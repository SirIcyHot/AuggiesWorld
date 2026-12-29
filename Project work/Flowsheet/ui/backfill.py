"""Import the results already saved in the repository as view-only runs.

    python -m ui.backfill            # every model that has saved streams
    python -m ui.backfill --model full

Each model writes its final-time streams to a JSON next to its script
(``flowsheet_profiles.MODELS[...]["streams"]``), and the full model's map
cache carries its unit classes and links as well. Those files hold the real
CVode and IDA runs -- the ones measured on a machine with Assimulo -- so
importing them means the UI has every model's stream table and assumptions
on the first launch, without solving anything.

What they cannot give is a time series: the repository saves profiles as
PNGs only. A backfilled run is therefore marked ``source: "imported"`` and
its Plots tab says so rather than drawing an empty axis. Re-solving a model
through ``ui.runner`` produces the series.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from . import assumptions as assumptions_mod
from . import layout, models, runstore


def _logged_wall(folder: Path) -> tuple[float | None, str]:
    """The wall time a run log in this folder reports, in seconds.

    The scripts print one summary line per solve, e.g. "Concurrent solve
    on CVode: 1025 states, 511 saved points, t = 16.0 h, 570.1 min wall".
    The last such line in the newest log is the run that folder is for.
    """
    best: tuple[float, str] | None = None
    for log in sorted(folder.glob("*.log")):
        try:
            text = log.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        found = re.findall(r"([\d.]+)\s*min wall", text)
        if found:
            best = (float(found[-1]) * 60.0, log.name)
    return best if best else (None, "")


def saved_streams(key: str) -> tuple[Path | None, dict]:
    """The streams JSON a model last wrote, and its parsed contents."""
    profiles = assumptions_mod.profiles()
    entry = profiles.MODELS.get(key)
    if entry is None:
        return None, {}
    path = models.FLOWSHEET_DIR / entry["streams"]
    if not path.is_file():
        return path, {}
    try:
        return path, json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return path, {}


def species_of(streams: dict) -> list[str]:
    """Species in database order, as far as the saved streams show them.

    The saved files drop a component that is zero everywhere in a stream, so
    the order is taken from the compound database and filtered to what
    appears -- the stream table's columns then match the other runs'.
    """
    models.on_path()
    from stream_volume import densities

    known = list(densities())
    seen = set()
    for row in streams.values():
        seen.update(row.get("liquid", {}))
        seen.update(row.get("solid", {}))
    ordered = [name for name in known if name in seen]
    ordered += sorted(name for name in seen if name not in known)
    return ordered


def balances(streams: dict) -> dict:
    """Mass in/out per unit, from the layout's own stream names."""
    def total(label: str) -> float:
        row = streams.get(label)
        if row is None:
            return 0.0
        return (sum(row.get("liquid", {}).values())
                + sum(row.get("solid", {}).values()))

    models.on_path()
    from flowsheet_tiers import ROOT                       # noqa: F401

    units = {}
    pairs = _unit_balances()
    for unit, (ins, outs) in pairs.items():
        mass_in = sum(total(s) for s in ins)
        mass_out = sum(total(s) for s in outs)
        units[unit] = {"in": mass_in, "out": mass_out,
                       "gap": mass_in - mass_out,
                       "relative": ((mass_in - mass_out) / mass_in
                                    if mass_in else 0.0),
                       "inlets": list(ins), "outlets": list(outs)}
    plant_in = sum(total(s) for s in layout.PLANT_IN)
    plant_out = sum(total(s) for s in layout.PLANT_OUT)
    units["Plant"] = {"in": plant_in, "out": plant_out,
                      "gap": plant_in - plant_out,
                      "relative": ((plant_in - plant_out) / plant_in
                                   if plant_in else 0.0),
                      "inlets": list(layout.PLANT_IN),
                      "outlets": list(layout.PLANT_OUT)}
    return units


def _unit_balances() -> dict:
    """``UNIT_BALANCES`` without importing a model script.

    Importing full/Coupled to read a constant would rewrite the unit
    modules for the rest of the process, which is exactly what the
    one-model-per-process rule forbids; the pairs are derived from the
    layout instead.
    """
    pairs: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {}
    for block in layout.BLOCKS:
        upstream = [edge["stream"] for edge in layout.EDGES
                    if edge["to"] == block["id"]]
        ins = tuple(upstream + list(block["feeds"]))
        outs = [block["outlet"]]
        if block.get("waste"):
            outs.append(block["waste"])
        if ins:
            pairs[block["id"]] = (ins, tuple(outs))
    return pairs


def import_model(key: str, runs_dir: Path | None = None) -> str | None:
    """Write one model's saved streams into the run store."""
    path, saved = saved_streams(key)
    streams = saved.get("streams") or {}
    if not streams:
        return None

    species = species_of(streams)
    rows = {}
    models.on_path()
    from stream_volume import record_volume

    for label, row in streams.items():
        entry = {
            "temp": float(row.get("temp", 0.0)),
            "liquid": {k: float(v) for k, v in row.get("liquid", {}).items()},
            "solid": {k: float(v) for k, v in row.get("solid", {}).items()},
        }
        entry["total"] = sum(entry["liquid"].values()) + sum(entry["solid"].values())
        entry["crystals"] = sum(entry["solid"].values())
        entry["volume_Ls"] = record_volume(entry)
        if "holdup_L" in row:
            entry["holdup_L"] = float(row["holdup_L"])
        rows[label] = entry

    order = [name for name in _stream_order() if name in rows]
    order += [name for name in rows if name not in order]

    model = models.MODELS.get(key)

    # Is this streams file from the run its folder's log describes?
    #
    # The scripts pass one `wall` to both print_report and save_streams,
    # so a folder's log and its JSON must agree. Where they do not, the
    # folder holds artifacts of two different runs and the JSON is
    # whichever ran last -- usually a short --runtime check, whose
    # numbers are nowhere near steady state.
    #
    # full/Coupled/results_recycle is the live case: the JSON says
    # wall_s = 191 s and the log beside it says 570.1 min. Comparing
    # them stream by stream, the specified feeds (Feed C, Feed B, A
    # push) match to the digit while every cake is empty -- F01R cake
    # and W02R cake are 0.52 and 0.47 g/s in the log and exactly zero
    # in the JSON, and the whole R train carries no solid at all. That
    # is an unconverged run, not a noisy one.
    #
    # The folder's own log is the authority; the registry's quoted wall
    # time is the fallback where there is no log.
    saved_wall = saved.get("wall_s")
    logged_wall, log_name = _logged_wall(path.parent)
    quoted_wall = (model.wall_min * 60.0) if model and model.wall_min else None
    against, source = ((logged_wall, log_name) if logged_wall
                       else (quoted_wall, "the registry"))

    mismatch = None
    if saved_wall and against:
        ratio = max(saved_wall, against) / min(saved_wall, against)
        if ratio >= 2.0:
            mismatch = (
                f"this streams file took {saved_wall / 60:.1f} min but "
                f"{source} reports {against / 60:.1f} min for the same "
                f"folder ({ratio:.0f}x apart), so they are not the same "
                f"run. The scripts write both from one timer, so the "
                f"folder holds two runs and this is whichever ran last "
                f"-- most likely a short --runtime check that never "
                f"reached steady state. Its plant time is the "
                f"registry's 16 h and is not read from the file")

    config = {
        "model": key,
        "runtime_s": 16 * 3600.0,
        "points": None,
        "solver": {"integrator": model.integrator if model else "CVode"},
        "overrides": {},
        "label": f"imported from {path.name}",
        "source": "imported",
        # Not "ok": find_by_hash only offers an "ok" run as an already
        # solved config, and a run this far from steady state must never
        # be handed back as the answer to a 16 h request. The UI shows
        # any other status in the run picker and the header.
        "status": "unverified" if mismatch else "ok",
        "started": datetime.fromtimestamp(path.stat().st_mtime,
                                          timezone.utc).isoformat(
                                              timespec="seconds"),
        "solver_note": {"states": model.states if model else None,
                        "wall_min": model.wall_min if model else None},
        "provenance": {"started": datetime.fromtimestamp(
            path.stat().st_mtime, timezone.utc).isoformat(timespec="seconds"),
            "wall_s": saved_wall,
            "runtime_s_assumed": True,
            "mismatch": mismatch,
            "source_file": str(path.relative_to(models.FLOWSHEET_DIR))},
    }
    config["hash"] = runstore.config_hash(config)
    run_id = f"imported-{key}"
    folder = runstore.create(run_id, runs_dir)

    runstore.write_json(folder, "run.json", config)
    runstore.write_json(folder, "streams.json",
                        {"species": species, "streams": rows,
                         "balances": balances(streams), "order": order})
    runstore.write_json(folder, "units.json",
                        {"species": species, "units": _units_from_cache(key),
                         "order": [], "contested": {},
                         "captured_defaults": [], "fingerprint": None})
    runstore.write_json(folder, "assumptions.json", {
        "written": assumptions_mod.written(key), "derived": [],
        "argued_with": []})
    (folder / "report.txt").write_text(
        f"Imported from {path}.\n\nThis run holds the final-time streams the "
        f"script saved. The repository keeps its profiles as PNGs, so there "
        f"is no time series to show; solve the model through ui.runner for "
        f"one.\n", encoding="utf-8")
    return run_id


def _stream_order() -> list[str]:
    """Process order, from the layout."""
    order: list[str] = []
    for block in layout.BLOCKS:
        order.extend(block["feeds"])
        order.append(block["outlet"])
        if block.get("waste"):
            order.append(block["waste"])
    return order


def _units_from_cache(key: str) -> dict:
    """The full model's map cache also saved each unit's class and solids."""
    path = (models.FLOWSHEET_DIR / "full/Coupled/results"
            / "flowsheet_map_cache.json")
    if key != "full" or not path.is_file():
        return {}
    try:
        cached = json.loads(path.read_text(encoding="utf-8")).get("units", {})
    except json.JSONDecodeError:
        return {}
    out = {}
    for unit, entry in cached.items():
        info = entry.get("class", {})
        out[unit] = {
            "class": info.get("name", "?"), "module": info.get("module", "?"),
            "mixins": info.get("mixins", []), "phases": [],
            "solids": entry.get("solids", []), "reactions": None,
            "utility": None, "settings": [], "constants": [],
            "settings_note": "imported from the saved map cache, which holds "
                             "the unit classes and solids but not the "
                             "settings; solve the model for those",
        }
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", action="append", default=None,
                        help="a model key; repeatable, default every one")
    parser.add_argument("--runs-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    profiles = assumptions_mod.profiles()
    keys = args.model or list(profiles.MODELS)
    for key in keys:
        run_id = import_model(key, args.runs_dir)
        path, _ = saved_streams(key)
        if run_id:
            print(f"  {key:14} -> {run_id}")
        else:
            print(f"  {key:14} -- no saved streams at {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
