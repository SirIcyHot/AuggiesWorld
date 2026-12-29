"""Turn a solved flowsheet into the JSON the UI reads.

The shapes follow what the repository already writes, so one format serves
both the UI and the existing scripts:

``streams.json``
    ``{"streams": {label: {temp, liquid: {species: kg/s}, solid: {...},
    holdup_L, volume_Ls}}, "balances": {...}, "species": [...]}`` -- the
    ``streams`` block is exactly the shape of
    ``full/Coupled/results/flowsheet_map_cache.json`` and of every
    ``flowsheet_*_streams.json``, with volume and holdup added from
    ``stream_volume.py``.

``series.json``
    ``{"units": {unit: {time_s, temp, dissolved: {species: [...]},
    crystals: {...}}}}`` -- new; the repository has only PNGs of these.

``units.json``
    what each unit op is and the kinetics it was *built* with, read off the
    vessel rather than off the module constants, so the UI shows what the
    solver was given.

Numbers are rounded on the way out: twelve significant digits in the
stream table (the reports quote four), six in a time series. Twelve is
enough that the exported table matches what the scripts print to the digit,
which a test asserts; six keeps ``series.json`` to a sensible size without
touching anything a person reads off a chart.
"""

from __future__ import annotations

import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import assumptions as assumptions_mod
from . import layout
from . import introspect, models, runstore


def _round(value: float, digits: int = 12) -> float:
    try:
        return float(f"%.{digits}g" % float(value))
    except (TypeError, ValueError):
        return 0.0


def _series_round(values: list[float], digits: int = 6) -> list[float]:
    return [_round(v, digits) for v in values]


# ------------------------------------------------------------- provenance
def git_commit(repo: Path | None = None) -> str | None:
    repo = repo or models.PROJECT_DIR
    try:
        out = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def git_dirty(repo: Path | None = None) -> bool:
    """Does the checkout have changes the commit does not describe?

    Without this, a page built mid-edit stamps itself with the last
    commit and looks like that build, which is wrong precisely while
    you are iterating and comparing exports.
    """
    repo = repo or models.PROJECT_DIR
    try:
        out = subprocess.run(["git", "-C", str(repo), "status", "--porcelain"],
                             capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return False
    return bool(out.stdout.strip())


def provenance(wall_s: float | None = None,
               started: str | None = None) -> dict:
    pharmapy = None
    try:                                  # the package exposes no __version__
        from importlib.metadata import version
        pharmapy = version("pharmapy-org")
    except Exception:
        try:
            import PharmaPy
            pharmapy = getattr(PharmaPy, "__version__", None)
        except Exception:
            pharmapy = None
    return {
        "started": started or datetime.now(timezone.utc).isoformat(
            timespec="seconds"),
        "wall_s": None if wall_s is None else _round(wall_s, 6),
        "git_commit": git_commit(),
        "pharmapy": pharmapy,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }


# ------------------------------------------------------------- streams
def stream_payload(adapter, run) -> dict:
    """Final-time streams, with volume flow and holdup, plus the balances."""
    models.on_path()
    from stream_volume import record_volume

    species = adapter.species()
    table = adapter.stream_table(run)
    holdup = adapter.holdups(run)

    streams: dict[str, dict] = {}
    for label, entry in table.items():
        row = {
            "temp": _round(entry["temp"]),
            "liquid": {n: _round(v) for n, v in entry["liquid"].items()},
            "solid": {n: _round(v) for n, v in entry["solid"].items()},
        }
        row["total"] = _round(sum(row["liquid"].values())
                              + sum(row["solid"].values()))
        row["crystals"] = _round(sum(row["solid"].values()))
        # record_volume takes the saved-JSON shape, which is what `row` is.
        row["volume_Ls"] = _round(record_volume(row))
        if label in holdup:
            row["holdup_L"] = _round(holdup[label])
        streams[label] = row

    return {
        "species": species,
        "streams": streams,
        "balances": adapter.balances(table),
        "order": list(table.keys()),
    }


# ------------------------------------------------------------- series
def series_payload(adapter, run) -> dict:
    """Each unit's discharge vs time, rounded for transport."""
    raw = adapter.series(run)
    units: dict[str, dict] = {}
    for unit, record in raw.items():
        units[unit] = {
            "time_s": _series_round(record["time_s"], 9),
            "temp": _series_round(record.get("temp") or []),
            "dissolved": {s: _series_round(v)
                          for s, v in record["dissolved"].items()},
            "crystals": {s: _series_round(v)
                         for s, v in record["crystals"].items()},
        }
    first = next(iter(units.values()), None)
    return {
        "units": units,
        "time_s": first["time_s"] if first else [],
        "settling": {u: _round(v, 6)
                     for u, v in (adapter.settling(run) or {}).items()},
    }


# ------------------------------------------------------------- units
def _filter_class(module) -> str:
    """What a filter module actually builds.

    Read rather than assumed. Today every one of them builds a
    ContinuousFilter, but a flowsheet that swaps in the NutscheFilter
    would still route through here, and a panel headed
    "F01H — ContinuousFilter" over a nutsche's settings is a lie that
    costs nothing to avoid.
    """
    builder = getattr(module, "build_filter", None)
    if callable(builder):
        try:
            return type(builder()).__name__
        except Exception:                                # noqa: BLE001
            pass
    for name in dir(module):
        if name.endswith("Filter") and isinstance(
                getattr(module, name, None), type):
            return name
    return "filter"


def units_payload(adapter, run, cv=None) -> dict:
    """What each unit op is, what it was built with, and every setting it has.

    Three layers, most trustworthy first: the structured kinetics read off
    the built vessel (what the solver was actually given), the unit script's
    constants as they stand after the model has had its way with them (the
    grid the Unit ops tab shows), and the script's own settings table where
    its signature allows it to be called.
    """
    import importlib

    species = adapter.species()
    cv = cv if cv is not None else getattr(run, "cv", None)
    info = introspect.unit_info(cv, species) if cv is not None else {}
    contested = introspect.contested(adapter.before, adapter.after)

    transfer = getattr(adapter, "transfer_laws", None)
    laws = transfer(run) if callable(transfer) else {}

    for unit, detail in info.items():
        rows, why = introspect.settings_rows(unit, run.vessels[unit])
        detail["settings"] = rows
        detail["settings_note"] = why
        try:
            module = importlib.import_module(unit)
            detail["constants"] = introspect.module_constants(
                unit, module, contested)
        except Exception as error:
            detail["constants"] = []
            detail["constants_note"] = (f"{unit} did not import: "
                                        f"{type(error).__name__}")
        if unit in laws:
            detail["transfer_laws"] = laws[unit]
            # The lite model has no population balances, so the solid phases
            # carry no target species; the species that move are the ones
            # with a transfer law.
            if not detail["solids"]:
                detail["solids"] = [law["species"] for law in laws[unit]]

    # The filters. A filter is a steady-state split inside a link, not a
    # vessel, so it has no entry in cv.members and would otherwise have no
    # row in the grid -- even though its solids loss and cake moisture
    # reach the solver, which is exactly what the prover says about them.
    # The plant diagram already draws them (dashed); this gives them their
    # settings too.
    for unit in layout.LINK_UNITS:
        if unit in info:
            continue
        try:
            module = importlib.import_module(unit)
        except Exception:                                # noqa: BLE001
            continue
        info[unit] = {
            "class": _filter_class(module),
            "module": unit,
            "mixins": [],
            "phases": [],
            "solids": [],
            "reactions": None,
            "utility": None,
            "built_rows": [],
            "settings": [],
            "settings_note": (
                f"{unit} is a steady-state split evaluated inside a link, "
                "not a vessel, so it has no state to report -- its "
                "settings are the constants below."),
            "link": True,
            "constants": introspect.module_constants(unit, module,
                                                     contested),
        }

    return {
        "species": species,
        "units": info,
        "order": list(info.keys()),
        "contested": contested,
        "captured_defaults": introspect.captured_defaults(),
        "fingerprint": introspect.fingerprint(cv) if cv is not None else None,
    }


# ------------------------------------------------------------- assumptions
def assumptions_payload(model_key: str, contested: dict, patch: dict,
                        solver_note: dict | None) -> dict:
    return {
        "written": assumptions_mod.written(model_key),
        "derived": assumptions_mod.derived(contested, solver_note),
        "argued_with": assumptions_mod.argued_with(patch, contested),
    }


# ------------------------------------------------------------- the whole run
def write_run(folder: Path, config: dict, adapter, run,
              report: str = "", log: str = "") -> dict:
    """Write every file of one solved run and return the stored config."""
    cv = getattr(run, "cv", None)
    solver_note = None
    note = getattr(adapter, "solver_note", None)
    if callable(note):
        try:
            solver_note = note(run)
        except Exception:
            solver_note = None

    streams = stream_payload(adapter, run)
    series = series_payload(adapter, run)
    units = units_payload(adapter, run, cv)
    notes = assumptions_payload(config["model"], units["contested"],
                               config.get("overrides") or {}, solver_note)

    stored = dict(config)
    stored["hash"] = runstore.config_hash(config)
    stored["status"] = "ok"
    stored["solver_note"] = solver_note
    stored["provenance"] = provenance(getattr(run, "wall_s", None),
                                      config.get("started"))
    stored["fingerprint"] = units["fingerprint"]
    # What the override layer actually did to each constant, including
    # which builders it had to bind. An override recorded as "set" that
    # the layer could not bind is the difference between a run that means
    # what it says and one that quietly ignored an edit.
    stored["override_notes"] = getattr(adapter, "override_notes", []) or []

    runstore.write_json(folder, "run.json", stored)
    runstore.write_json(folder, "streams.json", streams)
    runstore.write_json(folder, "series.json", series)
    runstore.write_json(folder, "units.json", units)
    runstore.write_json(folder, "assumptions.json", notes)
    (folder / "report.txt").write_text(report, encoding="utf-8")
    if log:
        (folder / "log.txt").write_text(log, encoding="utf-8")
    return stored


def write_failure(folder: Path, config: dict, error: BaseException,
                  log: str = "") -> dict:
    """Record a solve that did not finish, with enough to see why."""
    import traceback

    stored = dict(config)
    stored["hash"] = runstore.config_hash(config)
    stored["status"] = "failed"
    stored["error"] = {"type": type(error).__name__, "message": str(error),
                       "traceback": "".join(traceback.format_exception(
                           type(error), error, error.__traceback__))[-8000:]}
    stored["provenance"] = provenance(None, config.get("started"))
    runstore.write_json(folder, "run.json", stored)
    if log:
        (folder / "log.txt").write_text(log, encoding="utf-8")
    return stored
