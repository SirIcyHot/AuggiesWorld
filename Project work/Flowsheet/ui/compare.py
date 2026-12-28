"""Two runs, side by side: what changed and what caused it.

A run on its own answers "what does the plant do". Two runs answer "what
does this parameter do", which is the question a study is actually asking,
and it is not one you can answer by reading two stream tables in
sequence -- the numbers that matter move in the fourth figure.

What is diffed, in the order the page shows it:

the configuration
    model, plant time, points, integrator, and the overrides. This comes
    first because every other difference has to be attributable to
    something here; a pair of runs that differ in their answer and not in
    their configuration is a bug in one of them.

the streams
    every species of every stream, absolute and relative. Relative is the
    useful one and the dangerous one: a 300 % change in a flow of 1e-9
    kg/s is noise, so each row carries both and the page sorts on the
    absolute size of the move.

the holdups and the closure
    whether the edit moved the inventory or broke the mass balance.

the settling
    whether both runs are at steady state. Comparing a settled run against
    one still filling is the most likely way to read an effect that is
    not there, so the comparison says so at the top rather than leaving
    it in a column on another tab.

Nothing here imports PharmaPy: it works on two exported runs.
"""

from __future__ import annotations

from typing import Any

#: Below this, a relative change is reported but not called a difference:
#: two integrators on the same problem disagree by about this much.
NOISE = 1e-6


def _total(row: dict) -> float:
    return (sum(row.get("liquid", {}).values())
            + sum(row.get("solid", {}).values()))


def config_diff(before: dict, after: dict) -> list[dict]:
    """What was changed between the two runs."""
    out: list[dict] = []
    for label, key in (("model", "model"), ("plant time [s]", "runtime_s"),
                       ("saved points", "points")):
        if before.get(key) != after.get(key):
            out.append({"what": label, "before": before.get(key),
                        "after": after.get(key), "kind": "config"})
    solver_before = before.get("solver") or {}
    solver_after = after.get("solver") or {}
    for key in sorted(set(solver_before) | set(solver_after)):
        if solver_before.get(key) != solver_after.get(key):
            out.append({"what": f"solver.{key}",
                        "before": solver_before.get(key),
                        "after": solver_after.get(key), "kind": "solver"})
    patch_before = before.get("overrides") or {}
    patch_after = after.get("overrides") or {}
    for key in sorted(set(patch_before) | set(patch_after)):
        if patch_before.get(key) != patch_after.get(key):
            out.append({"what": key, "before": patch_before.get(key),
                        "after": patch_after.get(key), "kind": "override"})
    if before.get("fingerprint") != after.get("fingerprint"):
        out.append({"what": "build fingerprint",
                    "before": before.get("fingerprint"),
                    "after": after.get("fingerprint"), "kind": "build"})
    return out


def explained(diff: list[dict], moved: bool) -> dict:
    """Whether the difference in the answer has a cause in the inputs.

    Two runs whose answers differ and whose configurations do not is
    either a non-deterministic solve or a bug, and it is worth saying so
    loudly rather than letting someone attribute the move to a parameter
    they did not change.
    """
    causes = [item for item in diff if item["kind"] != "solver"]
    if moved and not diff:
        return {"state": "unexplained",
                "message": "These two runs were configured identically and "
                           "did not give the same answer. That should not "
                           "happen: the same inputs and the same integrator "
                           "settle to the same numbers. Check the solver "
                           "tolerances before reading anything below as an "
                           "effect."}
    if moved and not causes:
        return {"state": "solver-only",
                "message": "Only the solver settings differ, so everything "
                           "below is integration error rather than "
                           "chemistry. That makes this a useful check on "
                           "the tolerances and a bad basis for a "
                           "conclusion."}
    if not moved and causes:
        return {"state": "no-effect",
                "message": "The inputs differ and the answer does not. "
                           "Either the parameter has no effect in this "
                           "model -- the Unit ops tab says which do -- or "
                           "neither run has settled."}
    return {"state": "ok", "message": ""}


def settling_note(before: dict, after: dict) -> dict | None:
    """Warn when the two runs are not comparable at steady state."""
    def worst(stored: dict) -> float | None:
        series = (stored.get("series") or {}).get("settling") or {}
        values = [abs(float(v)) for v in series.values()
                  if isinstance(v, (int, float))]
        return max(values) if values else None

    left, right = worst(before), worst(after)
    if left is None or right is None:
        return None
    if max(left, right) <= 0.01:
        return None
    unsettled = []
    if left > 0.01:
        unsettled.append(f"the baseline is still moving by {left:.2%} over "
                         "its last tenth")
    if right > 0.01:
        unsettled.append(f"this run is still moving by {right:.2%}")
    return {"severity": "warn",
            "message": "; ".join(unsettled)
                       + ". A run that has not settled is not a steady "
                         "state, so a difference between these two may "
                         "just be the two being at different points on "
                         "the way there. Solve for longer before reading "
                         "the table below."}


def streams(before: dict, after: dict, species: list[str]) -> dict:
    """Per-stream, per-species differences, biggest absolute move first."""
    left = (before.get("streams") or {}).get("streams") or {}
    right = (after.get("streams") or {}).get("streams") or {}

    rows: list[dict] = []
    for label in sorted(set(left) | set(right)):
        a, b = left.get(label), right.get(label)
        if a is None or b is None:
            rows.append({"stream": label, "missing": a is None and "before"
                         or "after"})
            continue
        row: dict[str, Any] = {
            "stream": label,
            "total": _pair(_total(a), _total(b)),
            "crystals": _pair(sum(a.get("solid", {}).values()),
                              sum(b.get("solid", {}).values())),
            "temp": _pair(a.get("temp", 0.0), b.get("temp", 0.0)),
            "species": {},
        }
        for name in species:
            one = a.get("liquid", {}).get(name, 0.0) \
                + a.get("solid", {}).get(name, 0.0)
            two = b.get("liquid", {}).get(name, 0.0) \
                + b.get("solid", {}).get(name, 0.0)
            if one or two:
                row["species"][name] = _pair(one, two)
        row["moved"] = any(part["moved"] for part in
                           [row["total"], row["crystals"], row["temp"]]
                           + list(row["species"].values()))
        rows.append(row)
    rows.sort(key=lambda item: -abs(item.get("total", {}).get("delta", 0.0)))

    balances = {}
    left_b = (before.get("streams") or {}).get("balances") or {}
    right_b = (after.get("streams") or {}).get("balances") or {}
    for unit in sorted(set(left_b) | set(right_b)):
        a, b = left_b.get(unit, {}), right_b.get(unit, {})
        balances[unit] = {
            "in": _pair(a.get("in", 0.0), b.get("in", 0.0)),
            "out": _pair(a.get("out", 0.0), b.get("out", 0.0)),
            "relative": _pair(a.get("relative", 0.0),
                              b.get("relative", 0.0)),
        }
    return {"rows": rows, "balances": balances,
            "moved": any(row.get("moved") for row in rows)}


def _pair(before: float, after: float) -> dict:
    """One number before and after, with both kinds of difference.

    Relative alone lies about small numbers and absolute alone lies about
    large ones, so both travel together and the caller decides.
    """
    before, after = float(before), float(after)
    delta = after - before
    relative = (delta / abs(before)) if abs(before) > 0 else None
    return {
        "before": before, "after": after, "delta": delta,
        "relative": relative,
        "moved": abs(delta) > 0 and (relative is None
                                     or abs(relative) > NOISE),
    }


def units(before: dict, after: dict) -> list[dict]:
    """Constants that differ between the two runs' built flowsheets.

    Not the same as the override list: this catches a constant that one
    model rewrote on import and the other did not, which is the real
    difference when the two runs are of different models.
    """
    def constants(stored: dict) -> dict:
        out = {}
        for detail in ((stored.get("units") or {}).get("units")
                       or {}).values():
            for row in detail.get("constants") or []:
                out[row["key"]] = row.get("display")
        return out

    left, right = constants(before), constants(after)
    out = []
    for key in sorted(set(left) | set(right)):
        if left.get(key) != right.get(key):
            out.append({"key": key, "before": left.get(key),
                        "after": right.get(key)})
    return out


def report(before: dict, after: dict) -> dict:
    """The whole comparison."""
    species = (after.get("streams") or {}).get("species") \
        or (before.get("streams") or {}).get("species") or []
    stream_diff = streams(before, after, species)
    config = config_diff(before.get("run") or {}, after.get("run") or {})

    # A run that was cancelled, capped or killed has a folder and a
    # run.json and no stream table. Compared with a finished run it looks
    # exactly like a run where nothing moved, and the verdict would read
    # "the inputs differ and the answer does not" -- a statement about
    # the chemistry, made from a missing file. Say what is actually true.
    empty = [_label(stored)["id"] or "?" for stored in (before, after)
             if not ((stored.get("streams") or {}).get("streams") or {})]
    if empty:
        verdict = {
            "state": "no-table",
            "message": (
                f"{' and '.join(empty)} has no stream table: the solve did "
                f"not get that far, so there is nothing here to compare. "
                f"Its status is on the Solver tab.")}
    else:
        verdict = explained(config, stream_diff["moved"])

    return {
        "before": _label(before),
        "after": _label(after),
        "species": species,
        "config": config,
        "verdict": verdict,
        "settling": settling_note(before, after),
        "streams": stream_diff,
        "units": units(before, after),
    }


def _label(stored: dict) -> dict:
    run = stored.get("run") or {}
    return {
        "id": run.get("id"), "model": run.get("model"),
        "label": run.get("label") or "",
        "runtime_s": run.get("runtime_s"), "points": run.get("points"),
        "overrides": run.get("overrides") or {},
        "fingerprint": run.get("fingerprint"),
        "wall_s": (run.get("provenance") or {}).get("wall_s"),
    }
