"""What a model assumes, and which edits argue with it.

Three sources, in the order the Assumptions tab shows them:

written down
    ``flowsheet_profiles.py`` -- ``SHARED_ASSUMPTIONS``, each model's
    ``changes``, and the per-unit solids-model lines. Typed in from the
    script docstrings by hand, so the tab quotes the script and its commit
    beside them.

derived from the run
    the constants the model rewrote on import, the grids it chose, the
    tear count, which units had their nucleation and growth zeroed.

argued with by your edits
    an override that lands on a constant the model itself sets, or on one
    the written assumptions depend on (``CAKE_LIQUID_DESIGN`` and the
    mother liquor it stands for). These are the reason the tab is not
    static text.

``flowsheet_profiles`` imports nothing, so this module is safe to use from
the server without a flowsheet or PharmaPy being loaded.
"""

from __future__ import annotations

from types import ModuleType

from . import models

#: Assumptions that a given constant puts in doubt when it is overridden.
#: Keyed by "<module>.<constant>"; the text says what to re-check and why.
SENSITIVE: dict[str, str] = {
    "CR02H.CR02_TEMPERATURE":
        "D02H's and D01H's S0 and temperature are fixed at CR02H's design "
        "mother liquor (CAKE_LIQUID_DESIGN, CAKE_TEMPERATURE_DESIGN). "
        "Moving CR02H's temperature moves that liquor, so the fixed S0 no "
        "longer matches the run. The report's CAKE_LIQUID_DESIGN warning is "
        "the check.",
    "CR02H.FLOW_A_PUSH":
        "The A push sets CR02H's mother liquor, which fixes D02H's and "
        "D01H's S0 (CAKE_LIQUID_DESIGN). Re-check the warning in the report.",
    "CR01H.FLOW_A":
        "Feed A feeds CR01H and so, through CR02H, the liquor behind "
        "CAKE_LIQUID_DESIGN.",
    "CR01H.FLOW_B":
        "Feed C feeds CR01H and so, through CR02H, the liquor behind "
        "CAKE_LIQUID_DESIGN.",
    "D01R.ANTISOLVENT_FLOW":
        "The B flow sets how much of D, E and J crystallizes in D01R, which "
        "the assumption 'the rest crystallizes in D01R' rests on. CR02R's "
        "made-up Apelblat solubilities were set so ~20 % crystallizes there "
        "and the rest here.",
    "D03R.DISSOLVING_SPECIES":
        "D03R dissolving only D and E is why J leaves as solid in the "
        "product, and why the product's dissolved shares are quoted for D "
        "and E alone.",
    "F01H.SOLIDS_LOSS": "F02H uses F01H's settings; both filters change.",
    "F01H.CAKE_MOISTURE": "F02H uses F01H's settings; both filters change.",
    "F01R.SOLIDS_LOSS": "F02R uses F01R's settings; both filters change.",
    "F01R.CAKE_MOISTURE": "F02R uses F01R's settings; both filters change.",
}


def profiles() -> ModuleType:
    """``flowsheet_profiles`` -- plain data, no PharmaPy."""
    models.on_path()
    import flowsheet_profiles

    return flowsheet_profiles


def written(model_key: str) -> dict:
    """The assumptions typed into ``flowsheet_profiles`` for this model."""
    fp = profiles()
    entry = fp.MODELS.get(model_key)
    if entry is None:
        return {"known": False, "model": model_key, "shared": [],
                "changes": [], "units": {}, "title": model_key,
                "summary": "", "source": "", "recycle": None}
    kinds = fp.SOLIDS_KINDS
    return {
        "known": True,
        "model": model_key,
        "title": entry["title"],
        "summary": entry["summary"],
        "source": entry["source"],
        "recycle": bool(entry["recycle"]),
        "shared": list(fp.SHARED_ASSUMPTIONS),
        "changes": list(entry["changes"]),
        "units": {unit: {"kind": kind, "kind_label": kinds[kind][0],
                         "colour": kinds[kind][1], "lines": list(lines)}
                  for unit, (kind, lines) in entry["units"].items()},
        "scripts": [{"script": s, "coupling": c, "solver": v, "wall": w,
                     "states": n} for s, c, v, w, n in entry["scripts"]],
    }


def derived(contested: dict[str, dict], solver_note: dict | None) -> list[dict]:
    """Assumptions the run itself shows, from the contested-constant diff."""
    out: list[dict] = []
    grids = {key: value for key, value in contested.items()
             if key.endswith(("SIZE_GRID", "_GRID"))}
    if grids:
        out.append({
            "kind": "grids",
            "title": f"{len(grids)} size grids are the model's, not the "
                     "unit scripts'",
            "detail": "The crystal populations travel between vessels "
                      "unchanged, so each chain shares one grid; the model "
                      "script sets it on every unit in the chain.",
            "items": [{"key": key, "script": value["script"],
                       "model": value["model"]}
                      for key, value in sorted(grids.items())],
        })
    zeroed = {key: value for key, value in contested.items()
              if key.endswith(("NUCL_PRIM", "NUCL_SEC", "GROWTH",
                               "DISSOLUTION"))}
    if zeroed:
        out.append({
            "kind": "kinetics",
            "title": f"{len(zeroed)} kinetic constants are overridden by the "
                     "model",
            "detail": "This model sets these itself; the value in the unit "
                      "script is not what was solved.",
            "items": [{"key": key, "script": value["script"],
                       "model": value["model"]}
                      for key, value in sorted(zeroed.items())],
        })
    other = {key: value for key, value in contested.items()
             if key not in grids and key not in zeroed}
    if other:
        out.append({
            "kind": "other",
            "title": f"{len(other)} other constants are set by the model",
            "detail": "Rewritten when the model script imported.",
            "items": [{"key": key, "script": value["script"],
                       "model": value["model"]}
                      for key, value in sorted(other.items())],
        })
    if solver_note:
        tears = solver_note.get("tears")
        if tears:
            out.append({"kind": "tears",
                        "title": f"{tears} recycle tear(s) in the solve",
                        "detail": "A tear is iterated to consistency rather "
                                  "than solved directly.",
                        "items": []})
    return out


def argued_with(patch: dict, contested: dict[str, dict]) -> list[dict]:
    """Where the current overrides collide with the model or an assumption."""
    out: list[dict] = []
    for key in sorted(patch):
        if key in contested:
            out.append({
                "key": key, "severity": "overridden",
                "message": "This model sets this constant itself when it "
                           "imports, so your edit is applied after it and "
                           "does take effect -- but the value shown in the "
                           "unit script is not the model's.",
                "model_value": contested[key]["model"],
            })
        if key in SENSITIVE:
            out.append({"key": key, "severity": "assumption",
                        "message": SENSITIVE[key]})
    return out
