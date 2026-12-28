"""Apply a parameter override patch to the already-imported unit modules.

An override is ``{"D01R.ANTISOLVENT_FLOW": 0.005}``: a module constant and
the value to put there, applied after the model script has imported and
before anything is built. The unit scripts' .py files are never touched.

Two kinds of target:

plain constants
    read inside the builder's body, so a plain assignment is enough
    (``D01R.ANTISOLVENT_FLOW``, every kinetics tuple, the grids).

constants captured as a builder's default argument
    bound when the module imported, so an assignment is ignored
    (``CR02H.FLOW_A_PUSH``, see PLAN.md section 4, hazard A). For these the
    value is also bound onto the builder with ``functools.partial``, which
    leaves the model script's call site alone.

``CAPTURED`` is not typed in: it is derived from
``introspect.captured_defaults``, so a constant that becomes a captured
default later is picked up without this module changing.
"""

from __future__ import annotations

import functools
from types import ModuleType
from typing import Any

import numpy as np


def captured_map() -> dict[str, list[tuple[str, str]]]:
    """``{"CR02H.FLOW_A_PUSH": [("build_reactor", "flow_a_push"), ...]}``."""
    from . import introspect

    found: dict[str, list[tuple[str, str]]] = {}
    for item in introspect.captured_defaults():
        key = f"{item['module']}.{item['constant']}"
        found.setdefault(key, []).append((item["function"], item["parameter"]))
    return found


def coerce(current: Any, value: Any) -> Any:
    """Make ``value`` look like what the constant already holds.

    JSON gives lists where the scripts hold tuples, arrays and per-species
    dicts; putting a list where a tuple was can change how a builder reads
    it, so the shape is preserved rather than trusted.
    """
    if isinstance(current, np.ndarray):
        return np.asarray(value, dtype=float)
    if isinstance(current, tuple):
        return tuple(value)
    if isinstance(current, dict) and isinstance(value, dict):
        return {key: coerce(current.get(key), item)
                for key, item in value.items()}
    if isinstance(current, bool):
        return bool(value)
    if isinstance(current, int) and not isinstance(current, bool):
        return int(value)
    if isinstance(current, float):
        return float(value)
    return value


def apply(patch: dict[str, Any],
          modules: dict[str, ModuleType]) -> list[dict]:
    """Apply ``patch`` and report what was done to each entry."""
    captured = captured_map()
    applied: list[dict] = []
    for key, value in patch.items():
        module_name, _, attribute = key.partition(".")
        module = modules.get(module_name)
        if module is None or not attribute:
            applied.append({"key": key, "status": "unknown module"})
            continue
        if not hasattr(module, attribute):
            applied.append({"key": key, "status": "unknown constant"})
            continue
        current = getattr(module, attribute)
        wanted = coerce(current, value)
        setattr(module, attribute, wanted)
        note = {"key": key, "status": "set",
                "was": _text(current), "now": _text(wanted)}
        for function, parameter in captured.get(key, []):
            builder = getattr(module, function, None)
            if builder is None:
                continue
            setattr(module, function,
                    functools.partial(builder, **{parameter: wanted}))
            note["status"] = "set and bound"
            note.setdefault("bound", []).append(f"{function}({parameter}=)")
        applied.append(note)
    return applied


def _text(value: Any) -> str:
    if isinstance(value, np.ndarray):
        return f"array[{value.size}]"
    return repr(value)
