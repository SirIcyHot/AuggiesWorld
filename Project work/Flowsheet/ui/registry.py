"""What can be edited, in what units, and within what bounds.

The registry is *derived*. Every upper-case constant of a unit script is a
candidate; this module decides which of them a person may change, what the
number means, and what counts as a sane value. Nothing here is a list of
parameters typed in by hand, because such a list goes stale the moment a
script gains a constant -- what is typed in is the meaning: that a name
containing ``TEMPERATURE`` is kelvin and must be positive, that
``SOLIDS_LOSS`` is a fraction, that a ``(k, Ea, order)`` triple has those
three parts in that order.

Three things stop an edit from being offered:

structural
    species lists, database paths, plot colours, reaction stoichiometry.
    Changing these is changing the flowsheet, not a parameter, and the
    override layer cannot do it safely -- ``REACTIONS`` is read at import
    to build the kinetics object, and a species list must match the
    database. ``introspect.STRUCTURAL`` names them.

no proven effect
    a constant the build does not read. ``prove.py`` perturbs each
    candidate and watches the build fingerprint; one that does not move it
    is shown but not editable, with the reason, rather than quietly
    accepting a value that goes nowhere. That is hazard C of PLAN.md
    section 4, turned into a property of the registry.

not a number
    text, paths and objects. A person editing those wants the script.

Bounds are rejections, not opinions: a negative absolute temperature, a
mass fraction above one, a NaN. Anything physically possible is allowed
through even when it is a bad idea -- the Assumptions tab is where an edit
that argues with the model gets argued with.
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from . import introspect

#: What a constant's name says its value means. First match wins.
UNITS: tuple[tuple[str, str], ...] = (
    ("CRYSTAL_SIZE_GRID", "um"),
    ("SIZE_GRID", "um"),
    ("TEMPERATURE", "K"),
    ("TEMP", "K"),
    ("ANTISOLVENT_FLOW", "kg/s"),
    ("FLOW", "kg/s"),
    ("MAKEUP", "kg/s"),
    ("CHARGE", "kg"),
    ("MASS", "kg"),
    ("WASH", "kg/s"),
    ("VOLUME", "m3"),
    ("DIAMETER", "m"),
    ("HEIGHT", "m"),
    ("H_CONV", "W/m2/K"),
    ("SOLIDS_LOSS", "fraction"),
    ("CAKE_MOISTURE", "fraction"),
    ("MOISTURE", "fraction"),
    ("RUNTIME", "s"),
    ("ACTIVATION", "J/mol"),
    ("HEAT_OF_REACTION", "J/mol"),
    ("SOLUBILITY", "kg/kg solvent"),
    ("RATE_CONSTANT", "1/s"),
)

#: A constant whose value is a fraction of one. Checked, not guessed at.
FRACTIONS = ("SOLIDS_LOSS", "CAKE_MOISTURE", "MOISTURE", "EFFICIENCY",
             "RECOVERY", "SPLIT", "PURITY")

#: Names whose value cannot be negative, whatever else is true of it.
NON_NEGATIVE = ("FLOW", "MASS", "CHARGE", "VOLUME", "DIAMETER", "HEIGHT",
                "RUNTIME", "TEMPERATURE", "TEMP", "SIZE_GRID", "MAKEUP",
                "WASH", "NUCL_", "GROWTH", "DISSOLUTION", "SOLUBILITY",
                "RATE_CONSTANT", "H_CONV", "POINTS", "KV")

#: The parts of the kinetic triples the scripts use, in order. The unit
#: scripts write these as ``(pre-exponential, activation energy, order)``
#: and PharmaPy reads them positionally, so naming them is the difference
#: between an editable row and three anonymous numbers.
TRIPLE_PARTS = {
    "NUCL_PRIM": ("k_b primary", "Ea", "order in supersaturation"),
    "NUCL_SEC": ("k_b secondary", "Ea", "order in supersaturation"),
    "GROWTH": ("k_g", "Ea", "order in supersaturation"),
    "DISSOLUTION": ("k_d", "Ea", "order in undersaturation"),
}

#: Three numbers that describe an evenly spaced grid, which is how the
#: scripts always build theirs (``np.arange``).
GRID_PARTS = ("first cell", "last cell", "step")


def units_of(name: str) -> str:
    for needle, unit in UNITS:
        if needle in name:
            return unit
    return ""


def parts_of(name: str, value: Any) -> list[str] | None:
    """Names for the elements of a tuple, where the scripts give them one."""
    for needle, parts in TRIPLE_PARTS.items():
        if needle in name and isinstance(value, (tuple, list)) \
                and len(value) == len(parts):
            return list(parts)
    return None


def bounds_of(name: str) -> tuple[float | None, float | None]:
    """``(low, high)``; ``None`` for open."""
    if any(needle in name for needle in FRACTIONS):
        return (0.0, 1.0)
    if "TEMPERATURE" in name or name.endswith("TEMP"):
        return (0.0, None)      # absolute zero; no upper bound is defensible
    if any(needle in name for needle in NON_NEGATIVE):
        return (0.0, None)
    return (None, None)


def editable_kind(kind: str) -> bool:
    return kind in ("number", "tuple", "array", "mapping", "grid", "bool")


def entry(row: dict, proof: dict | None = None) -> dict:
    """One registry entry, from an ``introspect.module_constants`` row."""
    from . import assumptions as assumptions_mod

    name = row["name"]
    proof = proof or {}
    low, high = bounds_of(name)
    item = dict(row)
    item.update({
        "units": units_of(name),
        "low": low, "high": high,
        "parts": parts_of(name, row.get("value")),
        "sensitive": assumptions_mod.SENSITIVE.get(row["key"]),
    })
    if row.get("structural"):
        item["editable"] = False
        item["reason"] = (
            "structural: this names species, files or reactions rather than "
            "setting a number, and changing it is changing the flowsheet. "
            "Edit the script.")
    elif not editable_kind(row["kind"]):
        item["editable"] = False
        item["reason"] = f"not a number ({row['kind']})"
    elif row["key"] in proof and not proof[row["key"]]["reaches"]:
        item["editable"] = False
        item["reason"] = proof[row["key"]].get("note") or (
            "the build does not read this constant in this model, so an "
            "edit here would be accepted and then ignored")
    else:
        item["editable"] = True
        item["reason"] = ""
    if row["key"] in proof:
        item["proof"] = proof[row["key"]]
    if name.endswith("_GRID") and row["kind"] == "grid":
        item["parts"] = list(GRID_PARTS)
    return item


def build(unit_rows: dict[str, list[dict]],
          proof: dict | None = None) -> dict:
    """The whole registry: ``{unit: [entry, ...]}`` plus a count."""
    out: dict[str, Any] = {"units": {}, "editable": 0, "shown": 0}
    for unit, rows in unit_rows.items():
        entries = [entry(row, proof) for row in rows]
        out["units"][unit] = entries
        out["editable"] += sum(1 for item in entries if item["editable"])
        out["shown"] += len(entries)
    return out


# ------------------------------------------------------------- validation
class Invalid(ValueError):
    """A value the registry will not pass to the solver."""


def _finite(value: Any, where: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise Invalid(f"{where}: {value!r} is not a number") from None
    if math.isnan(number) or math.isinf(number):
        raise Invalid(f"{where}: {value!r} is not finite")
    return number


def _in_bounds(number: float, low, high, where: str, units: str) -> float:
    suffix = f" {units}" if units else ""
    if low is not None and number < low:
        raise Invalid(f"{where}: {number:g}{suffix} is below {low:g}"
                      + (" (a fraction of one)" if high == 1.0 else ""))
    if high is not None and number > high:
        raise Invalid(f"{where}: {number:g}{suffix} is above {high:g}"
                      + (" (a fraction of one)" if high == 1.0 else ""))
    return number


def validate(key: str, value: Any, current: Any) -> Any:
    """Check one override and return it in the shape the constant holds.

    Raises ``Invalid`` with a sentence a person can act on. The shape check
    is as important as the range one: PharmaPy reads these tuples
    positionally, so a triple arriving with two elements is a crash deep in
    a mechanism rather than a message here.
    """
    name = key.partition(".")[2] or key
    low, high = bounds_of(name)
    units = units_of(name)

    if isinstance(current, bool):
        if not isinstance(value, bool):
            raise Invalid(f"{key}: expected true or false")
        return value

    if isinstance(current, (int, float)) and not isinstance(current, bool):
        number = _in_bounds(_finite(value, key), low, high, key, units)
        return int(number) if isinstance(current, int) else number

    if isinstance(current, np.ndarray):
        return _validate_grid(key, value, current, low, high, units)

    if isinstance(current, (tuple, list)):
        if not isinstance(value, (tuple, list)):
            raise Invalid(f"{key}: expected {len(current)} numbers")
        if len(value) != len(current):
            parts = parts_of(name, current)
            wanted = (", ".join(parts) if parts
                      else f"{len(current)} numbers")
            raise Invalid(f"{key}: expected {wanted}, got {len(value)}")
        out = []
        for index, (was, now) in enumerate(zip(current, value)):
            label = f"{key}[{index}]"
            parts = parts_of(name, current)
            if parts:
                label = f"{key} ({parts[index]})"
            if isinstance(was, (tuple, list, np.ndarray, dict)):
                out.append(validate(label, now, was))
            else:
                out.append(_in_bounds(_finite(now, label), low, high,
                                      label, units))
        return tuple(out) if isinstance(current, tuple) else out

    if isinstance(current, dict):
        if not isinstance(value, dict):
            raise Invalid(f"{key}: expected a value per species")
        unknown = set(value) - set(current)
        if unknown:
            raise Invalid(f"{key}: {', '.join(sorted(unknown))} "
                          f"{'is' if len(unknown) == 1 else 'are'} not in "
                          f"this constant ({', '.join(sorted(current))})")
        return {name_: validate(f"{key}[{name_}]", item, current[name_])
                for name_, item in value.items()}

    raise Invalid(f"{key}: {type(current).__name__} cannot be edited here")


def _validate_grid(key: str, value: Any, current: np.ndarray,
                   low, high, units: str) -> np.ndarray:
    """A grid arrives as ``[first, last, step]`` or as the cells themselves.

    The scripts build every grid with ``np.arange``, so three numbers are
    what a person has to say; the full array is accepted too, for a grid
    that is not evenly spaced.
    """
    if isinstance(value, dict):
        value = [value.get("start"), value.get("stop"), value.get("step")]
    if not isinstance(value, (list, tuple, np.ndarray)):
        raise Invalid(f"{key}: expected first, last and step")
    numbers = [_finite(v, key) for v in np.ravel(np.asarray(value,
                                                            dtype=object))]
    if len(numbers) == 3 and current.size > 3:
        first, last, step = numbers
        if step <= 0:
            raise Invalid(f"{key}: the step must be above zero")
        if last <= first:
            raise Invalid(f"{key}: the last cell must be above the first")
        cells = int(math.floor((last - first) / step)) + 1
        if cells < 3:
            raise Invalid(f"{key}: {cells} cells is too few to resolve a "
                          "distribution; reduce the step")
        if cells > 4000:
            raise Invalid(f"{key}: {cells} cells -- the full model already "
                          "takes an hour at 501; reduce the range or raise "
                          "the step")
        for number in (first, last):
            _in_bounds(number, low, high, key, units)
        return np.arange(first, last + step * 0.5, step)
    grid = np.asarray(numbers, dtype=float)
    if grid.size < 3:
        raise Invalid(f"{key}: a grid needs at least three cells")
    if np.any(np.diff(grid) <= 0):
        raise Invalid(f"{key}: the cells must increase")
    for number in (float(grid[0]), float(grid[-1])):
        _in_bounds(number, low, high, key, units)
    return grid


def check(patch: dict[str, Any], current: dict[str, Any]) -> tuple[dict, list]:
    """Validate a whole patch. Returns the clean part and the complaints."""
    clean: dict[str, Any] = {}
    problems: list[dict] = []
    for key, value in patch.items():
        if key not in current:
            problems.append({"key": key, "message":
                             f"{key}: no such constant in this model"})
            continue
        try:
            clean[key] = validate(key, value, current[key])
        except Invalid as error:
            problems.append({"key": key, "message": str(error)})
    return clean, problems


def as_python(patch: dict[str, Any], current: dict[str, Any] | None = None
              ) -> str:
    """The patch as a Python snippet, to paste into a script or a session.

    The point of the JSON-override design was that the unit scripts stay
    the source of truth; this is the way back out, so an edit that proves
    itself in the UI can be made permanent by hand where it belongs.
    """
    current = current or {}
    lines = ["# Overrides from the flowsheet UI. Apply these after the "
             "model script",
             "# has imported and before build_flowsheet(), which is what "
             "ui/overrides.py does.",
             ""]
    by_module: dict[str, list[tuple[str, Any]]] = {}
    for key in sorted(patch):
        module, _, attribute = key.partition(".")
        by_module.setdefault(module, []).append((attribute, patch[key]))
    lines.append("import " + ", ".join(sorted(by_module)))
    lines.append("")
    for module in sorted(by_module):
        for attribute, value in by_module[module]:
            was = current.get(f"{module}.{attribute}")
            comment = f"    # was {_python(was)}" if was is not None else ""
            lines.append(f"{module}.{attribute} = {_python(value)}{comment}")
    captured = _captured_in(patch)
    if captured:
        lines += ["", "# These are captured as builder defaults, so the "
                  "assignment above is not",
                  "# enough on its own -- the value has to be bound onto "
                  "the builder too.",
                  "import functools"]
        for key, (function, parameter) in captured.items():
            module, _, attribute = key.partition(".")
            lines.append(
                f"{module}.{function} = functools.partial("
                f"{module}.{function}, {parameter}={module}.{attribute})")
    return "\n".join(lines) + "\n"


def _captured_in(patch: dict) -> dict[str, tuple[str, str]]:
    from . import overrides

    captured = overrides.captured_map()
    return {key: captured[key][0] for key in patch if key in captured}


def _python(value: Any) -> str:
    if isinstance(value, np.ndarray):
        flat = np.ravel(value).astype(float)
        if flat.size > 4:
            step = float(flat[1] - flat[0])
            return (f"np.arange({flat[0]:g}, {flat[-1] + step * 0.5:g}, "
                    f"{step:g})")
        return "np.array([" + ", ".join(f"{v:g}" for v in flat) + "])"
    if isinstance(value, tuple):
        return "(" + ", ".join(_python(v) for v in value) + ")"
    if isinstance(value, list):
        return "[" + ", ".join(_python(v) for v in value) + "]"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k!r}: {_python(v)}"
                               for k, v in value.items()) + "}"
    if isinstance(value, float):
        return repr(value)
    return repr(value)


def slug(key: str) -> str:
    """A DOM-safe id for a key, so the page can find a cell again."""
    return re.sub(r"[^A-Za-z0-9]+", "-", key).strip("-").lower()
