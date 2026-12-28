"""Read a built flowsheet, and guard the three hazards of PLAN.md section 4.

Three jobs:

``snapshot`` / ``contested``
    Every upper-case constant of the unit modules, before and after a model
    script is imported. The difference is what that model rewrites -- the
    grids, the zeroed nucleation and growth -- which the UI shows next to a
    parameter instead of pretending the script's value is live (hazard B).

``fingerprint``
    The numbers a *built* flowsheet carries: inlet flows and temperatures,
    phase masses and temperatures, every kinetic parameter, the jacket. Two
    builds that differ anywhere differ here, so perturbing a parameter and
    rebuilding says whether the edit reached the model (hazard C) -- which
    also catches a constant the builder captured as a default argument
    (hazard A) without being told it exists.

``captured_defaults``
    A static scan for hazard A itself: builder parameters whose default is a
    module constant, read at import and deaf to a later assignment.

Plus ``unit_info``, which reads what each unit op is and what kinetics it
uses off the built vessel rather than off the module constants, so what the
UI shows is what the solver was given.
"""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

from . import models


# ------------------------------------------------------------- constants
def _value(obj: Any) -> str:
    """A stable text form of a constant, arrays included."""
    if isinstance(obj, np.ndarray):
        flat = np.ravel(obj).astype(float)
        if flat.size > 4:
            step = flat[1] - flat[0] if flat.size > 1 else 0.0
            even = (flat.size > 2
                    and bool(np.allclose(np.diff(flat), step, rtol=1e-9)))
            span = f"{flat[0]:g} to {flat[-1]:g}"
            return (f"{flat.size} cells, {span}, step {step:g}" if even
                    else f"{flat.size} values, {span}")
        return "[" + ", ".join(f"{v:g}" for v in flat) + "]"
    return repr(obj)


def snapshot(modules: dict[str, ModuleType]) -> dict[str, str]:
    """``{"D01R.GROWTH": "<value>"}`` for every upper-case module constant."""
    out: dict[str, str] = {}
    for name, module in modules.items():
        for key, value in vars(module).items():
            if key.isupper() and not key.startswith("_"):
                out[f"{name}.{key}"] = _value(value)
    return out


def contested(before: dict[str, str],
              after: dict[str, str]) -> dict[str, dict[str, str]]:
    """Constants a model script rewrote at import, with both values."""
    return {key: {"script": before[key], "model": after[key]}
            for key in sorted(before)
            if key in after and before[key] != after[key]}


# ------------------------------------------------------------- fingerprint
def _finite(value: Any) -> float:
    try:
        number = float(np.sum(value))
    except (TypeError, ValueError):
        return 0.0
    return number if np.isfinite(number) else 0.0


def fingerprint_items(cv) -> list[tuple[str, str, Any]]:
    """(unit, what, value) for everything a build fixes numerically."""
    items: list[tuple[str, str, Any]] = []
    for name, vessel in sorted(cv.members.items()):
        for index, connection in enumerate(
                getattr(vessel, "inlet_connections", None) or []):
            stream = getattr(connection, "stream", None)
            if stream is None:
                continue
            for part in getattr(stream, "Streams", [stream]):
                items.append((name, f"inlet{index}.mass_flow",
                              round(_finite(getattr(part, "mass_flow", 0.0)), 12)))
                items.append((name, f"inlet{index}.temp",
                              round(_finite(getattr(part, "temp", 0.0)), 9)))
        # Vessel geometry and heat transfer. These reach the solver through
        # the energy balance, not through any phase, so a fingerprint of the
        # phases alone calls a diameter or a film coefficient inert.
        for attr in ("diam", "diam_tank", "vol_tank", "area_base", "area_ht",
                     "h_conv", "u_ht", "temp_ref", "isothermal", "adiabatic",
                     "ht_mode"):
            value = getattr(vessel, attr, None)
            if isinstance(value, bool) or isinstance(value, str):
                items.append((name, f"vessel.{attr}", value))
            elif isinstance(value, (int, float)):
                items.append((name, f"vessel.{attr}",
                              round(_finite(value), 12)))

        for index, phase in enumerate(vessel.Phases):
            items.append((name, f"phase{index}.mass",
                          round(_finite(getattr(phase, "mass", 0.0)), 12)))
            items.append((name, f"phase{index}.temp",
                          round(_finite(getattr(phase, "temp", 0.0)), 9)))
            # What the phase is made of, not only how much of it there is:
            # an initial composition changes the fractions and nothing else.
            for attr in ("mass_frac", "mole_frac", "mass_conc", "conc"):
                value = getattr(phase, attr, None)
                if isinstance(value, np.ndarray) and value.size:
                    items.append((name, f"phase{index}.{attr}",
                                  [round(float(v), 12)
                                   for v in np.ravel(value)]))
            for label, params in _kinetics(phase).items():
                items.append((name, f"phase{index}.{label}", params))
            grid = _grid(phase)
            if grid is not None:
                items.append((name, f"phase{index}.grid",
                              [len(grid), round(float(grid[0]), 9),
                               round(float(grid[-1]), 9)]))
        utility = getattr(vessel, "Utility", None)
        if utility is not None:
            items.append((name, "utility.mass_flow",
                          round(_finite(getattr(utility, "mass_flow", 0.0)), 12)))
            items.append((name, "utility.temp_in",
                          round(_finite(getattr(utility, "temp_in", 0.0)), 9)))
        # The lite model's transfer laws. Lite has no population balances:
        # each vessel carries one law per species, holding the solubility
        # read off the medium model's kinetics and whether that species
        # grows or dissolves. Everything lite does to the solids is in
        # here, so leaving it out would call every solubility inert.
        for index, law in enumerate(getattr(vessel, "lite_laws", None) or []):
            items.append((name, f"law{index}.species",
                          str(getattr(law, "species", ""))))
            items.append((name, f"law{index}.grows",
                          bool(getattr(law, "grows", False))))
            items.append((name, f"law{index}.dissolves",
                          bool(getattr(law, "dissolves", False))))
            kinetics = getattr(law, "kinetics", None)
            for attr in ("params", "coeff_solub", "solubility_type",
                         "custom_sol", "temp_ref"):
                value = getattr(kinetics, attr, None)
                if value is None or callable(value):
                    continue
                items.append((name, f"law{index}.{attr}", _numbers(value)))

        reactions = _reactions(vessel)
        if reactions is not None:
            for index, region in enumerate(reactions["regions"]):
                items.append((name, f"rxn{index}.params", region["params"]))
                items.append((name, f"rxn{index}.dh", region["delta_hrxn"]))

    # The links. A filter is not a vessel -- it is a steady-state split
    # evaluated inside the link -- so its settings live on the link's
    # coupling, and a fingerprint of the members alone would miss every
    # change to F01H, F02H, F01R and F02R.
    for index, link in enumerate(getattr(cv, "links", None) or []):
        label = getattr(link, "name", None) or f"link{index}"
        coupling = getattr(link, "coupling", None)
        items.append((label, "link.source", str(getattr(link, "source", ""))))
        items.append((label, "link.sink", str(getattr(link, "sink", ""))))
        items.append((label, "link.coupling", type(coupling).__name__))
        separator = getattr(coupling, "separator", None)
        for attr in ("solids_loss", "cake_moisture"):
            value = getattr(separator, attr, None)
            if value is not None:
                items.append((label, f"link.{attr}",
                              round(float(np.sum(value)), 12)))
        for attr in ("fraction", "solids_fraction"):
            value = getattr(coupling, attr, None)
            if isinstance(value, (int, float)):
                items.append((label, f"link.{attr}", round(float(value), 12)))
    return items


def _numbers(value: Any) -> Any:
    """A comparable, rounded form of whatever a kinetics object holds."""
    if isinstance(value, dict):
        return {str(key): _numbers(item) for key, item in sorted(value.items())}
    if isinstance(value, np.ndarray):
        if value.dtype == object:
            return [_numbers(item) for item in np.ravel(value)]
        return [round(float(v), 12) for v in np.ravel(value)]
    if isinstance(value, (list, tuple)):
        return [_numbers(item) for item in value]
    if isinstance(value, (bool, str)) or value is None:
        return value
    if isinstance(value, (int, float, np.generic)):
        return round(float(value), 12)
    return repr(value)


def fingerprint(cv) -> str:
    """A short digest of ``fingerprint_items``."""
    payload = repr(fingerprint_items(cv)).encode()
    return hashlib.sha1(payload).hexdigest()[:12]


# ------------------------------------------------------------- hazard A
def captured_defaults(project_dir: Path | None = None
                      ) -> list[dict[str, str]]:
    """Builder parameters whose default is one of the module's constants.

    Such a default is bound when the module is imported, so assigning the
    constant afterwards does nothing -- the override has to be bound onto
    the builder instead (``functools.partial``). Static, so it keeps working
    as the scripts grow.
    """
    project_dir = project_dir or models.PROJECT_DIR
    found: list[dict[str, str]] = []
    # Only the unit scripts: those are the modules the override layer can
    # reach, and a hit in anything else would be an override key that never
    # resolves. The file has to be the folder's own script (CR01H/CR01H.py),
    # not a study that lives beside it.
    for name in models.UNIT_MODULES:
        path = project_dir / name / f"{name}.py"
        if not path.is_file():
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        constants = {node.targets[0].id for node in tree.body
                     if isinstance(node, ast.Assign)
                     and isinstance(node.targets[0], ast.Name)
                     and node.targets[0].id.isupper()}
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef):
                continue
            if not node.name.startswith(("build_", "make_", "run_")):
                continue
            args = node.args.args + node.args.kwonlyargs
            defaults = ([None] * (len(node.args.args) - len(node.args.defaults))
                        + list(node.args.defaults) + list(node.args.kw_defaults))
            for arg, default in zip(args, defaults):
                if isinstance(default, ast.Name) and default.id in constants:
                    found.append({"module": path.stem, "function": node.name,
                                  "parameter": arg.arg, "constant": default.id})
    return found


# ------------------------------------------------------------- unit detail
def _kinetics(phase) -> dict[str, list[float]]:
    """``{"growth": [k, Ea, order], ...}`` from a phase's own mechanism."""
    mechanisms = getattr(phase, "mechanisms", None)
    if mechanisms is None:
        return {}
    if not isinstance(mechanisms, (list, tuple)):
        mechanisms = [mechanisms]
    out: dict[str, list[float]] = {}
    for mechanism in mechanisms:
        kinetics = getattr(mechanism, "mechanism_kinetics", None)
        params = getattr(kinetics, "params", None)
        if not isinstance(params, dict):
            continue
        for label, values in params.items():
            out[label] = np.asarray(values, dtype=float).round(12).tolist()
    return out


def _grid(phase):
    mechanisms = getattr(phase, "mechanisms", None)
    if mechanisms is None:
        return None
    if not isinstance(mechanisms, (list, tuple)):
        mechanisms = [mechanisms]
    for mechanism in mechanisms:
        grid = getattr(mechanism, "x_grid", None)
        if grid is not None and len(np.ravel(grid)):
            return np.ravel(np.asarray(grid, dtype=float))
    return None


def _target_species(phase, names: list[str]) -> list[str]:
    mechanisms = getattr(phase, "mechanisms", None)
    if mechanisms is None:
        return []
    if not isinstance(mechanisms, (list, tuple)):
        mechanisms = [mechanisms]
    species = []
    for mechanism in mechanisms:
        for index in np.ravel(getattr(mechanism, "target_ind", []) or []):
            index = int(index)
            if 0 <= index < len(names) and names[index] not in species:
                species.append(names[index])
    return species


# Kinetic parameters, as PharmaPy orders them inside CrystKinetics.params.
PARAM_LABELS = {
    "nucl_prim": ("k_bp [#/(s m3)]", "Ea_bp [J/mol]", "order b"),
    "nucl_sec": ("k_bs [#/(s m3)]", "Ea_bs [J/mol]", "order s1", "order s2"),
    "growth": ("k_g [um/s]", "Ea_g [J/mol]", "order g"),
    "dissolution": ("k_d [um/s]", "Ea_d [J/mol]", "order d"),
}
MECHANISM_TITLES = {"nucl_prim": "Primary nucleation",
                    "nucl_sec": "Secondary nucleation",
                    "growth": "Growth", "dissolution": "Dissolution"}


def unit_info(cv, species: list[str]) -> dict[str, dict]:
    """What each unit op is and what kinetics it was built with."""
    out: dict[str, dict] = {}
    for name, vessel in cv.members.items():
        phases = []
        for index, phase in enumerate(vessel.Phases):
            grid = _grid(phase)
            kinetics = _kinetics(phase)
            phases.append({
                "index": index,
                "family": getattr(phase, "phase_family", "?"),
                "species": _target_species(phase, species),
                "mass": round(_finite(getattr(phase, "mass", 0.0)), 12),
                "temp": round(_finite(getattr(phase, "temp", 0.0)), 6),
                "grid": (None if grid is None else
                         {"cells": int(len(grid)),
                          "start_um": round(float(grid[0]), 6),
                          "stop_um": round(float(grid[-1]), 6),
                          "step_um": (round(float(grid[1] - grid[0]), 6)
                                      if len(grid) > 1 else None)}),
                "kinetics": [
                    {"mechanism": label,
                     "title": MECHANISM_TITLES.get(label, label),
                     "params": values,
                     "labels": list(PARAM_LABELS.get(label, ()))[:len(values)],
                     "active": any(abs(v) > 0 for v in values[:1])}
                    for label, values in kinetics.items()],
                "solubility_basis": _solubility_basis(phase),
            })
        reactions = _reactions(vessel)
        out[name] = {
            "class": type(vessel).__name__,
            "module": type(vessel).__module__,
            "mixins": [base.__name__ for base in type(vessel).__bases__
                       if base.__name__ != type(vessel).__name__][:4],
            "phases": phases,
            "solids": [s for phase in phases if phase["family"] == "solid"
                       for s in phase["species"]],
            "reactions": reactions,
            "utility": _utility(vessel),
            "states": None,
        }
    return out


def _solubility_basis(phase) -> str | None:
    mechanisms = getattr(phase, "mechanisms", None)
    if mechanisms is None:
        return None
    if not isinstance(mechanisms, (list, tuple)):
        mechanisms = [mechanisms]
    for mechanism in mechanisms:
        kinetics = getattr(mechanism, "mechanism_kinetics", None)
        basis = getattr(kinetics, "solubility_basis", None)
        if basis:
            return str(basis)
    return None


def _reactions(vessel) -> dict | None:
    """The liquid reactions, from the vessel's intraphase processes.

    ``vessel.RxnKinetics`` is a write-only convenience setter in PharmaPy
    0.3.3 -- reading it raises -- so the kinetics are taken where they
    actually live, on each intraphase process's mechanism. The parameters
    arrive as a dict keyed by PharmaPy's own symbols (``k_1``,
    ``E_{a, 1}``), which is what the UI shows.
    """
    processes = vessel.__dict__.get("_intraphase_processes") or []
    found = []
    for process in processes:
        kinetics = getattr(getattr(process, "mechanism", None), "kinetics",
                           None)
        params = getattr(kinetics, "params", None)
        if not isinstance(params, dict):
            continue
        found.append({
            "params": {str(key): np.asarray(value, dtype=float)
                       .round(10).ravel().tolist()
                       for key, value in params.items()},
            "delta_hrxn": (np.asarray(kinetics.delta_hrxn, dtype=float)
                           .round(6).ravel().tolist()
                           if getattr(kinetics, "delta_hrxn", None) is not None
                           else None),
            "temp_ref": (round(float(kinetics.tref_hrxn), 6)
                         if getattr(kinetics, "tref_hrxn", None) is not None
                         else None),
        })
    if not found:
        return None
    first = found[0]["params"]
    count = max((len(v) for v in first.values()), default=0)
    return {"regions": found, "count": count,
            "k_params": next((v for k, v in first.items()
                              if k.startswith("k")), None),
            "ea_params": next((v for k, v in first.items()
                               if k.startswith("E")), None),
            "delta_hrxn": found[0]["delta_hrxn"],
            "temp_ref": found[0]["temp_ref"]}


def _utility(vessel) -> dict | None:
    utility = getattr(vessel, "Utility", None)
    if utility is None:
        return None
    return {"class": type(utility).__name__,
            "mass_flow": round(_finite(getattr(utility, "mass_flow", 0.0)), 9),
            "temp_in": round(_finite(getattr(utility, "temp_in", 0.0)), 6),
            "h_conv": round(_finite(getattr(utility, "h_conv", 0.0)), 6)}


# ------------------------------------------------------------- constants
#: Constants that describe the unit rather than parameterise it; shown in the
#: grid but never offered as editable, because they change a model's shape.
STRUCTURAL = ("DB_PATH", "DEFAULT_DATABASE_PATH", "HERE", "RESULTS_DIR",
              "PROJECT", "R02R_DIR", "SOLID_SPECIES", "CRYSTAL_SPECIES",
              "DISSOLVING_SPECIES", "REACTIONS", "REACTIONS_AS_WRITTEN",
              "REACTION_ORDERS", "TRANSFER_LAWS", "SOLUBILITY_BASIS",
              "SPECIES_COLORS", "TEXT_PRIMARY", "TEXT_MUTED", "GRID_COLOR",
              "SERIES_COLORS", "HEAT_TERM_LABELS", "SOLVENT_NAME",
              "ANTISOLVENT_NAME", "DESIGN_FEED", "DESIGN_FEED_SOLVENT")

#: What a constant's name says about the group it belongs in. First match
#: wins, so the order matters.
GROUPS = (
    ("Kinetics", ("NUCL_", "GROWTH", "DISSOLUTION", "RATE_CONSTANT",
                  "ACTIVATION", "KINETICS_", "HEAT_OF_REACTION", "KB_",
                  "KG_", "B_ORDER", "G_ORDER", "REACTION")),
    ("Solubility", ("SOLUBILITY", "SOLUB_", "APELBLAT", "K_B", "S0")),
    ("Crystal grid", ("CRYSTAL_SIZE_GRID", "SIZE_GRID", "CRYSTAL_KV")),
    ("Feeds", ("FEED", "FLOW", "CHARGE", "INITIAL_", "MAKEUP", "WASH",
               "PUSH", "ANTISOLVENT")),
    ("Temperatures", ("TEMPERATURE", "TEMP")),
    ("Jacket", ("COOLANT", "H_CONV", "JACKET")),
    ("Vessel", ("DIAMETER", "VOLUME", "MASS", "HEIGHT", "SCALE")),
    ("Filter", ("SOLIDS_LOSS", "CAKE_", "FILTER", "CLOTH")),
    ("Run", ("RUNTIME", "REPORT_POINTS", "NUM_RESIDENCE", "TOL",
             "SOLVER_OPTIONS", "STEADY_STATE")),
)


def group_of(name: str) -> str:
    for group, needles in GROUPS:
        if any(needle in name for needle in needles):
            return group
    return "Other"


def source_comments(path: Path) -> dict[str, str]:
    """The comment a module-level constant was written with.

    The scripts explain their numbers in comments -- "was 20 g/s", "1/s",
    "fraction of crystals passing into the filtrate" -- and that is the one
    documentation a person editing the value most wants. Both forms are
    picked up: the trailing comment on the assignment's own line, and the
    comment block immediately above it.
    """
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(text)
    except (OSError, SyntaxError):
        return {}
    lines = text.splitlines()
    found: dict[str, str] = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if not (isinstance(node.targets[0], ast.Name)
                and node.targets[0].id.isupper()):
            continue
        name = node.targets[0].id
        parts: list[str] = []
        above = node.lineno - 2
        block: list[str] = []
        while above >= 0 and lines[above].lstrip().startswith("#"):
            block.insert(0, lines[above].lstrip().lstrip("#").strip())
            above -= 1
        if block:
            parts.append(" ".join(block))
        end = getattr(node, "end_lineno", node.lineno) - 1
        if 0 <= end < len(lines) and "#" in lines[end]:
            trailing = lines[end].split("#", 1)[1].strip()
            if trailing:
                parts.append(trailing)
        if parts:
            found[name] = " -- ".join(parts)
    return found


def module_constants(name: str, module: ModuleType,
                     contested_map: dict[str, dict] | None = None
                     ) -> list[dict]:
    """Every upper-case constant of a unit script, as a grid row.

    The value is what the module holds *now* -- after the model script has
    had its way with it -- so the grid shows what was solved. Where the model
    rewrote it, ``script_value`` carries what the unit script itself says.
    """
    contested_map = contested_map or {}
    path = Path(getattr(module, "__file__", "") or "")
    comments = source_comments(path) if path.is_file() else {}
    rows: list[dict] = []
    for key, value in vars(module).items():
        if not key.isupper() or key.startswith("_"):
            continue
        if isinstance(value, ModuleType) or callable(value):
            continue
        full = f"{name}.{key}"
        row = {
            "name": key,
            "key": full,
            "group": group_of(key),
            "value": _jsonable(value),
            "display": _value(value),
            "kind": _kind(value),
            "comment": comments.get(key, ""),
            "structural": key in STRUCTURAL,
        }
        if full in contested_map:
            row["script_value"] = contested_map[full]["script"]
            row["contested"] = True
        rows.append(row)
    rows.sort(key=lambda row: (row["group"], row["name"]))
    return rows


def _kind(value: Any) -> str:
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, np.ndarray):
        return "grid" if value.ndim == 1 and value.size > 4 else "array"
    if isinstance(value, (tuple, list)):
        return "tuple"
    if isinstance(value, dict):
        return "mapping"
    if isinstance(value, str):
        return "text"
    return "other"


def _jsonable(value: Any) -> Any:
    """A JSON form of a constant, abbreviating a long grid to its shape."""
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, (int, float)):
        return float(value) if isinstance(value, float) else int(value)
    if isinstance(value, np.ndarray):
        flat = np.ravel(value).astype(float)
        if flat.size > 8:
            step = (float(flat[1] - flat[0]) if flat.size > 1 else None)
            return {"cells": int(flat.size), "start": float(flat[0]),
                    "stop": float(flat[-1]), "step": step}
        return [float(v) for v in flat]
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (str, Path)):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    return repr(value)


def settings_rows(unit: str, vessel) -> tuple[list[dict], str]:
    """A unit script's own settings table, where its signature allows.

    ``settings_rows`` differs from script to script: CR01H wants only the
    vessel, while D01R, D03R, D02R and D01H also want the profiles and
    balance objects that only a standalone run of that script produces. Where
    those are needed the table is skipped and the reason is returned, rather
    than a silent empty list.
    """
    import importlib
    import inspect

    try:
        module = importlib.import_module(unit)
    except Exception as error:
        return [], f"{unit} did not import: {type(error).__name__}"
    function = getattr(module, "settings_rows", None)
    if function is None:
        return [], f"{unit} has no settings_rows"
    required = [name for name, parameter
                in inspect.signature(function).parameters.items()
                if parameter.default is inspect.Parameter.empty
                and parameter.kind in (parameter.POSITIONAL_ONLY,
                                       parameter.POSITIONAL_OR_KEYWORD)]
    if len(required) > 1:
        return [], (f"{unit}.settings_rows needs {', '.join(required[1:])}, "
                    "which only a standalone run of that script produces")
    try:
        rows = function(vessel)
    except Exception as error:
        return [], (f"{unit}.settings_rows failed on this model's vessel: "
                    f"{type(error).__name__}: {error}")
    return ([{"group": str(group), "setting": str(setting),
              "value": str(value)} for group, setting, value in rows], "")
