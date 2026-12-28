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
    sources = feed_names(cv)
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
            # Always present, for every unit of every model. The
            # script's own settings_rows is added by the exporter where
            # its signature can be satisfied; this one needs nothing but
            # the vessel.
            "built_rows": built_rows(name, vessel, species, sources),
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
    """The liquid reactions, written out: equation, rate law, parameters.

    Everything here is read off the kinetics object the solver will call,
    never off the script, and three of the readings are deliberately
    awkward:

    ``vessel.RxnKinetics`` is a write-only convenience setter in PharmaPy
    0.3.3 -- reading it raises -- so the kinetics are taken where they
    actually live, on each intraphase process's mechanism.

    The reaction orders come from ``params_f`` and not from the
    stoichiometry. ``Kinetics.py`` line 537 passes ``self.params_f``
    straight into ``elem_f_model`` as the exponent matrix, so params_f is
    what gets integrated. PharmaPy fills it from |stoich| only when the
    script does not supply orders, and CR01H does supply them: its
    stoichiometry is ``2 A + C -> B + F`` and its rate is first order in
    A. A panel that derived the rate law from the arrow would state the
    wrong exponent, which is the sort of error nobody catches because it
    looks like chemistry.

    The rate constant and the activation energy come from ``phi_1`` and
    ``phi_2`` rather than from the keys of ``params``. Those keys are not
    stable: one reaction gives ``k_1`` and ``E_{a, 1}``, three reactions
    give ``k_1`` and ``k_2`` -- the second of which is the activation
    energies, not a second rate constant. phi_1 and phi_2 are what
    ``temp_term`` uses, so they are what is true.
    """
    processes = vessel.__dict__.get("_intraphase_processes") or []
    found = []
    for process in processes:
        kinetics = getattr(getattr(process, "mechanism", None), "kinetics",
                           None)
        params = getattr(kinetics, "params", None)
        if not isinstance(params, dict):
            continue
        found.append(_one_kinetics(kinetics, params))
    if not found:
        return None

    first = found[0]
    return {"regions": found, "count": first["count"],
            "species": first["species"],
            "reactions": first["reactions"],
            "temp_ref": first["temp_ref"],
            "heat_ref": first["heat_ref"],
            "arrhenius": first["arrhenius"],
            "params": first["params"],
            "k_params": first["k_ref"], "ea_params": first["ea"],
            "delta_hrxn": first["delta_hrxn"]}


def _one_kinetics(kinetics, params: dict) -> dict:
    """One RxnKinetics, written out reaction by reaction."""
    names = [str(name) for name in
             (getattr(kinetics, "partic_species", None) or [])]
    stoich = np.atleast_2d(np.asarray(
        getattr(kinetics, "stoich_matrix", [[]]), dtype=float))
    orders = np.atleast_2d(np.asarray(
        getattr(kinetics, "params_f", np.zeros_like(stoich)), dtype=float))
    k_ref = np.ravel(np.asarray(getattr(kinetics, "phi_1", []), dtype=float))
    activation = np.ravel(np.asarray(getattr(kinetics, "phi_2", []),
                                     dtype=float))
    heat = (np.ravel(np.asarray(kinetics.delta_hrxn, dtype=float))
            if getattr(kinetics, "delta_hrxn", None) is not None
            else np.array([]))
    # Two different reference temperatures, and they are not the same
    # number: `temp_ref` is where the rate constants are quoted (CR02R
    # 333.15 K) and `tref_hrxn` is where the heat of reaction is
    # (298.15 K). Reading one for the other misstates the Arrhenius
    # expression by 35 K.
    temp_ref = (round(float(kinetics.temp_ref), 6)
                if getattr(kinetics, "temp_ref", None) is not None else None)
    heat_ref = (round(float(kinetics.tref_hrxn), 6)
                if getattr(kinetics, "tref_hrxn", None) is not None else None)

    def at(values, i):
        if i < len(values):
            return round(float(values[i]), 10)
        return None

    reactions = []
    for i, row in enumerate(stoich):
        consumes = {names[j]: -float(row[j]) for j in range(len(row))
                    if j < len(names) and row[j] < 0}
        produces = {names[j]: float(row[j]) for j in range(len(row))
                    if j < len(names) and row[j] > 0}
        exponents = {names[j]: round(float(orders[i][j]), 6)
                     for j in range(min(len(names), orders.shape[1]))
                     if i < orders.shape[0] and orders[i][j] != 0}
        reactions.append({
            "n": i + 1,
            "equation": f"{_side(consumes)} \u2192 {_side(produces)}",
            "orders": exponents,
            "rate_law": _rate_law(i + 1, exponents),
            "consumes": {k: round(v, 6) for k, v in consumes.items()},
            "produces": {k: round(v, 6) for k, v in produces.items()},
            "k_ref": at(k_ref, i),
            "ea": at(activation, i),
            "delta_h": at(heat, i),
            # Stoichiometry and rate order disagree more often than not,
            # and when they do it is a modelling choice worth seeing.
            "non_elementary": any(
                abs(exponents.get(name, 0.0) - coefficient) > 1e-9
                for name, coefficient in consumes.items()),
        })

    return {
        "count": len(reactions),
        "species": names,
        "reactions": reactions,
        "temp_ref": temp_ref,
        "heat_ref": heat_ref,
        "reformulated": bool(getattr(kinetics, "reformulate_kin", False)),
        "arrhenius": ("k(T) = k_ref \u00b7 exp(Ea/R \u00b7 (1/T_ref - 1/T))"
                      if not getattr(kinetics, "reformulate_kin", False)
                      else "k(T) = exp(phi_1 + exp(phi_2) \u00b7 "
                           "(1/T_ref - 1/T))"),
        "params": {str(key): np.asarray(value, dtype=float)
                   .round(10).ravel().tolist()
                   for key, value in params.items()},
        "k_ref": k_ref.round(10).tolist(),
        "ea": activation.round(10).tolist(),
        "delta_hrxn": heat.round(6).tolist(),
    }


def _side(terms: dict) -> str:
    """One side of a reaction equation, coefficients and all."""
    if not terms:
        return "\u2205"
    return " + ".join(
        (f"{coefficient:g} {name}" if abs(coefficient - 1.0) > 1e-9
         else name)
        for name, coefficient in terms.items())


def _rate_law(n: int, orders: dict) -> str:
    if not orders:
        return f"r{n} = k{n}"
    terms = "".join(
        f" [{name}]" + ("" if abs(order - 1.0) < 1e-9 else f"^{order:g}")
        for name, order in orders.items())
    return f"r{n} = k{n}{terms}"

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


# ---------------------------------------------------------------------------
# The settings table, for units whose script cannot produce its own
# ---------------------------------------------------------------------------
GEOMETRY = (
    ("vol", "Volume", "m3"),
    ("vol_tank", "Tank volume", "m3"),
    ("vol_offset", "Volume offset", "m3"),
    ("diam", "Diameter", "m"),
    ("diam_tank", "Tank diameter", "m"),
    ("height_tank", "Tank height", "m"),
    ("area_base", "Base area", "m2"),
    ("area_ht", "Heat transfer area", "m2"),
    ("u_ht", "Overall heat transfer coefficient", "W/m2/K"),
    ("h_conv", "Convective film coefficient", "W/m2/K"),
)


def feed_names(cv) -> dict[tuple[str, int], str]:
    """Which unit each inlet of each unit comes from.

    A StreamConnection carries only ``stream``, ``phase_mappings`` and
    ``split_fraction`` -- no name, no source. The links know: each one
    has a ``source``, a ``sink`` and the ``inlet`` index it feeds, so
    one pass over them turns "stream 1" into "from CR01H".
    """
    out: dict[tuple[str, int], str] = {}
    for link in getattr(cv, "links", []) or []:
        sink = getattr(link, "sink", None)
        index = getattr(link, "inlet", None)
        source = getattr(link, "source", None)
        if sink is None or index is None:
            continue
        label = f"from {source}" if source else str(
            getattr(link, "name", "linked"))
        if getattr(link, "is_tear", False):
            label += " (tear)"
        out[(str(sink), int(index))] = label
    return out


def built_rows(name: str, vessel, species: list[str],
               sources: dict | None = None) -> list[dict]:
    """A settings table for any unit, read off the vessel as built.

    Each unit script carries its own ``settings_rows``, and where one can
    be called it is the better table: it is the engineer's own summary,
    in the engineer's own words. But most of them cannot be called from
    here. They want ``profiles`` and ``balance``, the results of a
    standalone run of that script, and the two of those read
    ``result.distrib_solid0`` -- the finite-volume crystal distribution,
    which exists in the full model and nowhere else. On the moments
    model there is no distribution to read, and on lite there are no
    population balances at all.

    So rather than two units having a table and ten having an apology,
    every unit gets this one, assembled from what the flowsheet itself
    knows: geometry, what each phase was charged with, every inlet and
    outlet, and the jacket. It is labelled as the UI's, not the
    script's, because the two are not the same table and pretending
    otherwise would be the worse error.
    """
    rows: list[dict] = []

    def put(group: str, setting: str, value: str) -> None:
        rows.append({"group": group, "setting": setting,
                     "value": str(value)})

    put("Vessel", "PharmaPy class", type(vessel).__name__)
    mode = getattr(vessel, "oper_mode", None)
    if mode is not None:
        put("Vessel", "Operating mode", mode)
    if getattr(vessel, "isothermal", None) is not None:
        put("Vessel", "Energy balance",
            "isothermal (temperature held)" if vessel.isothermal
            else "dynamic (temperature solved)")

    for attr, label, unit in GEOMETRY:
        value = getattr(vessel, attr, None)
        if value is None or isinstance(value, (str, bool)):
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if number == 0.0:
            continue           # PharmaPy's unset default, not a design value
        put("Geometry", label, f"{number:.6g} {unit}")

    for index, phase in enumerate(getattr(vessel, "Phases", []) or []):
        rows.extend(_phase_rows(index, phase, species))

    # Inlets only. At build time an outlet stream is a copy of the
    # vessel's own phase, so its "flow" is the holdup in kg wearing a
    # kg/s label -- a number that looks like a result and is not one.
    # What the vessel actually discharges is on the Streams tab, after
    # the solve.
    rows.extend(_connection_rows(name, vessel, species, sources or {}))

    utility = _utility(vessel)
    if utility:
        put("Jacket", "Utility",
            f"{utility['class']}, {utility['mass_flow']:.4g} kg/s in at "
            f"{utility['temp_in']:.5g} K")
    return rows


def _phase_rows(index: int, phase, species: list[str]) -> list[dict]:
    """What one phase was charged with."""
    family = getattr(phase, "phase_family", "phase")
    group = f"Initial {family}"
    rows = []

    def put(setting, value):
        rows.append({"group": group, "setting": setting,
                     "value": str(value)})

    temp = _finite(getattr(phase, "temp", None))
    if temp:
        put("Temperature", f"{temp:.6g} K")
    mass = _finite(getattr(phase, "mass", None))
    if mass is not None:
        put("Mass", f"{mass:.6g} kg")
    volume = _finite(getattr(phase, "vol", None))
    if volume:
        put("Volume", f"{volume:.6g} m3")

    # An empty solid phase carries a uniform mass_frac of 1/n -- not a
    # charge, just PharmaPy's unset array. Printing it as a composition
    # invents a solid nobody put there.
    composition = _composition(phase, species) if mass else ""
    if composition:
        put("Composition", composition)
    elif not mass:
        put("Charge", "empty at t = 0")

    density = 0.0
    getter = getattr(phase, "getDensity", None)
    if family == "solid" and callable(getter):
        try:
            density = _finite(getter())
        except Exception:                                  # noqa: BLE001
            density = 0.0
    if density:
        put("Crystal density", f"{density:.6g} kg/m3")
    kv = _finite(getattr(phase, "kv", None))
    if kv and family == "solid":
        put("Shape factor kv", f"{kv:.6g}")

    grid = _grid(phase)
    if grid is not None and len(grid):
        step = (f", step {grid[1] - grid[0]:.6g}" if len(grid) > 1 else "")
        put("Size grid",
            f"{len(grid)} cells, {grid[0]:.6g} to {grid[-1]:.6g} um{step}")
    return rows


def _composition(phase, species: list[str]) -> str:
    """Mass fractions above a tenth of a percent, biggest first."""
    fractions = getattr(phase, "mass_frac", None)
    if fractions is None:
        return ""
    values = np.ravel(np.asarray(fractions, dtype=float))
    named = [(species[i] if i < len(species) else f"#{i}", float(v))
             for i, v in enumerate(values) if float(v) > 1e-3]
    named.sort(key=lambda pair: -pair[1])
    if not named:
        return ""
    return ", ".join(f"{name} {value:.4g}" for name, value in named[:8])


def _connection_rows(name: str, vessel, species: list[str],
                     sources: dict) -> list[dict]:
    """Every stream into the vessel, as it was wired and charged."""
    rows = []
    connections = getattr(vessel, "inlet_connections", None) or []
    for index, connection in enumerate(connections):
        stream = getattr(connection, "stream", None)
        if stream is None:
            continue
        label = sources.get((name, index)) or f"feed {index + 1} (external)"
        parts = []
        flow = _finite(getattr(stream, "mass_flow", None))
        if flow is not None:
            parts.append(f"{flow:.6g} kg/s")
        temp = _finite(getattr(stream, "temp", None))
        if temp:
            parts.append(f"{temp:.5g} K")
        for phase in getattr(stream, "Phases", []) or []:
            composition = _composition(phase, species)
            if composition:
                parts.append(
                    f"{getattr(phase, 'phase_family', 'phase')}: "
                    f"{composition}")
        split = getattr(connection, "split_fraction", None)
        if split is not None and abs(float(np.sum(split)) - 1.0) > 1e-9:
            parts.append(f"split {float(np.sum(split)):.4g}")
        rows.append({"group": "Feeds", "setting": str(label),
                     "value": " · ".join(parts) or "(empty)"})
    return rows
