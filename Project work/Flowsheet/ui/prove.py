"""Which edits actually reach the solver, found by trying them.

    python -m ui.prove --model lite

This is hazard C of PLAN.md section 4 applied to every parameter at once.
For each candidate constant: perturb it through the real override layer,
rebuild the flowsheet, and compare the build fingerprint. If the
fingerprint moves, the edit reaches the solver and the UI may offer it. If
it does not, the UI shows the constant greyed with the reason, rather than
accepting a number that goes nowhere.

The result is a fact about *this model*, not about the scripts. The lite
model has no population balances, so its nucleation and growth constants
are inert; the full model reads every one of them. A constant can also be
inert because its unit is not in the flowsheet at all. Both are worth
saying out loud, and neither is discoverable by reading the unit script.

Proving is a rebuild per parameter, not a solve, so the whole sweep is
seconds rather than hours -- but it has to happen in a process that has
imported the model, which is why it writes a cache (``ui/proof/``) that
the server reads instead of importing anything itself.

What a rebuild cannot see
-------------------------
A constant read inside a closure that the integrator calls -- D01R's
``SOLUBILITY_S0`` is read by its solubility function, not by its builder --
reaches the solver without touching the build. Calling that one inert
would be the same mistake as hazard C, in the other direction, so a
constant whose fingerprint does not move is then read statically: if the
unit script references it from a function that is not a report or a
standalone entry point, it is marked ``solve-time`` and stays editable.
Only a constant that nothing reads, or that belongs to a unit the model
does not have, is called inert.

A constant can also be unprovable rather than inert: an empty dict has
nothing to perturb, and an alias (``D02H.H_FLOW = D01H.H_FLOW``) sends the
edit to the wrong name. Both are reported as what they are.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from . import adapters, introspect, models, registry

#: Functions whose use of a constant says nothing about the flowsheet:
#: they print it, draw it, or run that unit on its own.
DISPLAY_ONLY = ("settings_rows", "print_report", "main", "report",
                "describe", "summary", "plot", "figure", "save_")
STANDALONE = ("run_", "study", "sweep", "demo", "example", "_main")

PROOF_DIR = Path(__file__).resolve().parent / "proof"


def perturb(value: Any) -> Any:
    """A different value of the same shape, chosen to be noticeable.

    Not a doubling: a doubled zero is still zero, and a doubled order of 2
    is 4, which some kinetics treat specially. An affine nudge moves every
    number, including zero, without landing anywhere meaningful.
    """
    if isinstance(value, bool):
        return not value
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return int(value) + 3
    if isinstance(value, (float, np.floating)):
        return float(value) * 1.37 + 0.11
    if isinstance(value, np.ndarray):
        # Keep the LENGTH. Widening a grid's step used to halve its size,
        # which is not a different value of the same constant but a
        # different-shaped one: every CRYSTAL_SIZE_GRID came back as "the
        # build fails -- operands could not be broadcast together with
        # shapes (42,) (21,)", which says nothing about whether an edit
        # to the grid reaches the solver. An affine nudge moves every
        # number, keeps the order, and keeps the shape.
        flat = np.ravel(value).astype(float)
        return (flat * 1.37 + 0.11).reshape(np.shape(value))
    if isinstance(value, tuple):
        return tuple(perturb(item) for item in value)
    if isinstance(value, list):
        return [perturb(item) for item in value]
    if isinstance(value, dict):
        if _is_composition(value):
            # Scale DOWN, so the fractions still sum to less than one.
            # Scaling up by 1.37 is what made CR01H.FEED_B and
            # CR02H.FEED_A_PUSH report "the build fails -- Solute mass
            # fractions sum to 1.39643 > 1": a perturbation the model is
            # right to reject, and a verdict on the prover rather than on
            # the constant.
            if all(float(item) == 0.0 for item in value.values()):
                share = min(0.1, 1.0 / len(value))
                return {key: share for key in value}
            return {key: float(item) * 0.73 for key, item in value.items()}
        return {key: perturb(item) for key, item in value.items()}
    return value


def _is_composition(value: dict) -> bool:
    """Does this mapping look like a set of mass or mole fractions?

    Every value a plain number in [0, 1] summing to no more than one --
    the shape of a ``{species: fraction}`` feed, where the solvent is the
    remainder. Scaling such a mapping up is not a different value of the
    same constant, it is an invalid one.
    """
    if not value:
        return False
    try:
        numbers = [float(item) for item in value.values()]
    except (TypeError, ValueError):
        return False
    return (all(0.0 <= number <= 1.0 for number in numbers)
            and sum(numbers) <= 1.0 + 1e-9)


def readers(path: Path) -> dict[str, dict[str, list[str]]]:
    """Where each constant is read: ``{name: {"direct": [], "closure": []}}``.

    The distinction decides what a silent fingerprint means. A read in a
    function's own body happens when that function is called, which for a
    builder is build time -- so if the build did not change, something is
    unexplained. A read inside a *nested* function or lambda happens when
    that inner function is called, and the inner functions these scripts
    define are solubility laws and rate laws handed to PharmaPy: the
    integrator calls them. ``make_solubility_function`` returns one, which
    is why its name tells you nothing and its shape tells you everything.
    """
    import ast

    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return {}

    found: dict[str, dict[str, list[str]]] = {}
    factories: set[str] = set()

    def record(name: str, where: str, function: str) -> None:
        entry = found.setdefault(name, {"direct": [], "closure": []})
        if function not in entry[where]:
            entry[where].append(function)

    def names_in(node, outer: str, nested: bool) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef,
                                  ast.Lambda)):
                names_in(child, outer, True)
                continue
            if isinstance(child, ast.Name) and isinstance(child.ctx,
                                                          ast.Load) \
                    and child.id.isupper():
                record(child.id, "closure" if nested else "direct", outer)
            names_in(child, outer, nested)

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names_in(node, node.name, False)
            if any(isinstance(inner, (ast.FunctionDef, ast.Lambda))
                   for inner in ast.walk(node) if inner is not node):
                factories.add(node.name)
    found["__factories__"] = {"direct": sorted(factories), "closure": []}
    return found


def live_readers(functions: list[str]) -> list[str]:
    """The readers that are neither reports nor standalone entry points."""
    out = []
    for name in functions:
        lowered = name.lower()
        if any(lowered.startswith(p) or p in lowered for p in DISPLAY_ONLY):
            continue
        if any(lowered.startswith(p) for p in STANDALONE):
            continue
        out.append(name)
    return out


def aliases(path: Path) -> dict[str, str]:
    """Module-level ``X = Other.Y``: editing X does not move Y."""
    import ast

    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return {}
    out = {}
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and isinstance(node.value, ast.Attribute)
                and isinstance(node.value.value, ast.Name)
                and node.targets[0].id.isupper()
                and node.value.attr.isupper()):
            out[node.targets[0].id] = \
                f"{node.value.value.id}.{node.value.attr}"
    return out


def empty(value: Any) -> bool:
    """Nothing to perturb: an empty container perturbs to itself."""
    if isinstance(value, np.ndarray):
        return value.size == 0
    if isinstance(value, (dict, list, tuple, set, str)):
        return len(value) == 0
    return False


def candidates(adapter, contested: dict) -> list[dict]:
    """Every constant worth trying: editable in kind, not structural."""
    rows: list[dict] = []
    for name, module in models.unit_modules().items():
        for row in introspect.module_constants(name, module, contested):
            if row["structural"] or not registry.editable_kind(row["kind"]):
                continue
            rows.append(row)
    return rows


def prove(model_key: str, verbose: bool = True) -> dict:
    """Perturb every candidate and record whether the build notices."""
    adapter = adapters.for_model(model_key)
    adapter.load({})
    unit_modules = models.unit_modules()

    base_cv = adapter.build()
    base = introspect.fingerprint(base_cv)
    # cv.members is keyed by unit name, which is what the reasons need.
    adapter.vessel_names = sorted(getattr(base_cv, "members", {}) or {})
    second = introspect.fingerprint(adapter.build())
    if second != base:
        raise RuntimeError(
            "two untouched builds of this model disagree, so no "
            "perturbation can be read as an effect; the fingerprint is "
            f"not deterministic ({base} then {second})")

    results: dict[str, dict] = {}
    started = time.time()
    contested = introspect.contested(adapter.before, adapter.after)
    rows = candidates(adapter, contested)
    for index, row in enumerate(rows, 1):
        key = row["key"]
        module_name, _, attribute = key.partition(".")
        module = unit_modules[module_name]
        original = getattr(module, attribute)
        builders = {name: getattr(module, name) for name in dir(module)
                    if name.startswith(("build_", "make_"))}
        wanted = perturb(copy.deepcopy(original)
                         if isinstance(original, (dict, list)) else original)
        note = ""
        try:
            from . import overrides
            overrides.apply({key: wanted}, unit_modules)
            moved = introspect.fingerprint(adapter.build()) != base
        except Exception as error:                       # noqa: BLE001
            moved = False
            note = (f"the build raised {type(error).__name__} with this "
                    f"constant perturbed: {error}")
        finally:
            setattr(module, attribute, original)
            for name, builder in builders.items():
                setattr(module, name, builder)

        record = {"reaches": bool(moved), "kind": row["kind"],
                  "group": row["group"],
                  "how": "build" if moved else ("error" if note else ""),
                  "note": note}
        if not moved and not note:
            record.update(_unproven(key, row, module, original, adapter))
        results[key] = record
        if verbose and index % 25 == 0:
            print(f"  {index}/{len(rows)} tried", flush=True)

    # The restore has to be complete, or everything solved afterwards in
    # this process is suspect.
    after = introspect.fingerprint(adapter.build())
    if after != base:
        raise RuntimeError(
            "the flowsheet did not come back to its original state after "
            f"proving ({base} -> {after}); the cache was not written")

    reaching = sum(1 for item in results.values() if item["reaches"])
    by_how: dict[str, int] = {}
    for item in results.values():
        by_how[item["how"] or "error"] = by_how.get(item["how"] or "error",
                                                    0) + 1
    return {
        "model": model_key,
        "fingerprint": base,
        "tried": len(results),
        "reaches": reaching,
        "by_how": by_how,
        "wall_s": round(time.time() - started, 2),
        "parameters": results,
    }


def _unproven(key: str, row: dict, module, value, adapter) -> dict:
    """Why the fingerprint did not move, and whether that means inert."""
    unit, _, name = key.partition(".")
    path = Path(getattr(module, "__file__", "") or "")

    if empty(value):
        return {"reaches": True, "how": "unprovable",
                "note": "this is empty in the unit script, so there is "
                        "nothing to perturb and no way to prove the edit "
                        "either way; a value you set here may or may not "
                        "be read"}

    alias = aliases(path).get(name)
    if alias:
        return {"reaches": False, "how": "alias",
                "note": f"this is an alias: the script sets it from "
                        f"{alias}, which is what the flowsheet reads. "
                        f"Edit {alias} instead."}

    vessels = set(adapter.vessel_names or [])
    if vessels and unit not in vessels and not _is_link_unit(unit):
        return {"reaches": False, "how": "absent",
                "note": f"{unit} is not in this model, so nothing reads "
                        f"its constants"}

    found = readers(path)
    factories = set(found.get("__factories__", {}).get("direct", []))
    where = found.get(name, {"direct": [], "closure": []})
    closures = live_readers(where["closure"])
    builders = live_readers(where["direct"])
    captured_by = [f for f in builders if f in factories]

    if closures:
        # Read inside a function defined inside another one: a solubility
        # law or a rate law, handed to PharmaPy and called by the
        # integrator. The edit reaches the solver without touching the
        # build, which is exactly why the fingerprint is silent.
        return {"reaches": True, "how": "solve-time",
                "readers": closures,
                "note": "the build does not read this, but the function "
                        + ", ".join(f"{name_}()" for name_ in closures[:3])
                        + (" defines" if len(closures) == 1 else " define")
                        + " does -- a law handed to the solver and called "
                          "while it integrates. The edit takes effect "
                          "without changing the build, so proving it needs "
                          "a solve rather than a rebuild."}

    if captured_by:
        # Read in the body of a function that defines and returns another
        # one -- D01R's make_solubility_function reads SOLUBILITY_S0 into
        # a local and the closure it returns uses that local. The value is
        # fixed when the factory runs, at build time, and then lives
        # inside a function object, which is not a number the fingerprint
        # can hash. The edit takes effect; it cannot be shown this way.
        return {"reaches": True, "how": "captured-by-law",
                "readers": captured_by,
                "note": ", ".join(f"{name_}()" for name_ in captured_by[:3])
                        + " reads this into the law it hands the solver. "
                          "The value is fixed when the flowsheet is built, "
                          "which is after the override is applied, so the "
                          "edit does take effect -- but it ends up inside "
                          "a function rather than in a number the "
                          "fingerprint can check."}

    if builders:
        # A builder reads it and the build did not change. Either this
        # model does not call that builder, or the effect lands somewhere
        # the fingerprint does not look. Both mean unproven, not inert --
        # claiming either way here would be a guess.
        return {"reaches": True, "how": "unproven",
                "readers": builders,
                "note": ", ".join(f"{name_}()" for name_ in builders[:3])
                        + (" reads" if len(builders) == 1 else " read")
                        + " this, but perturbing it did not change the "
                          "build. Either this model does not call that "
                          "builder, or the effect is somewhere the "
                          "fingerprint does not look. The edit is allowed "
                          "and is not proven; check the result."}

    if any(needle in name for needle in ("NUCL_", "GROWTH", "DISSOLUTION",
                                         "SIZE_GRID", "CRYSTAL_KV")):
        return {"reaches": False, "how": "no-population-balance",
                "note": "this model has no population balances, so the "
                        "size grids and the nucleation, growth and "
                        "dissolution kinetics are not read -- the lite "
                        "transfer law uses the solubility and its own rate "
                        "instead"}

    return {"reaches": False, "how": "unread",
            "note": "nothing in the unit script reads this outside its "
                    "reports and its standalone run, so an edit here would "
                    "be accepted and then ignored"}


def _is_link_unit(unit: str) -> bool:
    """A filter is a link, not a vessel, so it has no entry in vessels."""
    return unit.startswith(("F0", "W0"))


def path_for(model_key: str, folder: Path | None = None) -> Path:
    return (folder or PROOF_DIR) / f"{model_key}.json"


def load(model_key: str, folder: Path | None = None) -> dict:
    path = path_for(model_key, folder)
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def parameters(model_key: str, folder: Path | None = None) -> dict:
    return load(model_key, folder).get("parameters", {})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="lite")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    print(f"proving {args.model}: perturbing each constant and rebuilding")
    report = prove(args.model)
    folder = args.out or PROOF_DIR
    folder.mkdir(parents=True, exist_ok=True)
    path = path_for(args.model, folder)
    path.write_text(json.dumps(report, indent=1, sort_keys=True),
                    encoding="utf-8")
    print(f"  {report['reaches']} of {report['tried']} constants reach the "
          f"solver, in {report['wall_s']} s")
    for how, count in sorted(report["by_how"].items(),
                             key=lambda pair: -pair[1]):
        print(f"    {count:4}  {how}")
    print(f"  written to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
