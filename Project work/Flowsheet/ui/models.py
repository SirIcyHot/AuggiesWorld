"""Which flowsheet models the UI knows, and how to load one.

One entry per model, keyed as ``flowsheet_profiles.MODELS`` keys them, so the
two registries line up and the assumptions text can be looked up by the same
name. Each entry says where the script is (tier, mode, module), what its
builder and runner are called, which adapter reads its results, and what a
solve costs -- the measured wall time and state count from the script
docstrings, by way of ``flowsheet_profiles``.

Nothing here imports a flowsheet. ``load`` does, and only when called: the
model scripts rewrite the unit modules at import (see PLAN.md section 4,
hazard B), so a process that has imported one model must not import another.
``runner.py`` therefore loads exactly one model per process, and the server
never loads one at all.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType

FLOWSHEET_DIR = Path(__file__).resolve().parents[1]   # Project work/Flowsheet
PROJECT_DIR = FLOWSHEET_DIR.parent                    # Project work

# The unit-op folders the flowsheet scripts expect on sys.path, in the order
# full/Coupled/Flowsheet.py inserts them.
UNIT_DIRS = ("D03R", "F02R", "D02R", "F01R", "D01R", "R02R", "CR02R",
             "F02H", "D02H", "D01H", "F01H", "R01H", "CR02H", "CR01H")

# Every unit module the UI reports on, and the unit ops each one covers.
UNIT_MODULES = ("CR01H", "CR02H", "D01H", "D02H", "CR02R", "D01R", "D02R",
                "D03R", "F01H", "F01R", "F02H", "F02R", "R01H", "R02R")


@dataclass(frozen=True)
class Model:
    """How to load and drive one flowsheet model."""

    key: str
    tier: str                      # full | med | lite
    mode: str                      # Coupled | Sequential
    module: str = "Flowsheet"      # the script's stem
    adapter: str = "full"          # full | lite -- how its results are read
    wall_min: float | None = None  # measured wall time for the 16 h run
    #: Which integrator wall_min was measured on. Every number here came
    #: off a script docstring, and those runs were CVode or IDA on the
    #: author's machine. Quoting them at a SciPy solve without saying so
    #: turns a measurement into a bad guess, so the Solver tab says what
    #: the number is of whenever it is not what you are about to run.
    wall_on: str = "CVode"
    #: Measured here: this model does not solve on SciPy in any usable
    #: time, whatever plant time you ask for.
    #:
    #: PharmaPy's ScipyBackend docstring names the mechanism: scipy's
    #: implicit methods always do a *direct* linear solve, so a
    #: crystallizer's set_linear_solver("krylov") is ignored and a dense
    #: finite-difference Jacobian is built instead -- one extra
    #: right-hand-side evaluation per state. The scripts here ask for
    #: CVode with unpreconditioned GMRES (SOLVER_OPTIONS maxkrylov=25)
    #: precisely to avoid that.
    #:
    #: Asking for Krylov is not on its own enough to earn this flag.
    #: full_direct asks for it too, has 965 states, and solved 300 s in
    #: 1.3 min here, because its DirectTransfer replaces the stiff
    #: dissolution kinetics and LSODA then needs few Jacobians. The
    #: models that fail are the ones that keep those kinetics at ~1024
    #: states: full did not finish 300 s in 30 min, and full_recycle,
    #: which adds a Wegstein tear sweep to every one of those
    #: finite-difference columns, finished neither 300 s in 69 min nor
    #: even 10 s in 25 min -- the floor is the first Jacobian, not the
    #: plant time. It builds in 0.8 s; the whole cost is the solve.
    #:
    #: The way out that PharmaPy names is jac_sparsity through the
    #: backend options. It is not wired up: solver_state_collection does
    #: not exist until solve time, so the pattern has to be assembled
    #: there, and a pattern that misses a coupling makes the answer
    #: quietly wrong rather than slow.
    #:
    #: MEASURED 2026-12-29: `casadi` is the way out, and it is wired up.
    #: It compiles the right-hand side and hands IDAS an exact Jacobian
    #: instead of forming one column by column, and it needs no SUNDIALS
    #: and no Fortran -- just `pip install casadi`. On this container
    #: `full` solved 16 h, 481 points, in 6.6 min, where scipy did not
    #: finish 60 s of plant in 25 minutes. So this flag means "not on
    #: scipy", not "not without Assimulo": try casadi first.
    scipy_impractical: bool = False
    states: int | None = None
    integrator: str = "CVode"      # as the script ships it
    notes: str = ""
    #: Why the Run button cannot drive this model, if it cannot. A model
    #: with a reason here is still read from saved results.
    blocked: str = ""
    #: A package the script needs to import at all, if it needs one the
    #: base install does not bring. Not the same as `blocked`: the model
    #: runs perfectly well where the package is there.
    requires: str = ""
    #: Shown in the dropdown and on the Solver tab, for the two models
    #: worth going out of your way for.
    recommended: str = ""

    @property
    def script(self) -> Path:
        return FLOWSHEET_DIR / self.tier / self.mode / f"{self.module}.py"

    @property
    def exists(self) -> bool:
        return self.script.is_file()


#: Said once, because it is the same reason for all three sequential
#: scripts and it is a property of how they are written, not a limitation
#: anyone should go looking for in the UI code.
SEQUENTIAL_NOTE = (
    "This script solves one vessel at a time: it has no build_flowsheet(), "
    "and each unit's ConcurrentVessel and integrator are created inside "
    "run_flowsheet(). There is no single build for an override to act on "
    "and no way to choose the integrator from outside, so it is read from "
    "saved results rather than driven from here. Its coupled sibling does "
    "the same chemistry and is runnable.")

# Measured wall times and state counts come from flowsheet_profiles.MODELS
# (which takes them from the script docstrings); they are repeated here so
# the UI can quote a cost before a solve without importing a flowsheet.
MODELS: dict[str, Model] = {
    "lite": Model("lite", "lite", "Coupled", adapter="lite",
                  wall_min=1.4, states=195,
                  notes="One mass-based solid per vessel, two-way "
                        "DirectTransfer. The fast edit-rerun loop."),
    "lite_sequential": Model("lite_sequential", "lite", "Sequential",
                             adapter="lite", wall_min=1.1, states=195,
                             notes="The lite model one vessel at a time.",
                             blocked=SEQUENTIAL_NOTE),
    "lite_recycle": Model("lite_recycle", "lite", "Coupled",
                          module="Flowsheet_recycle", adapter="lite",
                          wall_min=2.8, states=195,
                          recommended="the default",
                          notes="Lite plus the recycle streams, tear "
                                "iterated. The default: it closes the "
                                "plant the way the plant is actually "
                                "piped, and at under three minutes it is "
                                "cheap enough to re-solve after every "
                                "edit. Its solids are one lumped mass per "
                                "vessel, so it answers how much "
                                "crystallizes and not what size."),
    "med": Model("med", "med", "Sequential", adapter="full",
                 wall_min=15.1, states=1006, blocked=SEQUENTIAL_NOTE,
                 notes="Crystals form only in the crystallizers; "
                       "DirectTransfer dissolves J in D01R and D, E in D03R."),
    "full": Model("full", "full", "Coupled", adapter="full",
                  wall_min=60.0, states=1024,
                  notes="Every vessel with its own finite-volume population "
                        "balances. CVode with unpreconditioned GMRES. "
                        "Not usable on SciPy -- but casadi solved 16 h of "
                        "it here in 6.6 min, against the 60 min this row "
                        "quotes for CVode, and its H-side mass closure "
                        "matches the repository's own IDA run digit for "
                        "digit. Choose casadi on the Solver tab.",
                  recommended="fast on casadi",
                  scipy_impractical=True),
    "full_nutsche": Model(
        "full_nutsche", "full", "Coupled", module="Flowsheet_nutsche",
        adapter="full", wall_min=168.0, wall_on="casadi", states=1556,
        scipy_impractical=True,
        notes="The full model with the two Nutsche filter pairs in place "
              "of all four ContinuousFilters: N01HA/N01HB on CR02H and "
              "N01RA/N01RB on D01R, each pair tiling the cycle so the "
              "feed never stops. D02H and D02R are gone -- a Nutsche "
              "washes the cake it just made -- while D01H and D03R stay, "
              "because D03R gives every species its own kinetics and that "
              "is what keeps J solid. Reports every 30 s, not 120 s, and "
              "every rate is a cycle mean, reported beside the peak: a "
              "vessel fed by a Nutsche spikes at each discharge, D01H's "
              "outlet flow by 185 % of trough. That pulse is real -- the "
              "vessel holds its volume to 1.85 %, so the outlet tracks the "
              "inlet, and charging it 10x only moves the swing to 165 %. "
              "Compare on the mean; size on the peak. Measured 10 h of "
              "plant in 105 min on casadi; "
              "the 16 h figure here is extrapolated from that, not "
              "measured, and no run has yet reached 16 h.",
        recommended="the filters you are costing"),
    "full_mom": Model("full_mom", "full", "Coupled", module="Flowsheet_mom",
                      adapter="full", wall_min=8.5, states=159,
                      notes="Population balances as moments mu0..mu3."),
    "full_direct": Model("full_direct", "full", "Coupled",
                         module="Flowsheet_direct", adapter="full",
                         wall_min=27.0, states=965,
                         notes="Fed crystals turn into liquid by "
                               "DirectTransfer; no dissolution kinetics."),
    "full_recycle": Model("full_recycle", "full", "Coupled",
                          module="Flowsheet_recycle", adapter="full",
                          wall_min=570.0, states=1025,
                          recommended="for crystal size",
                          notes="The full model with the recycle streams: "
                                "finite-volume population balances AND the "
                                "recycle. The only model that gives a "
                                "crystal size distribution on the plant as "
                                "piped, which is what a filtration or a "
                                "washing calculation needs -- cake "
                                "resistance goes as the square of the "
                                "specific surface, so a CSD is not a "
                                "refinement of the mass balance, it is a "
                                "different question. The most expensive "
                                "run in the repository: budget the "
                                "quoted wall time, and budget it on "
                                "CVode: on SciPy it does not finish.",
                          scipy_impractical=True),
    "full_dae": Model("full_dae", "full", "Coupled", module="Flowsheet_dae",
                      adapter="full", wall_min=194.0, states=1024,
                      integrator="IDA", requires="assimulo", wall_on="IDA",
                      notes="The full model as a DAE on IDA. The script "
                            "imports assimulo.exception at module level, "
                            "so without Assimulo it cannot even be loaded "
                            "-- not only not solved. There is no SciPy "
                            "fallback for it: a DAE needs IDA.",
                      scipy_impractical=True),
    "full_sequential": Model("full_sequential", "full", "Sequential",
                             adapter="full", wall_min=36.8, states=1024,
                             notes="The full model one vessel at a time.",
                             blocked=SEQUENTIAL_NOTE),
}

#: Models the Run button drives today. The rest are view-only until their
#: adapter is finished; see PLAN.md section 5.
#: The models the Run button drives. Everything coupled: each exposes
#: ``build_flowsheet()``, so the override layer has a build to act on and
#: the integrator can be chosen from outside. The sequential scripts do
#: not -- they solve one vessel at a time, each with its own
#: ``ConcurrentVessel`` built inside ``run_flowsheet`` and its integrator
#: fixed there -- so they stay view-only and say why.
RUNNABLE = tuple(key for key, model in MODELS.items() if not model.blocked)

#: What the Run button offers before you choose. lite_recycle rather
#: than lite: the recycle streams are how the plant is piped, so leaving
#: them out is a simplification you should opt into rather than one you
#: get by default, and the extra 1.4 minutes does not change whether the
#: edit-solve loop is usable.
DEFAULT_MODEL = "lite_recycle"


def on_path() -> None:
    """Put the flowsheet and unit-op folders on sys.path, once, in order."""
    for folder in UNIT_DIRS:
        path = str(PROJECT_DIR / folder)
        if path not in sys.path:
            sys.path.insert(0, path)
    flowsheet = str(FLOWSHEET_DIR)
    if flowsheet not in sys.path:
        sys.path.insert(0, flowsheet)


def load(key: str) -> ModuleType:
    """Import one model's script and return it.

    Importing a model script rewrites constants in the unit modules, so call
    this at most once per process (PLAN.md section 4, hazard B). The import
    is done through ``flowsheet_tiers.load``, which registers the module
    under ``<name>_<tier>_<mode>`` so scripts that build on another tier
    share one copy.
    """
    model = MODELS[key]
    if not model.exists:
        raise FileNotFoundError(f"{key}: no script at {model.script}")
    on_path()
    from flowsheet_tiers import load as load_tier

    if model.module != "Flowsheet":
        # A variant (Flowsheet_mom, Flowsheet_direct, ...) ends with
        # ``import Flowsheet as base``: a plain import, which resolves to
        # its own folder when the script is run from there. Loaded through
        # the tier loader there is no such folder on sys.path, so the base
        # is loaded first and registered under the bare name. Aliasing
        # rather than adding the folder to sys.path matters: a second
        # import would be a second copy, rewriting the unit constants
        # twice and leaving the variant patching an object nobody holds.
        base = load_tier(model.tier, model.mode, "Flowsheet")
        sys.modules.setdefault("Flowsheet", base)
    return load_tier(model.tier, model.mode, model.module)


def unit_modules() -> dict[str, ModuleType]:
    """Import the unit-op scripts (not a model) and return them by name.

    Safe before a model is loaded: these hold the shipped defaults. After a
    model is loaded they hold that model's values, which is what makes the
    contested-constant diff in ``introspect.contested`` possible.
    """
    import importlib

    on_path()
    found = {}
    for name in UNIT_MODULES:
        try:
            found[name] = importlib.import_module(name)
        except Exception:                       # a unit script that cannot
            continue                            # import is reported as absent
    return found
