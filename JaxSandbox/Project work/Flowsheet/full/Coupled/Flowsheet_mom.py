"""The full flowsheet with every population balance solved by the method of
moments (MoM) instead of the finite-volume method (FVM).

Everything else is ``Flowsheet.py``: the same vessels from the same unit
scripts, the same links, filters, kinetics, solver and report. The unit
scripts are not changed. Each vessel is built exactly as the FVM flowsheet
builds it, and then every solid's ``OneDFVMMechanism`` (in the vessel and in
its inlet streams) is swapped for a ``GridMoments`` mechanism carrying
mu_0..mu_3 of the same population, with the same kinetics, density, shape
factor and nucleus size. ``apply_moments(module)`` does the swap for a
flowsheet module, so ``Flowsheet_mom_dae.py`` reuses it on ``Flowsheet_dae``.

Why four moments are enough
---------------------------
Every unit's growth law is size independent (``GROWTH`` has three
parameters everywhere), so d(mu_k)/dt needs only mu_{k-1}, and mu_0..mu_3
close exactly for nucleation and growth. Crystal mass is rho kv mu_3, and the
kinetics' secondary nucleation reads the moments in m**n per m3 of slurry,
which is what both mechanisms hand them. The nucleus size is the FVM grid's
first node (``x_grid[0]``, 1 um), where the FVM injects its nuclei, so the
nucleation mass term matches too.

Dissolution: the one closure
----------------------------
Plain MoM cannot dissolve a population away. Shrinking every crystal at D
(< 0, um/s) gives d(mu_k)/dt = k D mu_{k-1}, which never removes a crystal
(mu_0 stays put) because the crystals that reach zero size need n(0), which
the moments do not carry. In a vessel that dissolves most of what it is fed
(CR02R's F, D01R's J, D03R's D and E) mu_1, then mu_2 and mu_3, go negative
at steady state: 0 = (mu_1,in - mu_1)/tau + D mu_0 has mu_1 < 0 once
|D| tau mu_0 > mu_1,in.

So dissolution here is self-similar: every moment shrinks at the same
relative rate,

    d(mu_k)/dt |dissolution = (3 D mu_2 / mu_3) mu_k,

which removes exactly the FVM's dissolved mass, rho kv 3 D mu_2 (the k = 3
row), keeps every moment positive and empties the population smoothly. It
keeps the mean sizes (mu_1/mu_0, mu_3/mu_2) fixed while dissolving, whereas
real crystals shrink and the smallest vanish, so the surface left per unit
mass (mu_2/mu_3), and hence the dissolution rate per mass, does not rise as
it does in the FVM. Growth and nucleation are standard MoM.

Not available with moments
--------------------------
- ``fold_top_cell`` (the FVM top-cell padding fix) has nothing to fold.
- ``check_filter`` compares against ``ContinuousFilter``, which needs a
  resolved size distribution; the report prints n/a.

Run from an activated environment::

    conda activate PharmaPy
    python Flowsheet_mom.py --no-show
    python Flowsheet_mom.py --runtime 600   # a short run, to check the wiring

Results go to ``results_mom/``.
"""

from __future__ import annotations

import argparse
import time as clock
from types import SimpleNamespace

from PharmaPy import xp as np  # JAX sandbox: numpy outside a trace

from PharmaPy.DataClasses import PhaseRef, StateKey
from PharmaPy.IntegratorBackends import AssimuloBackend
from PharmaPy.Mechanisms import (MechanismView, MomentsPopulationBalance,
                                 OneDFVMMechanism)

NUM_MOMENTS = 4  # mu_0..mu_3; closed for size-independent growth
MU3_FLOOR = 1e-30  # um**3 per m3 slurry; below this nothing is left to dissolve


# ------------------------------------------------------------ the mechanism
class GridMoments(MomentsPopulationBalance):
    """PharmaPy's MomentsPopulationBalance with self-similar dissolution.

    Moments in um**k per m3 of slurry, as PharmaPy carries them. See the
    module docstring for the dissolution closure.
    """

    def compute_third_moment(self, moments):
        """mu_3 [um**3 per m3]; the FVM name, so the base flowsheet's
        SlurryFeedMassFlow reads a moment feed unchanged."""
        return float(np.asarray(moments, dtype=float)[3])

    def solve_population_balance(self, liquid, solid, completed_state, time,
                                 connection):
        from PharmaPy.DataClasses import TransferResult

        key = StateKey(self.moments_state_name, self.owning_phase_ref)
        mu = np.asarray(completed_state[key], dtype=float)
        conc, supersat, solubility = self.compute_supersaturation(liquid)
        mu_susp = mu * (1e-6) ** np.arange(mu.size)  # m**k per m3 slurry
        vol_slurry = self.slurry_volume_from(liquid, mu)

        nucl, growth, dissol = self.mechanism_kinetics.get_kinetics(
            conc, liquid.temp, self.kv, mu_susp)
        nucl = float(np.ravel(nucl)[0])
        growth = float(np.ravel(growth)[0]) * float(
            np.ravel(self.mechanism_kinetics.alpha_fn(conc))[0])
        dissol = float(np.ravel(dissol)[0])

        order = np.arange(1, mu.size)
        dmu_dt = np.concatenate(([nucl], order * growth * mu[:-1]
                                 + nucl * self.rad ** order))

        mu2 = max(mu[2], 0.0)
        if mu[3] > MU3_FLOOR and dissol != 0.0:
            dmu_dt = dmu_dt + (3.0 * dissol * mu2 / mu[3]) * mu
            dissol_volume = 3.0 * dissol * mu2
        else:
            dissol_volume = 0.0

        mass_transfer = (self.density * self.kv
                         * (3.0 * growth * mu2 + dissol_volume
                            + nucl * self.rad ** 3)
                         * self.VOLUME_UNIT_FACTOR * vol_slurry)

        aux = {"supersat": supersat, "solubility": solubility,
               "growth": growth, "dissolution": dissol, "nucleation": nucl}
        state_rates = {
            StateKey(self.moments_state_name, self.owning_phase): dmu_dt,
            StateKey("mass_j", self._liquid_phaseref(connection)):
                self.compute_species_transfer(mass_transfer, liquid),
        }
        return TransferResult(state_rates=state_rates, aux=aux,
                              net_mass_rate=mass_transfer)


def moments_of(fvm) -> np.ndarray:
    """mu_0..mu_3 [um**k per m3] of an FVM population, by its own quadrature."""
    distrib = np.asarray(getattr(fvm, fvm.distribution_state_name), dtype=float)
    grid = np.asarray(fvm.x_grid, dtype=float)
    return np.array([float(fvm.integrate_over_size(distrib * grid ** k))
                     for k in range(NUM_MOMENTS)])


def phase_to_moments(phase):
    """Swap ``phase``'s FVM mechanism for GridMoments. Returns (old, new),
    or None if the phase has no FVM population."""
    fvm = next((m for m in (getattr(phase, "mechanisms", None) or ())
                if isinstance(m, OneDFVMMechanism)), None)
    if fvm is None:
        return None

    mom = GridMoments(
        owning_phase=phase, target_components=list(fvm.target_components),
        solvent_name=fvm.solvent_name, moments_init=moments_of(fvm),
        kinetics=fvm._mechanism_kinetics, density=fvm._density, kv=fvm.kv,
        rad=float(fvm.rad))
    mom.fraction = fvm.fraction
    for name in ("liquid_phase_ref", "owning_phase_ref", "liquid_phase"):
        if hasattr(fvm, name):
            setattr(mom, name, getattr(fvm, name))
    phase.mechanisms = [mom if m is fvm else m for m in phase.mechanisms]
    return fvm, mom


def stream_to_moments(stream):
    """Every solid of an inlet stream (a MixedStream or a single phase)."""
    for phase in getattr(stream, "Phases", None) or [stream]:
        if getattr(phase, "phase_family", None) == "solid":
            phase_to_moments(phase)
    return stream


def vessel_to_moments(vessel):
    """Swap every population balance of a built vessel, and of its inlets,
    then rebuild the vessel's state collections around the new states."""
    phases = list(vessel.Phases)
    swapped = {}
    for phase in phases:
        if phase.phase_family == "solid":
            pair = phase_to_moments(phase)
            if pair is not None:
                swapped[id(pair[0])] = pair[1]

    connections = list(vessel.phase_connections)
    for connection in connections:
        mechanism = connection.mechanism
        if isinstance(mechanism, MechanismView):
            inner = object.__getattribute__(mechanism, "mechanism")
            if id(inner) in swapped:
                mechanism.mechanism = swapped[id(inner)]
        elif id(mechanism) in swapped:
            connection.mechanism = swapped[id(mechanism)]

    inlets = [stream_to_moments(c.stream) for c in vessel.inlet_connections]
    vessel.phase_connections = []
    vessel._initialize_state_collections()
    vessel.Phases = phases
    vessel.phase_connections = connections
    vessel.outlet_connections = []
    vessel.configure_default_connections()
    vessel.Inlet = inlets
    vessel.nomenclature(overwrite=True)
    return vessel


# ------------------------------------------------ the flowsheet on moments
def apply_moments(base, results_dir, integrator_factory):
    """Point a flowsheet module (Flowsheet or Flowsheet_dae) at moments.

    Replaces its distribution bookkeeping with moment bookkeeping and its
    ``build_flowsheet`` with one that converts each vessel after building it.
    ``integrator_factory()`` returns the integrator backend to use.
    """
    class SlurryShape:
        """Moment weights in the base flowsheet's form: a population is the
        4-vector mu [um**k per m3], and ``mu @ vol_weights`` is the crystal
        volume per m3 (kv mu_3 1e-18), ``mu @ mass_weights`` the mass."""

        def __init__(self, vessel):
            from PharmaPy.Mechanisms import PopulationBalanceMechanism
            liquid = vessel.Phases.get_phase_from_ref(PhaseRef("liquid", 0))
            self.mw = np.asarray(liquid.mw, dtype=float)
            self.names = list(liquid.name_species)
            self.mass_weights, self.vol_weights, self.species = [], [], []
            for phase in vessel.Phases:
                if phase.phase_family != "solid":
                    continue
                pbm = phase.get_mechanism(PopulationBalanceMechanism)
                self.species.append(self.names[pbm.target_ind[0]])
                vol = np.zeros(NUM_MOMENTS)
                vol[3] = pbm.kv * 1e-18
                self.vol_weights.append(vol)
                self.mass_weights.append(pbm.density * vol)

        absolute = base.SlurryShape.absolute
        liquid_mass_j = base.SlurryShape.liquid_mass_j
        crystal_mass = base.SlurryShape.crystal_mass

    def live_outlet(vessel, shape):
        values = vessel.outlet_values()
        point = vessel._last_evaluation
        moments = [
            np.maximum(np.asarray(vessel._state_value_at(
                StateKey("mu_n", PhaseRef("solid", k)), point), dtype=float),
                0.0)
            for k in range(len(shape.mass_weights))]
        conc = np.maximum(np.asarray(values["mole_conc"], dtype=float), 0.0)
        vol_flow = max(float(values["vol_flow"]), 0.0)
        liquid_flow, crystal_flows = shape.absolute(vol_flow, conc, moments)
        return float(values["temp"]), conc, liquid_flow, crystal_flows

    def fold_top_cell(moments, vol_weights):
        return np.array(moments, dtype=float)  # no grid, nothing to fold

    original_live_values = base.SlurryInlet.live_values

    def live_values(self):
        values = original_live_values(self)
        values["mu_n"] = values.pop("distrib")
        return values

    def evaluate_inputs(self, time):
        values = self.cake.evaluate_inputs(time)
        return {"temp": values["temp"],
                "mu_n": self.cake.solids[self.index].copy()}

    def outlet_at(vessel, index=-1) -> SimpleNamespace:
        shape = SlurryShape(vessel)
        out = vessel.outputs
        liquid = vessel.Phases.get_phase_from_ref(PhaseRef("liquid", 0))
        vol_flow = float(np.ravel(out["vol_flow"])[index])
        conc = np.maximum(np.atleast_2d(out["mole_conc"])[index], 0.0)
        temp = (float(np.ravel(out["temp"])[index]) if "temp" in out
                else float(liquid.temp))
        moments = [np.maximum(np.atleast_2d(
            getattr(vessel.result, f"mu_n_solid{k}"))[index], 0.0)
            for k in range(len(shape.mass_weights))]
        liquid_flow, crystals = shape.absolute(vol_flow, conc, moments)
        return SimpleNamespace(
            temp=temp, conc=conc, shape=shape, liquid_flow=liquid_flow,
            crystals=crystals,
            liquid_mass_j=shape.liquid_mass_j(liquid_flow, conc),
            solid_mass=shape.crystal_mass(crystals))

    def check_filter(cv):
        return float("nan")  # ContinuousFilter needs a size distribution

    def build_flowsheet():
        """Flowsheet.build_flowsheet, converting each vessel to moments."""
        from PharmaPy.ConcurrentVessel import ConcurrentVessel, StreamLink
        b = base
        names = b.species_names()
        cake_h = lambda: stream_to_moments(b.cake_template_f01h(names))  # noqa: E731

        def build(vessel, slurry_feed=True):
            vessel = vessel_to_moments(vessel)
            return b.with_true_slurry_feed(vessel) if slurry_feed else vessel

        cr01 = build(b.CR01H.build_reactor(b.DB_PATH), slurry_feed=False)
        cr02 = build(b.CR02H.build_reactor(
            b.DB_PATH, feed=b.liquid_template(names, "H")))
        d02h = build(b.D02H.build_dissolver(b.cake_template_f01h(names)))
        d01h = build(b.D01H.build_dissolver(b.cake_template_f01h(names)))
        cr02r = build(b.CR02R.build_reactor(
            feed=b.cake_template_f01h(names),
            makeup=b.CR02R.makeup_stream(names)))
        d01r = build(b.D01R.build_crystallizer(b.product_template(names)))
        d02r = build(b.D02R.build_dissolver(b.cake_template_r(names, b.D02R)))
        d03r = build(b.D03R.build_dissolver(b.cake_template_r(names, b.D03R)))

        cv = ConcurrentVessel(
            {"CR01H": cr01, "CR02H": cr02, "D02H": d02h, "D01H": d01h,
             "CR02R": cr02r, "D01R": d01r, "D02R": d02r, "D03R": d03r},
            integrator=integrator_factory())

        cv.add_link(StreamLink("CR01H", "CR02H", inlet=0))
        b.attach(cv, StreamLink("CR02H", "D02H", inlet=0, name="F01H"),
                 b.SlurryInlet(cr02, ("F",), b.F01H.build_filter()), cake_h())
        b.attach(cv, StreamLink("D02H", "D01H", inlet=0, name="F02H"),
                 b.SlurryInlet(d02h, ("F",), b.F02H.build_filter()), cake_h())
        b.attach(cv, StreamLink("D01H", "CR02R", inlet=0, name="D01H->CR02R"),
                 b.SlurryInlet(d01h, ("F",)), cake_h())
        b.attach(cv, StreamLink("CR02R", "D01R", inlet=0, name="CR02R->D01R"),
                 b.SlurryInlet(cr02r, b.D01R.SOLID_SPECIES),
                 stream_to_moments(b.product_template(names)))
        b.attach(cv, StreamLink("D01R", "D02R", inlet=0, name="F01R"),
                 b.SlurryInlet(d01r, b.D02R.CRYSTAL_SPECIES,
                               b.F01R.build_filter()),
                 stream_to_moments(b.cake_template_r(names, b.D02R)))
        b.attach(cv, StreamLink("D02R", "D03R", inlet=0, name="F02R"),
                 b.SlurryInlet(d02r, b.D03R.CRYSTAL_SPECIES,
                               b.F02R.build_filter()),
                 stream_to_moments(b.cake_template_r(names, b.D03R)))
        return cv

    base.SlurryShape = SlurryShape
    base.live_outlet = live_outlet
    base.fold_top_cell = fold_top_cell
    base.SlurryInlet.live_values = live_values
    base.SolidCakeInlet.evaluate_inputs = evaluate_inputs
    base.outlet_at = outlet_at
    base.check_filter = check_filter
    base.build_flowsheet = build_flowsheet
    base.RESULTS_DIR = results_dir
    base.save_figures.__defaults__ = (results_dir,)
    return base


def main(base, label):
    parser = argparse.ArgumentParser(description=f"{label}: the full "
                                     "flowsheet on the method of moments")
    parser.add_argument("--no-show", action="store_true",
                        help="save the figures without opening windows")
    parser.add_argument("--runtime", type=float, default=base.RUNTIME,
                        help=f"simulated time [s], default {base.RUNTIME:g}")
    parser.add_argument("--points", type=int, default=base.REPORT_POINTS,
                        help="saved time points")
    args = parser.parse_args()

    if args.no_show:
        import matplotlib
        matplotlib.use("Agg")

    print(f"{label}: population balances by the method of moments "
          f"(mu_0..mu_{NUM_MOMENTS - 1}), self-similar dissolution")
    start = clock.time()
    flowsheet = base.run_flowsheet(args.runtime, args.points)
    base.print_report(flowsheet, clock.time() - start)
    base.save_figures(flowsheet, base.RESULTS_DIR)
    print(f"\nFigures saved to {base.RESULTS_DIR}")

    if not args.no_show:
        import matplotlib.pyplot as plt
        plt.show()
    return flowsheet


import Flowsheet as base  # noqa: E402

apply_moments(base, base.HERE / "results_mom",
              lambda: AssimuloBackend(options=dict(base.SOLVER_OPTIONS)))

if __name__ == "__main__":
    main(base, "Flowsheet_mom (CVode)")
