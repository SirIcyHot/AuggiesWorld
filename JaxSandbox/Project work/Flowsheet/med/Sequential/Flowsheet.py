"""Medium-resolution flowsheet: the full model (``Flowsheet.py``) with a
methodical set of simplifying assumptions, every unit its own
ConcurrentVessel, solved one after another (sequential modular).

The coupling is ``full/Sequential/Flowsheet.py``'s: each vessel is wrapped in a
ConcurrentVessel of its own, with its own integrator, and the units are
solved in process order, each over the whole run, fed the upstream unit's
recorded outlet::

    CR01H -> CR02H -> [F01H] -> D02H -> [F02H] -> D01H -> CR02R -> D01R
          -> [F01R] -> D02R -> [F02R] -> D03R

Assumptions (all set here; no unit script is changed)
-----------------------------------------------------
1. Crystallization happens only in the crystallizers (CR01H, CR02H, CR02R,
   D01R). The washes and dissolvers make no new crystals: nucleation and
   growth are zero in D02H (W02H), D01H, D02R (W02R, already zero in its own
   script) and D03R. Whatever F, D or E would have come out of solution there
   is taken to have crystallized upstream, in CR02H or D01R; with these
   kinetics at zero it stays in the liquid instead.
   D02H and D01H keep their own population-balance dissolution of F.
2. D01R dissolves CR02R's J crystals, and D03R the washed cake's D and E
   crystals, by DirectTransfer from a "feed solid" phase to the liquid
   instead of a population balance. The rate is first order in the solid
   held, times the undersaturation, so it stops at the solubility law the
   unit already has::

       rate_j = k * m_solid,j * clip(1 - S_j / S_sat,j, 0, 1)      [kg/s]

   D01R, J: S = [J] in mol/L against ``D01R.J_SOLUBILITY``.
   D03R, D and E: S in kg per kg L against ``D03R.solubility`` (Apelblat,
   ``mass_per_mass_solvent``), the same expressions PharmaPy evaluates for
   the population balances. That form is the "exponential" (first-order)
   law, k = ``DIRECT_TRANSFER_RATE``; ``TRANSFER_LAW = "linear"`` (or
   ``--law linear``) makes it zero order instead (see the settings).
   A feed solid never leaves the vessel: if a liquid reaches saturation the
   undissolved solid builds up in it, and the report states how much.
   D01R keeps its D and E population balances (CR02R's D and E crystals pass
   into them) with all of their kinetics, dissolution included. CR02R's few
   F crystals still dissolve inside the CR02R -> D01R link, as in
   Flowsheet.py, since D01R has no solubility law for F.

Everything else (builders, grids, filters, design values, solver options,
report and figures) is ``Flowsheet.py``'s, through ``full/Sequential/Flowsheet``.
Do not import full/Coupled/Flowsheet_direct into the same process: it sets its own
settings on the shared unit modules at import.

Run from an activated environment, or LAPACK fails to load::

    conda activate PharmaPy
    python Flowsheet.py                 # solve, save, show figures
    python Flowsheet.py --no-show       # solve and save only
    python Flowsheet.py --runtime 600   # a short wiring check

Results go to ``results/`` next to this file: the two figures and
``flowsheet_medium_streams.json`` (every stream at the final time).
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import sys
import time as clock
from pathlib import Path
from types import SimpleNamespace

from PharmaPy import xp as np  # JAX sandbox: numpy outside a trace

HERE = Path(__file__).resolve().parent          # Project work/Flowsheet/med/Sequential
# parents[3] is JaxSandbox, which no longer keeps its own copy of the
# unit ops; they come from the real tree one level above it.
PROJECT = HERE.parents[3].parent / "Project work"
RESULTS_DIR = HERE / "results"
sys.path.insert(0, str(HERE.parents[1]))      # Project work/Flowsheet
from flowsheet_tiers import load  # noqa: E402

# Importing Flowsheet sets the shared H and R size grids on every unit module
# and puts the unit folders on sys.path.
base = load("full", "Coupled")                  # full/Coupled/Flowsheet.py
seq = load("full", "Sequential")               # full/Sequential/Flowsheet.py
from Flowsheet_full_coupled import (  # noqa: E402
    CR01H, CR02H, CR02R, D01H, D01R, D02H, D02R, D03R, F01H, F01R, F02H,
    F02R, DB_PATH, REPORT_POINTS, RUNTIME, SOLVER_OPTIONS,
    cake_template_f01h, cake_template_r, fold_top_cell, liquid_template,
    product_template, species_names, split_cake)
from PharmaPy.ConcurrentVessel import ConcurrentVessel  # noqa: E402
from PharmaPy.DataClasses import (  # noqa: E402
    PhaseConnection, PhaseMapping, PhaseRef, StreamConnection)
from PharmaPy.IntegratorBackends import AssimuloBackend  # noqa: E402
from PharmaPy.Mechanisms import (  # noqa: E402
    DirectTransfer, PopulationBalanceMechanism)
from PharmaPy.MixedPhases_Refactored import MixedStream  # noqa: E402
from PharmaPy.Phases_Refactored import SolidPhase  # noqa: E402
from PharmaPy.Streams_Refactored import SolidStream  # noqa: E402

# ---------------------------------------------------------------- settings
# DirectTransfer rate law, for a mass m that can move (the solid held when
# dissolving; in lite/Sequential/Flowsheet, the dissolved mass when crystallizing) and
# a driving force f in [0, 1] (1 - S/S_sat when dissolving, 1 - S_sat/S
# when crystallizing), which is zero at saturation:
#   "exponential"  rate = DIRECT_TRANSFER_RATE * m * f              [1/s]
#                  first order in m: with f held, m decays exponentially.
#   "linear"       rate = LINEAR_TRANSFER_RATE * f * m / (m + LINEAR_HALF_MASS)
#                  zero order in m: a constant LINEAR_TRANSFER_RATE [kg/s]
#                  at full driving force, so m falls linearly, eased to zero
#                  over the last ~LINEAR_HALF_MASS so the rate stays smooth
#                  as m empties. It must exceed the solid fed to a vessel,
#                  or that solid builds up (the medium report shows holdups).
# Both are linear in f, so the liquid approaches saturation the same way;
# applying the zero-order form to m * f instead made the rate's slope at
# saturation ~LINEAR_TRANSFER_RATE / LINEAR_HALF_MASS = 10 /s and stalled D02H.
# PharmaPy's DirectTransfer has both natively (a constant rate, and
# DirectTransfer.first_order), but neither stops at a solubility, so the
# laws are applied here, through ``transfer_rate``. ``--law`` on the command
# line picks one.
TRANSFER_LAW = "exponential"
# Each vessel holds ~10 s of its solid feed. Not faster: PharmaPy's
# positivity limiter looks 1 s ahead and at k >= ~1 /s it engages on every
# evaluation and the solver chatters (full/Coupled/Flowsheet_direct's note).
DIRECT_TRANSFER_RATE = 0.1  # 1/s
LINEAR_TRANSFER_RATE = 1.0e-3  # kg/s, ~3x the largest solid flow fed
LINEAR_HALF_MASS = 1.0e-4  # kg
TRANSFER_LAWS = ("exponential", "linear")


def transfer_rate(mass, driving):
    """Mass flow [kg/s] moving ``mass`` [kg] at driving force ``driving``
    (clipped to [0, 1]), by TRANSFER_LAW."""
    # JAX sandbox: maximum/minimum, not max/min on a float, so a traced
    # value passes through. Identical numerically outside a trace.
    mass = np.maximum(mass, 0.0)
    driving = np.minimum(np.maximum(driving, 0.0), 1.0)
    if TRANSFER_LAW == "exponential":
        return DIRECT_TRANSFER_RATE * mass * driving
    if TRANSFER_LAW == "linear":
        return (LINEAR_TRANSFER_RATE * driving
                * mass / (mass + LINEAR_HALF_MASS))
    raise ValueError(f"TRANSFER_LAW must be one of {TRANSFER_LAWS}, "
                     f"not {TRANSFER_LAW!r}")

# Assumption 1: no crystallization outside the crystallizers.
NO_CRYSTALLIZATION_UNITS = (D02H, D01H, D02R, D03R)


def no_crystallization(module):
    """Zero a unit module's nucleation and growth (its orders kept)."""
    if isinstance(module.NUCL_PRIM, dict):
        module.NUCL_PRIM = {s: (0.0, 0.0, law[2])
                            for s, law in module.NUCL_PRIM.items()}
        module.NUCL_SEC = {s: (0.0, 0.0, 0.0, 0.0) for s in module.NUCL_SEC}
        module.GROWTH = {s: (0.0, 0.0, law[2])
                         for s, law in module.GROWTH.items()}
    else:  # D01H, D02H: one species, plain tuples (CR01H's, so not mutated)
        module.NUCL_PRIM = (0.0, 0.0, module.NUCL_PRIM[2])
        module.NUCL_SEC = (0.0, 0.0, 0.0, 0.0)
        module.GROWTH = (0.0, 0.0, module.GROWTH[2])


for _module in NO_CRYSTALLIZATION_UNITS:  # D02H also builds through D01H
    no_crystallization(_module)

# Assumption 2: D01R's J goes to a feed solid, not a population balance.
D01R.SOLID_SPECIES = D01R.CRYSTAL_SPECIES  # ("D", "E")
base.UNIT_CRYSTALS["D01R"] = D01R.SOLID_SPECIES
DIRECT_SPECIES = {"D01R": ("J",), "D03R": tuple(D03R.CRYSTAL_SPECIES)}


# ------------------------------------------------- feed solids
class SlurryShape(base.SlurryShape):
    """Flowsheet.SlurryShape, skipping a feed solid (no population balance).

    A feed solid is appended after the crystal solids and never leaves, so
    the crystal solids keep their indices. Installed as
    ``Flowsheet.SlurryShape``, which every link and report function reads.
    """

    def __init__(self, vessel):
        liquid = vessel.Phases.get_phase_from_ref(PhaseRef("liquid", 0))
        self.mw = np.asarray(liquid.mw, dtype=float)
        self.names = list(liquid.name_species)
        self.mass_weights, self.vol_weights, self.species = [], [], []

        for phase in vessel.Phases:
            if phase.phase_family != "solid":
                continue
            pbm = phase.get_mechanism(PopulationBalanceMechanism)
            if pbm is None:
                continue
            self.species.append(self.names[pbm.target_ind[0]])
            vol = pbm.kv * np.asarray(pbm.x_grid)**3 * pbm.dx * 1e-18
            self.vol_weights.append(vol)
            self.mass_weights.append(pbm.density * vol)


base.SlurryShape = SlurryShape


def saturation_limited(names, species, undersaturation):
    """A DirectTransfer rate: transfer_rate(m_solid,j, 1 - S_j/S_sat,j) per
    species.

    ``undersaturation(liquid)`` returns S/S_sat for each of ``species``.
    """
    index = [names.index(s) for s in species]

    def rate(source_phase, sink_phase, time, completed_state):
        held = np.maximum(np.asarray(source_phase.mass_j, dtype=float), 0.0)
        ratio = np.asarray(undersaturation(sink_phase), dtype=float)
        flows = np.zeros(len(names))
        for j, r in zip(index, ratio):
            flows[j] = transfer_rate(held[j], 1.0 - r)
        return flows

    rate.species = tuple(species)
    rate.saturation = undersaturation
    return rate


def j_saturation(names):
    """D01R, J: [J] [mol/L] over the constant J_SOLUBILITY."""
    j = names.index("J")
    return lambda liquid: [max(float(liquid.mole_conc[j]), 0.0)
                           / D01R.J_SOLUBILITY]


def apelblat_saturation(names):
    """D03R, D and E: kg per kg L over D03R's Apelblat solubility."""
    index = [names.index(s) for s in D03R.CRYSTAL_SPECIES]
    solvent = names.index(D03R.SOLVENT_NAME)
    # D03R.mass_per_mass_solvent, without re-reading the database each call.
    with open(DB_PATH) as handle:
        db = json.load(handle)
    mw = np.array([db[n]["mw"] for n in names], dtype=float)

    def saturation(liquid):
        mass_conc = np.maximum(np.asarray(liquid.mole_conc, dtype=float),
                               0.0) * mw
        solvent_conc = max(float(mass_conc[solvent]), 1e-12)
        return [float(mass_conc[j]) / solvent_conc
                / float(D03R.solubility(s, liquid.temp))
                for j, s in zip(index, D03R.CRYSTAL_SPECIES)]

    return saturation


def add_feed_solid(vessel, rate, species) -> PhaseRef:
    """Give ``vessel`` a feed solid of ``species`` that DirectTransfer at
    ``rate`` dissolves, and an inlet of its own for it (the last one).

    The feed solid is appended after the crystal solids, so their indices
    and the outlet are unchanged. Unlike full/Coupled/Flowsheet_direct's, this keeps
    the vessel's reverse (dissolution) connections: D01R's D and E still
    dissolve by their population balances. The feed solid's inlet is a
    separate, solid-only connection: in one connection with the liquid,
    MultiPhaseVessel._inlet_phase_shares would split the liquid's flow with
    a solid that has no distribution to measure.
    """
    liquid = vessel.Phases.get_phase_from_ref(PhaseRef("liquid", 0))
    names = list(liquid.name_species)
    inlets = [connection.stream for connection in vessel.inlet_connections]
    connections = list(vessel.phase_connections)
    n_solids = sum(p.phase_family == "solid" for p in vessel.Phases)
    ref = PhaseRef("solid", n_solids)

    feed_solid = SolidPhase(str(DB_PATH), temp=float(liquid.temp), mass=0.0,
                            mass_frac=np.full(len(names), 1.0 / len(names)),
                            name_solv=getattr(liquid, "name_solv", None))
    vessel.Phases = list(vessel.Phases.Phases) + [feed_solid]
    connections.append(PhaseConnection(ref, PhaseRef("liquid", 0),
                                       mechanism=DirectTransfer(rate)))
    vessel.phase_connections = connections

    # Crystallizers integrate only the liquid's mass_j by default.
    for phase_state in vessel.phase_states:
        if phase_state.phaseref == ref and phase_state.state.name == "mass_j":
            phase_state.state.update_variable("state_type", "diff")

    frac = np.zeros(len(names))
    frac[[names.index(s) for s in species]] = 1.0 / len(species)
    solid_in = MixedStream([SolidStream(str(DB_PATH), temp=float(liquid.temp),
                                        mass_flow=1.0e-8, mass_frac=frac)])
    vessel.Inlet = inlets + [solid_in]
    feeds = list(vessel.inlet_connections)
    feeds[-1] = StreamConnection(
        stream=feeds[-1].stream,
        phase_mappings=[PhaseMapping(PhaseRef("solid", 0), ref)])
    vessel.inlet_connections = feeds

    vessel.nomenclature(overwrite=True)
    vessel.feed_solid_ref = ref
    vessel.feed_solid_inlet = len(feeds) - 1
    vessel.feed_solid_rate = rate
    return ref


class TrueSlurryFeed:
    """Flowsheet.SlurryFeedMassFlow (a live solid feed's true mass flow, for
    the inlet enthalpy), skipping solids without a population balance."""

    def resolve_inlets(self, completed_state, operating_conditions,
                       inlet_inputs=None):
        resolved = super().resolve_inlets(
            completed_state, operating_conditions, inlet_inputs)

        for connection in resolved:
            slurry_flow = sum(float(t.vol_flow or 0.0) for t in connection)

            for transfer in connection:
                phase = transfer.stream_phase
                if phase.phase_family != "solid":
                    continue
                pbm = transfer.vessel_phase.get_mechanism(
                    PopulationBalanceMechanism)
                fed = phase.get_mechanism(PopulationBalanceMechanism)
                if pbm is None or fed is None:
                    continue  # a feed solid: it is fed as a mass flow
                distrib = np.asarray(getattr(fed, fed.flow_state_name),
                                     dtype=float)
                mass = float(pbm.density * pbm.kv * 1e-18 * slurry_flow
                             * pbm.compute_third_moment(distrib))
                transfer.species_flow = (np.asarray(phase.mass_frac,
                                                    dtype=float) * mass)

        return resolved


def with_true_slurry_feed(vessel):
    cls = type(vessel)
    vessel.__class__ = type(cls.__name__, (TrueSlurryFeed, cls), {})
    return vessel


# ------------------------------------------------- recorded feeds
class SplitSlurryInlet(seq.RecordedSlurryInlet):
    """full/Sequential/Flowsheet.RecordedSlurryInlet, with the crystals of
    ``direct`` species sent to the sink's feed solid (``solid``, kg/s per
    species, served by ``FeedSolidShare``) instead of its population
    balances. With no ``sink_species`` it serves the liquid alone."""

    def __init__(self, source, sink_species, separator=None, direct=()):
        super().__init__(source, sink_species, separator)
        self.direct = [(k, self.shape.names.index(s))
                       for k, s in enumerate(self.shape.species)
                       if s in direct]
        self.dissolve = [(k, j) for k, j in self.dissolve
                         if self.shape.species[k] not in direct]
        self.solid = np.zeros(len(self.shape.names))

    def live_values(self):
        temp, conc, liquid_flow, crystals = self._recorded(self._now)
        if self.separator is not None:
            liquid_flow, crystals = split_cake(
                self.separator, self.shape, conc, liquid_flow, crystals)
        crystals = [fold_top_cell(n, w) for n, w in
                    zip(crystals, self.shape.vol_weights)]

        solid = np.zeros(len(self.shape.names))
        for k, j in self.direct:
            solid[j] += max(float(crystals[k] @ self.shape.mass_weights[k]),
                            0.0)
        self.solid = solid

        self.dissolved = 0.0
        if self.dissolve and liquid_flow > 0:
            conc = conc.copy()
            for k, j in self.dissolve:
                mass = float(crystals[k] @ self.shape.mass_weights[k])
                conc[j] += mass / (self.shape.mw[j] * liquid_flow)
                self.dissolved += mass

        kept = [crystals[k] for k in self.picks]
        vol_weights = [self.shape.vol_weights[k] for k in self.picks]
        cake_flow = liquid_flow + sum(
            float(n @ w) for n, w in zip(kept, vol_weights))
        self.solids = ([n / cake_flow for n in kept] if cake_flow > 0
                       else [np.zeros_like(n) for n in kept])

        values = {"vol_flow": cake_flow, "mole_conc": conc, "temp": temp}
        if kept:
            values["distrib"] = np.mean(self.solids, axis=0)
        return values


class FeedSolidShare:
    """The feed-solid share of a SplitSlurryInlet: its own inlet, as a mass
    flow per species (a vessel drops mass_flow on a non-liquid phase)."""

    follows_state = False

    def __init__(self, link):
        self.link = link
        self.controllable = ()
        self.parent_instance = None

    def evaluate_inputs(self, time):
        values = self.link.evaluate_inputs(time)
        return {"temp": values["temp"], "mass_j_flow": self.link.solid.copy()}


# ---------------------------------------------------------------- builders
def build_vessels() -> dict:
    """Every vessel from its own script (as Flowsheet.build_flowsheet), with
    D01R's and D03R's feed solids."""
    names = species_names()
    vessels = {
        "CR01H": CR01H.build_reactor(DB_PATH),
        "CR02H": CR02H.build_reactor(DB_PATH,
                                     feed=liquid_template(names, "H")),
        "D02H": D02H.build_dissolver(cake_template_f01h(names)),
        "D01H": D01H.build_dissolver(cake_template_f01h(names)),
        "CR02R": CR02R.build_reactor(feed=cake_template_f01h(names),
                                     makeup=CR02R.makeup_stream(names)),
        "D01R": D01R.build_crystallizer(product_template(names)),
        "D02R": D02R.build_dissolver(cake_template_r(names, D02R)),
        "D03R": D03R.build_dissolver(cake_template_r(names, D03R)),
    }
    add_feed_solid(vessels["D01R"],
                   saturation_limited(names, ("J",), j_saturation(names)),
                   DIRECT_SPECIES["D01R"])
    add_feed_solid(vessels["D03R"],
                   saturation_limited(names, D03R.CRYSTAL_SPECIES,
                                      apelblat_saturation(names)),
                   DIRECT_SPECIES["D03R"])
    for name, vessel in vessels.items():
        if name != "CR01H":
            with_true_slurry_feed(vessel)
    return vessels


def wire(unit, upstream, filter_module, vessels, names):
    """Plug ``unit``'s feed from ``upstream``'s recorded outlet."""
    sink, source = vessels[unit], vessels[upstream]
    separator = (filter_module.build_filter() if filter_module is not None
                 else None)

    if unit in DIRECT_SPECIES:
        if unit == "D01R":  # D and E into the population balances
            inlet = SplitSlurryInlet(source, D01R.SOLID_SPECIES, separator,
                                     direct=DIRECT_SPECIES[unit])
            template = product_template(names)
        else:  # D03R: the cake liquid, its crystals all to the feed solid
            inlet = SplitSlurryInlet(source, (), separator,
                                     direct=DIRECT_SPECIES[unit])
            template = MixedStream([copy.deepcopy(
                cake_template_r(names, D03R).Phases[0])])
        seq.plug(sink, inlet, template)
        feed = sink.inlet_connections[sink.feed_solid_inlet]
        feed.stream.Phases[0].DynamicInlet = FeedSolidShare(inlet)
        return inlet

    inlet = seq.RecordedSlurryInlet(source, seq.sink_species(unit), separator)
    seq.plug(sink, inlet, seq.feed_template(unit, upstream, vessels, names))
    return inlet


def run_flowsheet(runtime: float = RUNTIME, points: int = REPORT_POINTS,
                  verbose: bool = True) -> SimpleNamespace:
    """Solve every unit's ConcurrentVessel in process order."""
    names = species_names()
    vessels = build_vessels()
    grid = np.linspace(0.0, runtime, points)
    units, walls, inlets = {}, {}, {}

    for unit, upstream, filter_module in seq.SEQUENCE:
        if upstream is not None:
            inlets[unit] = wire(unit, upstream, filter_module, vessels, names)

        cv = ConcurrentVessel(
            {unit: vessels[unit]},
            integrator=AssimuloBackend(options=dict(SOLVER_OPTIONS)))
        start = clock.time()
        cv.solve_unit(time_grid=grid, verbose=False)
        walls[unit] = clock.time() - start
        units[unit] = cv
        if verbose:
            via = (f" via {seq.FILTER_NAMES[filter_module]}"
                   if filter_module is not None else "")
            fed = f"fed by {upstream}{via}" if upstream else "fresh feeds only"
            print(f"  {unit:<6} {cv.solver_state_collection.dim:>5} states  "
                  f"{walls[unit] / 60:>6.1f} min  ({fed})", flush=True)

    return SimpleNamespace(units=units, vessels=vessels, walls=walls,
                           inlets=inlets)


# ---------------------------------------------------------------- results
def feed_solid_report(vessel) -> SimpleNamespace:
    """A feed solid at the final time: held [kg], dissolving [kg/s] and the
    liquid's S/S_sat per species."""
    k = vessel.feed_solid_ref.index
    held = np.atleast_2d(getattr(vessel.result, f"mass_j_solid{k}"))
    rate = vessel.feed_solid_rate
    liquid = vessel.Phases.get_phase_from_ref(PhaseRef("liquid", 0))
    names = list(liquid.name_species)
    time = np.asarray(vessel.result.time, dtype=float).ravel()
    mark = int(0.9 * (time.size - 1))
    out = base.outlet_at(vessel)
    probe = SimpleNamespace(mole_conc=out.conc, temp=out.temp)
    return SimpleNamespace(
        species=rate.species,
        held={s: float(held[-1, names.index(s)]) for s in rate.species},
        growth={s: float((held[-1, names.index(s)] - held[mark, names.index(s)])
                         / (time[-1] - time[mark])) for s in rate.species},
        saturation=dict(zip(rate.species, rate.saturation(probe))))


def print_report(run, wall: float):
    """Flowsheet.py's report, with a header for this model and the feed
    solids."""
    plant = seq.as_plant(run)
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        base.print_report(plant, wall)
    header = (f"Medium-resolution solve: {len(run.units)} ConcurrentVessels, "
              f"one per unit, {plant.solver_state_collection.dim} states in "
              f"all, {len(plant.result.time)} saved points, t = "
              f"{plant.result.time[-1] / 3600:.1f} h, {wall / 60:.1f} min "
              f"wall, linear solver {plant.integrator.linear_solver}")
    print("\n".join(header if line.startswith("Concurrent solve:") else line
                    for line in buffer.getvalue().splitlines()))

    print("\nDirectTransfer feed solids at the final time (saturation-limited):")
    for unit in DIRECT_SPECIES:
        report = feed_solid_report(run.vessels[unit])
        for s in report.species:
            print(f"  {unit} {s}: liquid at {report.saturation[s]:.1%} of "
                  f"saturation; {report.held[s] * 1e3:.4f} g held, changing "
                  f"{report.growth[s] * 1e3:+.2e} g/s over the last 10 %")
    print("  (a feed solid never leaves: a held mass that keeps growing means "
          "that liquid has saturated)")
    f_link = run.inlets["D01R"].dissolved
    print(f"  F crystals dissolved inside the CR02R -> D01R link: "
          f"{f_link * 1e3:.2e} g/s")


def save_streams(run, wall: float, out_dir: Path = RESULTS_DIR,
                 name: str = "flowsheet_medium_streams.json") -> Path:
    """Every stream at the final time, as full/Coupled/Flowsheet_direct saves them."""
    names = species_names()
    streams = {}
    for label, entry in base.stream_table(seq.as_plant(run)).items():
        streams[label] = {
            "temp": float(entry.temp),
            "liquid": {n: float(v) for n, v in zip(names, entry.liquid)
                       if abs(float(v)) > 1e-12},
            "solid": {n: float(v) for n, v in entry.solids.items()
                      if abs(float(v)) > 1e-12}}
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    path.write_text(json.dumps(
        {"streams": streams, "wall_s": wall,
         "unit_walls_s": {u: float(w) for u, w in run.walls.items()}},
        indent=1))
    return path


def save_figures(run, out_dir: Path = RESULTS_DIR):
    return base.save_figures(seq.as_plant(run), out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-show", action="store_true",
                        help="save the figures without opening windows")
    parser.add_argument("--runtime", type=float, default=RUNTIME,
                        help=f"simulated time [s], default {RUNTIME:g}")
    parser.add_argument("--points", type=int, default=REPORT_POINTS,
                        help="saved time points")
    parser.add_argument("--law", choices=TRANSFER_LAWS, default=TRANSFER_LAW,
                        help="DirectTransfer rate law (see TRANSFER_LAW)")
    args = parser.parse_args()
    TRANSFER_LAW = args.law
    if args.law != "exponential":
        RESULTS_DIR = HERE / f"results_{args.law}"
    print(f"DirectTransfer law: {TRANSFER_LAW}")

    if args.no_show:
        import matplotlib
        matplotlib.use("Agg")

    print("Solving each unit's ConcurrentVessel in process order:")
    start = clock.time()
    solved = run_flowsheet(args.runtime, args.points)
    elapsed = clock.time() - start
    print_report(solved, elapsed)
    save_figures(solved, RESULTS_DIR)
    print(f"\nStreams saved to {save_streams(solved, elapsed, RESULTS_DIR)}")
    print(f"Figures saved to {RESULTS_DIR}")

    if not args.no_show:
        import matplotlib.pyplot as plt
        plt.show()
