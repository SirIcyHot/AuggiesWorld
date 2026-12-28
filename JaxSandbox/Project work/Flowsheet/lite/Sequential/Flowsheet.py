"""Lite flowsheet: the medium-resolution model (``med/Sequential/Flowsheet.py``) with
no crystal size distributions at all. Every vessel holds one mass-based solid
and moves material between it and the liquid by DirectTransfer, limited by
the solubility law the unit already has.

Why every unit, not only the crystallizers
------------------------------------------
Making CR01H, CR02H, CR02R and D01R crystallize into a mass-based solid
means their crystals leave as mass flows with no size distribution, so the
population balances downstream (D02H, D01H and CR02R dissolving F, D01R
dissolving J and growing D and E, D03R dissolving D and E) have nothing to
work on. So every vessel is converted the same way:

- each unit is built by its own script (with the medium-resolution
  settings), its population balances are read for their solubility laws and
  which ways they act, and then removed;
- in their place goes ONE solid phase holding every species as a mass
  (``mass_j``), which leaves with the outlet in proportion to its volume, as
  the crystals did;
- one two-way DirectTransfer between that solid and the liquid, per species
  with a solubility law in that unit::

      solid -> liquid, kg/s:
        k * m_solid,j  * clip(1 - S_j/S_sat,j, 0, 1)     if it dissolves there
      - k * m_liquid,j * clip(1 - S_sat,j/S_j, 0, 1)     if it crystallizes there

  S_j and S_sat,j are the population balance's own: the liquid in the
  solubility basis the unit states (``liquid_in_solubility_basis``) and its
  ``get_solubility``. The crystallization term moves the dissolved mass in
  excess of saturation, the dissolution term the solid's share of the
  undersaturation, so the liquid relaxes to saturation at ~k from either
  side and never past it. As written (k times the mass that can move) it
  is the "exponential" law, k = ``med/Sequential/Flowsheet.DIRECT_TRANSFER_RATE``;
  ``--law linear`` uses the zero-order law instead
  (``med/Sequential/Flowsheet.transfer_rate``).

Which ways each unit acts is read from its kinetics: crystallizes if any of
its nucleation or growth constants is non-zero, dissolves if its dissolution
constant is. With the medium-resolution assumptions that gives

    CR01H F: crystallizes          CR02H F: crystallizes
    D02H, D01H F: dissolve         CR02R F: dissolves; D, E, J crystallize
    D01R D, E, J: both             D02R: nothing (passes solids through)
    D03R D, E: dissolve (Apelblat)

A species with no solubility law in a unit (CR02R's few F crystals reaching
D01R, say) simply stays solid there and travels on.

Links carry liquid and solid as mass flows; the filters split the solid with
their own solids loss and cake liquid per solid (``F01H.build_filter`` etc.).
The coupling is the medium model's: one ConcurrentVessel per unit, solved in
process order, each fed the upstream unit's recorded outlet.

Run from an activated environment::

    conda activate PharmaPy
    python Flowsheet.py                 # solve and save
    python Flowsheet.py --runtime 600   # a short wiring check

Results go to ``results/`` next to this file: the report and
``flowsheet_lite_streams.json`` (every stream at the final time, in the same
format as the medium model's, for comparison).
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time as clock
from pathlib import Path
from types import SimpleNamespace

from PharmaPy import xp as np  # JAX sandbox: numpy outside a trace

# Importing the medium model applies its assumptions to the unit modules (no
# crystallization in D02H, D01H, D02R and D03R), sets the shared grids and
# puts the unit folders on sys.path.
HERE = Path(__file__).resolve().parent          # Project work/Flowsheet/lite/Sequential
sys.path.insert(0, str(HERE.parents[1]))      # Project work/Flowsheet
from flowsheet_tiers import load  # noqa: E402
from stream_volume import (HOLDUP_ROWS, holdup_litres,  # noqa: E402
                           holdup_text, volume_text)
med = load("med", "Sequential")                # med/Sequential/Flowsheet.py
from Flowsheet_med_sequential import (  # noqa: E402
    CR01H, CR02H, CR02R, D01H, D01R, D02H, D02R, D03R, F01H, F01R, F02H,
    F02R, DB_PATH, REPORT_POINTS, RUNTIME, SOLVER_OPTIONS, base, seq,
    cake_template_f01h, cake_template_r, liquid_template, product_template,
    species_names)
from PharmaPy.ConcurrentVessel import CoupledInlet, ConcurrentVessel
from PharmaPy.DataClasses import PhaseConnection, PhaseRef
from PharmaPy.IntegratorBackends import AssimuloBackend
from PharmaPy.Mechanisms import DirectTransfer, PopulationBalanceMechanism
from PharmaPy.MixedPhases_Refactored import MixedStream
from PharmaPy.Phases_Refactored import SolidPhase
from PharmaPy.Streams_Refactored import SolidStream

RESULTS_DIR = HERE / "results"


# ------------------------------------------------- the lite vessel
def law_of(pbm, names) -> SimpleNamespace:
    """What a population balance says about its species: its index, its
    solubility law and which ways it acts."""
    kin = pbm.mechanism_kinetics
    params = kin.params
    grows = bool(params["nucl_prim"][0] or params["nucl_sec"][0]
                 or params["growth"][0])
    dissolves = bool(params["dissolution"][0])
    j = int(pbm.target_ind[0])
    return SimpleNamespace(species=names[j], j=j, pbm=pbm, kinetics=kin,
                           grows=grows, dissolves=dissolves)


def two_way_rate(laws, n_species):
    """The DirectTransfer rate, solid -> liquid [kg/s per species]."""

    def rate(solid, liquid, time, completed_state):
        flows = np.zeros(n_species)
        m_s = np.maximum(np.asarray(solid.mass_j, dtype=float), 0.0)
        m_l = np.maximum(np.asarray(liquid.mass_j, dtype=float), 0.0)
        for law in laws:
            conc = law.pbm.liquid_in_solubility_basis(liquid)
            s = np.as_float(np.asarray(conc).T[law.j])
            sat = np.as_float(np.ravel(
                law.kinetics.get_solubility(liquid.temp, conc))[0])
            # JAX sandbox: where() and add_at, not branches and in-place
            # writes - a trace needs both outcomes as expressions. The
            # safe_* denominators only keep the unused branch finite.
            safe_sat = np.where(sat > 0.0, sat, 1.0)
            safe_s = np.where(s > 0.0, s, 1.0)
            # law.last is a diagnostic the report reads. Setting it while
            # tracing would park a tracer on the law object and leak it out
            # of the trace, so it is only recorded on real numbers.
            if not np.is_traced(s):
                law.last = (np.where(sat > 0.0, s / safe_sat, np.inf), sat)
            if law.dissolves:
                flows = np.add_at(flows, law.j, np.where(
                    sat > 0.0,
                    med.transfer_rate(m_s[law.j], 1 - s / safe_sat), 0.0))
            if law.grows:
                flows = np.add_at(flows, law.j, -np.where(
                    s > 0.0,
                    med.transfer_rate(m_l[law.j], 1 - safe_sat / safe_s), 0.0))
        return flows

    return rate


def solid_stream(names, temp, species) -> SolidStream:
    frac = np.zeros(len(names))
    frac[[names.index(s) for s in species]] = 1.0 / len(species)
    return SolidStream(str(DB_PATH), temp=float(temp), mass_flow=1.0e-8,
                       mass_frac=frac)


def make_lite(vessel, linked_inlet=None, species=("F",)):
    """Replace ``vessel``'s population balances by one mass-based solid and
    a two-way DirectTransfer (module docstring). ``linked_inlet``: the inlet
    fed by the upstream unit, which becomes liquid + solid (``species``)."""
    liquid = vessel.Phases.get_phase_from_ref(PhaseRef("liquid", 0))
    names = list(liquid.name_species)
    laws = [law_of(p.get_mechanism(PopulationBalanceMechanism), names)
            for p in vessel.Phases if p.phase_family == "solid"]
    laws = [law for law in laws if law.grows or law.dissolves]

    inlets = [connection.stream for connection in vessel.inlet_connections]
    if linked_inlet is not None:
        first = inlets[linked_inlet]
        liq = copy.deepcopy(first.Phases[0] if hasattr(first, "Phases")
                            else first)
        inlets[linked_inlet] = MixedStream(
            [liq, solid_stream(names, liq.temp, species)])

    solid = SolidPhase(str(DB_PATH), temp=float(liquid.temp), mass=0.0,
                       mass_frac=np.full(len(names), 1.0 / len(names)),
                       name_solv=getattr(liquid, "name_solv", None))
    vessel.phase_connections = []
    vessel._initialize_state_collections()
    vessel.Phases = [liquid, solid]
    if laws:
        vessel.phase_connections = [PhaseConnection(
            PhaseRef("solid", 0), PhaseRef("liquid", 0),
            mechanism=DirectTransfer(two_way_rate(laws, len(names))))]
    for phase_state in vessel.phase_states:
        if (phase_state.phaseref == PhaseRef("solid", 0)
                and phase_state.state.name == "mass_j"):
            phase_state.state.update_variable("state_type", "diff")
    vessel.outlet_connections = []
    vessel.configure_default_connections()  # liquid and solid both leave
    vessel.Inlet = inlets
    vessel.nomenclature(overwrite=True)
    vessel.lite_laws = laws
    return vessel


# ------------------------------------------------- recorded outlets
class LiteOutlet:
    """A solved lite vessel's outlet [kg/s], read back in time.

    Each phase leaves at the vessel's outlet flow times its share of the
    vessel volume (MultiPhaseVessel.compute_requested_phase_outlet_flow),
    so every phase drains at Q / V: m_j * Q / V for liquid and solid alike.
    """

    def __init__(self, vessel):
        r = vessel.result
        self.time = np.asarray(r.time, dtype=float).ravel()
        drain = (np.ravel(r.outlet_vol_flow).astype(float)
                 / np.ravel(r.vessel_vol).astype(float))
        self.liquid = np.atleast_2d(r.mass_j_liquid0) * drain[:, None]
        self.solid = np.atleast_2d(r.mass_j_solid0) * drain[:, None]
        out = vessel.outputs
        liquid = vessel.Phases.get_phase_from_ref(PhaseRef("liquid", 0))
        self.temp = (np.ravel(out["temp"]).astype(float) if "temp" in out
                     else np.full(self.time.size, float(liquid.temp)))

    def at(self, time):
        t = self.time
        time = min(max(float(time), t[0]), t[-1])
        i = min(int(np.searchsorted(t, time, side="right")) - 1, t.size - 2)
        w = (time - t[i]) / (t[i + 1] - t[i])

        def lerp(a):
            return (1.0 - w) * a[i] + w * a[i + 1]

        return (float(lerp(self.temp)), np.maximum(lerp(self.liquid), 0.0),
                np.maximum(lerp(self.solid), 0.0))

    def final(self):
        return self.temp[-1], self.liquid[-1], self.solid[-1]


def cake_split(separator, liquid, solid):
    """A filter on mass flows: (cake liquid, cake solid) [kg/s]."""
    cake_solid = solid * (1.0 - float(separator.solids_loss))
    retained = np.as_float(cake_solid.sum()) * separator._liquid_per_solid()
    available = np.as_float(liquid.sum())
    # JAX sandbox: where(), not a branch - same shape as the full tier's
    # split_cake. The safe denominator only keeps the unused side finite.
    wet = available > 0.0
    safe = np.where(wet, available, 1.0)
    held = np.where(wet, np.minimum(retained / safe, 1.0), 0.0)
    return liquid * held, cake_solid


class LiteLink(CoupledInlet):
    """A link on mass flows: the source's recorded outlet, or the cake of
    ``separator`` on it. Serves the sink's liquid as a mass flow (a
    vol_flow would be split with the solid by _inlet_phase_shares);
    ``SolidShare`` serves the solid (``solid``, kg/s per species)."""

    follows_state = False

    def __init__(self, record, liquid_frac, separator=None):
        super().__init__(None)
        self.record = record
        self.separator = separator
        self.liquid_frac = np.asarray(liquid_frac, dtype=float)
        self.solid = np.zeros_like(self.liquid_frac)
        self._now = 0.0

    def evaluate_inputs(self, time):
        # JAX sandbox: keep the time as it comes, tracer included; the record
        # is read through xp.of_time below.
        self._now = time
        return super().evaluate_inputs(time)

    def live_values(self):
        # A recorded upstream trajectory is a function of time alone, which
        # a trace cannot look inside (it interpolates on a time grid).
        # xp.of_time runs it on the number and feeds the result in as an
        # input of the compiled function; derivatives in the state are
        # unaffected.
        temp, liquid, solid = np.of_time(
            lambda t: list(self.record.at(t)), self._now)
        if self.separator is not None:
            liquid, solid = cake_split(self.separator, liquid, solid)
        self.solid = solid
        return {"temp": temp, **as_flow(liquid, self.liquid_frac)}

    def __deepcopy__(self, memo):
        copied = type(self).__new__(type(self))
        memo[id(self)] = copied
        for name, value in self.__dict__.items():
            copied.__dict__[name] = copy.deepcopy(value, memo)
        return copied


class SolidShare:
    """The solid share of a LiteLink."""

    follows_state = False

    def __init__(self, link):
        self.link = link
        self.controllable = ()
        self.parent_instance = None

    def evaluate_inputs(self, time):
        values = self.link.evaluate_inputs(time)
        return {"temp": values["temp"], "mass_j_flow": self.link.solid.copy()}


def as_flow(mass_j, fallback):
    """{mass_flow, mass_frac} of ``mass_j`` [kg/s]; an empty stream keeps
    ``fallback`` as its composition."""
    mass_j = np.maximum(np.asarray(mass_j, dtype=float), 0.0)
    total = np.as_float(mass_j.sum())
    # JAX sandbox: where(), not a branch on the total; the safe denominator
    # only keeps the unused side finite.
    enough = total > 1e-30
    frac = np.where(enough, mass_j / np.where(enough, total, 1.0),
                    np.asarray(fallback, dtype=float))
    return {"mass_flow": total, "mass_frac": frac}


def plug_lite(sink, link, index=0):
    """Give inlet ``index`` (liquid + solid) its link."""
    stream = sink.inlet_connections[index].stream
    liquid, solid = stream.Phases
    liquid.DynamicInlet = link
    solid.DynamicInlet = SolidShare(link)


# ---------------------------------------------------------------- builders
FILTERS = {"D02H": F01H, "D01H": F02H, "D02R": F01R, "D03R": F02R}


def build_vessels() -> dict:
    """Every vessel from its own script, made lite."""
    names = species_names()
    every = ("F", "D", "E", "J")
    return {
        "CR01H": make_lite(CR01H.build_reactor(DB_PATH)),
        "CR02H": make_lite(CR02H.build_reactor(
            DB_PATH, feed=liquid_template(names, "H")), 0, every),
        "D02H": make_lite(D02H.build_dissolver(cake_template_f01h(names)),
                          0, every),
        "D01H": make_lite(D01H.build_dissolver(cake_template_f01h(names)),
                          0, every),
        "CR02R": make_lite(CR02R.build_reactor(
            feed=cake_template_f01h(names),
            makeup=CR02R.makeup_stream(names)), 0, every),
        "D01R": make_lite(D01R.build_crystallizer(product_template(names)),
                          0, every),
        "D02R": make_lite(D02R.build_dissolver(cake_template_r(names, D02R)),
                          0, every),
        "D03R": make_lite(D03R.build_dissolver(cake_template_r(names, D03R)),
                          0, every),
    }


def run_flowsheet(runtime: float = RUNTIME, points: int = REPORT_POINTS,
                  verbose: bool = True) -> SimpleNamespace:
    """Solve every unit's ConcurrentVessel in process order."""
    vessels = build_vessels()
    grid = np.linspace(0.0, runtime, points)
    units, walls, records = {}, {}, {}

    for unit, upstream, filter_module in seq.SEQUENCE:
        if upstream is not None:
            sink = vessels[unit]
            frac = sink.inlet_connections[0].stream.Phases[0].mass_frac
            separator = (filter_module.build_filter()
                         if filter_module is not None else None)
            plug_lite(sink, LiteLink(records[upstream], frac, separator))

        cv = ConcurrentVessel(
            {unit: vessels[unit]},
            integrator=AssimuloBackend(options=dict(SOLVER_OPTIONS)))
        start = clock.time()
        cv.solve_unit(time_grid=grid, verbose=False)
        walls[unit] = clock.time() - start
        units[unit] = cv
        records[unit] = LiteOutlet(vessels[unit])
        if verbose:
            via = (f" via {seq.FILTER_NAMES[filter_module]}"
                   if filter_module is not None else "")
            fed = f"fed by {upstream}{via}" if upstream else "fresh feeds only"
            print(f"  {unit:<6} {cv.solver_state_collection.dim:>5} states  "
                  f"{walls[unit]:>7.1f} s  ({fed})", flush=True)

    return SimpleNamespace(units=units, vessels=vessels, walls=walls,
                           records=records)


# ---------------------------------------------------------------- results
def entry(temp, liquid, solid):
    names = species_names()
    return base.stream(temp, liquid, {n: float(m) for n, m in zip(names, solid)
                                      if m > 1e-12})


def stream_table(run) -> dict:
    """Every stream at the final time, labelled as in Flowsheet.py."""
    names = species_names()
    out = {u: entry(*r.final()) for u, r in run.records.items()}

    def split(unit, filter_module):
        temp, liquid, solid = run.records[unit].final()
        cake_l, cake_s = cake_split(filter_module.build_filter(), liquid,
                                    solid)
        return (entry(temp, cake_l, cake_s),
                entry(temp, liquid - cake_l, solid - cake_s))

    cake_1, filtrate_1 = split("CR02H", F01H)
    wash_h_cake, wash_h_filtrate = split("D02H", F02H)
    cake_2, filtrate_2 = split("D01R", F01R)
    wash_r_cake, wash_r_filtrate = split("D02R", F02R)
    feed = base.fresh_feed
    return {
        "Feed A": feed(CR01H.make_feed(DB_PATH, CR01H.FEED_A, CR01H.FLOW_A,
                                       names, base.CR_SOLVENT)),
        "Feed C": feed(CR01H.make_feed(DB_PATH, CR01H.FEED_B, CR01H.FLOW_B,
                                       names, base.CR_SOLVENT)),
        "CR01H out": out["CR01H"],
        "A push": feed(CR01H.make_feed(DB_PATH, CR02H.FEED_A_PUSH,
                                       CR02H.FLOW_A_PUSH, names,
                                       base.CR_SOLVENT)),
        "CR02H out": out["CR02H"],
        "F01H cake": cake_1,
        "Filtrate 1": filtrate_1,
        "W02H wash H": feed(D02H.h_stream(names)),
        "W02H cake": wash_h_cake,
        "W02H filtrate": wash_h_filtrate,
        "Feed H": feed(D01H.h_stream(names)),
        "D01H out": out["D01H"],
        "CR02R makeup": feed(CR02R.makeup_stream(names)),
        "CR02R out": out["CR02R"],
        "Feed B": feed(D01R.antisolvent_stream(names)),
        "D01R out": out["D01R"],
        "F01R cake": cake_2,
        "Filtrate 2": filtrate_2,
        "W02R wash B": feed(D02R.b_stream(names)),
        "W02R cake": wash_r_cake,
        "W02R filtrate": wash_r_filtrate,
        "Feed L": feed(D03R.l_stream(names)),
        "D03R product": out["D03R"],
    }


def holdups(run) -> dict:
    """Each vessel's holdup at the final time [L], keyed by the stream-table
    row it is shown on (stream_volume.HOLDUP_ROWS)."""
    names = species_names()
    out = {}
    for unit, row in HOLDUP_ROWS.items():
        if unit not in run.vessels:
            continue
        r = run.vessels[unit].result
        out[row] = holdup_litres(float(np.ravel(r.vessel_vol)[-1]),
                                 float(np.ravel(r.outlet_vol_flow)[-1]),
                                 entry(*run.records[unit].final()), names)
    return out


def settling(record) -> float:
    """Largest relative change in a discharge over the last 10 % of the run."""
    series = np.hstack([record.liquid, record.solid])
    mark = int(0.9 * (record.time.size - 1))
    last, then = series[-1], series[mark]
    scale = 1e-3 * float(np.max(np.abs(last)))
    keep = np.maximum(np.abs(last), np.abs(then)) > scale
    return float(np.max(np.abs(last - then)[keep]
                        / np.maximum(np.abs(last), scale)[keep]))


def print_report(run, wall: float):
    table = stream_table(run)
    holdup = holdups(run)
    names = species_names()
    total = base.total
    dim = sum(cv.solver_state_collection.dim for cv in run.units.values())
    print(f"\nLite solve: {len(run.units)} ConcurrentVessels, one per unit, "
          f"{dim} states in all, t = {run.records['D03R'].time[-1] / 3600:.1f}"
          f" h, {wall / 60:.2f} min wall")

    print("\nStreams at the final time [g/s; L/s at the steady-state "
          "density]:")
    print(f"  {'stream':<14}{'T [K]':>8}{'total':>10}{'solids':>10}{'L/s':>11}{'holdup L':>10}  "
          "main components")
    for label, item in table.items():
        main = sorted(zip(item.liquid, names), reverse=True)[:4]
        text = ", ".join(f"{n} {m * 1e3:.4g}" for m, n in main if m > 1e-9)
        solid = ", ".join(f"{n} {m * 1e3:.4g}" for n, m in item.solids.items()
                          if m > 1e-9)
        print(f"  {label:<14}{item.temp:>8.2f}{total(item) * 1e3:>10.4f}"
              f"{sum(item.solids.values()) * 1e3:>10.4f}"
              f"{volume_text(label, item, names):>11}"
              f"{holdup_text(label, holdup):>10}  {text}"
              + (f" | solid {solid}" if solid else ""))

    print("\nMass closure [g/s], (in - out) at the final time:")
    for unit, (ins, outs) in base.UNIT_BALANCES.items():
        mass_in = sum(total(table[s]) for s in ins)
        mass_out = sum(total(table[s]) for s in outs)
        print(f"  {unit:<8}in {mass_in * 1e3:>9.4f}  out {mass_out * 1e3:>9.4f}"
              f"  gap {(mass_in - mass_out) * 1e3:>9.5f} "
              f"({(mass_in - mass_out) / mass_in:>7.2%})")
    plant_in = sum(total(table[s]) for s in base.PLANT_IN)
    plant_out = sum(total(table[s]) for s in base.PLANT_OUT)
    print(f"  {'Plant':<8}in {plant_in * 1e3:>9.4f}  out {plant_out * 1e3:>9.4f}"
          f"  gap {(plant_in - plant_out) * 1e3:>9.5f} "
          f"({(plant_in - plant_out) / plant_in:>7.2%})")

    print("\nS/S_sat at the solver's last evaluation (each unit's own law; "
          "S_sat = 0 shows as inf):")
    for unit, vessel in run.vessels.items():
        parts = []
        for law in vessel.lite_laws:
            ways = "/".join(w for w, on in (("cryst", law.grows),
                                            ("diss", law.dissolves)) if on)
            ratio = getattr(law, "last", (np.nan, np.nan))[0]
            parts.append(f"{law.species} {ratio:.4g} ({ways})")
        print(f"  {unit:<6} " + (", ".join(parts) if parts
                                 else "no transfer (solids pass through)"))

    print("\nChange over the last 10 % of the run (settled below ~1 %):")
    for unit, record in run.records.items():
        print(f"  {unit:<8}{settling(record):>9.2%}")


def save_streams(run, wall: float, out_dir: Path = RESULTS_DIR,
                 name: str = "flowsheet_lite_streams.json") -> Path:
    names = species_names()
    streams = {
        label: {"temp": float(item.temp),
                "liquid": {n: float(v) for n, v in zip(names, item.liquid)
                           if abs(float(v)) > 1e-12},
                "solid": {n: float(v) for n, v in item.solids.items()
                          if abs(float(v)) > 1e-12}}
        for label, item in stream_table(run).items()}
    for label, litres in holdups(run).items():
        streams[label]["holdup_L"] = float(litres)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    path.write_text(json.dumps(
        {"streams": streams, "wall_s": wall,
         "unit_walls_s": {u: float(w) for u, w in run.walls.items()}},
        indent=1))
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runtime", type=float, default=RUNTIME,
                        help=f"simulated time [s], default {RUNTIME:g}")
    parser.add_argument("--points", type=int, default=REPORT_POINTS,
                        help="saved time points")
    parser.add_argument("--law", choices=med.TRANSFER_LAWS,
                        default=med.TRANSFER_LAW,
                        help="DirectTransfer rate law "
                             "(med/Sequential/Flowsheet.TRANSFER_LAW)")
    args = parser.parse_args()
    med.TRANSFER_LAW = args.law
    if args.law != "exponential":
        RESULTS_DIR = HERE / f"results_{args.law}"
    print(f"DirectTransfer law: {med.TRANSFER_LAW}")

    print("Solving each unit's ConcurrentVessel in process order:")
    start = clock.time()
    solved = run_flowsheet(args.runtime, args.points)
    elapsed = clock.time() - start
    print_report(solved, elapsed)
    print(f"\nStreams saved to {save_streams(solved, elapsed, RESULTS_DIR)}")
