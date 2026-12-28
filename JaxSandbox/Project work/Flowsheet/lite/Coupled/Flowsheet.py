"""Lite flowsheet as ONE ConcurrentVessel: the eight lite vessels of
``lite/Sequential/Flowsheet.py`` coupled live and integrated together on one CVode.

``lite/Sequential/Flowsheet.py`` solves one ConcurrentVessel per unit, in process
order, each over the whole run, fed by an interpolated recording of the
upstream unit's finished outlet (``LiteOutlet``). Here the same vessels
(same mass-based solid, same two-way DirectTransfer, same filters and
settings) are members of one ConcurrentVessel and every link reads its
source's state at the point being evaluated:

- ``LiveOutlet`` is ``LiteOutlet`` read from the solver state instead of the
  saved results: each phase leaves at m_j * Q / V, with m_j the phase's
  ``mass_j``, Q the source's ``outlet_vol_flow`` and V its ``vessel_vol``;
- ``LiveLiteLink`` / ``LiveSolidShare`` are ``LiteLink`` / ``SolidShare`` on
  that live outlet (``follows_state``, so a traced right-hand side and the
  finite-difference Jacobian see the coupling), with the filters' cake split
  (``lite/Sequential/Flowsheet.cake_split``) unchanged.

The process has no recycle, so this solves the same equations as the
sequential model, but for one change to the transfer law (below) and the
recorded outlet's linear interpolation between saved points. The report
ends with that comparison, stream by stream, against ``../Sequential/results/`` (or
``../Sequential/results_<law>/``) when it exists.

The transfer law's kink at saturation is smoothed (``KINK_WIDTH``)
-------------------------------------------------------------------
``med/Sequential/Flowsheet.transfer_rate`` clips its driving force (1 - S/S_sat, or
1 - S_sat/S) at zero, so the rate's slope jumps at saturation. Several
states settle exactly there: D01H's F (dissolving, with solid to spare) and
CR02R's D, E and J (both ways). Coupled live, D01H's sub-tolerance wiggles
on its kink reach CR02R with the F it feeds and push D, E and J back and
forth across theirs, and CVode crawled: 25.6 h for the 16 h run (164 658
steps even with the positivity limiter off), against 1.08 min sequentially,
where CR02R reads D01H's outlet interpolated and never sees the wiggles.
Solving D01H + CR02R alone reproduced it (59 159 steps); dropping any one
of D01H's F law, CR02R's F law or CR02R's D/E/J laws removed it, and so did
any other grouping of the units, and a dense linear solver did not help.

Here the clip max(d, 0) is replaced by the smooth
w * ln(1 + exp(d / w)), w = ``KINK_WIDTH``, before the law's own clipping
to [0, 1]; both laws (``--law``) get it. It differs from max(d, 0) by at
most w ln 2 (at d = 0: 0.07 % of the full rate for w = 1e-3) and under
1e-9 once |d| > 20 w. With w = 1e-3 the 16 h run took 1.37 min (823 steps)
and every stream total stayed within 0.001 % of the sequential model's.
``--kink-width 0`` restores the hard clip. Importing this module installs
the smoothed law in ``med/Sequential/Flowsheet`` for the whole process.

Run from an activated environment::

    conda activate PharmaPy
    python Flowsheet.py                 # solve and save
    python Flowsheet.py --runtime 600   # a short wiring check

Results go to ``results/`` next to this file.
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

HERE = Path(__file__).resolve().parent          # Project work/Flowsheet/lite/Coupled
sys.path.insert(0, str(HERE.parents[1]))      # Project work/Flowsheet
from flowsheet_tiers import load  # noqa: E402
lite = load("lite", "Sequential")              # lite/Sequential/Flowsheet.py
med, seq = lite.med, lite.seq
from PharmaPy.ConcurrentVessel import ConcurrentVessel, StreamLink
from PharmaPy.DataClasses import PhaseRef, StateKey
from PharmaPy.IntegratorBackends import AssimuloBackend

RESULTS_DIR = HERE / "results"
SEQUENTIAL_DIR = HERE.parent / "Sequential"     # the sequential lite results

LIQUID_MASS = StateKey("mass_j", PhaseRef("liquid", 0))
SOLID_MASS = StateKey("mass_j", PhaseRef("solid", 0))
VOLUME = StateKey("vessel_vol", None)
OUTLET_FLOW = StateKey("outlet_vol_flow", None)
TEMP = StateKey("global_temp", None)

KINK_WIDTH = 1.0e-3  # width of the smoothed clip at saturation (docstring)


# ------------------------------------------------- smoothed transfer law
_hard_transfer_rate = med.transfer_rate


def smooth_ramp(driving, width):
    """A smooth max(driving, 0): width * ln(1 + exp(driving / width))."""
    if width <= 0:          # width is a constant, so this branch is static
        return driving
    # JAX sandbox: no float() - logaddexp takes the tracer straight.
    return width * np.logaddexp(0.0, driving / width)


def transfer_rate(mass, driving):
    """``med/Sequential/Flowsheet.transfer_rate`` with its kink at zero driving
    force smoothed over ``KINK_WIDTH`` (the law still clips to [0, 1])."""
    return _hard_transfer_rate(mass, smooth_ramp(driving, KINK_WIDTH))


# lite/Sequential/Flowsheet.two_way_rate looks this up on every call.
med.transfer_rate = transfer_rate


# ------------------------------------------------- live links
class LiveOutlet:
    """A lite vessel's outlet [kg/s] at the point it was last evaluated."""

    def __init__(self, vessel):
        self.vessel = vessel
        liquid = vessel.Phases.get_phase_from_ref(PhaseRef("liquid", 0))
        self.fixed_temp = float(liquid.temp)

    def at(self, time):
        vessel = self.vessel
        point = vessel._last_evaluation

        def value(key):
            return vessel._state_value_at(key, point)

        # JAX sandbox: maximum(), not max(float(...)) - this outlet depends
        # on the upstream vessel's state, so it has to be traced through.
        drain = (np.maximum(value(OUTLET_FLOW), 0.0)
                 / np.maximum(value(VOLUME), 1e-30))
        liquid = np.maximum(np.asarray(value(LIQUID_MASS), dtype=float), 0.0)
        solid = np.maximum(np.asarray(value(SOLID_MASS), dtype=float), 0.0)
        temp = value(TEMP)
        temp = self.fixed_temp if temp is None else np.as_float(temp)
        return temp, liquid * drain, solid * drain

    def __deepcopy__(self, memo):
        # Follow the vessel into a joint copy that already holds it (a
        # ConcurrentVessel replay, or the deep copy a trace makes); keep the
        # original when this outlet is copied on its own, which is what the
        # old behaviour did for every case. Without this, a traced copy read
        # the ORIGINAL vessel's last evaluation -- numbers from outside the
        # trace (see recycles._rebound).
        copied = LiveOutlet.__new__(LiveOutlet)
        memo[id(self)] = copied
        copied.vessel = memo.get(id(self.vessel), self.vessel)
        copied.fixed_temp = self.fixed_temp
        return copied


class LiveLiteLink(lite.LiteLink):
    """``LiteLink`` fed by the source vessel's live outlet."""

    follows_state = True

    def __init__(self, source, liquid_frac, separator=None):
        super().__init__(LiveOutlet(source), liquid_frac, separator)
        self.source = source

    def __deepcopy__(self, memo):
        # The results replay copies the members; keep the copy's source if it
        # was copied too, and never deep-copy the source vessel from here.
        copied = type(self).__new__(type(self))
        memo[id(self)] = copied
        for name, value in self.__dict__.items():
            if name == "source":
                copied.source = memo.get(id(value))
            elif name == "record":
                continue
            else:
                copied.__dict__[name] = copy.deepcopy(value, memo)
        copied.record = (LiveOutlet(copied.source)
                         if copied.source is not None else None)
        return copied


class LiveSolidShare(lite.SolidShare):
    follows_state = True


def plug_live(sink, link, index=0):
    stream = sink.inlet_connections[index].stream
    liquid, solid = stream.Phases
    liquid.DynamicInlet = link
    solid.DynamicInlet = LiveSolidShare(link)


# ------------------------------------------------- the flowsheet
def build_flowsheet() -> ConcurrentVessel:
    vessels = lite.build_vessels()
    # The lite inlet streams (liquid + mass-based solid), before add_link
    # swaps in a copy of the source's outlet.
    lite_inlets = {unit: copy.deepcopy(vessels[unit].inlet_connections[0]
                                       .stream)
                   for unit, upstream, _ in seq.SEQUENCE if upstream}

    cv = ConcurrentVessel(
        dict(vessels), integrator=AssimuloBackend(
            options=dict(lite.SOLVER_OPTIONS)))

    for unit, upstream, filter_module in seq.SEQUENCE:
        if upstream is None:
            continue
        name = (seq.FILTER_NAMES[filter_module] if filter_module is not None
                else f"{upstream}->{unit}")
        link = StreamLink(upstream, unit, inlet=0, name=name)
        cv.add_link(link)

        sink = cv.members[unit]
        connection = sink.make_stream_connection(lite_inlets[unit])
        connections = list(sink.inlet_connections)
        connections[0] = connection
        sink.inlet_connections = connections

        frac = connection.stream.Phases[0].mass_frac
        separator = (filter_module.build_filter()
                     if filter_module is not None else None)
        coupling = LiveLiteLink(cv.members[upstream], frac, separator)
        plug_live(sink, coupling)
        link.coupling = coupling

    return cv


def run_flowsheet(runtime: float = lite.RUNTIME,
                  points: int = lite.REPORT_POINTS) -> SimpleNamespace:
    cv = build_flowsheet()
    start = clock.time()
    cv.solve_unit(time_grid=np.linspace(0.0, runtime, points), verbose=False)
    wall = clock.time() - start
    vessels = dict(cv.members)
    return SimpleNamespace(
        cv=cv, units={"whole flowsheet": cv}, vessels=vessels,
        walls={"whole flowsheet": wall},
        records={unit: lite.LiteOutlet(v) for unit, v in vessels.items()})


# ------------------------------------------------- report
def print_report(run, wall: float):
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        lite.print_report(run, wall)
    lines = buffer.getvalue().splitlines()
    cv = run.cv
    t_end = run.records["D03R"].time[-1] / 3600
    header = (f"Lite solve: ONE ConcurrentVessel, {len(cv.members)} members, "
              f"{cv.solver_state_collection.dim} states, "
              f"{len(cv.links)} live links, t = {t_end:.1f} h, "
              f"{wall / 60:.2f} min wall")
    for i, line in enumerate(lines):
        if line.startswith("Lite solve:"):
            lines[i] = header
            break
    print("\n".join(lines))


def compare(run, reference_dir):
    """Stream totals against the sequential lite model's saved streams."""
    path = reference_dir / "flowsheet_lite_streams.json"
    if not path.exists():
        print(f"\nNo sequential results at {path} to compare with.")
        return
    saved = json.loads(path.read_text())
    reference = saved["streams"]
    table = lite.stream_table(run)
    names = lite.species_names()
    print(f"\nAgainst the sequential lite model ({path.parent.name}/, "
          f"{saved['wall_s'] / 60:.2f} min wall) [g/s]:")
    print(f"  {'stream':<14}{'sequential':>12}{'concurrent':>12}"
          f"{'rel diff':>10}{'max species diff':>18}")
    worst = 0.0
    for label, item in table.items():
        ref = reference.get(label)
        if ref is None:
            continue
        ref_l = np.array([ref["liquid"].get(n, 0.0) for n in names])
        ref_s = np.array([ref["solid"].get(n, 0.0) for n in names])
        new_l = np.asarray(item.liquid, dtype=float)
        new_s = np.array([item.solids.get(n, 0.0) for n in names])
        ref_tot = float(ref_l.sum() + ref_s.sum())
        new_tot = float(new_l.sum() + new_s.sum())
        rel = (new_tot - ref_tot) / ref_tot if ref_tot > 0 else 0.0
        species = np.abs(np.hstack([new_l - ref_l, new_s - ref_s]))
        worst = max(worst, abs(rel))
        print(f"  {label:<14}{ref_tot * 1e3:>12.5f}{new_tot * 1e3:>12.5f}"
              f"{rel:>10.3%}{species.max() * 1e3:>18.3e}")
    print(f"  largest relative difference in a stream total: {worst:.3%}")


def save_streams(run, wall: float):
    return lite.save_streams(run, wall, RESULTS_DIR,
                             "flowsheet_lite_concurrent_streams.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runtime", type=float, default=lite.RUNTIME,
                        help=f"simulated time [s], default {lite.RUNTIME:g}")
    parser.add_argument("--points", type=int, default=lite.REPORT_POINTS,
                        help="saved time points")
    parser.add_argument("--law", choices=med.TRANSFER_LAWS,
                        default=med.TRANSFER_LAW,
                        help="DirectTransfer rate law "
                             "(med/Sequential/Flowsheet.TRANSFER_LAW)")
    parser.add_argument("--kink-width", type=float, default=KINK_WIDTH,
                        help="smoothing of the transfer law at saturation, "
                             f"default {KINK_WIDTH:g}; 0 = hard clip")
    args = parser.parse_args()
    med.TRANSFER_LAW = args.law
    KINK_WIDTH = args.kink_width
    reference = SEQUENTIAL_DIR / "results"
    if args.law != "exponential":
        RESULTS_DIR = HERE / f"results_{args.law}"
        reference = SEQUENTIAL_DIR / f"results_{args.law}"
    print(f"DirectTransfer law: {med.TRANSFER_LAW}, kink smoothed over "
          f"{KINK_WIDTH:g}" if KINK_WIDTH > 0 else
          f"DirectTransfer law: {med.TRANSFER_LAW}, hard clip")
    print("Solving the whole lite flowsheet as one ConcurrentVessel:")

    start = clock.time()
    solved = run_flowsheet(args.runtime, args.points)
    elapsed = clock.time() - start
    print_report(solved, elapsed)
    if args.runtime == lite.RUNTIME:
        compare(solved, reference)
    print(f"\nStreams saved to {save_streams(solved, elapsed)}")
