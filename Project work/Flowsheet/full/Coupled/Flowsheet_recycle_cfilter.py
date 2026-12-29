"""ARCHIVED: Flowsheet_recycle.py as it stood at 33536ea, with ContinuousFilter.

Frozen on purpose. The filters here are the zero-state steady-state
splits of ``CustomUnitOps/continuous_filter.py``, sitting inside the
links rather than as members: F01H and F02H either side of D02H on the
H side, F01R and F02R either side of D02R on the R side. The wash is a
reslurry in a vessel.

The NutscheFilter work replaces all of that -- one chamber per side
that filters, washes and deliquors in place -- so this file is the
reference the new wiring is checked against, and the thing to fall
back to. Do not develop it. Run it the same way as the original:

    python Flowsheet_cfilter.py

Full flowsheet, one ConcurrentVessel, with the recycle streams.

``full/Coupled/Flowsheet.py`` (population balances, CVode) plus the
recycles of ``Flowsheet/recycles.py``:

- Filtrate 1 -> CR01H, whole and unaltered (its fines counted as F),
  through the Feed A inlet with the fresh "Feed A makeup", which buys only
  the A and B the recycle does not bring. A ConcurrentVessel tear (CR01H
  is evaluated before CR02H), iterated inside each right-hand side. The
  report flags anything the loop builds up.
- W02H / W02R filtrates: each split into "<block> filtrate A+B" and
  "<block> filtrate H+rest"; W02H's H+rest and W02R's A+B go back to their
  own wash inlet, the fresh wash buying only the H / B they lack
  (``recycles.WASH_RECYCLE``); the other part leaves.
- Filtrate 2: TODO, not recycled yet.

``Flowsheet_recycle_dae.py`` is the same on ``Flowsheet_dae.py`` (IDA).

Run from an activated environment::

    conda activate PharmaPy
    python Flowsheet_recycle.py --no-show
    python Flowsheet_recycle.py --runtime 600 --no-show   # a short check
    python Flowsheet_recycle.py --recycle-fraction 0      # recycle wired but
                                                          # empty: must match
                                                          # Flowsheet.py

Results go to ``results_recycle/`` (``results_recycle_dae/`` on IDA).
"""

from __future__ import annotations

import argparse
import json
import sys
import time as clock
from pathlib import Path

from PharmaPy import xp as np  # numpy outside a trace

HERE = Path(__file__).resolve().parent          # Project work/Flowsheet/full/Coupled
sys.path.insert(0, str(HERE.parents[1]))      # Project work/Flowsheet
from flowsheet_tiers import load  # noqa: E402
import recycles  # noqa: E402


def cr02h_filtrate(base, cr02h):
    """Filtrate 1 live: CR02H's outlet less the F01H cake [kg/s], its fines
    counted with their species (F)."""
    shape = base.SlurryShape(cr02h)
    separator = base.F01H.build_filter()
    names = list(base.species_names())
    fines_j = [names.index(s) for s in base.UNIT_CRYSTALS["CR02H"]]

    def filtrate():
        temp, conc, liquid_flow, crystals = base.live_outlet(cr02h, shape)
        held_flow, cake = base.split_cake(separator, shape, conc, liquid_flow,
                                          crystals)
        mass_j = np.array(shape.liquid_mass_j(liquid_flow - held_flow, conc),
                          dtype=float)
        fines = shape.crystal_mass([n - c for n, c in zip(crystals, cake)])
        for j, m in zip(fines_j, fines):
            mass_j[j] += max(float(m), 0.0)
        return temp, mass_j

    return filtrate


def washer_filtrate(base, cv):
    """filtrate_of(vessel) for recycles.attach_wash_recycles: D02H / D02R's
    outlet less its F02H / F02R cake, as (temp, liquid, fines) [kg/s]."""
    filters = {"D02H": base.F02H, "D02R": base.F02R}
    names = list(base.species_names())

    def filtrate_of(vessel_name):
        vessel = cv.members[vessel_name]
        shape = base.SlurryShape(vessel)
        separator = filters[vessel_name].build_filter()
        fines_j = [names.index(s) for s in base.UNIT_CRYSTALS[vessel_name]]

        def filtrate():
            temp, conc, liquid_flow, crystals = base.live_outlet(vessel, shape)
            held_flow, cake = base.split_cake(separator, shape, conc,
                                              liquid_flow, crystals)
            liquid = np.array(shape.liquid_mass_j(liquid_flow - held_flow,
                                                  conc), dtype=float)
            fines = np.zeros(len(names))
            for j, m in zip(fines_j, shape.crystal_mass(
                    [n - c for n, c in zip(crystals, cake)])):
                fines[j] += max(float(m), 0.0)
            return temp, liquid, fines

        return filtrate

    return filtrate_of


def build_flowsheet(base, tear_mode="iterate"):
    cv = base.build_flowsheet()
    recycles.attach_feed_recycle(cv, "CR02H", "CR01H", 0,
                                 cr02h_filtrate(base, cv.members["CR02H"]))
    recycles.attach_wash_recycles(cv, washer_filtrate(base, cv),
                                  list(base.species_names()))
    cv.tear_mode = cv.active_tear_mode = tear_mode
    return cv


def print_report(base, cv, wall, dae):
    names = list(base.species_names())
    stats = cv.tear_statistics
    print(f"\nConcurrent solve on {'IDA' if dae else 'CVode'}: "
          f"{cv.solver_state_collection.dim} states, "
          f"{len(cv.result.time)} saved points, t = "
          f"{cv.result.time[-1] / 3600:.1f} h, {wall / 60:.1f} min wall, "
          f"linear solver {cv.integrator.linear_solver}, tears "
          f"{len(cv.tears)} ({cv.active_tear_mode}; {stats['evaluations']} "
          f"iterated, at most {stats['max_sweeps']} sweeps)")
    plain = base.stream_table(cv)
    table = recycles.recycle_table(plain, names, base.stream,
                                   plain["Feed A"].temp)
    holdup = base.holdups(cv)
    recycles.print_recycle_report(table, names, plain, holdup)

    coupling = recycles.feed_coupling(cv)
    served = coupling.evaluate_inputs(cv.result.time[-1])
    print(f"\nCR01H mixed feed (makeup + recycle) at the end: "
          f"{served['mass_flow'] * 1e3:.4f} g/s at {served['temp']:.2f} K "
          f"(Feed A alone: {plain['Feed A'].temp:.2f} K)")
    print(f"F01H link vs ContinuousFilter: {base.check_filter(cv):.2e} "
          "relative")
    print("\nChange over the last 10 % of the run (settled below ~1 %):")
    settling = {name: base.settling(vessel, base.UNIT_CRYSTALS[name])
                for name, vessel in cv.members.items()}
    for name, value in settling.items():
        print(f"  {name:<8}{value:>9.2%}")
    reference = recycles.load_reference(
        HERE / "results" / "flowsheet_map_cache.json", names, base.stream)
    reference["Feed A"] = plain["Feed A"]
    recycles.print_buildup(recycles.buildup_warnings(
        table, names, reference, settling))
    split = recycles.split_summary(coupling.share_log)
    recycles.print_split(split)
    return table, coupling, split, holdup


def save_streams(table, names, wall, out_dir, split=None, holdup=None):
    streams = {
        label: {"temp": float(item.temp),
                "liquid": {n: float(v) for n, v in zip(names, item.liquid)
                           if abs(float(v)) > 1e-12},
                "solid": {n: float(v) for n, v in item.solids.items()
                          if abs(float(v)) > 1e-12}}
        for label, item in table.items()}
    for label, litres in (holdup or {}).items():
        if label in streams:
            streams[label]["holdup_L"] = float(litres)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "flowsheet_streams.json"
    path.write_text(json.dumps({"streams": streams, "wall_s": wall,
                                "filtrate_1_split": split}, indent=1))
    return path


def main(dae=False):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument("--runtime", type=float, default=None)
    parser.add_argument("--points", type=int, default=None)
    parser.add_argument("--recycle-fraction", type=float,
                        default=recycles.RECYCLE_FRACTION,
                        help="0 keeps the tear but recycles nothing (a check)")
    parser.add_argument("--tear", choices=("iterate", "algebraic"),
                        default="iterate",
                        help="how the CR01H recycle is closed (algebraic "
                             "needs IDA)")
    args = parser.parse_args()
    import matplotlib
    if args.no_show:
        matplotlib.use("Agg")
    recycles.RECYCLE_FRACTION = args.recycle_fraction
    if args.tear == "algebraic" and not dae:
        parser.error("--tear algebraic needs Flowsheet_recycle_dae.py")

    # the ARCHIVED base, so this pair stays self-consistent whatever
    # happens to the live Flowsheet.py
    base = load("full", "Coupled",
                "Flowsheet_dae" if dae else "Flowsheet_cfilter")
    runtime = args.runtime if args.runtime is not None else base.RUNTIME
    points = args.points if args.points is not None else base.REPORT_POINTS
    suffix = "_dae" if dae else ""
    if args.tear == "algebraic":
        suffix += "_alg"
    if recycles.RECYCLE_FRACTION != 1.0:
        suffix += f"_fraction{recycles.RECYCLE_FRACTION:g}"
    out_dir = HERE / f"results_recycle{suffix}"
    print(f"full/Coupled recycle flowsheet ({'IDA' if dae else 'CVode'}), "
          f"tear {args.tear}, recycle fraction {recycles.RECYCLE_FRACTION:g}")

    start = clock.time()
    cv = build_flowsheet(base, args.tear)
    cv.solve_unit(time_grid=np.linspace(0.0, runtime, points), verbose=False)
    wall = clock.time() - start
    table, coupling, split, holdup = print_report(base, cv, wall, dae)
    path = save_streams(table, list(base.species_names()), wall, out_dir,
                        split, holdup)
    print(f"\nStreams saved to {path}")
    recycles.plot_split(coupling.share_log, out_dir / "filtrate1_split.png")
    base.save_figures(cv, out_dir)
    print(f"Figures saved to {out_dir}")
    if dae:
        print(f"IDA residuals rejected and retried: "
              f"{type(cv.integrator).rejected}")
    return cv


if __name__ == "__main__":
    main()
