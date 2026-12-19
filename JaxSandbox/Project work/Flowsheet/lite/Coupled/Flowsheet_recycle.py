"""Lite flowsheet, one ConcurrentVessel, with the recycle streams.

``lite/Coupled/Flowsheet.py`` (the eight lite vessels coupled live, CVode)
plus the recycles of ``Flowsheet/recycles.py``:

- Filtrate 1 -> CR01H, whole and unaltered (its fines counted as F),
  through the Feed A inlet with the fresh "Feed A makeup", which buys only
  the A and B the recycle does not bring; the report flags anything the
  loop builds up. A ConcurrentVessel tear (CR01H is evaluated before CR02H), iterated
  inside each right-hand side here and carried as algebraic states by IDA
  in ``Flowsheet_recycle_dae.py``.
- W02H / W02R filtrates: each split into "<block> filtrate A+B" and
  "<block> filtrate H+rest"; W02H's H+rest and W02R's A+B go back to their
  own wash inlet, the fresh wash buying only the H / B they lack
  (``recycles.WASH_RECYCLE``); the other part leaves.
- Filtrate 2: TODO, not recycled yet.

Run from an activated environment::

    conda activate PharmaPy
    python Flowsheet_recycle.py                  # solve and save
    python Flowsheet_recycle.py --runtime 600    # a short check
    python Flowsheet_recycle.py --no-recycle     # must reproduce Flowsheet.py

Results go to ``results_recycle/`` next to this file (``results_recycle_dae/``
for the IDA version, ``results_norecycle*/`` with ``--no-recycle``).
"""

from __future__ import annotations

import argparse
import json
import sys
import time as clock
from pathlib import Path
from types import SimpleNamespace

from PharmaPy import xp as np  # JAX sandbox: numpy outside a trace

HERE = Path(__file__).resolve().parent          # Project work/Flowsheet/lite/Coupled
sys.path.insert(0, str(HERE.parents[1]))      # Project work/Flowsheet
from flowsheet_tiers import load  # noqa: E402
import recycles  # noqa: E402

lc = load("lite", "Coupled")                     # lite/Coupled/Flowsheet.py
lite = lc.lite                                   # lite/Sequential/Flowsheet.py
med = lc.med


def cr02h_filtrate(cr02h):
    """Filtrate 1 live: CR02H's outlet less the F01H cake, its fines
    counted with their species."""
    outlet = lc.LiveOutlet(cr02h)
    separator = lite.F01H.build_filter()

    def filtrate():
        temp, liquid, solid = outlet.at(0.0)
        cake_liquid, cake_solid = lite.cake_split(separator, liquid, solid)
        return temp, (liquid - cake_liquid) + (solid - cake_solid)

    return filtrate


def washer_filtrate(cv):
    """filtrate_of(vessel) for recycles.attach_wash_recycles: D02H / D02R's
    outlet less its F02H / F02R cake, as (temp, liquid, fines) [kg/s]."""
    filters = {"D02H": lite.F02H, "D02R": lite.F02R}

    def filtrate_of(vessel):
        outlet = lc.LiveOutlet(cv.members[vessel])
        separator = filters[vessel].build_filter()

        def filtrate():
            temp, liquid, solid = outlet.at(0.0)
            cake_liquid, cake_solid = lite.cake_split(separator, liquid, solid)
            return temp, liquid - cake_liquid, solid - cake_solid

        return filtrate

    return filtrate_of


def ida_backend():
    """IDA (Flowsheet_dae.DAEBackend), dense: the algebraic recycle tear."""
    dae = load("full", "Coupled", "Flowsheet_dae")
    dae.LINEAR_SOLVER = "dense"
    return dae.DAEBackend(options=dict(dae.SOLVER_OPTIONS))


JULIA = None  # None: IDA; else a DiffeqpyBackend algorithm key ("rodas5p",
              # "fbdf"): the same DAE on DifferentialEquations.jl


def julia_backend(algorithm):
    """DifferentialEquations.jl through diffeqpy, as a mass-matrix DAE (the
    algebraic tear rows get a zero diagonal), same tolerances as IDA."""
    from PharmaPy.IntegratorBackends import DiffeqpyBackend
    dae = load("full", "Coupled", "Flowsheet_dae")
    return DiffeqpyBackend(options=dict(dae.SOLVER_OPTIONS),
                           algorithm=algorithm)


def build_flowsheet(recycle=True, dae=False):
    cv = lc.build_flowsheet()
    if dae:
        cv.integrator = julia_backend(JULIA) if JULIA else ida_backend()
    if recycle:
        recycles.attach_feed_recycle(cv, "CR02H", "CR01H", 0,
                                     cr02h_filtrate(cv.members["CR02H"]))
        recycles.attach_wash_recycles(cv, washer_filtrate(cv),
                                      list(lite.species_names()))
        if dae:
            cv.tear_mode = cv.active_tear_mode = "algebraic"
    return cv


def run_flowsheet(runtime, points, recycle=True, dae=False):
    cv = build_flowsheet(recycle, dae)
    start = clock.time()
    cv.solve_unit(time_grid=np.linspace(0.0, runtime, points), verbose=False)
    wall = clock.time() - start
    vessels = dict(cv.members)
    return SimpleNamespace(
        cv=cv, units={"whole flowsheet": cv}, vessels=vessels,
        walls={"whole flowsheet": wall},
        records={unit: lite.LiteOutlet(v) for unit, v in vessels.items()})


def recycle_table(run):
    """The final-time stream table with the recycle streams."""
    names = list(lite.species_names())
    table = lite.stream_table(run)
    return (recycles.recycle_table(table, names, lite.med.base.stream,
                                   table["Feed A"].temp), table)


def print_report(run, wall, recycle, dae):
    names = list(lite.species_names())
    cv = run.cv
    stats = cv.tear_statistics
    t_end = run.records["D03R"].time[-1] / 3600
    solver = (f"Julia {JULIA}" if JULIA else "IDA") if dae else "CVode"
    print(f"\nLite solve: ONE ConcurrentVessel on {solver}, "
          f"{cv.solver_state_collection.dim} states, {len(cv.links)} links, "
          f"tears {len(cv.tears)} ({cv.active_tear_mode}; "
          f"{stats['evaluations']} iterated), t = {t_end:.1f} h, "
          f"{wall / 60:.2f} min wall, linear solver "
          f"{cv.integrator.linear_solver}")
    if not recycle:
        lc.print_report(run, wall)
        return
    table, plain = recycle_table(run)
    recycles.print_recycle_report(table, names, plain, lite.holdups(run))
    coupling = recycles.feed_coupling(cv)
    served = coupling.evaluate_inputs(run.records["CR01H"].time[-1])
    print(f"\nCR01H mixed feed (makeup + recycle) at the end: "
          f"{served['mass_flow'] * 1e3:.4f} g/s at {served['temp']:.2f} K "
          f"(Feed A alone: {plain['Feed A'].temp:.2f} K)")
    print("\nChange over the last 10 % of the run (settled below ~1 %):")
    settling = {unit: lite.settling(record)
                for unit, record in run.records.items()}
    for unit, value in settling.items():
        print(f"  {unit:<8}{value:>9.2%}")
    reference = recycles.load_reference(
        lc.RESULTS_DIR / "flowsheet_lite_concurrent_streams.json", names,
        lite.med.base.stream)
    reference["Feed A"] = plain["Feed A"]
    recycles.print_buildup(recycles.buildup_warnings(
        table, names, reference, settling))
    recycles.print_split(recycles.split_summary(coupling.share_log))
    return coupling


def compare_streams(table, reference_path, labels=None):
    """Final-time stream totals against a saved streams JSON."""
    if not reference_path.exists():
        print(f"\nNo reference at {reference_path}")
        return None
    reference = json.loads(reference_path.read_text())["streams"]
    names = list(lite.species_names())
    worst = 0.0
    print(f"\nAgainst {reference_path.parent.name}/{reference_path.name} "
          "[g/s]:")
    for label, item in table.items():
        if labels is not None and label not in labels:
            continue
        ref = reference.get(label)
        if ref is None:
            continue
        ref_tot = sum(ref["liquid"].values()) + sum(ref["solid"].values())
        new_tot = recycles.total(item)
        rel = (new_tot - ref_tot) / ref_tot if ref_tot > 0 else 0.0
        worst = max(worst, abs(rel))
        print(f"  {label:<22}{ref_tot * 1e3:>12.5f}{new_tot * 1e3:>12.5f}"
              f"{rel:>10.3%}")
    print(f"  largest relative difference: {worst:.4%}")
    return worst


def save_streams(table, wall, out_dir, name, split=None, holdup=None):
    names = list(lite.species_names())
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
    path = out_dir / name
    path.write_text(json.dumps({"streams": streams, "wall_s": wall,
                                "filtrate_1_split": split}, indent=1))
    return path


def main(dae=False):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runtime", type=float, default=lite.RUNTIME)
    parser.add_argument("--points", type=int, default=lite.REPORT_POINTS)
    parser.add_argument("--no-recycle", action="store_true",
                        help="no recycle at all: must match Flowsheet.py")
    parser.add_argument("--recycle-fraction", type=float,
                        default=recycles.RECYCLE_FRACTION,
                        help="share of Filtrate 1 recycled; 0 "
                             "keeps the tear but recycles nothing (a check)")
    if dae:
        parser.add_argument("--julia", choices=["rodas5p", "fbdf"],
                            help="solve the DAE on DifferentialEquations.jl "
                                 "(diffeqpy) instead of IDA")
    args = parser.parse_args()
    global JULIA
    JULIA = getattr(args, "julia", None)
    recycles.RECYCLE_FRACTION = args.recycle_fraction
    recycle = not args.no_recycle
    suffix = ("_dae" if dae else "") + (f"_julia_{JULIA}" if JULIA else "")
    out_dir = HERE / (f"results_norecycle{suffix}" if not recycle
                      else f"results_recycle{suffix}"
                      if recycles.RECYCLE_FRACTION == 1.0
                      else f"results_recycle{suffix}_fraction"
                           f"{recycles.RECYCLE_FRACTION:g}")
    print(f"lite/Coupled recycle flowsheet "
          f"({(f'Julia {JULIA}' if JULIA else 'IDA') if dae else 'CVode'}), "
          f"recycles {'on' if recycle else 'OFF'}, "
          f"kink width {lc.KINK_WIDTH:g}")

    start = clock.time()
    run = run_flowsheet(args.runtime, args.points, recycle, dae)
    wall = clock.time() - start
    coupling = print_report(run, wall, recycle, dae)

    if recycle:
        table, _ = recycle_table(run)
        if recycles.RECYCLE_FRACTION == 0.0 and args.runtime == lite.RUNTIME:
            compare_streams(table, lc.RESULTS_DIR
                            / "flowsheet_lite_concurrent_streams.json")
    else:
        table = lite.stream_table(run)
        if args.runtime == lite.RUNTIME:
            compare_streams(table, lc.RESULTS_DIR
                            / "flowsheet_lite_concurrent_streams.json")
    split = (recycles.split_summary(coupling.share_log) if recycle
             else None)
    path = save_streams(table, wall, out_dir, "flowsheet_streams.json",
                        split, lite.holdups(run))
    print(f"\nStreams saved to {path}")
    if recycle:
        recycles.plot_split(coupling.share_log,
                            out_dir / "filtrate1_split.png")
    if dae and JULIA:
        print(f"Julia solver statistics: {run.cv.integrator.statistics}")
    elif dae:
        print(f"IDA residuals rejected and retried: "
              f"{type(run.cv.integrator).rejected}")
    return run


if __name__ == "__main__":
    main()
