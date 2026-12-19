"""Filtrate conductivity of the washes: endpoint and steady state.

Phases A-C of the conductivity plan (CONTROL.md, "Wash conductivity"):
the conductivity soft sensor (``CustomUnitOps/conductivity.py``) applied to

- the carousel washes, W01H (H wash) and W01R (B wash), as the unit
  scripts build them (``CarouselFilter_Refactored``), and
- the reslurry washes in the flowsheet: D02H (W02H) and D02R (W02R), whose
  tank liquid is what F02H / F02R filter off.

For each carousel: every station's filtrate conductivity over the run, the
receivers and a lagged probe on each, the wash endpoint inside each cycle
(``--approach-tol`` or ``--kappa-spec``), the cycle at which the carousel
reaches periodic steady state, and each discharged cake's water (B) and
impurity per kg of dry solids. For each reslurry tank: conductivity over
time and its settling time.

**Every conductivity parameter is a placeholder** (which species are
ionic, too), so the numbers show the method and the shapes, not plant
values; the report lists the parameters and the calibration still needed.

Run it with::

    python wash_conductivity.py --no-show
    python wash_conductivity.py --units W01H --kappa-spec 0.05

Figures and ``conductivity_summary.csv`` go to ``results/`` next to this
file.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time as timer
import warnings
from pathlib import Path

from PharmaPy import xp as np  # JAX sandbox: numpy outside a trace

HERE = Path(__file__).resolve().parent          # Project work/Conductivity
PROJECT = HERE.parent
RESULTS_DIR = HERE / "results"
for sub in ("CarouselSizing", "W01H", "W01R", "D02H", "D02R"):
    sys.path.insert(0, str(PROJECT / sub))

import carousel_train as ct  # noqa: E402  (puts CustomUnitOps on the path)
import conductivity as cd  # noqa: E402
import wash_monitor as wm  # noqa: E402

CAROUSELS = ("W01H", "W01R")
TANKS = {"D02H": "H", "D02R": "B"}       # reslurry tank -> its wash solvent
UNITS = CAROUSELS + tuple(TANKS)

EXTRA_CYCLES = 8              # cycles past the first discharge
POINTS_PER_CYCLE = 150
APPROACH_TOL = 0.01           # endpoint: 1 % of the way left to the floor
PROBE_TAU = 10.0              # s

# Categorical slots in fixed order (dataviz reference palette, light).
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17",
          "#6a4ce2", "#ec4647")
TEXT_PRIMARY = "#0b0b0b"
TEXT_MUTED = "#52514e"
GRID_COLOR = "#e5e4e0"


# ---------------------------------------------------------------- runs
def run_carousel(name, extra_cycles, points_per_cycle):
    module = __import__(name)
    carousel = module.build()
    t0 = timer.time()
    ct.run_to_steady_state(carousel, extra_cycles=extra_cycles,
                           points_per_cycle=points_per_cycle)
    return module, carousel, timer.time() - t0


def run_tank(name):
    module = __import__(name)
    t0 = timer.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, _, tank = module.run_unit()
    return module, tank, timer.time() - t0


def wash_stations(carousel):
    return [s.name for s in carousel.stations if s.wash]


# ---------------------------------------------------------------- analysis
def analyse_carousel(name, args, model):
    module, carousel, wall = run_carousel(name, args.extra_cycles,
                                          args.points_per_cycle)
    traces = wm.carousel_traces(carousel, model, probe_tau=args.probe_tau)
    washes = wash_stations(carousel)
    last_wash = washes[-1]
    endpoints = {w: wm.wash_endpoints(traces, w, module.WASH_SOLVENT,
                                      kappa_spec=args.kappa_spec,
                                      approach_tol=args.approach_tol)
                 for w in washes}
    ss_cycle, series = wm.periodic_steady_state(traces, last_wash)
    cakes = wm.cake_by_cycle(carousel, module.IMPURITIES)
    return dict(name=name, module=module, carousel=carousel, wall=wall,
                traces=traces, washes=washes, last_wash=last_wash,
                endpoints=endpoints, ss_cycle=ss_cycle, series=series,
                cakes=cakes, floor=model.pure(module.WASH_SOLVENT))


def analyse_tank(name, args, model):
    module, tank, wall = run_tank(name)
    traces = wm.tank_traces(tank, model, probe_tau=args.probe_tau)
    settle = wm.tank_steady_state(traces)
    return dict(name=name, module=module, tank=tank, wall=wall,
                traces=traces, settle=settle,
                floor=model.pure(TANKS[name]),
                tau=module.residence_time(module.design_cake()[0]))


# ---------------------------------------------------------------- report
def fmt(k):
    """kappa [S/m] as mS/cm, the unit a transmitter shows."""
    return "nan" if k is None or np.isnan(k) else f"{k * 10:.4g} mS/cm"


def print_model(model):
    print("\nConductivity model (CustomUnitOps/conductivity.py)")
    print(f"  ionic species: {', '.join(model.ions)}; water = "
          f"{model.water}; peak free-ion concentration "
          f"{model.peak_concentration():.2f} mol/L")
    for row in model.parameter_rows():
        print(f"    {row[0]:<2} {row[1]:<11} {row[2]:<9.4g} {row[3]:<12} "
              f"{row[4]}")
    if not model.calibrated:
        e = cd.CALIBRATION_EXPERIMENT
        print(f"  ALL PARAMETERS ASSUMED. Needed: {e[0]} {e[1]}: {e[2]}")


def print_carousel(a):
    tr, c, m = a["traces"], a["carousel"], a["module"]
    print(f"\n{a['name']} - carousel, {c.num_stations} stations "
          f"({', '.join(c.station_names)}), T = {c.cycle_time:.0f} s, "
          f"wash {m.WASH_FLOW * 1e3:.3g} g/s {m.WASH_SOLVENT}  "
          f"[{a['wall']:.0f} s]")
    print(f"  pure {m.WASH_SOLVENT} floor {fmt(a['floor'])}")
    for r, y in tr.receivers.items():
        n = len(a["series"][f"{r} mean"])
        last = a["series"][f"{r} mean"][n - 1]
        flag = "  ABOVE THE PEAK: kappa ambiguous" if tr.ambiguous[r] else ""
        print(f"  {r:<14} last-cycle mean {fmt(last)}{flag}")
    crit = (f"kappa <= {fmt(a_spec)}" if (a_spec := ARGS.kappa_spec)
            is not None else f"{ARGS.approach_tol:.0%} left to the floor")
    for w, eps in a["endpoints"].items():
        if not eps:
            continue
        e = eps[-1]
        when = (f"{e.t_endpoint:.0f} s into the {c.cycle_time:.0f} s stage, "
                f"{e.surplus_fraction:.0%} of its wash after the endpoint"
                if e.t_endpoint is not None else "NOT reached in the stage")
        print(f"  {w} endpoint ({crit}): {fmt(e.kappa_start)} -> "
              f"{fmt(e.kappa_end)}; {when}")
    ss = a["ss_cycle"]
    print("  periodic steady state: "
          + (f"from cycle {ss} ({ss * c.cycle_time / 60:.0f} min)"
             if ss is not None else "NOT reached; run more cycles"))
    if a["cakes"]:
        k = a["cakes"][-1]
        print(f"  last cake: water (B) {k.water_per_solid:.4g} kg/kg dry, "
              f"{'+'.join(m.IMPURITIES)} {k.impurity_per_solid:.3g} kg/kg "
              f"dry, LOD {k.lod:.3f}")


def print_tank(a):
    s, tr = a["settle"], a["traces"]
    print(f"\n{a['name']} - reslurry wash tank (wash {TANKS[a['name']]}), "
          f"residence time {a['tau']:.0f} s  [{a['wall']:.0f} s]")
    print(f"  kappa {fmt(s.initial)} -> {fmt(s.final)} (pure "
          f"{TANKS[a['name']]} floor {fmt(a['floor'])})"
          + ("  ABOVE THE PEAK: kappa ambiguous" if tr.ambiguous else ""))
    print("  within 2 % of final from "
          + (f"{s.t_settle:.0f} s ({s.t_settle / a['tau']:.1f} residence "
             "times)" if s.t_settle is not None else "never")
          + f"; run settled: {'yes' if s.settled else 'NO'} (last 10 % "
          f"moved {fmt(s.tail_move)})")


def summary_rows(results):
    rows = []
    for a in results:
        if "carousel" in a:
            e = a["endpoints"][a["last_wash"]]
            e = e[-1] if e else None
            k = a["cakes"][-1] if a["cakes"] else None
            rows.append({
                "unit": a["name"], "type": "carousel",
                "wash_station": a["last_wash"],
                "kappa_wash_start_S_per_m": e.kappa_start if e else "",
                "kappa_wash_end_S_per_m": e.kappa_end if e else "",
                "endpoint_s": (e.t_endpoint if e and e.t_endpoint
                               is not None else ""),
                "surplus_wash_fraction": e.surplus_fraction if e else "",
                "steady_cycle": a["ss_cycle"] if a["ss_cycle"]
                is not None else "",
                "steady_time_s": (a["ss_cycle"] * a["carousel"].cycle_time
                                  if a["ss_cycle"] is not None else ""),
                "cake_water_kg_per_kg": k.water_per_solid if k else "",
                "cake_impurity_kg_per_kg": k.impurity_per_solid if k else "",
                "cake_lod": k.lod if k else "",
                "kappa_final_S_per_m": "", "settle_s": ""})
        else:
            s = a["settle"]
            rows.append({
                "unit": a["name"], "type": "reslurry tank",
                "wash_station": "", "kappa_wash_start_S_per_m": "",
                "kappa_wash_end_S_per_m": "", "endpoint_s": "",
                "surplus_wash_fraction": "", "steady_cycle": "",
                "steady_time_s": "", "cake_water_kg_per_kg": "",
                "cake_impurity_kg_per_kg": "", "cake_lod": "",
                "kappa_final_S_per_m": s.final,
                "settle_s": s.t_settle if s.t_settle is not None else ""})
    return rows


# ---------------------------------------------------------------- figures
def _style(ax, title, xlabel, ylabel, log=False):
    ax.set_title(title, color=TEXT_PRIMARY, fontsize=10, loc="left")
    ax.set_xlabel(xlabel, color=TEXT_MUTED)
    ax.set_ylabel(ylabel, color=TEXT_MUTED)
    if log:
        ax.set_yscale("log")
    ax.grid(True, color=GRID_COLOR, lw=0.6)
    ax.tick_params(colors=TEXT_MUTED, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID_COLOR)


def plot_carousel(a, path):
    import matplotlib.pyplot as plt

    tr, c, m = a["traces"], a["carousel"], a["module"]
    T = c.cycle_time
    t_min = tr.time / 60.0
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    to_ms = 10.0                                  # S/m -> mS/cm

    ax = axes[0, 0]
    for s, name in enumerate(tr.station_names):
        y = tr.station_kappa[:, s]
        if np.all(np.isnan(y)):
            continue
        ax.plot(t_min, y * to_ms, color=SERIES[s % len(SERIES)], lw=1.6,
                label=name)
    ax.axhline(a["floor"] * to_ms, color=TEXT_MUTED, lw=1, ls=":",
               label=f"pure {m.WASH_SOLVENT}")
    _style(ax, "Filtrate conductivity by station (while draining)",
           "Time [min]", "Conductivity at 25 C [mS/cm]", log=True)
    ax.legend(fontsize=7, frameon=False)

    ax = axes[0, 1]
    for i, (r, y) in enumerate(tr.receivers.items()):
        ax.plot(t_min, y * to_ms, color=SERIES[i], lw=1.6, label=f"{r}")
        ax.plot(t_min, tr.probes[r] * to_ms, color=SERIES[i], lw=1.2,
                ls="--", label=f"{r} probe (tau {tr.probe_tau:.0f} s)")
    _style(ax, "Receiver lines: liquid and probe reading", "Time [min]",
           "Conductivity at 25 C [mS/cm]", log=True)
    ax.legend(fontsize=7, frameon=False)

    ax = axes[0, 2]
    k_last = int(np.floor(tr.time[-1] / T + 1e-9)) - 1
    sel = (tr.time >= k_last * T - 1e-6) & (tr.time < (k_last + 1) * T - 1e-6)
    for w in a["washes"]:
        s = tr.station_names.index(w)
        y = tr.station_kappa[sel, s]
        color = SERIES[s % len(SERIES)]
        ax.plot(tr.time[sel] - k_last * T, y * to_ms, color=color, lw=2,
                label=w)
        e = [e for e in a["endpoints"][w] if e.cycle == k_last]
        if e and e[0].t_endpoint is not None:
            ax.axvline(e[0].t_endpoint, color=color, lw=1, ls="--")
            ax.annotate(f"endpoint {e[0].t_endpoint:.0f} s",
                        (e[0].t_endpoint, np.nanmax(y) * to_ms), fontsize=7,
                        color=TEXT_PRIMARY, xytext=(4, -10),
                        textcoords="offset points")
    if ARGS.kappa_spec is not None:
        ax.axhline(ARGS.kappa_spec * to_ms, color=TEXT_MUTED, lw=1, ls=":",
                   label="spec")
    ax.axhline(a["floor"] * to_ms, color=TEXT_MUTED, lw=1, ls=":",
               label=f"pure {m.WASH_SOLVENT}")
    _style(ax, f"Wash stations in the last stage (cycle {k_last})",
           "Time in stage [s]", "Conductivity at 25 C [mS/cm]", log=True)
    ax.legend(fontsize=7, frameon=False)

    ax = axes[1, 0]
    cycles = np.arange(len(next(iter(a["series"].values()))))
    for i, (label, vals) in enumerate(a["series"].items()):
        ax.plot(cycles, np.asarray(vals) * to_ms, color=SERIES[i],
                marker="o", ms=4, lw=1.6, label=label)
    if a["ss_cycle"] is not None:
        ax.axvline(a["ss_cycle"], color=TEXT_MUTED, lw=1, ls="--")
        ax.annotate(f"steady from cycle {a['ss_cycle']}",
                    (a["ss_cycle"], 0.5), xycoords=("data", "axes fraction"),
                    fontsize=7, color=TEXT_PRIMARY, xytext=(4, 0),
                    textcoords="offset points")
    _style(ax, "Cycle to cycle: periodic steady state", "Cycle [-]",
           "Conductivity at 25 C [mS/cm]", log=True)
    ax.legend(fontsize=7, frameon=False)

    cyc = [k.cycle for k in a["cakes"]]
    ax = axes[1, 1]
    ax.plot(cyc, [k.water_per_solid for k in a["cakes"]], color=SERIES[0],
            marker="o", ms=4, lw=1.6)
    water = [k.water_per_solid for k in a["cakes"]]
    ax.set_ylim(0, max(1.3 * max(water, default=0.0), 1e-3))  # noise stays flat
    _style(ax, "Discharged cake: water (B)", "Cycle discharged [-]",
           "Water [kg / kg dry solids]")

    ax = axes[1, 2]
    imp = np.maximum([k.impurity_per_solid for k in a["cakes"]], 1e-30)
    ax.plot(cyc, imp, color=SERIES[1], marker="o", ms=4, lw=1.6)
    ax.set_ylim(imp.min() / 30, imp.max() * 30)    # >= 3 decades: noise stays flat
    _style(ax, f"Discharged cake: {'+'.join(n for n in m.IMPURITIES if n != 'B')}",
           "Cycle discharged [-]", "Impurity [kg / kg dry solids]", log=True)

    fig.suptitle(f"{a['name']} - filtrate conductivity "
                 "(placeholder conductivity parameters, not calibrated)",
                 color=TEXT_PRIMARY, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    return fig


def plot_tank(a, path):
    import matplotlib.pyplot as plt

    tr, s = a["traces"], a["settle"]
    names = list(tr.names)
    t_min = tr.time / 60.0
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

    ax = axes[0]
    ax.plot(t_min, tr.kappa * 10, color=SERIES[0], lw=2, label="tank liquid")
    ax.plot(t_min, tr.probe * 10, color=SERIES[0], lw=1.2, ls="--",
            label="probe")
    if s.t_settle is not None:
        ax.axvline(s.t_settle / 60, color=TEXT_MUTED, lw=1, ls="--")
        ax.annotate(f"within 2 % from {s.t_settle / 60:.0f} min",
                    (s.t_settle / 60, 0.1), xycoords=("data", "axes fraction"),
                    fontsize=7, color=TEXT_PRIMARY, xytext=(4, 0),
                    textcoords="offset points")
    _style(ax, "Wash filtrate conductivity (tank liquid)", "Time [min]",
           "Conductivity at 25 C [mS/cm]")
    ax.legend(fontsize=7, frameon=False)

    ax = axes[1]
    ions = [n for n in tr.model.ions if n in names]
    for i, n in enumerate([tr.model.water] + ions):
        ax.plot(t_min, tr.comp[:, names.index(n)], color=SERIES[i + 1],
                lw=1.6, label=n)
    _style(ax, "Tank liquid: water and ionic species", "Time [min]",
           "Mass fraction [-]", log=True)
    ax.set_ylim(1e-4, 1.5)
    ax.legend(fontsize=7, frameon=False)

    fig.suptitle(f"{a['name']} - reslurry wash conductivity "
                 "(placeholder conductivity parameters, not calibrated)",
                 color=TEXT_PRIMARY, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    return fig


# ---------------------------------------------------------------- main
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--units", nargs="+", choices=UNITS, default=list(UNITS))
    p.add_argument("--extra-cycles", type=int, default=EXTRA_CYCLES)
    p.add_argument("--points-per-cycle", type=int, default=POINTS_PER_CYCLE)
    p.add_argument("--approach-tol", type=float, default=APPROACH_TOL)
    p.add_argument("--kappa-spec", type=float, default=None,
                   help="endpoint conductivity [S/m]; overrides "
                        "--approach-tol")
    p.add_argument("--probe-tau", type=float, default=PROBE_TAU)
    p.add_argument("--no-show", action="store_true")
    return p.parse_args(argv)


ARGS = parse_args([])


def main(argv=None):
    global ARGS
    ARGS = parse_args(argv)
    import matplotlib
    if ARGS.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    model = cd.ConductivityModel(ct.species_names())
    print_model(model)

    results = []
    for name in ARGS.units:
        if name in CAROUSELS:
            a = analyse_carousel(name, ARGS, model)
            print_carousel(a)
            plot_carousel(a, RESULTS_DIR / f"{name}_conductivity.png")
        else:
            a = analyse_tank(name, ARGS, model)
            print_tank(a)
            plot_tank(a, RESULTS_DIR / f"{name}_conductivity.png")
        results.append(a)

    rows = summary_rows(results)
    path = RESULTS_DIR / "conductivity_summary.csv"
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nFigures and {path.name} in {RESULTS_DIR}")
    if not ARGS.no_show:
        plt.show()
    return results


if __name__ == "__main__":
    main()
