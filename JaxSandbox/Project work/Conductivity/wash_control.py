"""Phase E: stage-to-stage wash control on the conductivity endpoint.

The loop of ``CustomUnitOps/wash_controller.py`` on W01H and W01R: a
probe on the wash station's filtrate line times when conductivity falls
through kappa_spec (the spec residual, phase D1), and after each stage the
wash flow for the next stage is set so that the endpoint lands at
``T_SP_FRACTION`` of the stage. Gains from the phase D sweeps.

Scenarios per unit (``SCENARIOS``):

- ``from_base``:  starts at the unit script's wash flow (over-washing),
  loop on from stage ``LOOP_ON``; should settle near phase D's least wash.
- ``from_low``:   starts at 0.4x base (under the spec), same loop.
- ``feed_loop`` / ``feed_open``: both start at the wash ``from_base`` ended
  at; feed crystals +20 % from stage ``STEP_STAGE``; with and without the
  loop.

**Placeholder conductivity parameters and spec** (see CONTROL.md). Run::

    python wash_control.py --no-show
    python wash_control.py --units W01R --noise 0.02
"""

from __future__ import annotations

import argparse
import csv
import sys
import time as timer
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

from PharmaPy import xp as np  # JAX sandbox: numpy outside a trace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import wash_sweep as ws  # noqa: E402  (sets the paths)
import carousel_train as ct  # noqa: E402
import conductivity as cd  # noqa: E402
import wash_controller as wc  # noqa: E402
from CarouselFilter_Refactored import stream_from_flow  # noqa: E402

OUT_DIR = HERE / "results" / "control"
UNITS = ("W01H", "W01R")

# d ln t / d ln u from the phase D wash-flow sweeps (time to kappa_spec at
# 0.6x and 2x base for W01H, 0.4x and 2x for W01R).
GAIN = {"W01H": float(np.log(276 / 105) / np.log(0.6 / 2.0)),
        "W01R": float(np.log(239 / 59) / np.log(0.4 / 2.0))}
LAM = 0.5
T_SP_FRACTION = 0.75
LOOP_ON = 6                  # first stage the loop acts on
STAGES = 30
STEP_STAGE = 14
STEP_STAGES = 34
FEED_STEP = 1.2
U_LIMITS = (0.15, 3.0)       # x base
POINTS_PER_STAGE = 60


def setup(unit, noise, seed):
    m = __import__(unit)
    flow = m.design_flow()
    model = cd.ConductivityModel(ct.species_names())
    cal = ws.calibration(unit, model, ws.PLACEHOLDER_SPEC)
    washes = [n for n, kind in m.STATIONS if kind == "wash"]
    probe = wc.EndpointProbe(model, washes[-1], m.WASH_SOLVENT,
                             cal.kappa_spec, noise=noise, seed=seed)
    ctrl = wc.RunToRunWash(t_sp=T_SP_FRACTION * m.CYCLE_TIME,
                           gain=GAIN[unit], lam=LAM,
                           u_min=U_LIMITS[0] * m.WASH_FLOW,
                           u_max=U_LIMITS[1] * m.WASH_FLOW)
    return m, flow, probe, ctrl, cal


def run_scenario(unit, scenario, u0, noise=0.0, seed=0):
    m, flow, probe, ctrl, cal = setup(unit, noise, seed)
    carousel = m.build(flow=flow, wash_flow=u0)
    events, stages, loop = {}, STAGES, ctrl
    if scenario.startswith("feed"):
        stages = STEP_STAGES
        hi = replace(flow, crystal_flow=flow.crystal_flow * FEED_STEP)
        events[STEP_STAGE] = lambda c: setattr(c, "Inlet",
                                               stream_from_flow(hi))
        if scenario == "feed_open":
            loop = None
    t0 = timer.time()
    log, _ = wc.run_stages(
        carousel, stages, probe, loop, start=LOOP_ON, events=events,
        points_per_stage=POINTS_PER_STAGE,
        feed_frac=flow.liquid_mass_j / flow.liquid_mass_flow,
        impurities=m.IMPURITIES)
    rows = [dict(stage=r.stage, wash_flow=r.wash_flow, t_end=r.t_end,
                 reached=r.reached, r_end=r.r_end, kappa_end=r.kappa_end,
                 cake_r=r.cake.r if r.cake else np.nan,
                 cake_lod=r.cake.lod if r.cake else np.nan,
                 controlled=r.controlled,
                 next_wash_flow=r.next_wash_flow) for r in log]
    return unit, scenario, rows, timer.time() - t0


def settle_stage(rows, t_sp, start, tol=0.05):
    """First controlled stage from which |ln t - ln t_sp| < tol stays."""
    ok = [r["controlled"] and r["t_end"] is not None
          and abs(np.log(r["t_end"] / t_sp)) < tol for r in rows]
    for i in range(len(rows)):
        if rows[i]["stage"] >= start and all(ok[i:]):
            return rows[i]["stage"]
    return None


def summarise(unit, runs):
    m = __import__(unit)
    T, base = m.CYCLE_TIME, m.WASH_FLOW
    t_sp = T_SP_FRACTION * T
    lines = [f"\n{unit}: kappa_th = kappa_spec, endpoint set point "
             f"{t_sp:.0f} s of {T:.0f} s; g = {GAIN[unit]:.2f}, lam {LAM}"]
    for sc in ("from_base", "from_low"):
        rows = runs[sc]
        last = rows[-1]
        st = settle_stage(rows, t_sp, LOOP_ON)
        lines.append(
            f"  {sc:<10} wash {rows[0]['wash_flow'] * 1e3:.3g} -> "
            f"{last['wash_flow'] * 1e3:.3g} g/s ({last['wash_flow'] / base:.2f}"
            f"x base), endpoint {last['t_end']:.0f} s, r at wash end "
            f"{last['r_end']:.2g}; settled (5 %) from stage "
            f"{st if st is not None else 'never'}")
    lo, op = runs["feed_loop"], runs["feed_open"]
    pre = [r for r in lo if r["stage"] == STEP_STAGE - 1][0]
    lines.append(
        f"  feed crystals x{FEED_STEP} at stage {STEP_STAGE}: open loop r "
        f"{pre['r_end']:.2g} -> {op[-1]['r_end']:.2g}, endpoint "
        f"{op[-1]['t_end']:.0f} s; loop r -> {lo[-1]['r_end']:.2g}, "
        f"wash {pre['wash_flow'] * 1e3:.3g} -> {lo[-1]['wash_flow'] * 1e3:.3g}"
        f" g/s, settled from stage "
        f"{settle_stage(lo, t_sp, STEP_STAGE) or 'never'}")
    worst = max(r["r_end"] for r in lo if r["stage"] >= STEP_STAGE)
    lines.append(f"  loop's worst r after the step {worst:.2g} (spec "
                 f"{ws.PLACEHOLDER_SPEC:g})")
    return "\n".join(lines)


def plot(unit, runs, path):
    import matplotlib.pyplot as plt
    m = __import__(unit)
    T, base = m.CYCLE_TIME, m.WASH_FLOW
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    groups = ((("from_base", "start at base wash"),
               ("from_low", "start at 0.4x base")),
              (("feed_loop", "loop"), ("feed_open", "open loop")))
    titles = ("Start-up: loop on from stage %d" % LOOP_ON,
              "Feed crystals x%.1f at stage %d" % (FEED_STEP, STEP_STAGE))
    for row, (group, title) in enumerate(zip(groups, titles)):
        for i, (sc, label) in enumerate(group):
            rows = runs[sc]
            st = [r["stage"] for r in rows]
            u = [r["wash_flow"] * 1e3 for r in rows]
            t = [np.nan if r["t_end"] is None else r["t_end"] for r in rows]
            rr = [r["r_end"] if r["r_end"] > 1e-12 else np.nan for r in rows]
            kw = dict(color=ws.SERIES[i], marker="o", ms=3, lw=1.6,
                      label=label)
            axes[row, 0].step(st, u, where="post", color=ws.SERIES[i],
                              lw=1.6, label=label)
            axes[row, 1].plot(st, t, **kw)
            axes[row, 2].plot(st, rr, **kw)
        ax = axes[row, 0]
        ax.axhline(base * 1e3, color=ws.TEXT_MUTED, ls=":", lw=1)
        ws._style(ax, f"{title}: wash flow", "Stage [-]",
                  f"Wash flow ({m.WASH_SOLVENT}) [g/s]")
        ax = axes[row, 1]
        ax.axhline(T_SP_FRACTION * T, color=ws.SERIES[1], ls="--", lw=1)
        ax.axhline(T, color=ws.TEXT_MUTED, ls=":", lw=1)
        ws._style(ax, f"{title}: endpoint time (probe)", "Stage [-]",
                  "Time to kappa_spec in the stage [s]")
        ax.set_ylim(0, 1.6 * T)
        ax = axes[row, 2]
        ax.axhline(ws.PLACEHOLDER_SPEC, color=ws.SERIES[1], ls="--", lw=1)
        ws._style(ax, f"{title}: mother liquor left at wash end",
                  "Stage [-]", "r [-]", logy=True)
        for a in axes[row]:
            a.axvline(LOOP_ON if row == 0 else STEP_STAGE,
                      color=ws.TEXT_MUTED, ls="--", lw=0.8)
            a.legend(fontsize=7, frameon=False)
    fig.suptitle(f"{unit} - stage-to-stage wash control on the endpoint "
                 "time (dashed: set point / spec; dotted: base wash, stage "
                 "end; placeholder conductivity)", color=ws.TEXT_PRIMARY,
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=120)
    return fig


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--units", nargs="+", choices=UNITS, default=list(UNITS))
    p.add_argument("--noise", type=float, default=0.0,
                   help="relative probe noise, 1 sigma")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--no-show", action="store_true")
    args = p.parse_args(argv)
    import matplotlib
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"_noise{args.noise:g}" if args.noise else ""

    runs = {u: {} for u in args.units}
    t0 = timer.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        first = {pool.submit(run_scenario, u, sc,
                             (1.0 if sc == "from_base" else 0.4)
                             * __import__(u).WASH_FLOW, args.noise): (u, sc)
                 for u in args.units for sc in ("from_base", "from_low")}
        for f in first:
            u, sc, rows, wall = f.result()
            runs[u][sc] = rows
            print(f"  {u} {sc}: {wall:.0f} s", flush=True)
        second = {pool.submit(run_scenario, u, sc,
                              runs[u]["from_base"][-1]["next_wash_flow"],
                              args.noise): (u, sc)
                  for u in args.units for sc in ("feed_loop", "feed_open")}
        for f in second:
            u, sc, rows, wall = f.result()
            runs[u][sc] = rows
            print(f"  {u} {sc}: {wall:.0f} s", flush=True)
    print(f"all scenarios in {(timer.time() - t0) / 60:.1f} min")

    text = "Phase E, placeholder conductivity and spec" + "".join(
        summarise(u, runs[u]) for u in args.units)
    print(text)
    (OUT_DIR / f"control_report{tag}.txt").write_text(text, encoding="utf-8")
    with open(OUT_DIR / f"control_log{tag}.csv", "w", newline="") as h:
        w = csv.writer(h)
        w.writerow(["unit", "scenario", "stage", "wash_flow_kg_s", "t_end_s",
                    "reached", "r_wash_end", "kappa_wash_end_S_m",
                    "cake_r", "cake_lod", "controlled"])
        for u in args.units:
            for sc, rows in runs[u].items():
                for r in rows:
                    w.writerow([u, sc, r["stage"], r["wash_flow"], r["t_end"],
                                r["reached"], r["r_end"], r["kappa_end"],
                                r["cake_r"], r["cake_lod"], r["controlled"]])
    for u in args.units:
        plot(u, runs[u], OUT_DIR / f"{u}_wash_control{tag}.png")
    print(f"\nFigures, control_log{tag}.csv and control_report{tag}.txt in "
          f"{OUT_DIR}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
