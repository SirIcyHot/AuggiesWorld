"""Phase D of the wash conductivity plan: sweeps of the handles an operator
can move, and the conductivity target they imply.

What can be moved during a run (stage time, chamber size and the number of
stations are design, fixed):

- wash flow                                 (both carousels, both tanks)
- wash-station and deliquor pressure drop   (both carousels)
- drying gas temperature and pressure drop  (W01R, whose drying station
  removes the B wash; W01H has no drying since the 2026-12-10 specs)

and two disturbances at the base settings: feed crystal flow and the
mother liquor's impurity content, each +-20 %.

Steps (see CONTROL.md, "Wash conductivity, phase D"):

D1  Calibration curve, no solve: kappa of mother liquor diluted with pure
    wash solvent to a residual share r. kappa_spec = kappa(r = spec); the
    smallest r a probe resolves; any ambiguous (above-peak) range.
D2  One handle at a time around the base design.
D3  Every run against the wash ratio W* = wash per chamber per stage /
    liquid in the chamber when it reaches the wash; the lumped (dilution)
    wash predicts r = exp(-W*). Tanks: one mixed stage, r = 1/(1 + W/L).
D4  Trade-off of wash used against residual; the least wash flow that
    meets the spec with ``MARGIN``.
D5  Gains for the phase E loop, of the residual and of the endpoint time
    (when kappa falls through kappa_spec in the wash stage), on wash flow
    and the disturbances.

**Runs are cached as compositions, not conductivities** (``results/sweep/
cache``): recalibrating ``conductivity.py`` only needs ``--plot``.

Run it with::

    python wash_sweep.py --run --workers 6     # solve what is not cached
    python wash_sweep.py --plot --no-show      # analyse and draw the cache
"""

from __future__ import annotations

import argparse
import csv
import sys
import time as timer
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from PharmaPy import xp as np  # JAX sandbox: numpy outside a trace

HERE = Path(__file__).resolve().parent          # Project work/Conductivity
PROJECT = HERE.parent
OUT_DIR = HERE / "results" / "sweep"
CACHE_DIR = OUT_DIR / "cache"
for sub in ("CarouselSizing", "W01H", "W01R", "D01H", "D02H", "D02R"):
    p = str(PROJECT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

import carousel_train as ct  # noqa: E402  (puts CustomUnitOps on the path)
import conductivity as cd  # noqa: E402
import wash_monitor as wm  # noqa: E402

# ---------------------------------------------------------------- settings
EXTRA_CYCLES = 5
POINTS_PER_CYCLE = 80
MARGIN = 2.0                 # design for residual <= spec / MARGIN
PLACEHOLDER_SPEC = 0.01      # the W01 scripts' SPEC['impurity_remaining']

CAROUSELS = ("W01H", "W01R")
TANKS = {"D02H": "W01H", "D02R": "W01R"}  # tank -> carousel on the same cake
TANK_WASH = {"D02H": "H", "D02R": "B"}

WASH_MULT = (0.25, 0.4, 0.6, 0.8, 1.0, 1.4, 2.0)
HANDLES = {   # handle -> (values, unit, label, units it applies to)
    "wash_flow": (WASH_MULT, "x base", "Wash flow", CAROUSELS),
    "dP_wash": ((2e4, 3.5e4, 5e4, 7e4, 1e5), "Pa", "Wash station dP",
                CAROUSELS),
    "dP_deliquor": ((4e4, 6e4, 8e4, 1e5, 1.2e5), "Pa", "Deliquor dP",
                    CAROUSELS),
    "gas_temp": ((323.15, 333.15, 343.15, 353.15), "K", "Drying gas T",
                 ("W01R",)),     # up to the 80 C cake limit (design_specs)
    "dP_dry": ((4e4, 6e4, 8e4, 1.2e5), "Pa", "Drying dP", ("W01R",)),
    "feed_solids": ((0.8, 1.0, 1.2), "x base", "Feed crystals (disturbance)",
                    CAROUSELS),
    "feed_impurity": ((0.8, 1.0, 1.2), "x base",
                      "Mother-liquor impurity (disturbance)", CAROUSELS),
}
TANK_MULT = (0.25, 0.5, 1.0, 2.0, 4.0)

SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17",
          "#6a4ce2", "#ec4647")
TEXT_PRIMARY = "#0b0b0b"
TEXT_MUTED = "#52514e"
GRID_COLOR = "#e5e4e0"


# ---------------------------------------------------------------- jobs
def base_value(unit, handle):
    m = __import__(unit)
    if handle in ("wash_flow", "feed_solids", "feed_impurity"):
        return 1.0
    if handle == "gas_temp":
        return m.GAS_TEMP
    return m.STATION_DP[handle[3:]]


def job_name(unit, handle, value):
    if unit in TANKS:
        return f"{unit}__base" if value == 1.0 else \
            f"{unit}__wash_flow={value:g}"
    if np.isclose(value, base_value(unit, handle)):
        return f"{unit}__base"
    return f"{unit}__{handle}={value:g}"


def all_jobs():
    jobs = {}
    for handle, (values, _, _, units) in HANDLES.items():
        for unit in units:
            for v in values:
                jobs[job_name(unit, handle, v)] = (unit, handle, v)
    for unit in TANKS:
        for v in TANK_MULT:
            jobs[job_name(unit, "wash_flow", v)] = (unit, "wash_flow", v)
    return jobs


def impurity_species(module):
    """The mother-liquor species a disturbance scales (not water)."""
    return [n for n in module.IMPURITIES if n != cd.WATER]


def carousel_settings(unit, handle, value):
    m = __import__(unit)
    dP = dict(m.STATION_DP)
    gas_temp = getattr(m, "GAS_TEMP", None)
    wash = m.WASH_FLOW
    flow = m.design_flow()
    if handle == "wash_flow":
        wash *= value
    elif handle.startswith("dP_"):
        dP[handle[3:]] = value
    elif handle == "gas_temp":
        gas_temp = value
    elif handle == "feed_solids":
        flow = replace(flow, crystal_flow=flow.crystal_flow * value)
    elif handle == "feed_impurity":
        names = list(flow.name_species)
        liq = flow.liquid_mass_j.copy()
        for n in impurity_species(m):
            liq[names.index(n)] *= value
        flow = replace(flow, liquid_mass_j=liq)
    return m, dP, gas_temp, wash, flow


def run_carousel_job(unit, handle, value, path):
    m, dP, gas_temp, wash, flow = carousel_settings(unit, handle, value)
    stations = ct.build_stations(m.STATIONS, dP, gas_temp)
    carousel = m.build(stations=stations, wash_flow=wash, flow=flow)
    ct.run_to_steady_state(carousel, extra_cycles=EXTRA_CYCLES,
                           points_per_cycle=POINTS_PER_CYCLE)
    arr = wm.carousel_arrays(carousel)
    recs = wm.cake_records(carousel)
    liq_err, cry_err, _ = ct.balances(carousel, flow)
    arr.update(
        kind="carousel", unit=unit, handle=handle, value=value,
        wash_flow=wash, wash_solvent=m.WASH_SOLVENT,
        n_wash=sum(s.wash for s in carousel.stations),
        feed_frac=flow.liquid_mass_j / flow.liquid_mass_flow,
        feed_solid_flow=flow.solid_mass_flow,
        impurities=np.array(m.IMPURITIES),
        cake_cycle=np.array([r[0] for r in recs]),
        cake_liquid=np.array([r[1] for r in recs]),
        cake_solids=np.array([r[2] for r in recs]),
        sat_end=ct.end_of_stage_saturation(carousel),
        n_filter=sum(1 for _, k in m.STATIONS if k == "filter"),
        liq_err=liq_err, cry_err=cry_err)
    np.savez_compressed(path, **arr)


def run_tank_job(unit, value, path):
    m = __import__(unit)
    if unit == "D02H":
        import D01H
        base = D01H.H_FLOW
        D01H.H_FLOW = m.H_FLOW = base * value
    else:
        base = m.B_FLOW
        m.B_FLOW = base * value
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cake, cake_flow, tank = m.run_unit()
    res = tank.result
    names = list(tank.Phases.Liquids[0].name_species)
    carousel = __import__(TANKS[unit])
    np.savez_compressed(
        path, kind="tank", unit=unit, handle="wash_flow", value=value,
        names=np.array(names), time=np.asarray(res.time, dtype=float),
        mass_j=np.asarray(res.mass_j_liquid0, dtype=float),
        temp=np.ravel(res.global_temp), wash_flow=base * value,
        cake_liquid=np.asarray(cake_flow.liquid_mass_j, dtype=float),
        cake_solids=float(cake_flow.solid_mass_flow),
        tau=float(m.residence_time(cake)),
        impurities=np.array(carousel.IMPURITIES))


def run_job(name, unit, handle, value):
    """One solve, cached to ``CACHE_DIR/<name>.npz``. Returns wall time."""
    t0 = timer.time()
    path = CACHE_DIR / f"{name}.npz"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if unit in TANKS:
            run_tank_job(unit, value, path)
        else:
            run_carousel_job(unit, handle, value, path)
    return name, timer.time() - t0


def run_missing(workers, force=False):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    jobs = all_jobs()
    todo = {n: j for n, j in jobs.items()
            if force or not (CACHE_DIR / f"{n}.npz").exists()}
    print(f"{len(jobs)} runs, {len(todo)} to solve, {workers} workers")
    t0 = timer.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_job, n, *j): n for n, j in todo.items()}
        for k, f in enumerate(as_completed(futures), 1):
            try:
                name, wall = f.result()
                print(f"  [{k}/{len(todo)}] {name}  {wall:.0f} s", flush=True)
            except Exception as exc:     # keep the rest of the sweep going
                print(f"  [{k}/{len(todo)}] {futures[f]} FAILED: {exc!r}",
                      flush=True)
    print(f"done in {(timer.time() - t0) / 60:.1f} min")


# ---------------------------------------------------------------- analysis
def load(name):
    with np.load(CACHE_DIR / f"{name}.npz", allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def residual(comp, feed_frac, names, impurities):
    """Mother liquor left: impurity share of a liquid / of the feed liquor."""
    idx = [list(names).index(n) for n in impurities]
    return float(np.sum(np.asarray(comp)[..., idx], axis=-1)
                 / np.sum(np.asarray(feed_frac)[idx]))


def calibration(unit, model, spec):
    """D1 for one carousel's liquor and wash solvent."""
    m = __import__(unit)
    flow = m.design_flow()
    names = list(flow.name_species)
    feed = flow.liquid_mass_j / flow.liquid_mass_flow
    wash = np.zeros(len(names))
    wash[names.index(m.WASH_SOLVENT)] = 1.0
    r = np.logspace(-8, 0, 400)
    comp = r[:, None] * feed + (1 - r[:, None]) * wash
    kappa = model.kappa25(comp)
    floor = model.pure(m.WASH_SOLVENT)
    seen = kappa - floor >= wm.KAPPA_RESOLUTION
    r_min = float(r[np.argmax(seen)]) if seen.any() else np.nan
    amb = model.ambiguous(comp)
    k_spec = float(np.interp(np.log(spec), np.log(r), kappa))
    k_design = float(np.interp(np.log(spec / MARGIN), np.log(r), kappa))
    return SimpleNamespace(unit=unit, r=r, kappa=kappa, floor=floor,
                           water=comp[:, names.index(cd.WATER)],
                           r_min=r_min, ambiguous_r=r[amb],
                           kappa_spec=k_spec, kappa_design=k_design,
                           spec=spec)


def analyse_carousel(name, model, cal):
    a = load(name)
    tr = wm.traces_from_arrays(a, model)
    names = tr.names
    T = tr.cycle_time
    washes = [n for n in tr.station_names if n.startswith("wash")]
    w = washes[-1]
    s = tr.station_names.index(w)
    k_last = int(np.floor(tr.time[-1] / T + 1e-9)) - 1
    sel = (tr.time >= k_last * T - 1e-6) & (tr.time < (k_last + 1) * T - 1e-6)
    idx = np.nonzero(sel)[0]
    imp = [str(x) for x in a["impurities"]]

    # Liquid in the chamber when it reaches the wash, and the wash it gets.
    hold = float(tr.station_liquid[idx[0], s]) * float(a["area"])
    wash_per_chamber = float(a["wash_flow"]) * T / int(a["n_wash"])
    w_star = wash_per_chamber / max(hold, 1e-30)

    comp_end = tr.station_comp[idx[-1], s]
    r_end = residual(comp_end, a["feed_frac"], names, imp)
    k_end = float(tr.station_kappa[idx[-1], s])
    e_spec = wm.wash_endpoints(tr, w, str(a["wash_solvent"]),
                               kappa_spec=cal.kappa_spec)
    e_spec = [e for e in e_spec if e.cycle == k_last]
    t_spec = e_spec[0].t_endpoint if e_spec else None
    ss, _ = wm.periodic_steady_state(tr, w)

    recs = list(zip(a["cake_cycle"], a["cake_liquid"], a["cake_solids"]))
    cakes = wm.cake_rows(names, recs, imp)
    cake = cakes[-1]
    liquid = np.asarray(a["cake_liquid"][-1])
    r_cake = residual(liquid / max(liquid.sum(), 1e-30), a["feed_frac"],
                      names, imp)
    sat = np.asarray(a["sat_end"])
    return SimpleNamespace(
        name=name, unit=str(a["unit"]), handle=str(a["handle"]),
        value=float(a["value"]), wash_flow=float(a["wash_flow"]),
        w_star=w_star, hold=hold, r_end=r_end, kappa_end=k_end,
        t_spec=t_spec, ss_cycle=ss, r_cake=r_cake,
        water=cake.water_per_solid, impurity=cake.impurity_per_solid,
        lod=cake.lod, solids=cake.solids,
        wash_per_solid=float(a["wash_flow"]) * T / max(cake.solids, 1e-30),
        filter_drained=bool(sat[int(a["n_filter"]) - 1] <= 1.0),
        liq_err=float(a["liq_err"]), cry_err=float(a["cry_err"]),
        traces=tr, k_last=k_last, wash_station=w)


def analyse_tank(name, model):
    a = load(name)
    names = [str(n) for n in a["names"]]
    mass = np.maximum(a["mass_j"], 0.0)
    comp = mass / np.maximum(mass.sum(axis=1, keepdims=True), 1e-30)
    feed = a["cake_liquid"] / a["cake_liquid"].sum()
    imp = [str(x) for x in a["impurities"]]
    kappa = model.kappa25(comp)
    settle = wm.tank_steady_state(SimpleNamespace(time=a["time"],
                                                  kappa=kappa))
    wl = float(a["wash_flow"]) / float(a["cake_liquid"].sum())
    return SimpleNamespace(
        name=name, unit=str(a["unit"]), value=float(a["value"]),
        wash_flow=float(a["wash_flow"]), w_over_l=wl,
        r=residual(comp[-1], feed, names, imp), kappa=float(kappa[-1]),
        t_settle=settle.t_settle, settled=settle.settled,
        tau=float(a["tau"]),
        wash_per_solid=float(a["wash_flow"]) / float(a["cake_solids"]))


def sweep_rows(runs, unit, handle):
    """The runs of one handle on one unit, sorted by value (base included)."""
    values = HANDLES[handle][0]
    rows = []
    for v in values:
        r = runs.get(job_name(unit, handle, v))
        if r is not None:
            rows.append((v, r))
    return rows


def recommend(rows, spec, base_flow):
    """Least wash flow with residual <= spec / MARGIN (log interpolation)."""
    flows = np.array([r.wash_flow for _, r in rows])
    res = np.array([max(r.r_end, 1e-300) for _, r in rows])
    target = spec / MARGIN
    ok = res <= target
    if not ok.any():
        return None
    i = int(np.argmax(ok))
    if i == 0:
        q = flows[0]
    else:
        y0, y1 = np.log(res[i - 1]), np.log(res[i])
        q = float(np.interp(np.log(target), [y1, y0], [flows[i], flows[i - 1]]))
    return SimpleNamespace(wash_flow=q, saving=1 - q / base_flow,
                           target=target)


def log_gain(rows, attr, base_value_):
    """d ln y / d ln u at the base from its two neighbours."""
    vals = [v for v, _ in rows]
    k = int(np.argmin(np.abs(np.array(vals) - base_value_)))
    if k == 0 or k == len(rows) - 1:
        return np.nan
    (u0, r0), (u1, r1) = rows[k - 1], rows[k + 1]
    y0, y1 = getattr(r0, attr), getattr(r1, attr)
    if y0 is None or y1 is None or y0 <= 0 or y1 <= 0:
        return np.nan
    return float(np.log(y1 / y0) / np.log(u1 / u0))


def slope(rows, attr, base_value_):
    """d y / d u at the base from its two neighbours."""
    vals = [v for v, _ in rows]
    k = int(np.argmin(np.abs(np.array(vals) - base_value_)))
    if k == 0 or k == len(rows) - 1:
        return np.nan
    (u0, r0), (u1, r1) = rows[k - 1], rows[k + 1]
    y0, y1 = getattr(r0, attr), getattr(r1, attr)
    if y0 is None or y1 is None:
        return np.nan
    return float((y1 - y0) / (u1 - u0))


# ---------------------------------------------------------------- report
def ms(k):
    return "nan" if k is None or not np.isfinite(k) else f"{k * 10:.4g}"


def report(cals, runs, tanks, spec):
    out = []
    p = out.append
    p(f"Phase D, placeholder spec: residual mother liquor <= {spec:g} "
      f"(design {spec / MARGIN:g}, margin {MARGIN:g}); conductivity "
      "parameters ASSUMED (C1 pending)")
    for unit in CAROUSELS:
        c = cals[unit]
        m = __import__(unit)
        p(f"\n{unit}  (wash {m.WASH_FLOW * 1e3:.3g} g/s "
          f"{m.WASH_SOLVENT}, stage {m.CYCLE_TIME:.0f} s)")
        p(f"  D1 kappa_spec {ms(c.kappa_spec)} mS/cm at r = {spec:g}; "
          f"design {ms(c.kappa_design)} mS/cm; pure {m.WASH_SOLVENT} "
          f"{ms(c.floor)}; smallest resolvable r {c.r_min:.2g}"
          + (f"; AMBIGUOUS above r = {c.ambiguous_r.min():.2g}"
             if c.ambiguous_r.size else "; no ambiguous range"))
        p(f"  {'handle':<14}{'value':>10}{'r wash end':>12}{'t@spec s':>10}"
          f"{'W*':>8}{'LOD':>8}{'B kg/kg':>10}{'wash/solid':>11}"
          f"{'steady':>7}{'drained':>8}{'bal':>9}")
        for handle, (_, unit_str, label, units) in HANDLES.items():
            if unit not in units:
                continue
            for v, r in sweep_rows(runs, unit, handle):
                t = "-" if r.t_spec is None else f"{r.t_spec:.0f}"
                p(f"  {handle:<14}{v:>10.4g}{r.r_end:>12.3g}{t:>10}"
                  f"{r.w_star:>8.2f}{r.lod:>8.3f}{r.water:>10.3g}"
                  f"{r.wash_per_solid:>11.3g}{str(r.ss_cycle):>7}"
                  f"{'yes' if r.filter_drained else 'NO':>8}"
                  f"{max(r.liq_err, r.cry_err):>9.1e}")
        rows = sweep_rows(runs, unit, "wash_flow")
        rec = recommend(rows, spec, m.WASH_FLOW)
        if rec:
            p(f"  D4 least wash for r <= {rec.target:g}: "
              f"{rec.wash_flow * 1e3:.3g} g/s, {rec.saving:.0%} less than "
              f"base {m.WASH_FLOW * 1e3:.3g} g/s")
        else:
            p("  D4 no swept wash flow reaches the design residual")
        p("  D5 gains at base: "
          f"d ln r / d ln wash {log_gain(rows, 'r_end', 1.0):.2f}; "
          f"d t@spec / d(wash x base) {slope(rows, 't_spec', 1.0):.0f} s")
        for handle in ("feed_solids", "feed_impurity"):
            drows = sweep_rows(runs, unit, handle)
            if len(drows) == 3:
                lo, base, hi = (r for _, r in drows)
                p(f"     {handle:<14} -20 %: r x{_ratio(lo, base)}, "
                  f"t@spec {_dt(lo, base)}; +20 %: r "
                  f"x{_ratio(hi, base)}, t@spec {_dt(hi, base)}")
    p("\nReslurry tanks (one mixed stage)")
    for unit in TANKS:
        for t in sorted((t for t in tanks if t.unit == unit),
                        key=lambda t: t.value):
            p(f"  {unit} wash x{t.value:<5g} W/L {t.w_over_l:6.3f}  r "
              f"{t.r:.3g} (one stage {1 / (1 + t.w_over_l):.3g})  kappa "
              f"{ms(t.kappa)} mS/cm  wash/solid {t.wash_per_solid:.3g}  "
              f"settled {'yes' if t.settled else 'NO'}")
    return "\n".join(out)


R_NOISE = 1e-5   # residuals below this are within the solver's tolerance


def _ratio(r, base):
    if min(r.r_end, base.r_end) < R_NOISE:
        return "n/a (r < 1e-5, solver noise)"
    return f"{r.r_end / base.r_end:.3g}"


def _dt(r, base):
    if r.t_spec is None or base.t_spec is None:
        return "n/a"
    return f"{r.t_spec - base.t_spec:+.0f} s"


def write_csv(runs, tanks, path):
    fields = ["name", "unit", "handle", "value", "wash_flow_kg_s", "w_star",
              "residual_wash_end", "kappa_wash_end_S_m", "t_at_spec_s",
              "steady_cycle", "residual_cake", "cake_B_kg_per_kg",
              "cake_impurity_kg_per_kg", "cake_lod", "wash_per_solid",
              "filter_drained", "balance_err"]
    with open(path, "w", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(fields)
        for r in runs.values():
            w.writerow([r.name, r.unit, r.handle, r.value, r.wash_flow,
                        r.w_star, r.r_end, r.kappa_end,
                        "" if r.t_spec is None else r.t_spec,
                        "" if r.ss_cycle is None else r.ss_cycle, r.r_cake,
                        r.water, r.impurity, r.lod, r.wash_per_solid,
                        r.filter_drained, max(r.liq_err, r.cry_err)])
        for t in tanks:
            w.writerow([t.name, t.unit, "wash_flow", t.value, t.wash_flow,
                        t.w_over_l, t.r, t.kappa, "", "", t.r, "", "", "",
                        t.wash_per_solid, "", ""])


# ---------------------------------------------------------------- figures
def _style(ax, title, xlabel, ylabel, logx=False, logy=False):
    ax.set_title(title, color=TEXT_PRIMARY, fontsize=9, loc="left")
    ax.set_xlabel(xlabel, color=TEXT_MUTED, fontsize=8)
    ax.set_ylabel(ylabel, color=TEXT_MUTED, fontsize=8)
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.grid(True, color=GRID_COLOR, lw=0.6)
    ax.tick_params(colors=TEXT_MUTED, labelsize=7)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID_COLOR)


def plot_calibration(cals, path):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(cals), 2, figsize=(12, 4 * len(cals)))
    for row, (unit, c) in enumerate(cals.items()):
        m = __import__(unit)
        ax = axes[row, 0]
        ax.plot(c.r, c.kappa * 10, color=SERIES[0], lw=2)
        ax.axhline(c.floor * 10, color=TEXT_MUTED, ls=":", lw=1)
        ax.axhline((c.floor + wm.KAPPA_RESOLUTION) * 10, color=TEXT_MUTED,
                   ls="--", lw=1)
        ax.axvline(c.spec, color=SERIES[1], ls="--", lw=1)
        ax.axvline(c.spec / MARGIN, color=SERIES[1], ls=":", lw=1)
        if c.ambiguous_r.size:
            ax.axvspan(c.ambiguous_r.min(), 1, color=GRID_COLOR, alpha=0.6)
        ax.annotate(f"spec r = {c.spec:g}: {c.kappa_spec * 10:.3g} mS/cm",
                    (c.spec, c.kappa_spec * 10), fontsize=7, xytext=(6, -12),
                    textcoords="offset points", color=TEXT_PRIMARY)
        ax.annotate(f"probe resolution (r >= {c.r_min:.1g})",
                    (1e-8, (c.floor + wm.KAPPA_RESOLUTION) * 10), fontsize=7,
                    xytext=(4, 4), textcoords="offset points",
                    color=TEXT_PRIMARY)
        _style(ax, f"{unit}: mother liquor diluted with pure "
               f"{m.WASH_SOLVENT}", "Mother liquor left, r [-]",
               "Conductivity at 25 C [mS/cm]", logx=True, logy=True)
        ax = axes[row, 1]
        ax.plot(c.water, c.kappa * 10, color=SERIES[0], lw=2)
        _style(ax, f"{unit}: conductivity against water (B) in the cake "
               "liquid", "Water (B) mass fraction [-]",
               "Conductivity at 25 C [mS/cm]", logy=True)
    fig.suptitle("D1 calibration curves (placeholder conductivity "
                 "parameters; shaded: above the peak, ambiguous)",
                 color=TEXT_PRIMARY, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    return fig


SWEEP_COLS = (("r_end", "Mother liquor left at wash end, r [-]", True),
              ("t_spec", "Time to kappa_spec in the wash stage [s]", False),
              ("lod", "Cake LOD [-]", False),
              ("water", "Cake water (B) [kg / kg dry]", False))


def plot_sweeps(unit, runs, cal, path):
    import matplotlib.pyplot as plt
    handles = [h for h, spec in HANDLES.items() if unit in spec[3]]
    fig, axes = plt.subplots(len(handles), len(SWEEP_COLS),
                             figsize=(15, 2.6 * len(handles)))
    for i, handle in enumerate(handles):
        values, unit_str, label, _ = HANDLES[handle]
        rows = sweep_rows(runs, unit, handle)
        x = np.array([v for v, _ in rows])
        base = base_value(unit, handle)
        if unit_str == "Pa":                       # readable ticks
            x, base, unit_str = x / 1e3, base / 1e3, "kPa"
        for j, (attr, ylabel, logy) in enumerate(SWEEP_COLS):
            ax = axes[i, j]
            y = np.array([np.nan if getattr(r, attr) is None
                          else getattr(r, attr) for _, r in rows], float)
            if logy:                         # below 1e-12 is solver noise
                y = np.where(y > 1e-12, y, np.nan)
            ax.plot(x, y, color=SERIES[0], marker="o", ms=4, lw=1.6)
            ax.axvline(base, color=TEXT_MUTED, ls=":", lw=1)
            if attr == "r_end":
                ax.axhline(cal.spec, color=SERIES[1], ls="--", lw=1)
                ax.axhline(cal.spec / MARGIN, color=SERIES[1], ls=":", lw=1)
            if attr == "water":               # from zero: small moves stay small
                ax.set_ylim(0, max(np.nanmax(y) * 1.3, 1e-3))
            if attr == "lod":
                ax.set_ylim(0, max(np.nanmax(y) * 1.3, 0.01))
            if attr == "t_spec" and np.isfinite(y).any() and \
                    np.nanmax(y) - np.nanmin(y) < 20:  # flat: noise stays flat
                mid = 0.5 * (np.nanmax(y) + np.nanmin(y))
                ax.set_ylim(mid - 10, mid + 10)
            _style(ax, f"{label}", f"{label} [{unit_str}]", ylabel,
                   logy=logy)
    fig.suptitle(f"{unit} - D2 one handle at a time (dotted: base; dashed: "
                 "spec, dotted: design residual; placeholder conductivity)",
                 color=TEXT_PRIMARY, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(path, dpi=110)
    return fig


def plot_wash_ratio(runs, tanks, path):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for ax, unit in zip(axes, CAROUSELS):
        x = np.linspace(0, max(r.w_star for r in runs.values()
                               if r.unit == unit), 200)
        for i, handle in enumerate(h for h in HANDLES
                                   if unit in HANDLES[h][3]):
            rows = sweep_rows(runs, unit, handle)
            ax.plot([r.w_star for _, r in rows],
                    [r.r_end if r.r_end > 1e-12 else np.nan
                     for _, r in rows], ls="none",
                    marker="o", ms=5, color=SERIES[i],
                    label=HANDLES[handle][2])
        ax.plot(x, np.exp(-x), color=TEXT_MUTED, lw=1.2, ls="--",
                label="exp(-W*) (dilution)")
        _style(ax, f"{unit}: residual against wash ratio",
               "W* = wash per chamber / liquid in it at the wash [-]",
               "Mother liquor left at wash end, r [-]", logy=True)
        ax.set_ylim(1e-12, 2)          # exp(-W*) runs on below the axis
        ax.legend(fontsize=6, frameon=False)
    ax = axes[2]
    x = np.logspace(-1.5, 1.5, 200)
    ax.plot(x, 1 / (1 + x), color=SERIES[0], lw=1.6,
            label="one mixed stage, 1/(1+W/L)")
    ax.plot(x, np.exp(-x), color=SERIES[1], lw=1.6,
            label="carousel dilution, exp(-W*)")
    for i, unit in enumerate(TANKS):
        pts = sorted((t for t in tanks if t.unit == unit),
                     key=lambda t: t.value)
        ax.plot([t.w_over_l for t in pts], [t.r for t in pts], ls="none",
                marker="o", ms=5, color=SERIES[2 + i], label=f"{unit} runs")
    _style(ax, "Reslurry tanks against the carousel wash",
           "Wash / mother liquor in the cake [kg/kg]",
           "Mother liquor left, r [-]", logx=True, logy=True)
    ax.legend(fontsize=6, frameon=False)
    fig.suptitle("D3 wash ratio", color=TEXT_PRIMARY, fontsize=11, x=0.01,
                 ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    return fig


def plot_tradeoff(runs, cals, path):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(CAROUSELS), figsize=(12, 4.4))
    for ax, unit in zip(axes, CAROUSELS):
        m = __import__(unit)
        rows = sweep_rows(runs, unit, "wash_flow")
        flows = np.array([r.wash_flow for _, r in rows]) * 1e3
        res = np.array([max(r.r_end, 1e-30) for _, r in rows])
        ax.plot(flows, res, color=SERIES[0], marker="o", ms=4, lw=1.6)
        ax.axhline(cals[unit].spec, color=SERIES[1], ls="--", lw=1)
        ax.axhline(cals[unit].spec / MARGIN, color=SERIES[1], ls=":", lw=1)
        ax.axvline(m.WASH_FLOW * 1e3, color=TEXT_MUTED, ls=":", lw=1)
        ax.annotate("base", (m.WASH_FLOW * 1e3, 0.02),
                    xycoords=("data", "axes fraction"), fontsize=7,
                    xytext=(3, 0), textcoords="offset points")
        rec = recommend(rows, cals[unit].spec, m.WASH_FLOW)
        if rec:
            ax.plot([rec.wash_flow * 1e3], [rec.target], marker="D", ms=7,
                    color=SERIES[1])
            ax.annotate(f"least wash {rec.wash_flow * 1e3:.3g} g/s "
                        f"({rec.saving:.0%} less)",
                        (rec.wash_flow * 1e3, rec.target), fontsize=7,
                        xytext=(6, 6), textcoords="offset points")
        _style(ax, f"{unit}: wash flow against mother liquor left",
               f"Wash flow ({m.WASH_SOLVENT}) [g/s]",
               "Mother liquor left at wash end, r [-]", logy=True)
    fig.suptitle(f"D4 trade-off (dashed: spec; dotted: design, spec/"
                 f"{MARGIN:g})", color=TEXT_PRIMARY, fontsize=11, x=0.01,
                 ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    return fig


# ---------------------------------------------------------------- main
def analyse_all(spec):
    model = cd.ConductivityModel(ct.species_names())
    cals = {u: calibration(u, model, spec) for u in CAROUSELS}
    runs, tanks, missing = {}, [], []
    for name, (unit, handle, value) in all_jobs().items():
        if not (CACHE_DIR / f"{name}.npz").exists():
            missing.append(name)
            continue
        if unit in TANKS:
            tanks.append(analyse_tank(name, model))
        else:
            runs[name] = analyse_carousel(name, model, cals[unit])
    return model, cals, runs, tanks, missing


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run", action="store_true", help="solve missing runs")
    p.add_argument("--force", action="store_true", help="re-solve all")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--plot", action="store_true",
                   help="analyse the cache and draw")
    p.add_argument("--spec", type=float, default=PLACEHOLDER_SPEC)
    p.add_argument("--no-show", action="store_true")
    args = p.parse_args(argv)
    if not (args.run or args.plot):
        args.run = args.plot = True
    if args.run:
        run_missing(args.workers, args.force)
    if not args.plot:
        return
    import matplotlib
    if args.no_show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model, cals, runs, tanks, missing = analyse_all(args.spec)
    if missing:
        print(f"{len(missing)} runs not cached yet: {', '.join(missing)}")
    text = report(cals, runs, tanks, args.spec)
    print(text)
    (OUT_DIR / "sweep_report.txt").write_text(text, encoding="utf-8")
    write_csv(runs, tanks, OUT_DIR / "sweep.csv")
    plot_calibration(cals, OUT_DIR / "D1_calibration.png")
    for unit in CAROUSELS:
        plot_sweeps(unit, runs, cals[unit], OUT_DIR / f"D2_{unit}_sweeps.png")
    plot_wash_ratio(runs, tanks, OUT_DIR / "D3_wash_ratio.png")
    plot_tradeoff(runs, cals, OUT_DIR / "D4_tradeoff.png")
    print(f"\nFigures, sweep.csv and sweep_report.txt in {OUT_DIR}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
