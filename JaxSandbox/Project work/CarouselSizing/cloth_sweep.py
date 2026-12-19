"""Sweep of the clean-cloth resistance R_m0 on the W01H and W01R carousels.

    python cloth_sweep.py                 run the cases not yet in
                                          cloth_sweep.csv, then plot
    python cloth_sweep.py --plot          redraw from cloth_sweep.csv
    python cloth_sweep.py W01H 1e9 full   one case, printed as JSON

Three cake models per R_m0: 'lumped'; 'full' (1D, the whole gas pressure
drop across the cake); 'share' (1D, the cake gets aw / (aw + R_m) of it).
"""

import csv
import json
import subprocess
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
CSV = HERE / "cloth_sweep.csv"
UNITS = ("W01H", "W01R")
R_M0 = (1e7, 1e8, 1e9, 1e10, 3e10, 1e11)                     # 1/m
# 'share' stops draining abruptly in here, so it gets a finer grid.
R_M0_SHARE = (3e7, 5e7, 2e8, 3e8, 5e8)
MODELS = {"lumped": {}, "full": {"axial_cells": 10},
          "share": {"axial_cells": 10, "deliquoring_pressure": "cake_share"}}
LABELS = {"lumped": "Lumped cake", "full": "1D, full gas pressure drop",
          "share": "1D, cake's share of the drop"}
TIMEOUT = 1500                                               # s per case
WORKERS = 8


def run_case(unit, r_m0, model):
    sys.path.insert(0, str(HERE.parent / unit))
    warnings.simplefilter("ignore")
    from PharmaPy import xp as np  # JAX sandbox: numpy outside a trace
    plant = __import__(unit)
    import carousel_train as ct

    plant.RESIST_MEDIUM = r_m0
    flow = plant.design_flow()
    start = time.time()
    unit_op = ct.run_to_steady_state(plant.build(**MODELS[model]))
    ss = ct.steady_state(unit_op, flow, plant.IMPURITIES)
    cake = unit_op.cake
    area = cake.area
    solids = ss["solids"] / area                             # kg/m2
    alpha_w = float(ss["constants"][0]) * solids
    # Ruth: time to push one charge's free liquid through cake and cloth.
    pores = unit_op.porosity * solids / (
        cake.rho_solid * (1 - unit_op.porosity))
    volume = (flow.liquid_mass_flow * unit_op.cycle_time / area
              / cake.rho_liquid) - pores
    dP = plant.STATION_DP["filter"]
    fill = float(cake.visc) / dP * volume * (0.5 * alpha_w + r_m0)
    return {"unit": unit, "r_m0": r_m0, "model": model, "status": "ok",
            "lod": float(ss["lod"]), "remaining": float(ss["remaining"]),
            "alpha_w": alpha_w, "p_th": float(ss["constants"][2]),
            "dP_deliquor": plant.STATION_DP["deliquor"],
            "filtration_time": fill,
            "cycle_time": float(unit_op.cycle_time),
            "balance": float(ct.balances(unit_op, flow)[0]),
            "run_time": round(time.time() - start, 1)}


def launch(case):
    unit, r_m0, model = case
    failed = {"unit": unit, "r_m0": r_m0, "model": model}
    try:
        done = subprocess.run(
            [sys.executable, __file__, unit, repr(r_m0), model],
            stdin=subprocess.DEVNULL, capture_output=True, text=True,
            timeout=TIMEOUT)
        lines = [x for x in done.stdout.splitlines() if x.startswith("{")]
        row = (json.loads(lines[-1]) if lines else
               dict(failed, status="failed: " + done.stderr.strip()[-200:]))
    except subprocess.TimeoutExpired:
        row = dict(failed, status="timeout")
    print(row, flush=True)
    return row


def read():
    if not CSV.exists():
        return []
    with open(CSV, newline="") as handle:
        rows = list(csv.DictReader(handle))
    text = ("unit", "model", "status")
    return [{k: v if k in text else float(v or "nan") for k, v in r.items()}
            for r in rows]


def sweep():
    rows = [row for row in read() if row["status"] == "ok"]
    have = {(row["unit"], row["r_m0"], row["model"]) for row in rows}
    cases = [(u, r, m) for m in MODELS for u in UNITS
             for r in R_M0 + (R_M0_SHARE if m == "share" else ())]
    cases = [case for case in cases if case not in have]
    with ThreadPoolExecutor(WORKERS) as pool:
        rows += pool.map(launch, cases)
    rows.sort(key=lambda r: (r["unit"], list(MODELS).index(r["model"]),
                             r["r_m0"]))
    names = ["unit", "r_m0", "model", "status", "lod", "remaining", "alpha_w",
             "p_th", "dP_deliquor",
             "filtration_time", "cycle_time", "balance", "run_time"]
    with open(CSV, "w", newline="") as handle:
        writer = csv.DictWriter(handle, names)
        writer.writeheader()
        writer.writerows(rows)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted = "#1f1f1f", "#6b6b6b"
    style = {"lumped": ("#257de0", "o"), "full": ("#f47230", "s"),
             "share": ("#00b894", "^")}
    rows = [row for row in read() if row["status"] == "ok"]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.6))
    for col, unit in enumerate(UNITS):
        mine = [r for r in rows if r["unit"] == unit]
        # LOD
        ax = axes[0, col]
        for model, (color, marker) in style.items():
            pts = sorted((r["r_m0"], r["lod"]) for r in mine
                         if r["model"] == model)
            ax.plot(*zip(*pts), color=color, marker=marker, ms=7, lw=2,
                    mec="white", mew=1, label=LABELS[model])
        ax.set_ylabel("LOD of the discharged cake [-]")
        ax.set_title(f"{unit}: LOD against cloth resistance", color=ink)
        if unit == "W01R":
            ax.set_yscale("log")
        else:
            ax.set_ylim(0, 0.45)
        ax.axhline(0.10, color=muted, lw=1, ls=":")
        ax.annotate("advisory LOD 0.10", (1.2e7, 0.10), xytext=(0, -12),
                    textcoords="offset points", color=muted, fontsize=8.5)
        # Filtration time
        ax2 = axes[1, col]
        pts = sorted({(r["r_m0"], r["filtration_time"]) for r in mine
                      if r["model"] == "lumped"})
        ax2.plot(*zip(*pts), color=ink, marker="o", ms=7, lw=2, mec="white",
                 mew=1)
        ax2.axhline(300, color=muted, lw=1, ls=":")
        ax2.annotate("cycle time 300 s", (1.2e7, 300), xytext=(0, 4),
                     textcoords="offset points", color=muted, fontsize=8.5)
        ax2.set_yscale("log")
        ax2.set_ylim(0.02, 900)
        ax2.set_ylabel("Filtration time of one charge [s]")
        ax2.set_title(f"{unit}: filtration time against cloth resistance",
                      color=ink)
        for a in (ax, ax2):
            a.set_xscale("log")
            a.set_xlabel("Clean cloth resistance R_m0 [1/m]")
            a.axvline(1e10, color=muted, lw=1, ls="--")
            a.annotate("assumed", (1e10, 0.02), xycoords=(
                "data", "axes fraction"), xytext=(4, 0),
                textcoords="offset points", color=muted, fontsize=8.5)
            a.grid(True, which="major", color="#e6e6e6", lw=0.8)
            a.set_axisbelow(True)
            a.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
               title="LOD panels: cake model")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(HERE / "cloth_sweep.png", dpi=150)


if __name__ == "__main__":
    if len(sys.argv) == 4:
        print(json.dumps(run_case(sys.argv[1], float(sys.argv[2]),
                                  sys.argv[3])))
    else:
        if "--plot" not in sys.argv:
            sweep()
        plot()
