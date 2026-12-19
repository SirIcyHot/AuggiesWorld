"""D01R study: G conversion against residence time.

D01R's G + B --> 2 H reaction converts k' tau / (1 + k' tau) of the G fed in
an ideal well-mixed tank (MSMPR), with k' = k(T) [B]: first order in G with
B in large excess, so [B] is nearly constant. This study solves D01R standalone on its
design feed at a range of charges (``CHARGES``), the charge being what sets
the residence time (tau = charge / total feed), and plots the conversion and
the tank temperature against tau. D01R itself keeps its design charge
(15.3 kg since the R-side scale; was 80 kg).

Only the charge changes from run to run. The tank keeps its shape: the
diameter scales with charge**(1/3) from D01R's design, so the jacket
area (4 V / D) grows as charge**(2/3), as a bigger tank of the same shape
would. Each run lasts ``NUM_RESIDENCE_TIMES`` residence times, enough for
the liquid (and so the conversion) to settle.

Run it with::

    python residence_study.py              # solve all charges, save, plot
    python residence_study.py --plot-only  # re-plot the saved table

Results go to ``results/residence_study/``: ``D01R_residence_conversion.png``
and ``residence_study.csv``.
"""

from __future__ import annotations

import argparse
import csv
import time as clock
import warnings
from pathlib import Path

from PharmaPy import xp as np  # JAX sandbox: numpy outside a trace

import D01R

OUT_DIR = D01R.RESULTS_DIR / "residence_study"
# kg: the old 20-4000 kg list times the R-side scale, so tau is unchanged.
CHARGES = tuple(c * D01R.R_SIDE_SCALE for c in (
    20.0, 40.0, 80.0, 160.0, 320.0, 640.0, 1280.0, 2560.0, 4000.0))
NUM_RESIDENCE_TIMES = 8.0
DESIGN_CHARGE = D01R.INITIAL_MASS  # kg
FIELDS = ("charge_kg", "diameter_m", "tau_s", "conversion", "temp_end_K",
          "heat_released_W", "jacket_duty_W", "k_prime_per_s", "wall_s")


def run_one(charge: float) -> dict:
    """D01R on its design feed with ``charge`` kg of B."""
    originals = D01R.INITIAL_MASS, D01R.CRYSTALLIZER_DIAMETER
    diameter = originals[1] * (charge / DESIGN_CHARGE) ** (1.0 / 3.0)
    D01R.INITIAL_MASS, D01R.CRYSTALLIZER_DIAMETER = charge, diameter
    try:
        start = clock.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            feed = D01R.design_slurry()
            tau = D01R.residence_time(feed)
            _, tank = D01R.run_unit(feed, runtime=NUM_RESIDENCE_TIMES * tau)
            balance = D01R.final_balance(tank)
        rxn = D01R.reaction_summary(tank, balance)
        names = D01R.species_names()
        conc_b = np.asarray(tank.result.mole_conc_liquid0)[-1][
            names.index("B")]
        k = D01R.RATE_CONSTANTS[0] * np.exp(
            -D01R.ACTIVATION_ENERGIES[0] / 8.314
            * (1.0 / rxn.temp_end - 1.0 / D01R.KINETICS_TEMP_REF))
        return {"charge_kg": charge, "diameter_m": diameter, "tau_s": tau,
                "conversion": rxn.conversion, "temp_end_K": rxn.temp_end,
                "heat_released_W": rxn.heat_released,
                "jacket_duty_W": rxn.jacket_duty,
                "k_prime_per_s": float(k * conc_b),
                "wall_s": clock.time() - start}
    finally:
        D01R.INITIAL_MASS, D01R.CRYSTALLIZER_DIAMETER = originals


def save_table(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def load_table(path):
    with open(path) as handle:
        return [{k: float(v) for k, v in row.items()}
                for row in csv.DictReader(handle)]


def plot(rows):
    """Conversion (top) and tank temperature (bottom) against tau [h]."""
    import matplotlib.pyplot as plt

    blue, grey = D01R.SERIES_COLORS[0], "#8a8984"
    rows = sorted(rows, key=lambda r: r["tau_s"])
    tau_h = np.array([r["tau_s"] for r in rows]) / 3600.0
    conv = np.array([r["conversion"] for r in rows]) * 100.0
    temp_c = np.array([r["temp_end_K"] for r in rows]) - 273.15
    design = next(r for r in rows if abs(r["charge_kg"] - DESIGN_CHARGE) < 1e-6)

    # Each panel has its own axis titles and tick numbers (no shared x).
    fig, (ax_x, ax_t) = plt.subplots(
        2, 1, figsize=(8.5, 8.5),
        gridspec_kw={"height_ratios": (2.2, 1.0)})

    # Ideal well-mixed tank (MSMPR/CSTR), first order in G at fixed [B]:
    # X = k' tau / (1 + k' tau), k' = k(T) [B] held at the design charge's
    # tank temperature and [B]. The solved points depart from it as the
    # tank's temperature (and so k) changes with the charge.
    smooth = np.geomspace(tau_h.min() * 0.8, tau_h.max() * 1.25, 200)
    kt = design["k_prime_per_s"] * smooth * 3600.0
    ax_x.plot(smooth, 100.0 * kt / (1.0 + kt), color=grey, lw=1.5, ls="--",
              label="ideal well-mixed tank, X = k'τ/(1+k'τ), "
                    "k' = k(T)[B] of the design charge")
    ax_x.plot(tau_h, conv, color=blue, lw=2, marker="o", ms=8,
              markeredgecolor="white", markeredgewidth=1.5, zorder=3,
              label="D01R solved")
    ax_x.axhline(99.0, color=D01R.GRID_COLOR, lw=1.2, zorder=0)
    ax_x.text(tau_h.min(), 99.3, "99 %", color=D01R.TEXT_MUTED, fontsize=9)
    ax_x.annotate(
        f"design: {DESIGN_CHARGE:.3g} kg, {design['tau_s'] / 60:.0f} min, "
        f"{design['conversion']:.1%}",
        (design["tau_s"] / 3600.0, design["conversion"] * 100.0),
        xytext=(12, -24), textcoords="offset points", fontsize=9,
        color=D01R.TEXT_PRIMARY,
        arrowprops=dict(arrowstyle="-", color=D01R.TEXT_MUTED, lw=0.8))
    for r in rows:
        if r["charge_kg"] in (CHARGES[0], CHARGES[-1]):
            ax_x.annotate(f"{r['charge_kg']:.3g} kg", (r["tau_s"] / 3600.0,
                          r["conversion"] * 100.0), xytext=(0, 10),
                          textcoords="offset points", ha="center",
                          fontsize=8.5, color=D01R.TEXT_MUTED)
    ax_x.set_ylabel("Conversion of G [%]")
    ax_x.set_xlabel("Residence time τ = charge / feed [h]  (log scale)")
    ax_x.set_xscale("log")
    ax_x.set_ylim(min(conv.min(), (100.0 * kt / (1.0 + kt)).min()) - 3.0,
                 101.5)
    ax_x.legend(frameon=False, loc="lower right", fontsize=9)
    ax_x.set_title("D01R: conversion of G (G + B → 2 H) against residence "
                   "time", fontsize=12, loc="left", color=D01R.TEXT_PRIMARY)

    ax_t.plot(tau_h, temp_c, color=blue, lw=2, marker="o", ms=7,
              markeredgecolor="white", markeredgewidth=1.5)
    ax_t.axhline(D01R.COOLANT_TEMPERATURE - 273.15, color=grey, lw=1.2,
                 ls="--")
    ax_t.text(tau_h.min(), D01R.COOLANT_TEMPERATURE - 273.15 + 0.15,
              "jacket fluid in", ha="left", va="bottom", fontsize=8.5,
              color=D01R.TEXT_MUTED)
    ax_t.set_ylabel("Tank temperature [°C]")
    ax_t.set_xlabel("Residence time τ = charge / feed [h]  (log scale)")
    ax_t.set_xscale("log")
    ax_t.set_title("D01R: tank temperature against residence time",
                   fontsize=11, loc="left", color=D01R.TEXT_PRIMARY)
    from matplotlib.ticker import FuncFormatter
    ax_t.set_xlim(ax_x.get_xlim())
    for axis in (ax_x, ax_t):
        D01R._style(axis)
        axis.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    fig.text(0.01, 0.005, "Each point: D01R standalone on its design feed, "
             f"{NUM_RESIDENCE_TIMES:g} residence times; only the charge "
             "changes (diameter ~ charge^(1/3)).", fontsize=8,
             color=D01R.TEXT_MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 1), h_pad=2.5)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")

    table = OUT_DIR / "residence_study.csv"
    if args.plot_only:
        rows = load_table(table)
    else:
        rows = []
        for charge in CHARGES:
            row = run_one(charge)
            rows.append(row)
            print(f"  {charge:>7g} kg  tau {row['tau_s'] / 3600:>7.3f} h  "
                  f"G converted {row['conversion']:>7.2%}  tank "
                  f"{row['temp_end_K'] - 273.15:>6.2f} C  "
                  f"({row['wall_s']:.0f} s)", flush=True)
            save_table(rows, table)
    fig = plot(rows)
    path = OUT_DIR / "D01R_residence_conversion.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved {path} and {table}")


if __name__ == "__main__":
    main()
