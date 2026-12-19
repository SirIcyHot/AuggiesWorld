"""D01R study: G conversion against tank (jacket) temperature.

D01R's G + B --> 2 H reaction is Arrhenius (k = 5e-5 L/(mol s) at 25 C,
Ea = 50 kJ/mol), so k roughly doubles every ~10 C near room temperature. In
an ideal well-mixed tank the conversion is k' tau / (1 + k' tau) with
k' = k(T) [B]; at the design charge (80 kg then, 15.3 kg since the R-side scale;
tau ~34 min) and the old 20 C jacket
D01R converted ~77 % of the G fed; this study led D01R to a 60 C jacket
(96.6 %). This study keeps the design charge and its
tank, and raises the jacket fluid temperature (``JACKET_TEMPS_C``); the
charge starts at the same temperature. Feed B still enters at 25 C.

Model caveat: D01R's solubilities (c_sat = S0 exp(-K_B [B])) and its
nucleation/growth kinetics (E_a = 0) do not depend on temperature, so this
study shows only the reaction's gain. A real D or E solubility that rises
with temperature would send more D and E to Filtrate 2.

Run it with::

    python temperature_study.py              # solve all temperatures, plot
    python temperature_study.py --plot-only  # re-plot the saved table

Results go to ``results/temperature_study/``: ``D01R_temperature_conversion.png``
and ``temperature_study.csv``.
"""

from __future__ import annotations

import argparse
import csv
import time as clock
import warnings

from PharmaPy import xp as np  # JAX sandbox: numpy outside a trace

import D01R

OUT_DIR = D01R.RESULTS_DIR / "temperature_study"
JACKET_TEMPS_C = (20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0)
DESIGN_JACKET_C = 20.0  # the reference run for the ideal curve (old design)
FIELDS = ("jacket_C", "tau_s", "conversion", "temp_end_K", "heat_released_W",
          "jacket_duty_W", "k_prime_per_s", "wall_s")


def run_one(jacket_c: float) -> dict:
    """D01R on its design feed with the jacket fluid (and charge) at
    ``jacket_c``."""
    originals = D01R.CRYSTALLIZER_TEMPERATURE, D01R.COOLANT_TEMPERATURE
    temp = jacket_c + 273.15
    D01R.CRYSTALLIZER_TEMPERATURE = D01R.COOLANT_TEMPERATURE = temp
    try:
        start = clock.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            feed = D01R.design_slurry()
            tau = D01R.residence_time(feed)
            _, tank = D01R.run_unit(feed,
                                    runtime=D01R.NUM_RESIDENCE_TIMES * tau)
            balance = D01R.final_balance(tank)
        rxn = D01R.reaction_summary(tank, balance)
        names = D01R.species_names()
        conc_b = np.asarray(tank.result.mole_conc_liquid0)[-1][
            names.index("B")]
        k = D01R.RATE_CONSTANTS[0] * np.exp(
            -D01R.ACTIVATION_ENERGIES[0] / 8.314
            * (1.0 / rxn.temp_end - 1.0 / D01R.KINETICS_TEMP_REF))
        return {"jacket_C": jacket_c, "tau_s": tau,
                "conversion": rxn.conversion, "temp_end_K": rxn.temp_end,
                "heat_released_W": rxn.heat_released,
                "jacket_duty_W": rxn.jacket_duty,
                "k_prime_per_s": float(k * conc_b),
                "wall_s": clock.time() - start}
    finally:
        D01R.CRYSTALLIZER_TEMPERATURE, D01R.COOLANT_TEMPERATURE = originals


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
    """Conversion (top) and jacket duty (bottom) against tank temperature."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    blue, grey = D01R.SERIES_COLORS[0], "#8a8984"
    rows = sorted(rows, key=lambda r: r["temp_end_K"])
    temp_c = np.array([r["temp_end_K"] for r in rows]) - 273.15
    conv = np.array([r["conversion"] for r in rows]) * 100.0
    duty_kw = np.array([r["jacket_duty_W"] for r in rows]) / 1e3
    design = next(r for r in rows if r["jacket_C"] == DESIGN_JACKET_C)

    # Each panel has its own axis titles and tick numbers (no shared x).
    fig, (ax_x, ax_q) = plt.subplots(
        2, 1, figsize=(8.5, 8.5),
        gridspec_kw={"height_ratios": (2.2, 1.0)})

    # Ideal well-mixed tank at the design tau and [B]: only k(T) changes.
    smooth = np.linspace(temp_c.min() - 2.0, temp_c.max() + 2.0, 200)
    k_ratio = np.exp(-D01R.ACTIVATION_ENERGIES[0] / 8.314
                     * (1.0 / (smooth + 273.15) - 1.0 / design["temp_end_K"]))
    kt = design["k_prime_per_s"] * design["tau_s"] * k_ratio
    ax_x.plot(smooth, 100.0 * kt / (1.0 + kt), color=grey, lw=1.5, ls="--",
              label="ideal well-mixed tank, X = k'τ/(1+k'τ), "
                    "k' = k(T)[B], τ and [B] of the 20 °C run")
    ax_x.plot(temp_c, conv, color=blue, lw=2, marker="o", ms=8,
              markeredgecolor="white", markeredgewidth=1.5, zorder=3,
              label=f"D01R solved ({D01R.INITIAL_MASS:.3g} kg, τ = "
                    f"{design['tau_s'] / 60:.0f} min)")
    ax_x.axhline(99.0, color=D01R.GRID_COLOR, lw=1.2, zorder=0)
    ax_x.text(temp_c.min(), 99.3, "99 %", color=D01R.TEXT_MUTED, fontsize=9)
    for r, t, x in zip(rows, temp_c, conv):
        ax_x.annotate(f"jacket {r['jacket_C']:g} °C", (t, x),
                      xytext=(6, -14), textcoords="offset points",
                      fontsize=8, color=D01R.TEXT_MUTED)
    ax_x.set_ylabel("Conversion of G [%]")
    ax_x.set_xlabel("Tank temperature at steady state [°C]")
    ax_x.set_ylim(min(conv.min(), 70.0) - 5.0, 101.5)
    ax_x.legend(frameon=False, loc="lower right", fontsize=9)
    ax_x.set_title("D01R: conversion of G (G + B → 2 H) against tank "
                   "temperature", fontsize=12, loc="left",
                   color=D01R.TEXT_PRIMARY)

    ax_q.plot(temp_c, duty_kw, color=blue, lw=2, marker="o", ms=7,
              markeredgecolor="white", markeredgewidth=1.5)
    ax_q.axhline(0.0, color=grey, lw=1.0, ls="--")
    ax_q.set_ylabel("Jacket duty [kW]\n(+ removes heat)")
    ax_q.set_xlabel("Tank temperature at steady state [°C]")
    ax_q.set_title("D01R: heat the jacket removes (negative = heating)",
                   fontsize=11, loc="left", color=D01R.TEXT_PRIMARY)
    for axis in (ax_x, ax_q):
        D01R._style(axis)
        axis.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    fig.text(0.01, 0.005, "Each point: D01R standalone on its design feed, "
             f"{D01R.NUM_RESIDENCE_TIMES:g} residence times; only the jacket "
             "(and charge) temperature changes. Solubility has no "
             "temperature term in this model.", fontsize=8,
             color=D01R.TEXT_MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 1), h_pad=2.5)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")

    table = OUT_DIR / "temperature_study.csv"
    if args.plot_only:
        rows = load_table(table)
    else:
        rows = []
        for jacket_c in JACKET_TEMPS_C:
            row = run_one(jacket_c)
            rows.append(row)
            print(f"  jacket {jacket_c:>5g} C  tank "
                  f"{row['temp_end_K'] - 273.15:>6.2f} C  G converted "
                  f"{row['conversion']:>7.2%}  duty "
                  f"{row['jacket_duty_W'] / 1e3:>7.2f} kW  "
                  f"({row['wall_s']:.0f} s)", flush=True)
            save_table(rows, table)
    fig = plot(rows)
    path = OUT_DIR / "D01R_temperature_conversion.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved {path} and {table}")


if __name__ == "__main__":
    main()
