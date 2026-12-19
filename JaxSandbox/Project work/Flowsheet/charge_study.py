"""Charge study: the A/B mix of the CR01H and CR02H 1 L charges against the
Filtrate 1 purge and the F that crystallizes right at start-up, on the lite
recycle flowsheet (lite/Coupled/Flowsheet_recycle.py).

Both crystallizers start full of their charge (``CR01H.CHARGE_COMPOSITION``,
``CR02H.CHARGE_COMPOSITION``; {} = pure B). The charges flush into Filtrate 1
over the first hour, and the recycle to CR01H takes only the share of
Filtrate 1 that keeps every species within Feed A; the rest is purged. A in
the charge lowers F's solubility (CR01H's correlation falls with [A]), so it
also sets how much F crystallizes in the first minutes.

Two degrees of freedom: the A mass fraction of each charge (the rest B, the
volume held at REACTOR_VOLUME). Each point records
- ``purged_kg``: Filtrate 1 purged over the run;
- ``F_early_g``: F crystallized in CR01H + CR02H by ``EARLY_S`` (crystals held
  in both vessels plus those CR02H has discharged), with the history to
  ``HISTORY_S`` for plotting.

Run from an activated environment (each point is one lite solve, ~5 min)::

    conda activate PharmaPy
    python charge_study.py --xa1 0.1 --xa2 0.2   # one point -> row JSON
    python charge_study.py --plot                # table, figures, optimum

Rows and figures go to ``lite/Coupled/results_charge_study/``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time as clock
import warnings
from pathlib import Path

from PharmaPy import xp as np  # JAX sandbox: numpy outside a trace

HERE = Path(__file__).resolve().parent            # Project work/Flowsheet
sys.path.insert(0, str(HERE))
from flowsheet_tiers import load  # noqa: E402
import recycles  # noqa: E402

KEY_STREAMS = ("Feed A makeup", "Filtrate 1", "F01H cake", "W02H cake",
               "D03R product", "CR02H out")
POINTS = 2881            # 20 s spacing over the lite run, to resolve start-up
EARLY_S = 300.0          # "immediate" crystallization: the first 5 min
HISTORY_S = 1800.0       # history kept for the figure
OUT = HERE / "lite" / "Coupled" / "results_charge_study"


def tag(xa1: float, xa2: float) -> str:
    return f"cr01h{xa1:g}_cr02h{xa2:g}"


def f_crystallized(run, names) -> tuple[np.ndarray, np.ndarray]:
    """(time [s], F crystallized in CR01H + CR02H so far [kg])."""
    j = names.index("F")
    out = {}
    for unit in ("CR01H", "CR02H"):
        r = run.vessels[unit].result
        out[unit] = (np.ravel(r.time).astype(float),
                     np.atleast_2d(r.mass_j_solid0)[:, j].astype(float))
    time = out["CR02H"][0]
    held = out["CR01H"][1] + out["CR02H"][1]
    leaving = run.records["CR02H"].solid[:, j]
    left = np.concatenate([[0.0], np.cumsum(
        0.5 * (leaving[1:] + leaving[:-1]) * np.diff(time))])
    return time, held + left


def f_crystallized_cr01h(run, names) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(time [s], F crystallized in CR01H so far [kg], F crystals held in
    CR01H [kg]): held plus what CR01H has discharged to CR02H."""
    j = names.index("F")
    r = run.vessels["CR01H"].result
    time = np.ravel(r.time).astype(float)
    held = np.atleast_2d(r.mass_j_solid0)[:, j].astype(float)
    leaving = run.records["CR01H"].solid[:, j]
    left = np.concatenate([[0.0], np.cumsum(
        0.5 * (leaving[1:] + leaving[:-1]) * np.diff(time))])
    return time, held + left, held


def run_point(xa1: float, xa2: float, runtime: float | None) -> dict:
    rec = load("lite", "Coupled", "Flowsheet_recycle")
    cr01h, cr02h = sys.modules["CR01H"], sys.modules["CR02H"]
    cr01h.CHARGE_COMPOSITION = {"A": xa1} if xa1 > 0 else {}
    cr02h.CHARGE_COMPOSITION = {"A": xa2} if xa2 > 0 else {}
    start = clock.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run = rec.run_flowsheet(runtime or rec.lite.RUNTIME, POINTS)
    wall = clock.time() - start
    feed = run.vessels["CR01H"].inlet_connections[0].stream
    coupling = (feed.Phases[0].DynamicInlet if hasattr(feed, "Phases")
                else feed.DynamicInlet)
    split = recycles.split_summary(coupling.share_log)
    table, _ = rec.recycle_table(run)
    names = list(rec.lite.species_names())
    time, formed = f_crystallized(run, names)
    keep = time <= HISTORY_S
    t1, f1, held1 = f_crystallized_cr01h(run, names)
    row = {"xa1": xa1, "xa2": xa2, "wall_s": wall, **split,
           "F_early_g": 1e3 * float(np.interp(EARLY_S, time, formed)),
           "F_2min_g": 1e3 * float(np.interp(120.0, time, formed)),
           "F_10min_g": 1e3 * float(np.interp(600.0, time, formed)),
           **{f"{name} [g/s]": 1e3 * recycles.total(table[name])
              for name in KEY_STREAMS if name in table},
           "CR01H charge [kg]": float(np.sum(
               cr01h.build_reactor(rec.lite.DB_PATH).Phases[0].mass)),
           "CR02H charge [kg]": float(np.sum(
               cr02h.build_reactor().Phases[0].mass)),
           **{f"CR01H_F_{m}min_g": 1e3 * float(np.interp(60.0 * m, t1, f1))
              for m in (2, 5, 10, 30, 60)},
           "CR01H_held_peak_g": 1e3 * float(held1[t1 <= 3600.0].max()),
           "CR01H_held_end_g": 1e3 * float(held1[-1]),
           "history_t_s": time[keep].tolist(),
           "history_CR01H_F_g": (1e3 * np.interp(time[keep], t1, f1)).tolist(),
           "history_F_g": (1e3 * formed[keep]).tolist()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"row_{tag(xa1, xa2)}.json").write_text(json.dumps(row))
    recycles.plot_split(coupling.share_log,
                        OUT / f"filtrate1_split_{tag(xa1, xa2)}.png")
    return row


# ------------------------------------------------------------- analysis
def load_rows() -> list[dict]:
    rows = [json.loads(p.read_text()) for p in OUT.glob("row_cr01h*.json")]
    return sorted(rows, key=lambda r: (r["xa1"], r["xa2"]))


def save_table(rows, path):
    fields = [k for k in dict.fromkeys(k for r in rows for k in r)
              if not k.startswith("history")]
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def pareto(rows) -> list[dict]:
    """Points no other point beats on both purge and early F."""
    front = [r for r in rows if not any(
        o["purged_kg"] <= r["purged_kg"] and o["F_early_g"] <= r["F_early_g"]
        and (o["purged_kg"] < r["purged_kg"] or o["F_early_g"] < r["F_early_g"])
        for o in rows)]
    return sorted(front, key=lambda r: r["purged_kg"])


PURGE_TOL = 0.05  # a point within 5 % of the lowest purge counts as "lowest"


def knee(rows, front) -> dict:
    """Purge first, early F second: of the points whose purge is within
    PURGE_TOL of the lowest, the one with the least early F."""
    low = min(r["purged_kg"] for r in rows) * (1.0 + PURGE_TOL)
    return min((r for r in rows if r["purged_kg"] <= low),
               key=lambda r: r["F_early_g"])


def _style(ax, ink, muted, grid):
    ax.grid(color=grid, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(muted)
    ax.tick_params(colors=muted, labelcolor=ink)


def plot(rows, path_maps, path_front):
    import matplotlib.pyplot as plt
    ink, muted, grid = "#1f1f1f", "#6b6b6b", "#e4e4e4"
    xa1 = sorted({r["xa1"] for r in rows})
    xa2 = sorted({r["xa2"] for r in rows})
    grid_of = {(r["xa1"], r["xa2"]): r for r in rows}

    def field(key):
        z = np.full((len(xa2), len(xa1)), np.nan)
        for i, b in enumerate(xa2):
            for k, a in enumerate(xa1):
                if (a, b) in grid_of:
                    z[i, k] = grid_of[(a, b)][key]
        return z

    front = pareto(rows)
    best = knee(rows, front)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, key, title, unit, cmap in (
            (axes[0], "purged_kg", "Filtrate 1 purged over the run", "kg",
             "Blues"),
            (axes[1], "F_early_g", f"F crystallized in the first "
             f"{EARLY_S / 60:g} min (CR01H + CR02H)", "g", "Oranges")):
        z = field(key)
        mesh = ax.pcolormesh(xa1, xa2, z, cmap=cmap, shading="nearest")
        for i, b in enumerate(xa2):
            for k, a in enumerate(xa1):
                if np.isfinite(z[i, k]):
                    shade = (z[i, k] - np.nanmin(z)) / (np.ptp(z[np.isfinite(z)]) or 1)
                    ax.text(a, b, f"{z[i, k]:.3g}", ha="center", va="center",
                            fontsize=7, color="white" if shade > 0.6 else ink)
        ax.plot(best["xa1"], best["xa2"], marker="s", ms=17, mfc="none",
                mec=ink, mew=1.6)
        bar = fig.colorbar(mesh, ax=ax)
        bar.set_label(unit, color=ink)
        ax.set_xticks(xa1)
        ax.set_yticks(xa2)
        ax.set_xlabel("A mass fraction of the CR01H charge (rest B)", color=ink)
        ax.set_ylabel("A mass fraction of the CR02H charge (rest B)", color=ink)
        ax.set_title(title, loc="left", color=ink, fontsize=10)
        ax.tick_params(colors=muted, labelcolor=ink, labelsize=8)
    fig.tight_layout()
    fig.savefig(path_maps, dpi=150)
    plt.close(fig)

    blue, orange, grey = "#2a6fdb", "#d9822b", "#b5b5b5"
    fig, (ax_f, ax_h) = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax in (ax_f, ax_h):
        _style(ax, ink, muted, grid)
    ax_f.scatter([r["purged_kg"] for r in rows], [r["F_early_g"] for r in rows],
                 s=36, color=grey, edgecolor="white", lw=1.2,
                 label="grid point", zorder=2)
    ax_f.plot([r["purged_kg"] for r in front], [r["F_early_g"] for r in front],
              color=blue, lw=2, marker="o", ms=7, mec="white", mew=2,
              label="trade-off front", zorder=3)
    base = grid_of.get((0.0, 0.0))
    for r, text in ((base, "pure B in both (old)"), (best, "chosen")):
        if r is None:
            continue
        ax_f.annotate(f"{text}\nCR01H {r['xa1']:g}, CR02H {r['xa2']:g}",
                      (r["purged_kg"], r["F_early_g"]), xytext=(10, 6),
                      textcoords="offset points", fontsize=8, color=ink)
    ax_f.set_xlabel("Filtrate 1 purged over the run [kg]", color=ink)
    ax_f.set_ylabel(f"F crystallized in the first {EARLY_S / 60:g} min [g]",
                    color=ink)
    ax_f.set_title("Purge against early F crystallization", loc="left",
                   color=ink, fontsize=10)
    ax_f.legend(frameon=False, fontsize=8)
    for r, color, text in ((base, grey, "pure B in both (old)"),
                           (best, blue, "chosen")):
        if r is None:
            continue
        ax_h.plot(np.array(r["history_t_s"]) / 60, r["history_F_g"],
                  color=color, lw=2,
                  label=f"{text}: CR01H {r['xa1']:g}, CR02H {r['xa2']:g}")
    ax_h.axvline(EARLY_S / 60, color=muted, lw=1, ls="--")
    ax_h.set_xlabel("Time from start-up [min]", color=ink)
    ax_h.set_ylabel("F crystallized in CR01H + CR02H [g]", color=ink)
    ax_h.set_title("Start-up F crystallization", loc="left", color=ink,
                   fontsize=10)
    ax_h.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path_front, dpi=150)
    plt.close(fig)
    return front, best


def plot_cr01h(rows, path):
    """Purge against F crystallized in CR01H alone, over the first 10 and
    60 min, each panel with its own trade-off front."""
    import matplotlib.pyplot as plt
    ink, muted, grid = "#1f1f1f", "#6b6b6b", "#e4e4e4"
    blue, grey = "#2a6fdb", "#b5b5b5"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, key, minutes in ((axes[0], "CR01H_F_10min_g", 10),
                             (axes[1], "CR01H_F_60min_g", 60)):
        _style(ax, ink, muted, grid)
        p = np.array([r["purged_kg"] for r in rows])
        f = np.array([r[key] for r in rows])
        front = sorted((r for r in rows if not any(
            o["purged_kg"] <= r["purged_kg"] and o[key] <= r[key]
            and (o["purged_kg"] < r["purged_kg"] or o[key] < r[key])
            for o in rows)), key=lambda r: r["purged_kg"])
        ax.scatter(p, f, s=36, color=grey, edgecolor="white", lw=1.2,
                   zorder=2, label="grid point")
        ax.plot([r["purged_kg"] for r in front], [r[key] for r in front],
                color=blue, lw=2, marker="o", ms=7, mec="white", mew=2,
                zorder=3, label="trade-off front")
        for r in front:
            ax.annotate(f"{r['xa1']:g}/{r['xa2']:g}",
                        (r["purged_kg"], r[key]), xytext=(6, 4),
                        textcoords="offset points", fontsize=7.5, color=ink)
        ax.set_xlabel("Filtrate 1 purged over the run [kg]", color=ink)
        ax.set_ylabel(f"F crystallized in CR01H, first {minutes} min [g]",
                      color=ink)
        ax.set_title(f"CR01H crystallization, first {minutes} min "
                     "(labels: CR01H/CR02H A)", loc="left", color=ink,
                     fontsize=10)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--xa1", type=float, help="A fraction, CR01H charge")
    parser.add_argument("--xa2", type=float, help="A fraction, CR02H charge")
    parser.add_argument("--runtime", type=float, default=None)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    if args.xa1 is not None or args.xa2 is not None:
        row = run_point(args.xa1 or 0.0, args.xa2 or 0.0, args.runtime)
        print({k: v for k, v in row.items() if not k.startswith("history")})
    if args.plot:
        rows = load_rows()
        save_table(rows, OUT / "charge_study.csv")
        front, best = plot(rows, OUT / "charge_study_maps.png",
                           OUT / "charge_study_front.png")
        if all("CR01H_F_60min_g" in r for r in rows):
            plot_cr01h(rows, OUT / "charge_study_cr01h.png")
        for r in rows:
            print(f"CR01H {r['xa1']:5.3g} CR02H {r['xa2']:5.3g}: purged "
                  f"{r['purged_kg']:.4g} kg until {r['purge_until_h']:.2f} h, "
                  f"F 2/5/10 min {r['F_2min_g']:.3g}/{r['F_early_g']:.3g}/"
                  f"{r['F_10min_g']:.3g} g, D03R "
                  f"{r.get('D03R product [g/s]', float('nan')):.4f} g/s")
        print("front:", [(r["xa1"], r["xa2"]) for r in front])
        print("chosen:", best["xa1"], best["xa2"], best["purged_kg"],
              best["F_early_g"])


if __name__ == "__main__":
    main()
