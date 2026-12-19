"""Compare a tier's recycle flowsheet with its base flowsheet.

The base flowsheet keeps its own name and files: ``Flowsheet.py`` in each
tier is the plant without recycles, ``Flowsheet_recycle.py`` the same plant
with the recycle streams of ``recycles.py``. This script reads the streams
each one saved at the final time (no solve) and shows how the base run
(no recycle) differs from the recycle run, stream by stream and species by
species: every change is base - recycle, relative to the recycle run.

    tier   base streams (Flowsheet.py)                       recycle streams
    lite   lite/Coupled/results/flowsheet_lite_concurrent_streams.json
                                                       lite/Coupled/results_recycle/flowsheet_streams.json
    full   full/Coupled/results/flowsheet_map_cache.json      full/Coupled/results_recycle/flowsheet_streams.json

Refresh the base streams by running the base script (lite) or
``flowsheet_visual.py --solve --model full`` (full), and the recycle streams
by running ``Flowsheet_recycle.py``.

Streams the recycle renames are paired with the base stream they replace
(Feed A makeup <-> Feed A); streams only one run has (the recycle, the purge,
the wash filtrate splits) are listed as such.

Run it with::

    python compare_recycle.py --tier lite
    python compare_recycle.py --tier full

Results go to ``<tier>/Coupled/results_recycle/``:
``recycle_vs_base.png`` and ``recycle_vs_base.csv``.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from PharmaPy import xp as np  # JAX sandbox: numpy outside a trace

HERE = Path(__file__).resolve().parent  # Project work/Flowsheet

TIERS = {
    "lite": (HERE / "lite/Coupled/results/flowsheet_lite_concurrent_streams.json",
             HERE / "lite/Coupled/results_recycle/flowsheet_streams.json",
             "lite/Coupled/Flowsheet.py", "lite/Coupled/Flowsheet_recycle.py"),
    "full": (HERE / "full/Coupled/results/flowsheet_map_cache.json",
             HERE / "full/Coupled/results_recycle/flowsheet_streams.json",
             "full/Coupled/Flowsheet.py", "full/Coupled/Flowsheet_recycle.py"),
}
# Recycle stream -> the base stream it replaces.
RENAMED = {"Feed A makeup": "Feed A"}

TEXT_PRIMARY, TEXT_MUTED, GRID = "#0b0b0b", "#52514e", "#e5e4e0"
UP, DOWN = "#2a78d6", "#eb6834"  # more / less in the base run
OFF_SCALE = 0.2  # streams changing by more than this are noted, not drawn


def load(path: Path) -> dict:
    return json.loads(path.read_text())["streams"]


def total(stream) -> float:
    return sum(stream["liquid"].values()) + sum(
        stream.get("solid", {}).values())


def species(stream) -> dict:
    out = dict(stream["liquid"])
    for name, mass in stream.get("solid", {}).items():
        out[f"{name} (s)"] = out.get(f"{name} (s)", 0.0) + mass
    return out


def pairs(base, recycle):
    """[(label, base stream or None, recycle stream or None)] in the
    recycle run's order, base-only streams last."""
    rows, used = [], set()
    for label, stream in recycle.items():
        base_label = RENAMED.get(label, label)
        rows.append((label, base.get(base_label), stream))
        if base_label in base:
            used.add(base_label)
    rows += [(label, stream, None) for label, stream in base.items()
             if label not in used]
    return rows


def rel(new, old):
    return (new - old) / old if old > 1e-12 else np.nan


def print_table(rows, base_name, recycle_name):
    print(f"\n{base_name} (base) against {recycle_name} (recycle), final "
          "time [g/s]; change = (base - recycle) / recycle")
    print(f"  {'stream':<24}{'recycle':>11}{'base':>11}{'change':>10}  "
          "largest species changes (base - recycle)")
    for label, old, new in rows:
        if old is None or new is None:
            only = "recycle run only" if old is None else "base run only"
            value = total(new if old is None else old) * 1e3
            print(f"  {label:<24}{f'{value:11.4f}' if old is None else '':>11}"
                  f"{'' if old is None else f'{value:11.4f}':>11}"
                  f"{'':>10}  ({only})")
            continue
        a, b = species(old), species(new)
        changes = sorted(((abs(a.get(n, 0) - b.get(n, 0)), n,
                           a.get(n, 0) - b.get(n, 0))
                          for n in set(a) | set(b)), reverse=True)[:3]
        text = ", ".join(f"{n} {d * 1e3:+.3g}" for size, n, d in changes
                         if size > 1e-9)
        change = rel(total(old), total(new))
        print(f"  {label:<24}{total(new) * 1e3:>11.4f}"
              f"{total(old) * 1e3:>11.4f}{change:>10.2%}  {text}")


def save_csv(rows, path):
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["stream", "species", "recycle_g_s", "base_g_s",
                         "base_minus_recycle_g_s",
                         "relative_to_recycle"])
        for label, old, new in rows:
            a = species(old) if old else {}
            b = species(new) if new else {}
            for name in sorted(set(a) | set(b)):
                x, y = a.get(name, 0.0), b.get(name, 0.0)
                writer.writerow([label, name, f"{y * 1e3:.6g}",
                                 f"{x * 1e3:.6g}", f"{(x - y) * 1e3:.6g}",
                                 "" if y <= 1e-12 else f"{(x - y) / y:.6g}"])
            writer.writerow([label, "total",
                             f"{total(new) * 1e3:.6g}" if new else "",
                             f"{total(old) * 1e3:.6g}" if old else "",
                             "", ""])


def plot(rows, base_name, recycle_name, tier):
    """Relative change of each shared stream's total flow, plus the streams
    only one run has."""
    import matplotlib.pyplot as plt

    # (label, change of the base run relative to the recycle run,
    #  recycle flow, base flow)
    shared = [(label, rel(total(old), total(new)), total(new), total(old))
              for label, old, new in rows if old and new]
    only = [(label, total(new or old), old is None)
            for label, old, new in rows if not (old and new)]
    shared = [s for s in shared if np.isfinite(s[1])]
    # The fresh feed the recycle replaces changes ~10x, the rest of the
    # plant by ~1 %: those are noted above the chart, off its scale.
    off_scale = [s for s in shared if abs(s[1]) > OFF_SCALE]
    shared = [s for s in shared if abs(s[1]) <= OFF_SCALE]

    height = 0.34 * len(shared) + 1.6
    fig, ax = plt.subplots(figsize=(10, height))
    y = np.arange(len(shared))[::-1]
    values = np.array([s[1] for s in shared]) * 100.0
    ax.barh(y, values, height=0.62, color=[UP if v >= 0 else DOWN
                                           for v in values],
            edgecolor="white", linewidth=2)
    ax.axvline(0, color=TEXT_MUTED, lw=1)
    ax.set_yticks(y, [s[0] for s in shared], fontsize=9, color=TEXT_PRIMARY)
    span = max(abs(values).max(), 1.0)
    for yi, (label, change, old, new) in zip(y, shared):
        text = f"{change:+.2%}  ({old * 1e3:.4g} → {new * 1e3:.4g} g/s)"
        ax.text(change * 100 + (0.02 if change >= 0 else -0.02) * span, yi,
                text, va="center", ha="left" if change >= 0 else "right",
                fontsize=8, color=TEXT_PRIMARY)
    ax.set_xlim(-1.9 * span, 1.9 * span)
    ax.set_xlabel("Change in total mass flow, base run relative to the "
                  "recycle run [%]", color=TEXT_PRIMARY)
    ax.grid(True, axis="x", color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    title = (f"{tier}: base {base_name} relative to recycle {recycle_name}, "
             "t = 16 h\n(recycle → base g/s; change = (base - recycle) / "
             "recycle)")
    if off_scale:
        title += "\nOff scale: " + ", ".join(
            f"{label} {change:+.1%} ({old * 1e3:.4g} → {new * 1e3:.4g} "
            "g/s)" for label, change, old, new in off_scale) + \
            " (Feed A makeup paired with the base Feed A)"
    ax.set_title(title, loc="left", fontsize=11, color=TEXT_PRIMARY)
    if only:
        note = "Only in the recycle run: " + ", ".join(
            f"{label} {flow * 1e3:.4g} g/s" for label, flow, rec in only if rec)
        base_only = [f"{label} {flow * 1e3:.4g} g/s"
                     for label, flow, rec in only if not rec]
        if base_only:
            note += ".  Only in the base run: " + ", ".join(base_only)
        fig.text(0.01, 0.005, note, fontsize=8, color=TEXT_MUTED, wrap=True)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tier", choices=list(TIERS), default="lite")
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")

    base_path, recycle_path, base_name, recycle_name = TIERS[args.tier]
    rows = pairs(load(base_path), load(recycle_path))
    print_table(rows, base_name, recycle_name)
    out_dir = recycle_path.parent
    save_csv(rows, out_dir / "recycle_vs_base.csv")
    fig = plot(rows, base_name, recycle_name, args.tier)
    fig.savefig(out_dir / "recycle_vs_base.png", dpi=150,
                bbox_inches="tight")
    print(f"\nSaved {out_dir / 'recycle_vs_base.png'} and "
          f"{out_dir / 'recycle_vs_base.csv'}")


if __name__ == "__main__":
    main()
