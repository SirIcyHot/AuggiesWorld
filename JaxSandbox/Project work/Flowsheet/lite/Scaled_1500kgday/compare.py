"""Plant boundary at 1500 kg/day of D+E: simulated vs the linear ratio.

Reads results_base/ (k = 1) and a scaled run (results_<tag>/), and writes
``boundary_<tag>.csv`` (per stream and species, kg/h) and
``boundary_<tag>_by_species.csv`` (plant totals per species, kg/h), with
the base run times k (the linear prediction) and the % difference.

    python compare.py geometric_final
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_run(tag):
    d = HERE / f"results_{tag}"
    meta = json.loads((d / "run_meta.json").read_text())
    with open(d / "plant_boundary_kg_h.csv") as f:
        rows = list(csv.DictReader(f))
    return meta, rows


def pct(sim, pred):
    return (sim - pred) / pred * 100 if abs(pred) > 1e-12 else float("nan")


def main(tag):
    base_meta, base_rows = load_run("base")
    meta, rows = load_run(tag)
    k = meta["scale"] / base_meta["scale"]
    species = [c for c in rows[0] if c not in ("side", "stream")]
    base = {(r["side"], r["stream"]): r for r in base_rows}

    detail, totals = [], {}
    for r in rows:
        key = (r["side"], r["stream"])
        b = base[key]
        for s in species:
            sim, pred = float(r[s]), float(b[s]) * k
            if abs(sim) < 1e-9 and abs(pred) < 1e-9:
                continue
            detail.append({"side": r["side"], "stream": r["stream"],
                           "compound": s, "base_kg_h": float(b[s]),
                           "linear_kg_h": pred, "simulated_kg_h": sim,
                           "diff_pct": pct(sim, pred)})
            t = totals.setdefault((r["side"], s), [0.0, 0.0, 0.0])
            t[0] += float(b[s]); t[1] += pred; t[2] += sim

    with open(HERE / f"boundary_{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(detail[0]))
        w.writeheader(); w.writerows(detail)
    by_species = [{"side": side, "compound": s, "base_kg_h": t[0],
                   "linear_kg_h": t[1], "simulated_kg_h": t[2],
                   "diff_pct": pct(t[2], t[1])}
                  for (side, s), t in sorted(totals.items())]
    with open(HERE / f"boundary_{tag}_by_species.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(by_species[0]))
        w.writeheader(); w.writerows(by_species)

    print(f"k = {k:.5g} ({meta['geometry']}); D+E {meta['DE_kg_day']:.2f} "
          f"kg/day (base {base_meta['DE_kg_day']:.3f})")
    print(f"\n{'side':<4} {'compound':<8}{'base':>12}{'linear':>12}"
          f"{'simulated':>12}{'diff %':>9}   [kg/h]")
    for r in by_species:
        print(f"{r['side']:<4} {r['compound']:<8}{r['base_kg_h']:>12.5g}"
              f"{r['linear_kg_h']:>12.5g}{r['simulated_kg_h']:>12.5g}"
              f"{r['diff_pct']:>9.2f}")
    tin = sum(r["simulated_kg_h"] for r in by_species if r["side"] == "in")
    tout = sum(r["simulated_kg_h"] for r in by_species if r["side"] == "out")
    print(f"\nPlant in {tin:.4f} kg/h, out {tout:.4f} kg/h, gap "
          f"{(tin - tout) / tin:.3%}")
    worst = max(detail, key=lambda r: abs(r["diff_pct"])
                if r["diff_pct"] == r["diff_pct"] else 0)
    print(f"Largest stream/compound difference: {worst['stream']} "
          f"{worst['compound']} {worst['diff_pct']:+.2f} %")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "geometric")
