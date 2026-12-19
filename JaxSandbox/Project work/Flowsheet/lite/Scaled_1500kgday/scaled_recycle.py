"""Lite recycle flowsheet, scaled up by a factor k (temporary study).

Runs ``lite/Coupled/Flowsheet_recycle.py`` (CVode, Filtrate 1 and wash
recycles on) with every size-dependent setting multiplied by k before the
units are built. No other file is changed; the patches live only in this
process.

Scaled by k (flows, charges, coolant):
  CR01H   Feed A and Feed C flows, 1 L charge volume, coolant flow
  CR02H   A push flow, 1 L charge volume, coolant flow
  D02H    wash H flow, charge mass       (copied from D01H at import)
  D01H    Feed H flow, charge mass
  CR02R   makeup (MAKEUP_SCALE), charge mass, coolant flow (R02R module)
  D01R    Feed B flow, charge mass, coolant flow
  D02R    wash B flow, charge mass
  D03R    Feed L flow, charge mass
Diameters (``--geometry``):
  geometric  D x k^(1/3), the same shape (as R_SIDE_SCALE does). The jacket
             area is 4 V / D, so area per volume falls by k^(1/3).
  linear     D unchanged, so jacket area grows with V: the scaled plant is
             exactly k copies of the base one (a check on the scaling).
Not scaled, because they do not depend on size: filter splits (fractions,
moisture per kg of solid), the exponential transfer law (rate per kg),
reaction and solubility laws (concentrations), recycle caps (ratios).

Run from the PharmaPy environment::

    python scaled_recycle.py --scale 1 --tag base
    python scaled_recycle.py --scale 56.2 --geometry linear --tag linear
    python scaled_recycle.py --scale 56.2 --geometry geometric --tag geometric
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time as clock
from pathlib import Path

from PharmaPy import xp as np  # JAX sandbox: numpy outside a trace

HERE = Path(__file__).resolve().parent          # Flowsheet/lite/Scaled_1500kgday
sys.path.insert(0, str(HERE.parents[1]))        # Project work/Flowsheet
from flowsheet_tiers import load  # noqa: E402
import recycles  # noqa: E402

rc = load("lite", "Coupled", "Flowsheet_recycle")
lite = rc.lite

from Flowsheet_med_sequential import (  # noqa: E402
    CR01H, CR02H, CR02R, D01H, D01R, D02H, D02R, D03R)
R01H = sys.modules["R01H"]
R02R = CR02R.R02R

TARGET_KG_DAY = 1500.0


def apply_scale(k: float, geometry: str) -> list[str]:
    """Patch every size-dependent module setting by k; returns a log."""
    d = k ** (1.0 / 3.0) if geometry == "geometric" else 1.0
    log = []

    def mul(module, name, factor):
        old = getattr(module, name)
        setattr(module, name, old * factor)
        log.append(f"{module.__name__}.{name}: {old:.6g} -> "
                   f"{getattr(module, name):.6g}")

    # H side reactors (CR02H imported CR01H's names, CR01H imported R01H's)
    for m in (R01H, CR01H):
        for name in ("FLOW_A", "FLOW_B", "REACTOR_VOLUME", "COOLANT_MASS_FLOW"):
            mul(m, name, k)
        mul(m, "REACTOR_DIAMETER", d)
    for name in ("FLOW_A_PUSH", "REACTOR_VOLUME", "COOLANT_MASS_FLOW"):
        mul(CR02H, name, k)
    mul(CR02H, "REACTOR_DIAMETER", d)
    # build_reactor's flow_a_push default was bound at definition time
    original = CR02H.build_reactor

    def build_reactor(database_path=CR02H.DEFAULT_DATABASE_PATH,
                      flow_a_push=None, feed=None):
        if flow_a_push is None:
            flow_a_push = CR02H.FLOW_A_PUSH
        return original(database_path, flow_a_push, feed)

    CR02H.build_reactor = build_reactor
    # H side dissolvers (D02H copied D01H's values at import)
    for m in (D01H, D02H):
        mul(m, "H_FLOW", k)
        mul(m, "INITIAL_MASS", k)
        mul(m, "DISSOLVER_DIAMETER", d)
    # R side
    mul(CR02R, "MAKEUP_SCALE", k)
    mul(CR02R, "CHARGE_MASS", k)
    mul(CR02R, "VESSEL_DIAMETER", d)
    mul(R02R, "COOLANT_MASS_FLOW", k)
    mul(D01R, "ANTISOLVENT_FLOW", k)
    mul(D01R, "INITIAL_MASS", k)
    mul(D01R, "COOLANT_MASS_FLOW", k)
    mul(D01R, "CRYSTALLIZER_DIAMETER", d)
    mul(D02R, "B_FLOW", k)
    mul(D02R, "INITIAL_MASS", k)
    mul(D02R, "DISSOLVER_DIAMETER", d)
    mul(D03R, "L_FLOW", k)
    mul(D03R, "INITIAL_MASS", k)
    mul(D03R, "DISSOLVER_DIAMETER", d)
    return log


BUILDERS = {"CR01H": (CR01H, "build_reactor"), "CR02H": (CR02H, "build_reactor"),
            "CR02R": (CR02R, "build_reactor"),
            "D01R": (D01R, "build_crystallizer")}


def set_coolant(temps: dict) -> list[str]:
    """Jacket coolant inlet temperature [K] per vessel, set on the built
    vessel's Utility (the charge temperature is left alone)."""
    log = []
    for unit, temp in temps.items():
        module, name = BUILDERS[unit]
        original = getattr(module, name)

        def build(*a, _original=original, _temp=temp, **kw):
            vessel = _original(*a, **kw)
            vessel.Utility.temp_in = float(_temp)
            return vessel

        setattr(module, name, build)
        log.append(f"{unit} coolant inlet -> {temp:.3f} K")
    return log


def species_flows(item, names) -> dict:
    """{species: kg/s}, liquid + solid."""
    out = {n: float(v) for n, v in zip(names, item.liquid)}
    for n, v in item.solids.items():
        out[n] = out.get(n, 0.0) + float(v)
    return out


def boundary_rows(table, names):
    rows = []
    for side, labels in (("in", recycles.plant_in()),
                         ("out", recycles.plant_out())):
        for label in labels:
            if label not in table:
                print(f"  (no stream '{label}' in the table)")
                continue
            flows = species_flows(table[label], names)
            rows.append({"side": side, "stream": label,
                         **{n: flows.get(n, 0.0) * 3600.0 for n in names}})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--scale", type=float, required=True)
    p.add_argument("--geometry", choices=("geometric", "linear"),
                   default="geometric")
    p.add_argument("--tag", required=True, help="results_<tag>/")
    p.add_argument("--runtime", type=float, default=lite.RUNTIME)
    p.add_argument("--points", type=int, default=lite.REPORT_POINTS)
    p.add_argument("--coolant", action="append", default=[],
                   metavar="UNIT=K", help="jacket coolant inlet T, e.g. "
                   "CR02R=326.7 (CR01H, CR02H, CR02R, D01R)")
    args = p.parse_args()

    log = apply_scale(args.scale, args.geometry)
    log += set_coolant({u: float(t) for u, t in
                        (c.split("=") for c in args.coolant)})
    print(f"Scaled lite recycle: k = {args.scale:.6g}, {args.geometry}, "
          f"{args.runtime / 3600:g} h")
    for line in log:
        print("  " + line)

    names = list(lite.species_names())
    start = clock.time()
    run = rc.run_flowsheet(args.runtime, args.points, True, False)
    wall = clock.time() - start
    table, plain = rc.recycle_table(run)
    recycles.print_recycle_report(table, names, plain, lite.holdups(run))
    print("\nChange over the last 10 % of the run (settled below ~1 %):")
    settling = {u: lite.settling(r) for u, r in run.records.items()}
    for unit, value in settling.items():
        print(f"  {unit:<8}{value:>9.2%}")
    coupling = recycles.feed_coupling(run.cv)
    split = recycles.split_summary(coupling.share_log)
    recycles.print_split(split)

    product = species_flows(table["D03R product"], names)
    de = product["D"] + product["E"]
    print(f"\nD03R product D+E: {de * 1e3:.5f} g/s = {de * 3600:.4f} kg/h "
          f"= {de * 86400:.2f} kg/day (target {TARGET_KG_DAY:g} kg/day)")
    print(f"  D alone {product['D'] * 86400:.2f} kg/day, "
          f"E alone {product['E'] * 86400:.2f} kg/day")
    print("Vessel temperatures at the end [K]:")
    for unit, record in run.records.items():
        print(f"  {unit:<8}{record.final()[0]:>9.2f}")

    out_dir = HERE / f"results_{args.tag}"
    path = rc.save_streams(table, wall, out_dir, "flowsheet_streams.json",
                           split, lite.holdups(run))
    rows = boundary_rows(table, names)
    with open(out_dir / "plant_boundary_kg_h.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["side", "stream", *names])
        w.writeheader()
        w.writerows(rows)
    meta = {"scale": args.scale, "geometry": args.geometry,
            "runtime_s": args.runtime, "wall_s": wall,
            "DE_kg_day": de * 86400, "D_kg_day": product["D"] * 86400,
            "E_kg_day": product["E"] * 86400, "settling": settling,
            "temps_K": {u: float(r.final()[0])
                        for u, r in run.records.items()},
            "patches": log}
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"\nSaved {path} and plant_boundary_kg_h.csv ({wall / 60:.2f} min)")


if __name__ == "__main__":
    main()
