"""Vessel sizes for each run: volume, diameter, implied height, jacket area.

Volume: the vessel's steady-state holdup (liquid + crystals) saved in
``flowsheet_streams.json`` (stream_volume.HOLDUP_ROWS). Diameter: the unit's
setting, times the patch in ``run_meta.json``. PharmaPy uses the diameter only
for the jacket area, 4 V / D (no base area). The height is the one implied
for a cylinder, 4 V / (pi D^2). The isothermal dissolvers (D02H, D01H, D02R,
D03R) have no jacket, so for them the diameter changes no result.

    python vessels.py base linear geometric_final
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROWS = {"CR01H": "CR01H out", "CR02H": "CR02H out",
        "D02H": "W02H filtrate", "D01H": "D01H out",
        "CR02R": "CR02R out", "D01R": "D01R out",
        "D02R": "W02R filtrate", "D03R": "D03R product"}
JACKETED = ("CR01H", "CR02H", "CR02R", "D01R")
# Unit setting name for each vessel's diameter, as patched in run_meta.json
DIAMETER_KEY = {"CR01H": "CR01H.REACTOR_DIAMETER",
                "CR02H": "CR02H.REACTOR_DIAMETER",
                "D02H": "D02H.DISSOLVER_DIAMETER",
                "D01H": "D01H.DISSOLVER_DIAMETER",
                "CR02R": "CR02R.VESSEL_DIAMETER",
                "D01R": "D01R.CRYSTALLIZER_DIAMETER",
                "D02R": "D02R.DISSOLVER_DIAMETER",
                "D03R": "D03R.DISSOLVER_DIAMETER"}


def diameters(meta):
    out = {}
    for line in meta["patches"]:
        if " -> " not in line or ": " not in line:
            continue  # coolant settings
        name, values = line.split(": ")
        out[name] = float(values.split(" -> ")[1])
    return {v: out[key] for v, key in DIAMETER_KEY.items()}


def sizes(tag):
    d = HERE / f"results_{tag}"
    meta = json.loads((d / "run_meta.json").read_text())
    streams = json.loads((d / "flowsheet_streams.json").read_text())["streams"]
    diam = diameters(meta)
    rows = []
    for vessel, label in ROWS.items():
        vol_l = streams[label]["holdup_L"]
        v = vol_l / 1e3
        D = diam[vessel]
        rows.append({"run": tag, "k": meta["scale"],
                     "geometry": meta["geometry"], "vessel": vessel,
                     "volume_L": vol_l, "diameter_m": D,
                     "height_m": 4 * v / (math.pi * D ** 2),
                     "jacket_area_m2": 4 * v / D if vessel in JACKETED else "",
                     "area_per_volume_1_m": 4 / D if vessel in JACKETED else "",
                     "T_K": meta["temps_K"][vessel]})
    return rows


def main(tags):
    rows = [r for t in tags for r in sizes(t)]
    with open(HERE / "vessel_sizes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    for r in rows:
        a = (f"{r['jacket_area_m2']:9.4f} {r['area_per_volume_1_m']:7.2f}"
             if r["jacket_area_m2"] != "" else f"{'-':>9} {'-':>7}")
        print(f"{r['run']:<16}{r['vessel']:<7}{r['volume_L']:>10.2f} L"
              f"{r['diameter_m']:>8.3f} m{r['height_m']:>8.3f} m {a}"
              f"{r['T_K']:>8.2f} K")


if __name__ == "__main__":
    main(sys.argv[1:] or ["base", "linear", "geometric_final"])
