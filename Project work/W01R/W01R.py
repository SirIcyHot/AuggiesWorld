"""W01R: carousel filter on the D01R outlet (filter + B wash in one unit).

The unit::

    slurry (D, E, J crystals in a B/H/A liquor, D01R out) --> W01R --> cake
                                           wash B ------------^    \\--> filtrate
                                                                    \\--> wash filtrate

``W01R`` is ``CarouselFilter`` from ``CustomUnitOps/CarouselFilter_Refactored.py``:
an indexing carousel with one chamber per station (filter, wash,
deliquor, discharge), a lumped cake model per chamber, and the mother
liquor and wash filtrate as separate streams. It is the dynamic,
cake-physics counterpart of F01R (filter) + W02R (reslurry wash); F01R and
the flowsheet are unchanged.

The carousel carries one solid, so the D, E and J crystals travel as one
mixed population, as in F01R (number flows add cell by cell, density is
total mass / total crystal volume; mass by species is exact).

Standalone it filters ``DESIGN_FEED``: the D01R outlet from the full/Coupled
flowsheet base run of 2026-12-09, with D01R at 60 C (F01R still carries the
2026-12-02, 20 C outlet). The size distribution (``design_feed_csd.json``)
is F01R's 2026-12-02 one: the model's crystallization kinetics have no
temperature term, so the crystal mass flows match to 0.3 %.

The feed is only ~0.9 wt% solids: the chambers are sized by the liquid
volume per charge, not by the cake, and the cakes are thin. See the sizing
warnings in ``CarouselSizing/carousel_sizing.py``.

The cake constants (alpha, S_inf, p_th) are estimated from the CSD by
PharmaPy's correlations, and the cloth resistance and porosity are
assumed: none is measured yet. ``python W01R.py`` ends with the data
checklist and the experiments still needed.

Run it with::

    python W01R.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent          # Project work/W01R
SIZING_DIR = HERE.parent / "CarouselSizing"
sys.path.insert(0, str(SIZING_DIR))

import carousel_train as ct  # noqa: E402  (puts CustomUnitOps on the path)
import design_feed  # noqa: E402
from carousel_sizing import (Param, fill_estimates,  # noqa: E402
                             print_checklist, print_missing)

NAME = "W01R"
DESCRIPTION = "carousel filter + B wash on the D01R outlet"

# ---------------------------------------------------------------- feed
CRYSTAL_SPECIES = ("D", "E", "J")     # carried as one mixed solid
SOLVENT_NAME = "B"                              # the slurry liquor's solvent
CRYSTAL_SIZE_GRID = np.arange(1.0, 2002.0, 20.0)     # um (as F01R)
CRYSTAL_KV = 1.0

DESIGN_FEED = {  # D01R out, full/Coupled flowsheet base run 2026-12-09 (D01R at 60 C); crystal mean/std from F01R's 2026-12-02 summary of design_feed_csd.json
    "temp": 334.70,  # K
    "liquid": {"B": 0.018673, "H": 0.015053, "A": 0.0034896,
               "I": 0.0011989, "G": 0.00026651, "J": 2.7711e-05,
               "F": 1.0242e-06, "D": 7.6812e-07, "E": 5.4296e-07,
               "C": 6.0149e-10},
    "crystals": {"D": (0.00011897, 385, 191), "E": (0.00022339, 431, 214),
                 "J": (3.7816e-09, 306, 158)},
}
DESIGN_FEED["csd"] = design_feed.load_csd(HERE / "design_feed_csd.json")
FEED_NOTE = "D01R out (60 C), flowsheet 2026-12-09"

# The mother liquor the wash is meant to remove from the cake.
IMPURITIES = ("A", "G", "H", "I")

# ---------------------------------------------------------------- wash
WASH_SOLVENT = "B"                     # as W02R
WASH_TEMPERATURE = 298.15              # K (the carousel itself is isothermal)
WASH_FLOW = 0.5e-3                     # kg/s, W02R's B flow

# ---------------------------------------------------------------- carousel
CYCLE_TIME = 300.0                     # s, stage (index) time
CHAMBER_DIAM = 0.22                    # m (set by the liquid per charge)
STATION_DP = {"filter": 5e4, "wash": 5e4, "deliquor": 8e4}   # Pa
# carousel_sizing's design: 1 filter + 1 wash + 1 deliquor + discharge.
STATIONS = [("filter 1", "filter"), ("wash 1", "wash"),
            ("deliquor 1", "deliquor"), ("discharge", "discharge")]

# Cake constants. None: estimated per charge from its CSD (PharmaPy
# CakePhysics). Replace with E1 / E2 results when measured.
ALPHA = None                           # m/kg
RESIST_MEDIUM = 1e10                   # 1/m
POROSITY = 0.4                         # -
SAT_INF = None                         # -
P_THRESH = None                        # Pa

# Specs and equipment limits for sizing (placeholders until decided).
SPEC = {"target_lod": 0.10, "impurity_remaining": 0.01}
EQUIPMENT = {"cycle_time": CYCLE_TIME}


def cake_params() -> dict:
    def est(value, unit, label):
        return Param(value, unit, "estimated" if value is None else
                     "measured", label,
                     "PharmaPy correlation on the CSD" if value is None
                     else "")
    return {
        "alpha": est(ALPHA, "m/kg", "Specific cake resistance alpha"),
        "resist_medium": Param(RESIST_MEDIUM, "1/m", "assumed",
                               "Cloth resistance R_m"),
        "porosity": Param(POROSITY, "-", "assumed", "Cake porosity eps"),
        "sat_inf": est(SAT_INF, "-", "Irreducible saturation S_inf"),
        "p_thresh": est(P_THRESH, "Pa", "Threshold pressure p_th"),
    }


# ---------------------------------------------------------------- builders
def design_flow():
    return ct.feed_flow(DESIGN_FEED, SOLVENT_NAME, CRYSTAL_SIZE_GRID,
                        CRYSTAL_KV, CRYSTAL_SPECIES)


def build(stations=None, chamber_diam=CHAMBER_DIAM, cycle_time=CYCLE_TIME,
          wash_flow=WASH_FLOW, flow=None):
    flow = design_flow() if flow is None else flow
    stations = stations or ct.build_stations(STATIONS, STATION_DP)
    return ct.build_carousel(
        flow, stations, chamber_diam, cycle_time,
        wash_solvent=WASH_SOLVENT, wash_flow=wash_flow,
        wash_temp=WASH_TEMPERATURE, alpha=ALPHA,
        resist_medium=RESIST_MEDIUM, porosity=POROSITY, sat_inf=SAT_INF,
        p_thresh=P_THRESH)


def run_unit(**kwargs):
    """Build and run the carousel to periodic steady state."""
    return ct.run_to_steady_state(build(**kwargs))


# ---------------------------------------------------------------- sizing hooks
def sizing_inputs() -> dict:
    return ct.standard_inputs(design_flow(), FEED_NOTE, WASH_SOLVENT,
                              WASH_TEMPERATURE, cake_params(),
                              equipment=EQUIPMENT, spec=SPEC)


def sizing_csd():
    return ct.sizing_csd(design_flow())


def verify_sizing(res):
    return ct.verify(sys.modules[__name__], res, sizing_inputs())


if __name__ == "__main__":
    flow = design_flow()
    carousel = run_unit(flow=flow)
    ss = ct.print_report(f"{NAME} - {DESCRIPTION}", carousel, flow,
                         IMPURITIES, WASH_SOLVENT, WASH_FLOW)
    path = ct.save_plot(carousel, HERE / "results" / f"{NAME}_profiles.png")
    print(f"\n  Plot: {path}")
    p = fill_estimates(sizing_inputs(), *ss["constants"])
    print_checklist(NAME, p)
    print_missing(NAME, p)
