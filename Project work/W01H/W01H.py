"""W01H: carousel filter on the CR02H outlet (filter + H wash in one unit).

The unit::

    slurry (F crystals in a B/A liquor, CR02H out) --> W01H --> cake
                                    wash H ------------^    \\--> filtrate
                                                             \\--> wash filtrate

``W01H`` is ``CarouselFilter`` from ``CustomUnitOps/CarouselFilter_Refactored.py``:
an indexing carousel with one chamber per station (filter, wash,
deliquor, discharge), a lumped cake model per chamber, and the mother
liquor and wash filtrate as separate streams. It is the dynamic,
cake-physics counterpart of F01H (filter) + W02H (reslurry wash); F01H and
the flowsheet are unchanged.

Standalone it filters ``DESIGN_FEED``: the CR02H outlet from the full/Coupled
flowsheet (copied from the 2026-12-09 base run; identical to F01H's), with
its real crystal size distribution (``design_feed_csd.json``).

The cake constants (alpha, S_inf, p_th) are estimated from that CSD by
PharmaPy's correlations, and the cloth resistance and porosity are
assumed: none is measured yet. ``python W01H.py`` ends with the data
checklist and the experiments still needed; ``CarouselSizing/
carousel_sizing.py`` sizes the stations and chambers.

Run it with::

    python W01H.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent          # Project work/W01H
SIZING_DIR = HERE.parent / "CarouselSizing"
sys.path.insert(0, str(SIZING_DIR))

import carousel_train as ct  # noqa: E402  (puts CustomUnitOps on the path)
import design_feed  # noqa: E402
from carousel_sizing import (Param, fill_estimates,  # noqa: E402
                             print_checklist, print_missing)

NAME = "W01H"
DESCRIPTION = "carousel filter + H wash on the CR02H outlet"

# ---------------------------------------------------------------- feed
CRYSTAL_SPECIES = ("F",)
SOLVENT_NAME = "B"                              # the slurry liquor's solvent
CRYSTAL_SIZE_GRID = np.arange(1.0, 10002.0, 100.0)   # um (F01H: 20 um step)
CRYSTAL_KV = 1.0

DESIGN_FEED = {  # CR02H out, full/Coupled flowsheet base run 2026-12-09 (same as F01H's 2026-12-02 copy); crystal mean/std summarise design_feed_csd.json
    "temp": 281.12,  # K
    "liquid": {"B": 0.00084663, "A": 0.00014431, "F": 3.0308e-06,
               "C": 8.4191e-08},
    "crystals": {"F": (0.0003643, 2485, 1239)},
}
DESIGN_FEED["csd"] = design_feed.load_csd(HERE / "design_feed_csd.json")
FEED_NOTE = "CR02H out, flowsheet 2026-12-09"

# The mother liquor the wash is meant to remove from the cake.
IMPURITIES = ("A", "B")

# ---------------------------------------------------------------- wash
WASH_SOLVENT = "H"                     # as W02H
WASH_TEMPERATURE = 298.15              # K (the carousel itself is isothermal)
WASH_FLOW = 1.1e-3                     # kg/s (carousel_sizing: 1.08 g/s for 1 % left; W02H uses 0.5)

# ---------------------------------------------------------------- carousel
CYCLE_TIME = 300.0                     # s, stage (index) time
CHAMBER_DIAM = 0.065                   # m (carousel_sizing, 50 mm cake)
STATION_DP = {"filter": 5e4, "wash": 5e4, "deliquor": 8e4}   # Pa
# carousel_sizing's design: 1 filter + 1 wash + 3 deliquor + discharge.
STATIONS = [("filter 1", "filter"), ("wash 1", "wash"),
            ("deliquor 1", "deliquor"), ("deliquor 2", "deliquor"),
            ("deliquor 3", "deliquor"), ("discharge", "discharge")]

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
