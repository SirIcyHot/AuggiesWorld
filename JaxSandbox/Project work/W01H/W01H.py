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

from PharmaPy import xp as np  # JAX sandbox: numpy outside a trace

HERE = Path(__file__).resolve().parent          # Project work/W01H
SIZING_DIR = HERE.parent / "CarouselSizing"
sys.path.insert(0, str(SIZING_DIR))

import carousel_train as ct  # noqa: E402  (puts CustomUnitOps on the path)
import design_feed  # noqa: E402
from carousel_sizing import (Param, fill_estimates,  # noqa: E402
                             print_checklist, print_missing)
import design_specs as ds  # noqa: E402  (Project work/design_specs.py)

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
WASH_FLOW = 1.62e-3                    # kg/s (carousel_sizing: 1.62 g/s for B left 1e-3; W02H uses 0.5)

# ---------------------------------------------------------------- carousel
CYCLE_TIME = 300.0                     # s, stage (index) time
CHAMBER_DIAM = 0.065                   # m (carousel_sizing, 50 mm cake)
STATION_DP = {"filter": 5e4, "wash": 5e4, "deliquor": 8e4,
              "dry": 8e4}                                     # Pa
# carousel_sizing's design: 1 filter + 1 wash + 1 deliquor + discharge
# (the H wash removes B; LOD is advisory, so no drying stations). Add
# ("dry 1", "dry") ... before discharge to dry the cake further.
STATIONS = [("filter 1", "filter"), ("wash 1", "wash"),
            ("deliquor 1", "deliquor"), ("discharge", "discharge")]

# Cake constants. None: estimated per charge from its CSD (PharmaPy
# CakePhysics). Replace with E1 / E2 results when measured.
ALPHA = None                           # m/kg
RESIST_MEDIUM = 1e10                   # 1/m
POROSITY = 0.4                         # -
SAT_INF = None                         # -
P_THRESH = None                        # Pa

# Cake model. None: lumped (depth-averaged) cake. An int: that many
# layers, depth-resolved after Destro et al. 2021 (slower). Deliquoring
# gas pressure through the cake: 'full' station dP, or 'cake_share'
# (Destro's Eq. 15: the cloth takes its share). R_m (E2) decides which.
AXIAL_CELLS = None
DELIQUORING_PRESSURE = "full"
# Cloth fouling: None keeps RESIST_MEDIUM constant; else a dict for
# CarouselFilter_Refactored.Fouling, e.g. {"rate": 1e12 (1/m2, CHECK),
# "rinse_recovery": 0.5, "clean_every": 20, "clean_downtime": 1800}.
FOULING = None

# Hot-gas drying ('dry' stations). None: hM a from a packed-bed
# correlation on the charge's Sauter diameter. Replace with E7 results.
GAS_TEMP = ds.DRYING_GAS_TEMP          # K, at the 80 C cake limit
HM_A = None                            # kg/(m3 s Pa)
LOD_CRITICAL = 0.02                    # -, falling rate starts (assumed)
LOD_EQUILIBRIUM = 0.0                  # -, drying stops (assumed)

# Specs (design_specs.py) and equipment limits for sizing.
SPEC = {"lod_critical": LOD_CRITICAL, "lod_equilibrium": LOD_EQUILIBRIUM}
EQUIPMENT = {"cycle_time": CYCLE_TIME, "gas_temp": GAS_TEMP,
             "dP_dry": STATION_DP["dry"]}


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
          wash_flow=WASH_FLOW, flow=None, axial_cells=AXIAL_CELLS,
          deliquoring_pressure=DELIQUORING_PRESSURE, fouling=FOULING):
    flow = design_flow() if flow is None else flow
    stations = stations or ct.build_stations(STATIONS, STATION_DP,
                                             GAS_TEMP)
    return ct.build_carousel(
        flow, stations, chamber_diam, cycle_time,
        wash_solvent=WASH_SOLVENT, wash_flow=wash_flow,
        wash_temp=WASH_TEMPERATURE, alpha=ALPHA,
        resist_medium=RESIST_MEDIUM, porosity=POROSITY, sat_inf=SAT_INF,
        p_thresh=P_THRESH, hm_a=HM_A, lod_critical=LOD_CRITICAL,
        lod_equilibrium=LOD_EQUILIBRIUM, axial_cells=axial_cells,
        deliquoring_pressure=deliquoring_pressure, fouling=fouling)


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
