"""N01R: a Nutsche filter pair in place of F01R + W02R, on the D01R outlet.

Phase 0 for the R side, the counterpart of ``N01H``. Standalone: nothing
in the flowsheet changes.

    slurry (D, E, J crystals in a B/H/A liquor, D01R out) --> N01R --> cake
                                           wash B ------------^   \\-> filtrate
                                                                   \\-> wash filtrate

What it replaces, in the flowsheet as it stands::

    D01R out --[F01R]--> F01R cake --> D02R + wash B --[F02R]--> W02R cake --> D03R
                     \\-> Filtrate 2                         \\-> W02R filtrate

The R side is a different shape from the H side, in three ways that all
matter:

1. **The slurry is dilute.** 10.96 L of liquid per 300 s charge against
   0.385 L on the H side -- 119 m3 of slurry per m3 of cake. The chamber
   is therefore sized by the LIQUID it must hold, not by cake height, and
   the cake sits 2.5 mm deep on a 0.22 m plate instead of 50 mm on a
   0.065 m one.

2. **Three crystal species.** D, E and J travel as ONE mixed population,
   because a NutscheFilter carries exactly one solid phase (it rejects
   anything else: ``len(solids) != 1``). Number flows add cell by cell
   and the composition is each species' share of the crystal mass, so
   every species' mass is exact -- the same treatment F01R and the
   carousel give it.

3. **The wash is the solvent the product must lose.** W02R washes with B,
   so B replaces H in the cake and then has to come off again. The
   carousel design answers that with a drying step, and so does this.

THE FEED IS NOT W01R's. W01R's design feed predates commit 7cc2975
("Stop J dissolving in the B wash"): it carries J as 3.78e-09 kg/s of
crystals and 2.77e-05 kg/s dissolved. Today J is 3.21e-05 kg/s of
SOLID, a factor of 8500 more, because D02R now takes D01R's
CRYSTAL_SPECIES. So the liquid and crystal flows here are read from the
16 h run of 2026-12-29; only the size-distribution SHAPES come from
W01R's design_feed_csd.json, and J's shape there was measured when J was
effectively absent, so it is the weakest number in this file.

Run it with::

    python N01R.py              # four cycles, then the comparison
    python N01R.py --no-dry     # without the drying step
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

from PharmaPy import xp as np  # numpy outside a trace

HERE = Path(__file__).resolve().parent           # Project work/N01R
PROJECT = HERE.parent                            # Project work
ROOT = PROJECT.parent                            # AuggiesWorld
for folder in (PROJECT, ROOT / "CustomUnitOps"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from PharmaPy.Mechanisms import OneDFVMMechanism  # noqa: E402
from PharmaPy.Phases_Refactored import LiquidPhase, SolidPhase  # noqa: E402
from PharmaPy.Streams_Refactored import LiquidStream  # noqa: E402
from PharmaPy.ThermoModule import ParseDatabase  # noqa: E402

from NutscheFilter_Refactored import NutscheFilter, Step  # noqa: E402
from continuous_filter import stream_from_flow  # noqa: E402
import design_feed  # noqa: E402
import design_specs as ds  # noqa: E402

NAME = "N01R"
DESCRIPTION = "Nutsche filter pair + B wash on the D01R outlet"
DB_PATH = ROOT / "compounddatabase" / "compound_databaseActual.json"


def species_names(database_path=DB_PATH):
    return tuple(ParseDatabase(str(database_path),
                               to_arrays=False)["name_species"])


# ---------------------------------------------------------------- the feed
CRYSTAL_SPECIES = ("D", "E", "J")      # carried as one mixed solid
SOLVENT_NAME = "B"
CRYSTAL_SIZE_GRID = np.arange(1.0, 2002.0, 20.0)     # um, as F01R and W01R
CRYSTAL_KV = 1.0
FEED_NOTE = "D01R out, 16 h run 20261229-194623 (post-7cc2975)"
CSD_PATH = PROJECT / "W01R" / "design_feed_csd.json"

DESIGN_FEED = {   # D01R out, read from the 16 h run; see the J note above
    "temp": 333.84,  # K
    "liquid": {"B": 0.00359345, "H": 0.00347353, "A": 0.000594189,
               "I": 0.000136044, "G": 5.67634e-05, "F": 1.2435e-06,
               "J": 6.843e-07, "D": 2.21713e-07, "E": 1.56664e-07,
               "C": 6.01505e-10},
    # mass [kg/s]; the mean/std are a summary only -- the stored CSD shape
    # wins when there is one, which there is for all three.
    "crystals": {"D": (0.000153989, 385, 191), "E": (0.000171292, 431, 214),
                 "J": (3.21138e-05, 306, 158)},
}
DESIGN_FEED["csd"] = design_feed.load_csd(CSD_PATH)

# ------------------------------------------------------------- the schedule
# As on the H side, a chamber's cycle is 2 x FILL_TIME: it fills while the
# other works. carousel_sizing's R duties are all short -- filter 29.2 s,
# wash 0.85 s, deliquor 3.53 s, dry 19.9 s -- so the 300 s window is roomy
# and these are generous.
FILL_TIME = 300.0        # s; 0.1072 kg of crystals in 10.96 L of liquor
FILTER_TIME = 40.0       # s (sizing: 29.2 s)
WASH_TIME = 20.0         # s (sizing: 0.85 s)
DRY_TIME = 120.0         # s (sizing: 19.9 s to the LOD target)
DISCHARGE_TIME = 30.0    # s
VALVE_TIME = 1.0         # s
FILTER_DP = 5.0e4        # Pa, as the carousel's stations
WASH_DP = 5.0e4          # Pa
DELIQUOR_DP = 8.0e4      # Pa
DRY_DP = 8.0e4           # Pa
GAS_TEMP = ds.DRYING_GAS_TEMP    # K, gas at the 80 C product limit

WASH_SOLVENT = "B"
WASH_RATIO = 1.399       # kg wash / kg crystals -- W02R's 0.500 g/s of B
WASH_TEMPERATURE = 298.15        # K, as W02R

# ----------------------------------------------------------- cake and cloth
# carousel_sizing.py, R train. None: estimated per charge from the CSD.
CHAMBER_DIAM = 0.22      # m -- set by the LIQUID per charge, not the cake
ALPHA = None             # m/kg  (sizing: 1.55e7, from the CSD)
RESIST_MEDIUM = 1.0e10   # 1/m   -- and it controls the flow here too
POROSITY = 0.4           # -
SAT_INF = None           # -     (sizing: 0.157, LOD floor 0.0528)
P_THRESH = None          # Pa    (sizing: 2.79e4)
AXIAL_CELLS = None       # lumped cake
HM_A = None              # kg/(m3 s Pa); None: packed-bed correlation
LOD_CRITICAL = 0.02
LOD_EQUILIBRIUM = 0.0

#: What F01R + W02R do with this feed today, from the same 16 h run. kg/s.
TODAY = {
    "cake_liquid": 0.1501e-3, "cake_solid": 0.3503e-3,
    "filtrate_liquid": 7.7046e-3, "filtrate_solid": 0.0036e-3,
    "wash_filtrate_liquid": 0.5015e-3, "wash_filtrate_solid": 0.0035e-3,
    "cake_B": 0.1312e-3, "cake_H": 0.0154e-3,
}

CYCLE_TIME = 2 * FILL_TIME


def charge_solids() -> float:
    return sum(m for m, _, _ in DESIGN_FEED["crystals"].values()) * FILL_TIME


def wash_flow() -> float:
    return WASH_RATIO * charge_solids() / WASH_TIME


def steps(dry: bool = True) -> list[Step]:
    """One cycle; the deliquor takes whatever the others leave."""
    worked = FILTER_TIME + WASH_TIME + DISCHARGE_TIME + (DRY_TIME if dry
                                                         else 0.0)
    deliquor = FILL_TIME - worked
    if deliquor <= 0:
        raise ValueError(
            f"filter + wash + dry + discharge is {worked:.0f} s, which does "
            f"not fit in the {FILL_TIME:.0f} s the other chamber's fill "
            f"allows.")
    out = [Step("fill", FILL_TIME, FILTER_DP, fill=True),
           Step("filter", FILTER_TIME, FILTER_DP),
           Step("wash", WASH_TIME, WASH_DP, wash=True),
           Step("deliquor", deliquor, DELIQUOR_DP)]
    if dry:
        out.append(Step("dry", DRY_TIME, DRY_DP, drying=True,
                        gas_temp=GAS_TEMP))
    out.append(Step("discharge", DISCHARGE_TIME, discharge=True))
    return out


def feed_flow():
    """The design feed as ONE mixed solid, the way F01R carries it."""
    return design_feed.slurry_flow(
        DESIGN_FEED, DB_PATH, species_names(), SOLVENT_NAME,
        CRYSTAL_SIZE_GRID, CRYSTAL_KV, CRYSTAL_SPECIES)


def build(start_time: float = 0.0, dry: bool = True) -> NutscheFilter:
    names = list(species_names())
    flow = feed_flow()
    unit = NutscheFilter(
        steps(dry), chamber_diam=CHAMBER_DIAM, start_time=start_time,
        valve_time=VALVE_TIME, gate_feed=True,
        # Filtrate 2 and the W02R wash filtrate are different streams
        # downstream, so they must not be pooled.
        separate_wash_filtrate=True,
        alpha=ALPHA, resist_medium=RESIST_MEDIUM, porosity=POROSITY,
        sat_inf=SAT_INF, p_thresh=P_THRESH, axial_cells=AXIAL_CELLS,
        hm_a=HM_A, lod_critical=LOD_CRITICAL,
        lod_equilibrium=LOD_EQUILIBRIUM)

    liquid = LiquidPhase(str(DB_PATH), mass=1e-6,
                         mass_frac=flow.liquid_mass_j / flow.liquid_mass_flow,
                         temp=flow.temp, name_solv=flow.name_solv,
                         verbose=False)
    solid = SolidPhase(str(DB_PATH), mass=0.0,
                       mass_frac=flow.solid_mass_frac, temp=flow.temp,
                       verbose=False)
    solid.mechanisms = OneDFVMMechanism(
        solid, target_components=list(flow.target_components),
        solvent_name=flow.solvent_name, x_grid=flow.x_grid,
        distrib_init=np.zeros_like(flow.x_grid),
        density=flow.solid_density, kv=flow.kv)
    unit.Phases = [liquid, solid]
    unit.Inlet = stream_from_flow(flow)

    wash_frac = np.zeros(len(names))
    wash_frac[names.index(WASH_SOLVENT)] = 1.0
    unit.WashInlet = LiquidStream(
        str(DB_PATH), mass_flow=wash_flow(), mass_frac=wash_frac,
        temp=WASH_TEMPERATURE, name_solv=WASH_SOLVENT, verbose=False)
    return unit


def run_unit(cycles: int = 4, dry: bool = True, **kwargs):
    unit = build(dry=dry, **kwargs)
    unit.solve_unit(runtime=cycles * CYCLE_TIME, verbose=False)
    return unit


# --------------------------------------------------------- outlet wiring
#: Where each Nutsche outlet goes when this is wired into the flowsheet,
#: against the flowsheet's own stream-table rows.
OUTLET_WIRING = {
    "cake": ("D03R", "W02R cake",
             "the washed, deliquored (and dried) cake -- W02R cake today"),
    "filtrate": (None, "Filtrate 2",
                 "mother liquor; not recycled yet (recycles.py: TODO)"),
    "wash_filtrate": (None, "W02R filtrate",
                      "the B wash displacing the liquor; the A+B recycle"),
    "vapour": (None, "(no row today)",
               "ONLY when a drying step runs -- the flowsheet has no "
               "vapour outlet on this position, so PLANT_OUT needs one"),
}


def rates(unit, cycles: int) -> dict:
    """The pair's continuous-equivalent rates [kg/s] from one chamber."""
    inv = unit.inventory()
    span = cycles * FILL_TIME
    names = list(species_names())
    out = {"feed_liquid": float(np.sum(inv["liquid_fed"])) / span,
           "feed_solid": inv["solids_fed"] / span,
           "wash": float(np.sum(inv["wash_used"])) / span,
           "cake_solid": inv["discharged_solids"] / span}
    cake = np.asarray(unit.cycle_log[-1]["discharged_liquid"], float)
    out["cake_liquid"] = float(cake.sum()) / FILL_TIME
    for species in ("B", "H"):
        out[f"cake_{species}"] = float(cake[names.index(species)]) / FILL_TIME
    for receiver, arr in inv["receiver_liquid"].items():
        out[f"{receiver}_liquid"] = float(np.sum(arr)) / span
    out["lod"] = float(unit.cycle_log[-1]["lod"])
    out["cake_temp"] = float(unit.cycle_log[-1]["discharged_temp"])
    out["solids_loss"] = 1.0 - out["cake_solid"] / out["feed_solid"]
    return out


def report(unit, cycles: int, dry: bool) -> None:
    got = rates(unit, cycles)
    liquid_error, solid_error = unit.balance_errors()
    print(f"\n{NAME}: {DESCRIPTION}"
          f"{'' if dry else '  (no drying step)'}")
    print(f"  chamber {CHAMBER_DIAM*1e3:.0f} mm (set by the liquid per "
          f"charge), fill {FILL_TIME:.0f} s, cycle {CYCLE_TIME:.0f} s")
    print(f"  balance closure: liquid {liquid_error:.1e}, "
          f"solids {solid_error:.1e}")

    print("\n  Cycles (one chamber):")
    print(f"    {'cycle':>6} {'solids_g':>10} {'liquid_g':>10} {'LOD':>8} "
          f"{'T_K':>8}")
    for record in unit.cycle_log:
        print(f"    {record['cycle']+1:>6} "
              f"{record['discharged_solids']*1e3:>10.4f} "
              f"{float(np.sum(record['discharged_liquid']))*1e3:>10.4f} "
              f"{record['lod']:>8.4f} {record['discharged_temp']:>8.2f}")

    today_lod = TODAY["cake_liquid"] / (TODAY["cake_liquid"]
                                        + TODAY["cake_solid"])
    print("\n  The pair against F01R + W02R, all g/s:")
    print(f"    {'stream':<24} {'nutsche':>11} {'today':>10} {'diff':>9}")
    for label, key in (("cake solids", "cake_solid"),
                       ("cake liquid", "cake_liquid"),
                       ("  of which B", "cake_B"),
                       ("  of which H", "cake_H"),
                       ("filtrate (Filtrate 2)", "filtrate_liquid"),
                       ("wash filtrate", "wash_filtrate_liquid")):
        mine, theirs = got[key] * 1e3, TODAY[key] * 1e3
        diff = (mine - theirs) / theirs if theirs else float("nan")
        print(f"    {label:<24} {mine:>11.5f} {theirs:>10.4f} {diff:>8.1%}")
    if "vapour_liquid" in got:
        print(f"    {'vapour (NEW stream)':<24} "
              f"{got['vapour_liquid']*1e3:>11.5f} {'--':>10} {'--':>9}")
    print(f"    {'cake LOD':<24} {got['lod']:>11.4f} {today_lod:>10.4f}"
          f"   <- F01R.CAKE_MOISTURE = 0.30")
    print(f"    {'cake temperature K':<24} {got['cake_temp']:>11.2f} "
          f"{333.15:>10.2f}")
    print(f"    {'solids lost':<24} {got['solids_loss']:>11.2%} "
          f"{0.01:>10.2%}")

    print("\n  Outlet wiring when this is wired in:")
    for key, (member, row, why) in OUTLET_WIRING.items():
        print(f"    Outlet['{key}']".ljust(26)
              + f"-> {member or '(plant out)':<12} {row:<16} {why}")


def main() -> None:
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--cycles", type=int, default=4)
    parser.add_argument("--no-dry", dest="dry", action="store_false",
                        help="leave the drying step out")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    unit = run_unit(cycles=args.cycles, dry=args.dry)
    report(unit, args.cycles, args.dry)


if __name__ == "__main__":
    main()
