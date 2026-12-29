"""N01H: a Nutsche filter pair in place of F01H + W02H, on the CR02H outlet.

Phase 0 of the Nutsche wiring: a standalone study, nothing in the
flowsheet changes. It answers one question -- can a pair of Nutsche
filters do what the flowsheet's F01H + W02H do today? -- by building
the filter on the real CR02H outlet and running it to a repeating
cycle.

    slurry (F crystals in a B/A liquor, CR02H out) --> N01H --> cake
                                      wash H ----------^   \\--> filtrate
                                                            \\--> wash filtrate

What it replaces, in the flowsheet as it stands::

    CR02H out --[F01H]--> F01H cake --> D02H + wash H --[F02H]--> W02H cake --> D01H
                      \\-> Filtrate 1                         \\-> W02H filtrate

F01H and F02H are the zero-state steady-state splits of
``CustomUnitOps/continuous_filter.py``, sitting INSIDE the links, and
D02H is a vessel that reslurries the cake in H. One Nutsche chamber
does all three: it filters, washes and deliquors the cake in place.

Why a PAIR. A Nutsche is a batch unit, so one chamber cannot take a
continuous feed. Two chambers on the same cycle, offset by one fill,
means exactly one is filling at any moment, and the pair discharges a
cake every fill. They never interact -- separate chambers, separate
wash, and the fills do not overlap -- so this script solves ONE of them
and reads the pair off by symmetry: chamber B is chamber A shifted by
``FILL_TIME``.

Where the numbers come from. The cake physics and the chamber size are
``CarouselSizing/carousel_sizing.py``'s H-train result, which is cake
filtration algebra on this same feed and carries over unchanged -- a
carousel station and a Nutsche step are the same operation. Its report
for the H train:

    chamber 0.0653 m, 0.1093 kg solids per 300 s charge in 0.385 L
    alpha 6.58e5 m/kg, S_inf 0.156, p_th 2.46e4 Pa
    filter 18.4 s, wash 27 s   <- fast
    deliquor to the LOD floor 1.59e4 s   <- the only slow duty
    cake LOD reached 0.139 with one 300 s deliquor

The flowsheet's own cake today is 0.0636 g/s liquid on 0.3606 g/s
crystals, i.e. LOD 0.150 -- so what the ContinuousFilter reports is
about what one deliquoring step reaches anyway. That is the whole
reason a pair is enough here: only deliquoring is slow, and the duty
does not ask for a dry cake.

Run it with::

    python N01H.py              # one chamber, four cycles, then the comparison
    python N01H.py --cycles 6
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

from PharmaPy import xp as np  # numpy outside a trace

HERE = Path(__file__).resolve().parent           # Project work/N01H
PROJECT = HERE.parent                            # Project work
for folder in (PROJECT, PROJECT / "CustomUnitOps"):
    if str(folder) not in sys.path:
        sys.path.append(str(folder))
sys.path.insert(0, str(PROJECT.parent / "CustomUnitOps"))

from PharmaPy.Mechanisms import OneDFVMMechanism  # noqa: E402
from PharmaPy.Phases_Refactored import LiquidPhase, SolidPhase  # noqa: E402
from PharmaPy.Streams_Refactored import LiquidStream  # noqa: E402
from PharmaPy.ThermoModule import ParseDatabase  # noqa: E402

from NutscheFilter_Refactored import NutscheFilter, Step  # noqa: E402
import design_feed  # noqa: E402

ROOT = PROJECT.parent                            # AuggiesWorld
DB_PATH = ROOT / "compounddatabase" / "compound_databaseActual.json"


def species_names(database_path=DB_PATH):
    return tuple(ParseDatabase(str(database_path),
                               to_arrays=False)["name_species"])

NAME = "N01H"
DESCRIPTION = "Nutsche filter pair + H wash on the CR02H outlet"

# ---------------------------------------------------------------- the feed
# CR02H out. The flows are the flowsheet's own, confirmed against the 16 h
# CasADi run of 2026-12-29 (0.9941 g/s liquid, 0.3643 g/s crystals): the H
# side has not drifted since the 2026-12-09 base run these were taken from.
CRYSTAL_SPECIES = ("F",)
SOLVENT_NAME = "B"
CRYSTAL_SIZE_GRID = np.arange(1.0, 10002.0, 100.0)   # um, the flowsheet's grid
CRYSTAL_KV = 1.0
FEED_NOTE = "CR02H out, flowsheet 2026-12-09, flows re-checked 2026-12-29"
CSD_PATH = PROJECT / "W01H" / "design_feed_csd.json"
DESIGN_FEED = {  # CR02H out; the same design feed W01H carries
    "temp": 281.12,  # K
    "liquid": {"B": 0.00084663, "A": 0.00014431, "F": 3.0308e-06,
               "C": 8.4191e-08},
    "crystals": {"F": (0.0003643, 2485, 1239)},   # kg/s, mean um, std um
}
DESIGN_FEED["csd"] = design_feed.load_csd(CSD_PATH)

# ------------------------------------------------------------- the schedule
# One chamber's cycle is 2 x FILL_TIME: it fills while the other works, and
# works while the other fills. So everything after the fill has to fit in
# FILL_TIME, and the deliquor takes whatever is left.
FILL_TIME = 300.0        # s, also the charge: 0.1093 kg of crystals
FILTER_TIME = 30.0       # s (sizing: 18.4 s; margin for the cloth)
WASH_TIME = 40.0         # s (sizing: 27 s)
DISCHARGE_TIME = 30.0    # s, the cake leaves as a slurry
VALVE_TIME = 1.0         # s, valves and pressure moving at a step change
FILTER_DP = 5.0e4        # Pa, as the carousel's filter station
WASH_DP = 5.0e4          # Pa
DELIQUOR_DP = 8.0e4      # Pa

# Wash duty. W02H washes with 0.500 g/s of H against 0.3643 g/s of crystals,
# a ratio of 1.37 kg/kg. The Nutsche washes only while its wash step runs, so
# to deliver the same H per kg of crystals the instantaneous flow is the
# ratio times the charge over WASH_TIME. (carousel_sizing recommends 4.45
# kg/kg to hit the impurity target; 1.37 is what the flowsheet does today,
# and matching today is what this study compares against.)
WASH_SOLVENT = "H"
WASH_RATIO = 1.37                     # kg wash / kg crystals, as W02H
WASH_TEMPERATURE = 298.15             # K, as W02H

# ----------------------------------------------------------- cake and cloth
# carousel_sizing.py, H train. None: estimated per charge from the CSD.
CHAMBER_DIAM = 0.0653    # m (area 0.00335 m2, 50 mm cake on a 300 s charge)
ALPHA = None             # m/kg  (sizing: 6.58e5, from the CSD)
RESIST_MEDIUM = 1.0e10   # 1/m   -- and it CONTROLS the flow here
POROSITY = 0.4           # -
SAT_INF = None           # -     (sizing: 0.156, LOD floor 0.0914)
P_THRESH = None          # Pa    (sizing: 2.46e4)
AXIAL_CELLS = None       # lumped cake; an int gives a 1D one
LOD_CRITICAL = 0.02
LOD_EQUILIBRIUM = 0.0

#: What the flowsheet's F01H + W02H do with this feed today, from the 16 h
#: run 20261229-194623-full-92b95d2f1fa6. All kg/s. This is the target.
TODAY = {
    "cake_liquid": 0.0629e-3, "cake_solid": 0.3567e-3,
    "filtrate_liquid": 0.9304e-3, "filtrate_solid": 0.0036e-3,
    "wash_filtrate_liquid": 0.5011e-3, "wash_filtrate_solid": 0.0036e-3,
    "cake_B": 0.006e-3, "cake_H": 0.056e-3,
}


def charge_solids() -> float:
    """kg of crystals one chamber collects over a fill."""
    return DESIGN_FEED["crystals"]["F"][0] * FILL_TIME


def wash_flow() -> float:
    """kg/s of H while the wash step runs, for WASH_RATIO over the charge."""
    return WASH_RATIO * charge_solids() / WASH_TIME


def steps() -> list[Step]:
    """One cycle. The deliquor takes the time the others leave."""
    worked = FILTER_TIME + WASH_TIME + DISCHARGE_TIME
    deliquor = FILL_TIME - worked
    if deliquor <= 0:
        raise ValueError(
            f"filter + wash + discharge is {worked:.0f} s, which does not fit "
            f"in the {FILL_TIME:.0f} s the other chamber's fill allows.")
    return [Step("fill", FILL_TIME, FILTER_DP, fill=True),
            Step("filter", FILTER_TIME, FILTER_DP),
            Step("wash", WASH_TIME, WASH_DP, wash=True),
            Step("deliquor", deliquor, DELIQUOR_DP),
            Step("discharge", DISCHARGE_TIME, discharge=True)]


def build(start_time: float = 0.0) -> NutscheFilter:
    """One chamber. ``start_time`` offsets it: the pair is 0 and FILL_TIME."""
    names = species_names()
    unit = NutscheFilter(
        steps(), chamber_diam=CHAMBER_DIAM, start_time=start_time,
        valve_time=VALVE_TIME,
        # The pair is driven by the fill windows, not by a switch: with
        # gate_feed each chamber draws its Inlet only while its own fill
        # runs, and the two fills never overlap.
        gate_feed=True,
        # The mother liquor and the wash filtrate are DIFFERENT streams
        # downstream -- Filtrate 1 goes back to CR01H, the wash filtrate
        # to the H+rest recycle -- so they must not be pooled.
        separate_wash_filtrate=True,
        alpha=ALPHA, resist_medium=RESIST_MEDIUM, porosity=POROSITY,
        sat_inf=SAT_INF, p_thresh=P_THRESH, axial_cells=AXIAL_CELLS,
        lod_critical=LOD_CRITICAL, lod_equilibrium=LOD_EQUILIBRIUM)

    unit.Phases = empty_chamber(names)
    unit.Inlet = design_feed.slurry_stream(
        DESIGN_FEED, DB_PATH, names, SOLVENT_NAME, CRYSTAL_SIZE_GRID,
        CRYSTAL_KV, CRYSTAL_SPECIES)

    wash_frac = np.zeros(len(names))
    wash_frac[names.index(WASH_SOLVENT)] = 1.0
    unit.WashInlet = LiquidStream(
        str(DB_PATH), mass_flow=wash_flow(), mass_frac=wash_frac,
        temp=WASH_TEMPERATURE, name_solv=WASH_SOLVENT, verbose=False)
    return unit


def empty_chamber(names) -> list:
    """The chamber before the first fill: a wetted cloth, no crystals."""
    frac = np.zeros(len(names))
    frac[names.index(SOLVENT_NAME)] = 1.0
    liquid = LiquidPhase(str(DB_PATH), mass=1e-6, mass_frac=frac,
                         temp=DESIGN_FEED["temp"], name_solv=SOLVENT_NAME,
                         verbose=False)
    solid_frac = np.zeros(len(names))
    solid_frac[names.index(CRYSTAL_SPECIES[0])] = 1.0
    solid = SolidPhase(str(DB_PATH), mass=0.0, mass_frac=solid_frac,
                       temp=DESIGN_FEED["temp"], verbose=False)
    solid.mechanisms = OneDFVMMechanism(
        solid, target_components=list(CRYSTAL_SPECIES),
        solvent_name=SOLVENT_NAME, x_grid=CRYSTAL_SIZE_GRID,
        distrib_init=np.zeros_like(CRYSTAL_SIZE_GRID), kv=CRYSTAL_KV)
    return [liquid, solid]


CYCLE_TIME = 2 * FILL_TIME   # s, one chamber's cycle; the pair's is half that


def run_unit(cycles: int = 4, unit=None, **kwargs):
    """Solve one chamber for ``cycles`` of its own cycle.

    The pair's continuous-equivalent rate for anything the chamber does
    once a cycle is that quantity over FILL_TIME: the chamber discharges
    once per CYCLE_TIME = 2 x FILL_TIME, and there are two of them.
    """
    unit = build(**kwargs) if unit is None else unit
    unit.solve_unit(runtime=cycles * CYCLE_TIME, verbose=False)
    return unit


# --------------------------------------------------------- outlet wiring
#: Where each Nutsche outlet goes when this is wired into the flowsheet.
#: The names on the right are the flowsheet's own stream-table rows
#: (full/Coupled/Flowsheet.py: stream_table, PLANT_OUT, UNIT_BALANCES).
#:
#: Getting this right is the whole point of the unit having three
#: outlets: Filtrate 1 goes back to CR01H whole, the wash filtrate joins
#: the H+rest recycle, and only the cake goes on to D01H. Pooling the two
#: filtrates would feed H back to CR01H, which is wrong.
OUTLET_WIRING = {
    "cake": ("D01H", "W02H cake",
             "the washed, deliquored cake -- what W02H cake is today"),
    "filtrate": (None, "Filtrate 1",
                 "mother liquor; recycled whole to CR01H"),
    "wash_filtrate": (None, "W02H filtrate",
                      "the H wash displacing the liquor; the H+rest recycle"),
}


def rates(unit, cycles: int) -> dict:
    """The pair's continuous-equivalent rates [kg/s] from one chamber.

    One chamber runs ``cycles`` cycles of ``CYCLE_TIME``; the pair does
    the same work in half the time, so a run total over ``cycles``
    divides by ``cycles * FILL_TIME``.
    """
    inv = unit.inventory()
    span = cycles * FILL_TIME
    names = list(species_names())
    out = {
        "feed_liquid": float(np.sum(inv["liquid_fed"])) / span,
        "feed_solid": inv["solids_fed"] / span,
        "wash": float(np.sum(inv["wash_used"])) / span,
        "cake_solid": inv["discharged_solids"] / span,
    }
    cake = np.asarray(unit.cycle_log[-1]["discharged_liquid"], float)
    out["cake_liquid"] = float(cake.sum()) / FILL_TIME
    for species in ("B", "H"):
        out[f"cake_{species}"] = float(cake[names.index(species)]) / FILL_TIME
    for receiver, arr in inv["receiver_liquid"].items():
        out[f"{receiver}_liquid"] = float(np.sum(arr)) / span
    out["lod"] = float(unit.cycle_log[-1]["lod"])
    out["solids_loss"] = 1.0 - out["cake_solid"] / out["feed_solid"]
    return out


def report(unit, cycles: int) -> None:
    """One chamber's cycles, then the pair against F01H + W02H today."""
    got = rates(unit, cycles)
    liquid_error, solid_error = unit.balance_errors()
    print(f"\n{NAME}: {DESCRIPTION}")
    print(f"  chamber {CHAMBER_DIAM*1e3:.1f} mm, fill {FILL_TIME:.0f} s, "
          f"cycle {CYCLE_TIME:.0f} s, two chambers offset {FILL_TIME:.0f} s")
    print(f"  balance closure: liquid {liquid_error:.1e}, "
          f"solids {solid_error:.1e}")

    print(f"\n  Cycles (one chamber). Steady when these stop moving:")
    print(f"    {'cycle':>6} {'solids_g':>10} {'liquid_g':>10} {'LOD':>8}")
    for record in unit.cycle_log:
        print(f"    {record['cycle']+1:>6} "
              f"{record['discharged_solids']*1e3:>10.4f} "
              f"{float(np.sum(record['discharged_liquid']))*1e3:>10.4f} "
              f"{record['lod']:>8.4f}")

    print(f"\n  The pair against F01H + W02H, all g/s:")
    print(f"    {'stream':<22} {'nutsche':>10} {'today':>10} {'diff':>9}")
    rows = [("cake solids", "cake_solid", "cake_solid"),
            ("cake liquid", "cake_liquid", "cake_liquid"),
            ("  of which B", "cake_B", "cake_B"),
            ("  of which H", "cake_H", "cake_H"),
            ("filtrate (-> CR01H)", "filtrate_liquid", "filtrate_liquid"),
            ("wash filtrate", "wash_filtrate_liquid",
             "wash_filtrate_liquid")]
    for label, key, today_key in rows:
        mine = got[key] * 1e3
        theirs = TODAY[today_key] * 1e3
        diff = (mine - theirs) / theirs if theirs else float("nan")
        print(f"    {label:<22} {mine:>10.4f} {theirs:>10.4f} "
              f"{diff:>8.1%}")
    print(f"    {'cake LOD':<22} {got['lod']:>10.4f} "
          f"{TODAY['cake_liquid']/(TODAY['cake_liquid']+TODAY['cake_solid']):>10.4f}")
    print(f"    {'solids lost':<22} {got['solids_loss']:>10.2%} "
          f"{TODAY['filtrate_solid']/ (TODAY['cake_solid']+TODAY['filtrate_solid']):>10.2%}")

    print(f"\n  Outlet wiring when this is wired in:")
    for key, (member, row, why) in OUTLET_WIRING.items():
        target = member or "(plant out)"
        print(f"    Outlet['{key}']".ljust(26)
              + f"-> {target:<12} {row:<16} {why}")


def main() -> None:
    parser = argparse.ArgumentParser(description=DESCRIPTION)
    parser.add_argument("--cycles", type=int, default=4,
                        help="cycles of one chamber (default 4)")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    unit = run_unit(cycles=args.cycles)
    report(unit, args.cycles)


if __name__ == "__main__":
    main()
