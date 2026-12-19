"""F02H: continuous filter on the H wash slurry (the filter half of W02H).

The unit::

    wash slurry (F crystals in a mostly-H liquor) --> F02H --> cake
                                                           \\--> wash filtrate

W02H is a reslurry wash in two unit ops: D02H re-suspends a cake in fresh H
and F02H filters it again. ``F02`` is ``ContinuousFilter`` from
``continuous_filter.py``, with F01H's settings: ``SOLIDS_LOSS``,
``CAKE_MOISTURE`` and ``MOISTURE_BASIS`` are read from ``F01H``, so the two
filters stay the same.

Standalone it filters ``DESIGN_FEED``: a fixed wash slurry (temperature,
liquid mass flow of each species, and the F crystals as a mass flow with a
real size distribution (``design_feed_csd.json``)). ``run_unit(feed)`` filters any other
``SlurryFlow``.

Run it with::

    python F02H.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# ---------------------------------------------------------------- paths
# Built from this file's location, so they work whichever folder Python is
# started from. Update them here if any of these files move.
HERE = Path(__file__).resolve().parent          # Project work/F02H
ROOT = HERE.parents[1]                          # AuggiesWorld

F01H_DIR = ROOT / "Project work" / "F01H"

sys.path[:0] = [str(F01H_DIR)]

import F01H  # noqa: E402  (puts CustomUnitOps on the path)
from continuous_filter import ContinuousFilter, SlurryFlow  # noqa: E402
import design_feed  # noqa: E402

DEFAULT_DATABASE_PATH = F01H.DEFAULT_DATABASE_PATH

# ---------------------------------------------------------------- settings
CRYSTAL_SPECIES = F01H.CRYSTAL_SPECIES  # "F"
SOLVENT_NAME = "H"  # the wash liquor's solvent

# Same settings as the F01H filter.
SOLIDS_LOSS = F01H.SOLIDS_LOSS  # fraction of crystals passing into the filtrate
CAKE_MOISTURE = F01H.CAKE_MOISTURE  # kg liquid / kg wet cake (LOD)
MOISTURE_BASIS = F01H.MOISTURE_BASIS

CRYSTAL_SIZE_GRID = F01H.CRYSTAL_SIZE_GRID  # um
CRYSTAL_KV = F01H.CRYSTAL_KV

# The wash slurry filtered standalone [kg/s]; crystals as (mass flow [kg/s],
# mean [um], std [um]) summarising its size
# distribution; the shape itself is in design_feed_csd.json.
DESIGN_FEED = {  # D02H out, full/Coupled flowsheet, 16 h, no recycle (2026-12-02); crystal mean/std summarise its size distribution, stored in design_feed_csd.json
    "temp": 281.12,  # K
    "liquid": {"H": 0.0005, "B": 5.4206e-05, "A": 9.2397e-06, "F": 5.8137e-07,
               "C": 5.3903e-09},
    "crystals": {"F": (0.00036027, 2485, 1239)},
}
# The real size distribution of each species' crystals (the shape; the
# mass flows above set the amount).
DESIGN_FEED["csd"] = design_feed.load_csd(HERE / "design_feed_csd.json")



# ---------------------------------------------------------------- builders
def design_slurry(database_path: Path | str = DEFAULT_DATABASE_PATH
                  ) -> SlurryFlow:
    """``DESIGN_FEED`` as a SlurryFlow on ``CRYSTAL_SIZE_GRID``."""
    return design_feed.slurry_flow(
        DESIGN_FEED, database_path, F01H.species_names(database_path),
        SOLVENT_NAME, CRYSTAL_SIZE_GRID, CRYSTAL_KV, [CRYSTAL_SPECIES])


def build_filter() -> ContinuousFilter:
    return ContinuousFilter(solids_loss=SOLIDS_LOSS,
                            cake_moisture=CAKE_MOISTURE,
                            moisture_basis=MOISTURE_BASIS)


def run_unit(feed: SlurryFlow | None = None,
             database_path: Path | str = DEFAULT_DATABASE_PATH
             ) -> ContinuousFilter:
    """Filter ``feed`` (default: ``DESIGN_FEED``). Returns the solved filter."""
    filt = build_filter()
    filt.Inlets = [design_slurry(database_path) if feed is None else feed]
    filt.solve()
    return filt


# ---------------------------------------------------------------- reporting
def species_table(filt: ContinuousFilter) -> list[list]:
    """Rows of [component, feed, cake, filtrate] in kg/s."""
    streams = [filt.feed, filt.cake_flow, filt.filtrate_flow]
    rows = []
    for j, name in enumerate(filt.feed.name_species):
        values = [s.liquid_mass_j[j] for s in streams]
        if max(abs(v) for v in values) > 1e-12:
            rows.append([f"{name} (dissolved)"] + values)
    rows.append([f"{CRYSTAL_SPECIES} (crystals)"]
                + [s.solid_mass_flow for s in streams])
    rows.append(["Total"]
                + [s.liquid_mass_flow + s.solid_mass_flow for s in streams])
    return rows


def print_report(filt: ContinuousFilter):
    """The wash filter's split."""
    feed = filt.feed
    summary = filt.summary()
    feed_total = feed.liquid_mass_flow + feed.solid_mass_flow

    print(f"Feed:        {feed_total:.6g} kg/s at {feed.temp:.2f} K")
    print(f"Settings:    solids loss {SOLIDS_LOSS:g}, cake moisture "
          f"{CAKE_MOISTURE:g} ({MOISTURE_BASIS} basis), as F01H\n")

    header = ["component", "feed", "cake", "filtrate"]
    print(f"  {header[0]:<16}" + "".join(f"{h:>12}" for h in header[1:])
          + "   [g/s]")
    for row in species_table(filt):
        print(f"  {row[0]:<16}" + "".join(f"{v * 1e3:>12.5f}"
                                          for v in row[1:]))

    print(f"\nCake LOD {summary['cake_lod']:.3f}, solids recovery "
          f"{summary['solids_recovery']:.2%}, mass balance error "
          f"{summary['mass_balance_error_kg_s']:.2e} kg/s")


if __name__ == "__main__":
    import warnings
    warnings.simplefilter("ignore", RuntimeWarning)
    print_report(run_unit())
