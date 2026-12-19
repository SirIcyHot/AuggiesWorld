"""F02R: continuous filter on the B wash slurry (the filter half of W02R).

The unit::

    wash slurry (D, E crystals in a mostly-B liquor) --> F02R --> cake
                                                              \\--> wash filtrate

W02R is a reslurry wash in two unit ops: D02R re-suspends a cake in fresh B
and F02R filters it again. ``F02`` is ``ContinuousFilter`` from
``continuous_filter.py``, with F01R's settings: ``SOLIDS_LOSS``,
``CAKE_MOISTURE`` and ``MOISTURE_BASIS`` are read from ``F01R``, so the two
filters stay the same. The D and E crystals travel as one mixed population,
as in F01R.

Standalone it filters ``DESIGN_FEED``: a fixed wash slurry (temperature,
liquid mass flow of each species, and each species' crystals as a mass flow
with its real size distribution (``design_feed_csd.json``)). ``run_unit(feed)`` filters any other
``SlurryFlow``.

Run it with::

    python F02R.py

The compound database defaults to ``compounddatabase/compound_databaseActual.json``;
set ``PHARMAPY_DATABASE`` to use another one.
"""

from __future__ import annotations

import sys
from pathlib import Path

# ---------------------------------------------------------------- paths
# Built from this file's location, so they work whichever folder Python is
# started from. Update them here if any of these files move.
HERE = Path(__file__).resolve().parent          # Project work/F02R
ROOT = HERE.parents[1]                          # AuggiesWorld

F01R_DIR = ROOT / "Project work" / "F01R"

sys.path[:0] = [str(F01R_DIR)]

import F01R  # noqa: E402  (puts CustomUnitOps on the path)
from continuous_filter import ContinuousFilter, SlurryFlow  # noqa: E402
import design_feed  # noqa: E402

DEFAULT_DATABASE_PATH = F01R.DEFAULT_DATABASE_PATH

# ---------------------------------------------------------------- settings
CRYSTAL_SPECIES = F01R.CRYSTAL_SPECIES  # ("D", "E")
SOLVENT_NAME = "B"  # the wash liquor's solvent
CRYSTAL_SIZE_GRID = F01R.CRYSTAL_SIZE_GRID  # um
CRYSTAL_KV = F01R.CRYSTAL_KV

# Same settings as the F01R filter.
SOLIDS_LOSS = F01R.SOLIDS_LOSS  # fraction of crystals passing into the filtrate
CAKE_MOISTURE = F01R.CAKE_MOISTURE  # kg liquid / kg wet cake (LOD)
MOISTURE_BASIS = F01R.MOISTURE_BASIS

# The wash slurry filtered standalone [kg/s]; crystals as (mass flow [kg/s],
# mean [um], std [um]) summarising its size
# distribution; the shape itself is in design_feed_csd.json.
DESIGN_FEED = {  # D02R out, full/Coupled flowsheet, 16 h, no recycle (2026-12-02); crystal mean/std summarise its size distribution, stored in design_feed_csd.json
    "temp": 293.15,  # K
    "liquid": {"B": 0.00057485, "G": 2.927e-05, "H": 2.3087e-05,
               "A": 1.3064e-05, "I": 4.4882e-06, "J": 1.0751e-07,
               "F": 3.8343e-09, "D": 1.862e-09, "E": 1.3162e-09,
               "C": 2.2517e-12},
    "crystals": {"D": (0.00011762, 385, 191), "E": (0.00022053, 431, 214)},
}
# The real size distribution of each species' crystals (the shape; the
# mass flows above set the amount).
DESIGN_FEED["csd"] = design_feed.load_csd(HERE / "design_feed_csd.json")



# ---------------------------------------------------------------- builders
def design_slurry(database_path: Path | str = DEFAULT_DATABASE_PATH
                  ) -> SlurryFlow:
    """``DESIGN_FEED`` as a SlurryFlow, its crystals one mixed population
    on ``CRYSTAL_SIZE_GRID``."""
    return design_feed.slurry_flow(
        DESIGN_FEED, database_path, F01R.species_names(database_path),
        SOLVENT_NAME, CRYSTAL_SIZE_GRID, CRYSTAL_KV, CRYSTAL_SPECIES)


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
    names = list(filt.feed.name_species)
    rows = []
    for j, name in enumerate(names):
        values = [s.liquid_mass_j[j] for s in streams]
        if max(abs(v) for v in values) > 1e-12:
            rows.append([f"{name} (dissolved)"] + values)
    for name in CRYSTAL_SPECIES:
        j = names.index(name)
        rows.append([f"{name} (crystals)"]
                    + [s.solid_mass_flow * s.solid_mass_frac[j]
                       for s in streams])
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
          f"{CAKE_MOISTURE:g} ({MOISTURE_BASIS} basis), as F01R\n")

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
