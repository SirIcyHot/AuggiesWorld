"""F01H: continuous filter on a slurry of F crystals.

The unit::

    slurry (F crystals in a B-based liquor) --> F01H --> cake
                                                     \\--> filtrate

``F01H`` is ``ContinuousFilter`` from ``CustomUnitOps/continuous_filter.py``,
a steady-state split. Two settings govern it: ``SOLIDS_LOSS`` (fraction of
crystals passing into the filtrate) and ``CAKE_MOISTURE`` (liquid held in
the cake, as LOD by default). Every crystal is treated alike, so the cake
and filtrate keep the feed's size distribution and liquid composition.

Standalone it filters ``DESIGN_FEED``: a fixed slurry (temperature, liquid
mass flow of each species, and the F crystals as a mass flow with a
real size distribution (``design_feed_csd.json``)). ``run_unit(feed)`` filters any other
``SlurryFlow``.

Run it with::

    python F01H.py

The compound database defaults to ``compounddatabase/compound_databaseActual.json``;
set ``PHARMAPY_DATABASE`` to use another one.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from PharmaPy import xp as np  # JAX sandbox: numpy outside a trace

from PharmaPy.Mechanisms import OneDFVMMechanism
from PharmaPy.ThermoModule import ParseDatabase

# ---------------------------------------------------------------- paths
# Built from this file's location, so they work whichever folder Python is
# started from. Update them here if any of these files move.
HERE = Path(__file__).resolve().parent          # Project work/F01H
ROOT = HERE.parents[1]                          # JaxSandbox

DB_PATH = ROOT / "compounddatabase" / "compound_databaseActual.json"
# The sandbox keeps its own compound database, but no longer its own
# copy of CustomUnitOps: the unit ops come from the real tree above it.
FILTER_DIR = ROOT.parent / "CustomUnitOps"

sys.path[:0] = [str(FILTER_DIR)]

from continuous_filter import ContinuousFilter, SlurryFlow  # noqa: E402
import design_feed  # noqa: E402

DEFAULT_DATABASE_PATH = DB_PATH

# ---------------------------------------------------------------- settings
CRYSTAL_SPECIES = "F"
SOLVENT_NAME = "B"  # the slurry liquor's solvent

# um. The design feed's crystals are put on this grid.
CRYSTAL_SIZE_GRID = np.arange(1.0, 10002.0, 20.0)
CRYSTAL_KV = 1.0

# Only for ``crystal_number_flow``: a Gaussian stand-in used to build stream
# templates before any crystals exist.
CSD_MEAN = 80.0  # um
CSD_STD = 20.0  # um

SOLIDS_LOSS = 0.01  # fraction of crystals passing into the filtrate
CAKE_MOISTURE = 0.15  # kg liquid / kg wet cake (LOD)
MOISTURE_BASIS = "wet"

# The slurry filtered standalone [kg/s]; crystals as (mass flow [kg/s],
# mean [um], std [um]) summarising its size
# distribution; the shape itself is in design_feed_csd.json.
DESIGN_FEED = {  # CR02H out, full/Coupled flowsheet, 16 h, no recycle (2026-12-02); crystal mean/std summarise its size distribution, stored in design_feed_csd.json
    "temp": 281.12,  # K
    "liquid": {"B": 0.00084663, "A": 0.00014431, "F": 3.0308e-06,
               "C": 8.4191e-08},
    "crystals": {"F": (0.0003643, 2485, 1239)},
}
# The real size distribution of each species' crystals (the shape; the
# mass flows above set the amount).
DESIGN_FEED["csd"] = design_feed.load_csd(HERE / "design_feed_csd.json")



# ---------------------------------------------------------------- builders
def solid_density(database_path: Path, name: str = CRYSTAL_SPECIES) -> float:
    """Crystal density [kg/m3] from the compound database."""
    with open(database_path) as handle:
        return float(json.load(handle)[name]["rho_solid"])


def crystal_number_flow(solid_mass_flow: float, density: float) -> np.ndarray:
    """Gaussian crystal number flow [#/(um s)] carrying solid_mass_flow,
    on ``CRYSTAL_SIZE_GRID`` with ``CSD_MEAN`` and ``CSD_STD``."""
    grid = np.asarray(CRYSTAL_SIZE_GRID, dtype=float)
    # The FVM cell widths, so this mass matches the one the filter and any
    # vessel compute from the same distribution.
    dx = OneDFVMMechanism._cell_widths(grid)
    mass_shape = np.exp(-0.5 * ((grid - CSD_MEAN) / CSD_STD) ** 2)

    # A mass-shaped distribution becomes a number distribution by dividing
    # by the crystal mass at each size.
    number_shape = mass_shape / grid**3
    mass_per_shape = (density * CRYSTAL_KV * 1e-18
                      * np.sum(number_shape * grid**3 * dx))

    return number_shape * solid_mass_flow / mass_per_shape


def species_names(database_path: Path | str = DEFAULT_DATABASE_PATH):
    """The database species in PharmaPy's declared order."""
    return tuple(ParseDatabase(str(database_path),
                               to_arrays=False)["name_species"])


def design_slurry(database_path: Path | str = DEFAULT_DATABASE_PATH
                  ) -> SlurryFlow:
    """``DESIGN_FEED`` as a SlurryFlow on ``CRYSTAL_SIZE_GRID``."""
    return design_feed.slurry_flow(
        DESIGN_FEED, database_path, species_names(database_path),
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


def crystalline_fraction(feed: SlurryFlow) -> float:
    """Fraction of the F in a flow that is crystalline [-]."""
    dissolved = feed.liquid_mass_j[list(feed.name_species).index(
        CRYSTAL_SPECIES)]
    total = feed.solid_mass_flow + dissolved
    return feed.solid_mass_flow / total if total > 0 else 0.0


def print_report(filt: ContinuousFilter):
    feed = filt.feed
    summary = filt.summary()
    feed_total = feed.liquid_mass_flow + feed.solid_mass_flow

    print(f"Feed:        {feed_total:.6g} kg/s at {feed.temp:.2f} K, "
          f"{crystalline_fraction(feed):.1%} of F crystalline")
    print(f"Settings:    solids loss {SOLIDS_LOSS:g}, cake moisture "
          f"{CAKE_MOISTURE:g} ({MOISTURE_BASIS} basis)\n")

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
    database = Path(os.environ.get("PHARMAPY_DATABASE",
                                   DEFAULT_DATABASE_PATH))
    print_report(run_unit(database_path=database))
