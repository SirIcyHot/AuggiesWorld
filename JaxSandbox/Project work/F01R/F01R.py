"""F01R: continuous filter on a slurry of D, E and J crystals.

The unit::

    slurry (D, E, J crystals in a B-based liquor) --> F01R --> cake
                                                           \\--> filtrate

``F01`` is ``ContinuousFilter`` from ``continuous_filter.py``, a steady-state
split. The filter carries one solid, so the D, E and J crystals travel as
one mixed population: number flows add cell by cell, the composition is
each species' share of the crystal mass, and the density is total mass /
total crystal volume. Mass by species is exact, because the filter treats
every crystal alike.

Two settings govern it: ``SOLIDS_LOSS`` (fraction of crystals passing into
the filtrate) and ``CAKE_MOISTURE`` (liquid held in the cake, as LOD by
default).

Standalone it filters ``DESIGN_FEED``: a fixed slurry (temperature, liquid
mass flow of each species, and each species' crystals as a mass flow with a
real size distribution (``design_feed_csd.json``)). ``run_unit(feed)`` filters any other
``SlurryFlow``.

Run it with::

    python F01R.py

The compound database defaults to ``compounddatabase/compound_databaseActual.json``;
set ``PHARMAPY_DATABASE`` to use another one.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PharmaPy import xp as np  # JAX sandbox: numpy outside a trace

from PharmaPy.Mechanisms import OneDFVMMechanism
from PharmaPy.ThermoModule import ParseDatabase

# ---------------------------------------------------------------- paths
# Built from this file's location, so they work whichever folder Python is
# started from. Update them here if any of these files move.
HERE = Path(__file__).resolve().parent          # Project work/F01R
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
CRYSTAL_SPECIES = ("D", "E")  # the species the crystals are made of
# The crystals carried by the design feed: J crystals too, a trace.
SOLID_SPECIES = CRYSTAL_SPECIES + ("J",)
SOLVENT_NAME = "B"  # the slurry liquor's solvent

CRYSTAL_SIZE_GRID = np.arange(1.0, 2002.0, 20.0)  # um
CRYSTAL_KV = 1.0

# Only for ``crystal_number_flow``: a Gaussian stand-in used to build stream
# templates before any crystals exist.
CSD_MEAN = 80.0  # um
CSD_STD = 20.0  # um

SOLIDS_LOSS = 0.01  # fraction of crystals passing into the filtrate
CAKE_MOISTURE = 0.30  # kg liquid / kg wet cake (LOD)
MOISTURE_BASIS = "wet"

# The slurry filtered standalone [kg/s]; crystals as (mass flow [kg/s],
# mean [um], std [um]) summarising its size
# distribution; the shape itself is in design_feed_csd.json.
DESIGN_FEED = {  # D01R out, full/Coupled flowsheet, 16 h, no recycle (2026-12-02); crystal mean/std summarise its size distribution, stored in design_feed_csd.json
    "temp": 293.15,  # K
    "liquid": {"B": 0.020006, "G": 0.0078188, "H": 0.006168, "A": 0.0034896,
               "I": 0.0011989, "J": 2.7711e-05, "F": 1.0242e-06,
               "D": 4.9738e-07, "E": 3.5159e-07, "C": 6.0149e-10},
    "crystals": {"D": (0.00011878, 385, 191), "E": (0.00022272, 431, 214), "J": (3.7677e-09, 306, 158)},
}
# The real size distribution of each species' crystals (the shape; the
# mass flows above set the amount).
DESIGN_FEED["csd"] = design_feed.load_csd(HERE / "design_feed_csd.json")



# ---------------------------------------------------------------- builders
def solid_densities(database_path: Path,
                    names=CRYSTAL_SPECIES) -> dict[str, float]:
    """Crystal density of each species [kg/m3], from the database."""
    with open(database_path) as handle:
        database = json.load(handle)
    return {name: float(database[name]["rho_solid"]) for name in names}


def mixed_density(solid_mass: dict[str, float],
                  densities: dict[str, float]) -> float:
    """Density of a crystal mix [kg/m3]: total mass / total volume."""
    total = sum(solid_mass.values())
    if total <= 0:
        # No crystals: any density will do; take the mass-free average.
        return float(np.mean(list(densities.values())))
    volume = sum(mass / densities[name] for name, mass in solid_mass.items())
    return total / volume


def crystal_number_flow(solid_mass_flow: float, density: float) -> np.ndarray:
    """Gaussian crystal number flow [#/(um s)] carrying solid_mass_flow.

    A template only, on ``CRYSTAL_SIZE_GRID`` with ``CSD_MEAN`` and ``CSD_STD``.
    """
    grid = np.asarray(CRYSTAL_SIZE_GRID, dtype=float)
    # The FVM cell widths, so this mass matches the one the filter and any
    # downstream vessel compute from the same distribution.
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
    """``DESIGN_FEED`` as a SlurryFlow, its crystals one mixed population
    on ``CRYSTAL_SIZE_GRID``."""
    return design_feed.slurry_flow(
        DESIGN_FEED, database_path, species_names(database_path),
        SOLVENT_NAME, CRYSTAL_SIZE_GRID, CRYSTAL_KV, SOLID_SPECIES)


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
def crystal_mass_by_species(flow: SlurryFlow) -> dict[str, float]:
    """Crystal mass flow of each species in the crystals [kg/s]."""
    names = list(flow.name_species)
    return {name: flow.solid_mass_flow * flow.solid_mass_frac[names.index(name)]
            for name in SOLID_SPECIES}


def species_table(filt: ContinuousFilter) -> list[list]:
    """Rows of [component, feed, cake, filtrate] in kg/s."""
    streams = [filt.feed, filt.cake_flow, filt.filtrate_flow]
    rows = []

    for j, name in enumerate(filt.feed.name_species):
        values = [s.liquid_mass_j[j] for s in streams]
        if max(abs(v) for v in values) > 1e-12:
            rows.append([f"{name} (dissolved)"] + values)

    crystals = [crystal_mass_by_species(s) for s in streams]
    for name in SOLID_SPECIES:
        rows.append([f"{name} (crystals)"] + [c[name] for c in crystals])

    rows.append(["Total"]
                + [s.liquid_mass_flow + s.solid_mass_flow for s in streams])
    return rows


def crystalline_fraction(feed: SlurryFlow) -> dict[str, float]:
    """Fraction of each species in the crystals that is crystalline [-]."""
    names = list(feed.name_species)
    crystals = crystal_mass_by_species(feed)
    out = {}
    for name in SOLID_SPECIES:
        total = crystals[name] + feed.liquid_mass_j[names.index(name)]
        out[name] = crystals[name] / total if total > 0 else 0.0
    return out


def print_report(filt: ContinuousFilter):
    feed = filt.feed
    summary = filt.summary()
    feed_total = feed.liquid_mass_flow + feed.solid_mass_flow
    fractions = ", ".join(f"{name} {value:.1%}"
                          for name, value in crystalline_fraction(feed).items())

    print(f"Feed:        {feed_total:.6g} kg/s at {feed.temp:.2f} K; "
          f"crystalline: {fractions}")
    print(f"Crystals:    {feed.solid_density:.1f} kg/m3 mixed density")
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
    print_report(run_unit())
