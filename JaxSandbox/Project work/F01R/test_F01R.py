"""Tests for F01R, the filter on a slurry of D, E and J crystals.

Units: mass flow [kg/s], concentration [kmol/m3 = mol/L], temperature [K],
density [kg/m3].
"""

import warnings

from PharmaPy import xp as np  # JAX sandbox: numpy outside a trace
import pytest

import F01R


@pytest.fixture(scope="module")
def filt():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return F01R.run_unit()


def test_feed_carries_each_species_crystals(filt):
    """The mixed population keeps every species' crystal mass exactly."""
    crystals = F01R.crystal_mass_by_species(filt.feed)
    for name, (mass, _, _) in F01R.DESIGN_FEED["crystals"].items():
        assert crystals[name] == pytest.approx(mass, rel=1e-9, abs=1e-15)


def test_mixed_density_is_mass_over_volume(filt):
    feed = filt.feed
    crystals = F01R.crystal_mass_by_species(feed)
    densities = F01R.solid_densities(F01R.DEFAULT_DATABASE_PATH,
                                     F01R.SOLID_SPECIES)

    volume = sum(crystals[n] / densities[n] for n in F01R.SOLID_SPECIES)
    assert feed.solid_density == pytest.approx(
        sum(crystals.values()) / volume, rel=1e-12)


def test_grid_is_the_filters(filt):
    np.testing.assert_array_equal(filt.feed.x_grid, F01R.CRYSTAL_SIZE_GRID)


def test_filter_balance_and_settings(filt):
    summary = filt.summary()

    assert abs(summary["mass_balance_error_kg_s"]) < 1e-15
    assert summary["solids_recovery"] == pytest.approx(1 - F01R.SOLIDS_LOSS)
    assert summary["cake_lod"] == pytest.approx(F01R.CAKE_MOISTURE)


def test_species_table_closes(filt):
    _, feed, cake, filtrate = F01R.species_table(filt)[-1]

    assert cake + filtrate == pytest.approx(feed, rel=1e-12)
