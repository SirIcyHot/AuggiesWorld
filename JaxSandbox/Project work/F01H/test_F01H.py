"""Tests for F01H, the filter on a slurry of F crystals.

Units: mass flow [kg/s], concentration [kmol/m3 = mol/L], temperature [K].
"""

import warnings

from PharmaPy import xp as np  # JAX sandbox: numpy outside a trace
import pytest

import F01H


@pytest.fixture(scope="module")
def filt():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return F01H.run_unit()


def test_feed_is_the_design_feed(filt):
    """The design slurry carries DESIGN_FEED's flows exactly."""
    feed = filt.feed
    names = list(feed.name_species)
    for name, value in F01H.DESIGN_FEED["liquid"].items():
        assert feed.liquid_mass_j[names.index(name)] == pytest.approx(
            value, rel=1e-12)
    assert feed.solid_mass_flow == pytest.approx(
        F01H.DESIGN_FEED["crystals"]["F"][0], rel=1e-9)
    assert feed.temp == F01H.DESIGN_FEED["temp"]


def test_crystals_sit_on_the_grid(filt):
    np.testing.assert_array_equal(filt.feed.x_grid, F01H.CRYSTAL_SIZE_GRID)
    mass = np.asarray(filt.feed.crystal_flow) * filt.feed.x_grid**3
    assert mass[-1] < 1e-6 * mass.max()


def test_filter_balance_and_settings(filt):
    summary = filt.summary()

    assert abs(summary["mass_balance_error_kg_s"]) < 1e-15
    assert summary["solids_recovery"] == pytest.approx(1 - F01H.SOLIDS_LOSS)
    assert summary["cake_lod"] == pytest.approx(F01H.CAKE_MOISTURE)


def test_species_table_closes(filt):
    _, feed, cake, filtrate = F01H.species_table(filt)[-1]

    assert cake + filtrate == pytest.approx(feed, rel=1e-12)


def test_a_given_feed_is_filtered_as_is(filt):
    again = F01H.run_unit(filt.feed)
    assert again.cake_flow.solid_mass_flow == pytest.approx(
        filt.cake_flow.solid_mass_flow, rel=1e-12)
