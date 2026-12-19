"""Checks of the wash conductivity on a real carousel run (W01R, ~25 s)."""

from PharmaPy import xp as np  # JAX sandbox: numpy outside a trace
import pytest

import wash_conductivity as wc

ARGS = wc.parse_args(["--units", "W01R", "--extra-cycles", "6",
                      "--points-per-cycle", "80"])


@pytest.fixture(scope="module")
def w01r():
    wc.ARGS = ARGS
    model = wc.cd.ConductivityModel(wc.ct.species_names())
    return wc.analyse_carousel("W01R", ARGS, model), model


def test_mother_liquor_receiver_reads_the_feed_liquor(w01r):
    a, model = w01r
    flow = a["module"].design_flow()
    feed = model.kappa25(flow.liquid_mass_j / flow.liquid_mass_flow)
    y = a["traces"].receivers["filtrate"]
    assert np.nanmax(np.abs(y - feed)) / feed < 1e-6


def test_wash_ends_near_the_wash_solvent(w01r):
    a, _ = w01r
    e = a["endpoints"][a["last_wash"]][-1]
    assert e.kappa_end < 0.01 * e.kappa_start
    assert e.kappa_end >= a["floor"] * 0.999


def test_periodic_steady_state_after_the_first_discharge(w01r):
    a, _ = w01r
    first_discharge = a["carousel"].num_stations       # buffer + stations
    assert a["ss_cycle"] is not None
    assert a["ss_cycle"] >= first_discharge - 1


def test_station_composition_is_normalised(w01r):
    a, _ = w01r
    comp = a["traces"].station_comp
    total = comp.sum(axis=-1)
    assert np.all((np.abs(total - 1) < 1e-9) | (total == 0))
