"""Depth-resolved (1D) cake of the carousel filter: ``axial_cells``.

Reuses the fixtures of ``test_carousel_filter_mpv``. The runs are short
(6 cycles, 8 layers) to keep the suite quick; the convergence check uses
more layers.
"""

from PharmaPy import xp as np  # JAX sandbox: numpy outside a trace
import pytest

from CarouselFilter_Refactored import CarouselFilter, Station
from test_carousel_filter_mpv import (CYCLE, DIAM, LIQUID_FLOW, LIQUID_FRAC,
                                      make_carousel, run, stations,
                                      wash_stream)

LAYERS = 8
END = 6 * CYCLE


def deliquoring_stations(dP=8e4):
    return [Station('filter', 5e4), Station('deliquor', dP),
            Station('deliquor 2', dP), Station('discharge', 0.0)]


def discharged_lod(carousel):
    record = carousel.cycle_log[-1]
    liquid = record['discharged_liquid'].sum()
    solids = float(carousel.cake.solids_per_area(
        record['discharged_crystals']))
    return liquid / (liquid + solids)


def layer_saturation(carousel, station):
    sat = np.asarray(carousel.result.layer_saturation)[-1]
    return sat.reshape(carousel.num_stations, -1)[station]


def assert_liquid_balances(carousel, end, wash=0.0):
    inv = carousel.inventory()
    fed = LIQUID_FLOW * LIQUID_FRAC * end + inv['wash_used']
    held = (inv['buffer_liquid'] + inv['chamber_liquid']
            + inv['discharged_liquid'] + inv['filtrate_liquid']
            + inv['evaporated'])
    np.testing.assert_allclose(held, fed, rtol=1e-8, atol=1e-12)


# ----------------------------------------------------------------------
def test_settings_are_checked():
    with pytest.raises(ValueError, match='axial_cells'):
        make_carousel(axial_cells=0)
    with pytest.raises(ValueError, match='deliquoring_pressure'):
        make_carousel(axial_cells=4, deliquoring_pressure='gas')
    with pytest.raises(ValueError, match='axial_stretch'):
        make_carousel(axial_cells=4, axial_stretch=0.5)


def test_layers_are_thinnest_at_the_cloth():
    carousel = make_carousel(station_list=deliquoring_stations(),
                             axial_cells=LAYERS)
    run(carousel, 2 * CYCLE)
    frac = carousel.cake.layer_frac
    assert frac.sum() == pytest.approx(1.0)
    assert np.all(np.diff(frac) < 0)
    assert frac[0] / frac[1] == pytest.approx(1.2)


def test_1d_cake_balances_and_reports_layers():
    carousel = run(make_carousel(station_list=deliquoring_stations(),
                                 axial_cells=LAYERS), END)
    assert_liquid_balances(carousel, END)
    sat = np.asarray(carousel.result.layer_saturation)
    assert sat.shape[1] == carousel.num_stations * LAYERS


def test_capillary_end_effect_keeps_the_bottom_wet():
    carousel = run(make_carousel(station_list=deliquoring_stations(),
                                 axial_cells=LAYERS), END)
    sat = layer_saturation(carousel, 2)              # last deliquoring
    sat_inf = carousel.sat_inf
    assert sat[0] < sat_inf + 0.05                   # top drained
    assert sat[-1] > sat[0] + 0.05                   # bottom wetter
    assert np.all(np.diff(sat) > -1e-3)              # wetter downwards


def test_higher_pressure_thins_the_wet_zone():
    low = run(make_carousel(station_list=deliquoring_stations(4e4),
                            axial_cells=LAYERS), END)
    high = run(make_carousel(station_list=deliquoring_stations(1.2e5),
                             axial_cells=LAYERS), END)
    assert discharged_lod(high) < discharged_lod(low)
    assert (layer_saturation(high, 2).mean()
            < layer_saturation(low, 2).mean())


def test_cake_share_pressure_barely_drains_behind_a_resistive_cloth():
    # R_m = 1e10 1/m dominates alpha w here, so Destro's Eq. 15 leaves
    # the cake well below its threshold pressure.
    full = run(make_carousel(station_list=deliquoring_stations(),
                             axial_cells=LAYERS), END)
    share = run(make_carousel(station_list=deliquoring_stations(),
                              axial_cells=LAYERS,
                              deliquoring_pressure='cake_share'), END)
    assert discharged_lod(share) > discharged_lod(full) + 0.1
    assert_liquid_balances(share, END)


def test_more_layers_converge():
    coarse = run(make_carousel(station_list=deliquoring_stations(),
                               axial_cells=10), END)
    fine = run(make_carousel(station_list=deliquoring_stations(),
                             axial_cells=20), END)
    assert discharged_lod(fine) == pytest.approx(discharged_lod(coarse),
                                                 rel=0.05)


def test_1d_wash_displaces_better_than_dilution():
    def impurity(axial):
        carousel = make_carousel(station_list=stations(wash=True),
                                 axial_cells=axial)
        carousel.WashInlet = wash_stream(0.004)
        run(carousel, END)
        assert_liquid_balances(carousel, END)
        liquid = carousel.cycle_log[-1]['discharged_liquid']
        return liquid[0] / liquid.sum()

    assert impurity(LAYERS) < impurity(None)


def test_1d_cake_dries_and_balances():
    station_list = [Station('filter', 5e4), Station('deliquor', 8e4),
                    Station('dry', 8e4, drying=True, gas_temp=340.0),
                    Station('discharge', 0.0)]
    deliquored = run(make_carousel(station_list=deliquoring_stations(),
                                   axial_cells=LAYERS), END)
    dried = run(make_carousel(station_list=station_list,
                              axial_cells=LAYERS), END)
    assert_liquid_balances(dried, END)
    assert dried.inventory()['evaporated'].sum() > 0
    assert discharged_lod(dried) < 0.5 * discharged_lod(deliquored)


@pytest.mark.parametrize('cycles', [1.1, 2.1, 3.1, 3.6])
def test_exact_jacobian_matches_differences(cycles):
    """Every entry, with some chambers empty and with all of them full."""
    carousel = make_carousel(
        station_list=[Station('filter', 5e4), Station('wash', 5e4, wash=True),
                      Station('dry', 8e4, drying=True, gas_temp=340.0),
                      Station('discharge', 0.0)],
        axial_cells=4, fouling={'rate': 1e9})
    carousel.WashInlet = wash_stream(0.004)
    run(carousel, cycles * CYCLE)
    y = np.asarray(carousel.create_solver_init_states(), dtype=float)
    exact = carousel.jacobian(y)
    assert np.isfinite(exact).all()

    def rates(states):
        # A copy: the unit reuses its rate buffer.
        return np.array(carousel.unit_model(time=0.0, states=states))

    here = rates(y)
    for j in range(y.size):
        # The best of several steps: round-off limits the small ones, the
        # upwind switches the large ones. One-sided slopes count too: a
        # species dried to zero sits on the corner where evaporation stops.
        error = np.full(y.size, np.inf)
        for rel in (1e-4, 1e-5, 1e-6, 1e-7, 1e-8):
            step = np.zeros_like(y)
            step[j] = rel * max(abs(y[j]), 1e-3)
            up, down = rates(y + step), rates(y - step)
            noise = 1e-14 * (np.abs(up) + np.abs(down)) / step[j]
            for slope in ((up - down) / (2 * step[j]), (up - here) / step[j],
                          (here - down) / step[j]):
                error = np.minimum(error,
                                   np.abs(slope - exact[:, j]) - noise)
        scale = np.abs(exact[:, j]).max()
        assert error.max() <= 1e-4 * scale + 1e-9, j
