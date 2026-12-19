"""Cloth fouling of the carousel filter: ``fouling=Fouling(...)``.

Each chamber's cloth resistance grows with the filtrate through it
(dR_m/dt = rate q), travels with the chamber, is rinsed at discharge and
cleaned every ``clean_every``-th discharge. Reuses the fixtures of
``test_carousel_filter_mpv``.
"""

from PharmaPy import xp as np  # JAX sandbox: numpy outside a trace
import pytest

from CarouselFilter_Refactored import Fouling
from test_carousel_filter_mpv import (CYCLE, LIQUID_FLOW, LIQUID_FRAC,
                                      make_carousel, run)

R0 = 1e10
END = 8 * CYCLE
RATE = 2e12        # 1/m2: R_m rises several-fold over one pass


def fouled_carousel(**fouling):
    return make_carousel(fouling=Fouling(rate=RATE, **fouling))


def cloth_now(carousel):
    return np.asarray(carousel.result.cloth_resistance)[-1]


def assert_liquid_balances(carousel, end):
    inv = carousel.inventory()
    fed = LIQUID_FLOW * LIQUID_FRAC * end + inv['wash_used']
    held = (inv['buffer_liquid'] + inv['chamber_liquid']
            + inv['discharged_liquid'] + inv['filtrate_liquid']
            + inv['evaporated'])
    np.testing.assert_allclose(held, fed, rtol=1e-8, atol=1e-12)


# ----------------------------------------------------------------------
def test_settings_are_checked():
    with pytest.raises(ValueError, match='rate'):
        Fouling(rate=-1.0)
    with pytest.raises(ValueError, match='rinse_recovery'):
        Fouling(rate=1.0, rinse_recovery=1.5)
    with pytest.raises(ValueError, match='clean_every'):
        Fouling(rate=1.0, clean_every=0)
    with pytest.raises(ValueError, match='clean_downtime'):
        Fouling(rate=1.0, clean_downtime=-1.0)
    with pytest.raises(TypeError, match='fouling'):
        make_carousel(fouling=3.0)
    # A dict works as well as a Fouling.
    carousel = make_carousel(fouling={'rate': 1.0, 'clean_every': 4})
    assert carousel.fouling == Fouling(rate=1.0, clean_every=4)


def test_without_fouling_the_cloth_stays_clean():
    carousel = make_carousel()
    run(carousel, END)
    np.testing.assert_allclose(cloth_now(carousel), R0)
    assert carousel.availability == 1.0
    assert all(r['cloth_at_discharge'] == R0 for r in carousel.cycle_log)


def test_cloth_resistance_follows_the_filtrate_through_it():
    """No rinse: all fouling stays, so the cloths together hold rate x
    the whole filtrate volume per area, exactly."""
    carousel = fouled_carousel()
    run(carousel, END)
    cake = carousel.cake
    excess = (np.asarray(getattr(cake, cake.CLOTH)) - R0).sum()
    volume = carousel.inventory()['filtrate_liquid'].sum() / cake.rho_liquid
    np.testing.assert_allclose(excess, RATE * volume / carousel.area,
                               rtol=1e-6)
    assert_liquid_balances(carousel, END)


def test_fouling_slows_filtration():
    """A chamber coming round with a fouled cloth filters slower from the
    start of its cycle, and leaves the filter station wetter."""
    clean, fouled = make_carousel(), fouled_carousel()
    run(clean, END)
    run(fouled, END)
    t = np.asarray(clean.result.time)
    start = np.argmin(abs(t - (END - CYCLE)))    # at the charge
    flux = [np.asarray(c.result.filtrate_flux)[start, 0]
            for c in (clean, fouled)]
    assert flux[1] < 0.5 * flux[0]
    sat = [np.asarray(c.result.saturation)[-1, 0] for c in (clean, fouled)]
    assert sat[1] > sat[0]


def test_full_rinse_restores_the_cloth():
    carousel = fouled_carousel(rinse_recovery=1.0)
    run(carousel, END)
    discharged = [r for r in carousel.cycle_log
                  if r['discharged_crystals'].sum() > 0]
    assert discharged
    for r in discharged:
        assert r['cloth_at_discharge'] > R0
        assert r['cloth_after_rinse'] == pytest.approx(R0)


def test_partial_rinse_keeps_the_rest():
    carousel = fouled_carousel(rinse_recovery=0.25)
    run(carousel, END)
    for r in carousel.cycle_log:
        before, after = r['cloth_at_discharge'], r['cloth_after_rinse']
        if r['discharged_crystals'].sum() > 0:
            assert after - R0 == pytest.approx(0.75 * (before - R0))


def test_cleaning_every_nth_discharge_and_availability():
    every, downtime = 2, 600.0
    carousel = fouled_carousel(clean_every=every, clean_downtime=downtime)
    run(carousel, 12 * CYCLE)
    cleaned = [r['cloth_cleaned'] for r in carousel.cycle_log]
    assert sum(cleaned) == carousel.cake.cleanings > 0
    for r in carousel.cycle_log:
        if r['cloth_cleaned']:
            assert r['cloth_after_rinse'] == R0
    assert carousel.availability == pytest.approx(
        CYCLE / (CYCLE + downtime / every))


def test_fouling_with_a_depth_resolved_cake():
    carousel = make_carousel(axial_cells=4,
                             fouling=Fouling(rate=RATE, rinse_recovery=0.5))
    run(carousel, 6 * CYCLE)
    assert np.all(cloth_now(carousel) >= R0)
    assert cloth_now(carousel).max() > R0
    assert_liquid_balances(carousel, 6 * CYCLE)
