"""Tests for the MultiPhaseVessel carousel filter (CarouselFilter_Refactored).

What is checked:

- liquid and crystal-number balances close exactly over a run, with and
  without a wash: what was fed is in the buffer, the chambers, the cake
  discharged so far or the filtrate collected so far;
- a charge takes one buffer cycle plus one cycle per station to be
  discharged, and at periodic steady state each discharge carries exactly
  one cycle's feed, bin by bin;
- while liquid stands on the cake, the filtering station follows classic
  constant-pressure cake filtration theory;
- the wash lowers the impurity left in the cake, and a stronger deliquoring
  vacuum lowers its moisture;
- the cake constants are computed per charge, and a CSD change in an
  upstream trajectory reaches the cake one carousel residence time later;
- a second solve continues the first exactly, the stitched result runs
  forward in time, and the outputs and outlet streams carry the discharge.

Run with MKL_THREADING_LAYER=SEQUENTIAL if numpy's MKL crashes on import of
its threading layer (Windows fatal exception 0xc06d007f).

Units: mass flow [kg/s], size [um], length [m], time [s].
"""

import os
import warnings

from PharmaPy import xp as np  # JAX sandbox: numpy outside a trace
import pytest

from PharmaPy.Mechanisms import OneDFVMMechanism
from PharmaPy.Phases_Refactored import LiquidPhase, SolidPhase
from PharmaPy.Streams_Refactored import LiquidStream

from CarouselFilter_Refactored import (CarouselFilter, SlurryFlow, Station,
                                 stream_from_flow)

DATA_PATH = os.path.join(os.path.dirname(__file__), os.pardir, 'tests',
                         'Flowsheet', 'data', 'compound_database.json')

SPECIES = ['A', 'B', 'C', 'D', 'solvent']
LIQUID_FRAC = np.array([0.02, 0.0, 0.05, 0.0, 0.93])
SOLID_FRAC = np.array([0.0, 0.0, 1.0, 0.0, 0.0])
X_GRID = np.linspace(5.0, 300.0, 40)                 # [um]
DX = X_GRID[1] - X_GRID[0]
DENSITY = 1200.0                                     # [kg/m3]
TEMP = 300.0                                         # [K]

LIQUID_FLOW = 0.010                                  # [kg/s]
SOLID_FLOW = 0.002                                   # [kg/s]

CYCLE = 60.0                                         # [s]
DIAM = 0.2                                           # [m]


def stations(deliquor=8e4, wash=False):
    return [Station('filter', 5e4),
            Station('wash', 5e4, wash=wash),
            Station('deliquor', deliquor),
            Station('discharge', 0.0)]


@pytest.fixture(autouse=True)
def quiet():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        yield


def shape(mean=100.0, sd=30.0):
    return np.exp(-0.5 * ((X_GRID - mean) / sd) ** 2)


def crystal_flow_for(mass_flow, mean=100.0):
    s = shape(mean)
    mu_3 = np.sum(s * X_GRID ** 3 * DX)
    return mass_flow / (DENSITY * mu_3 * 1e-18) * s


def slurry_flow(liquid_flow=LIQUID_FLOW, solid_flow=SOLID_FLOW, mean=100.0):
    return SlurryFlow(
        path_thermo=DATA_PATH, name_species=SPECIES, temp=TEMP,
        liquid_mass_j=liquid_flow * LIQUID_FRAC, name_solv='solvent',
        x_grid=X_GRID, crystal_flow=crystal_flow_for(solid_flow, mean),
        solid_mass_frac=SOLID_FRAC, solid_density=DENSITY,
        target_components=['C'], solvent_name='solvent')


def make_carousel(feed=None, station_list=None, **kwargs):
    settings = dict(stations=station_list or stations(), chamber_diam=DIAM,
                    cycle_time=CYCLE, resist_medium=1e10)
    settings.update(kwargs)
    carousel = CarouselFilter(**settings)

    liquid = LiquidPhase(DATA_PATH, mass=1.0, mass_frac=LIQUID_FRAC,
                         temp=TEMP, name_solv='solvent')
    solid = SolidPhase(DATA_PATH, mass=0, mass_frac=SOLID_FRAC, temp=TEMP)
    solid.mechanisms = OneDFVMMechanism(
        solid, target_components='C', solvent_name='solvent',
        x_grid=X_GRID, distrib_init=np.zeros_like(X_GRID), density=DENSITY)

    carousel.Phases = [liquid, solid]
    carousel.Inlet = (feed if feed is not None
                      else stream_from_flow(slurry_flow()))

    return carousel


def wash_stream(mass_flow=0.004):
    return LiquidStream(DATA_PATH, mass_flow=mass_flow,
                        mass_frac=[0, 0, 0, 0, 1.0], temp=TEMP,
                        name_solv='solvent')


def run(carousel, end, points=None):
    points = points or int(end / 5) + 1
    carousel.solve_unit(time_grid=np.linspace(0, end, points), verbose=False)
    return carousel


def mean_size(flow):
    return np.sum(flow * X_GRID ** 4) / np.sum(flow * X_GRID ** 3)


# ----------------------------------------------------------------------
# Balances and indexing
# ----------------------------------------------------------------------

def test_liquid_and_crystals_balance_exactly():
    end = 8 * CYCLE
    carousel = run(make_carousel(), end)
    inv = carousel.inventory()

    fed_liquid = LIQUID_FLOW * LIQUID_FRAC * end
    held_liquid = (inv['buffer_liquid'] + inv['chamber_liquid']
                   + inv['discharged_liquid'] + inv['filtrate_liquid'])
    np.testing.assert_allclose(held_liquid, fed_liquid, rtol=1e-9,
                               atol=1e-12)

    fed_crystals = crystal_flow_for(SOLID_FLOW) * end
    held_crystals = (inv['buffer_crystals'] + inv['chamber_crystals']
                     + inv['discharged_crystals'])
    np.testing.assert_allclose(held_crystals, fed_crystals, rtol=1e-9,
                               atol=1e-12 * fed_crystals.max())


def test_first_discharge_after_buffer_plus_one_cycle_per_station():
    carousel = run(make_carousel(), 8 * CYCLE)
    n = carousel.num_stations

    solids = [carousel.cake.solids_per_area(r['discharged_crystals'])
              for r in carousel.cycle_log]

    # Charged at the end of cycle 1, discharged at the end of cycle n + 1.
    assert all(s == 0 for s in solids[:n])
    assert solids[n] == pytest.approx(SOLID_FLOW * CYCLE, rel=1e-9)


def test_each_discharge_is_one_cycle_of_feed_bin_by_bin():
    carousel = run(make_carousel(), 9 * CYCLE)
    feed = crystal_flow_for(SOLID_FLOW) * CYCLE

    for record in carousel.cycle_log[carousel.num_stations:]:
        np.testing.assert_allclose(record['discharged_crystals'], feed,
                                   rtol=1e-9, atol=1e-12 * feed.max())


def test_periodic_steady_state_is_reached():
    carousel = run(make_carousel(), 9 * CYCLE)
    last, before = carousel.cycle_log[-1], carousel.cycle_log[-2]

    assert last['discharged_liquid'].sum() == pytest.approx(
        before['discharged_liquid'].sum(), rel=1e-5)


# ----------------------------------------------------------------------
# Physics
# ----------------------------------------------------------------------

def test_filtering_station_follows_cake_filtration_theory():
    """f(t) against alpha c f**2/2 + R_m f = dP t / mu, while S > 1.

    A dilute charge on a wide plate keeps liquid standing on the cake for
    the whole cycle.
    """
    feed = stream_from_flow(slurry_flow(liquid_flow=0.03, solid_flow=0.002))
    carousel = make_carousel(
        feed, station_list=[Station('filter', 1e4), Station('discharge')],
        chamber_diam=0.3, cycle_time=200.0, alpha=1e10)

    carousel.solve_unit(time_grid=np.linspace(0, 400, 201), verbose=False)

    cake = carousel.cake
    time = np.asarray(carousel.result.time)
    filtrate = np.asarray(carousel.result.station_filtrate_liquid0)[:, 0]
    saturation = np.asarray(carousel.result.saturation)[:, 0]

    in_cycle = (time > 200.0) & (saturation > 1.2)
    assert in_cycle.sum() >= 50, 'test needs a longer formation stage'

    t = time[in_cycle] - 200.0
    alpha_c = cake.alpha[0] * cake.csolids[0]
    exact = (-cake.r_medium + np.sqrt(
        cake.r_medium ** 2 + 2 * alpha_c * cake.deltaP[0] * t / cake.visc)
    ) / alpha_c

    np.testing.assert_allclose(filtrate[in_cycle], exact, rtol=1e-3)


def test_wash_lowers_the_impurity_and_balances():
    end = 9 * CYCLE

    plain = run(make_carousel(station_list=stations(wash=True)), end)

    washed = make_carousel(station_list=stations(wash=True))
    washed.WashInlet = wash_stream(0.004)
    run(washed, end)

    def impurity(carousel):
        liquid = carousel.cycle_log[-1]['discharged_liquid']
        return liquid[0] / liquid.sum()

    assert impurity(washed) < 0.7 * impurity(plain)

    inv = washed.inventory()
    # The wash is gated: no cake reaches the wash station before 2T.
    np.testing.assert_allclose(
        inv['wash_used'], 0.004 * np.array([0, 0, 0, 0, 1.0])
        * (end - 2 * CYCLE), rtol=1e-9, atol=1e-12)
    fed = LIQUID_FLOW * LIQUID_FRAC * end + inv['wash_used']
    held = (inv['buffer_liquid'] + inv['chamber_liquid']
            + inv['discharged_liquid'] + inv['filtrate_liquid'])
    np.testing.assert_allclose(held, fed, rtol=1e-9, atol=1e-12)


def test_wash_is_gated_off_until_a_cake_reaches_a_wash_station():
    """Two wash stations (2 and 3): the first cake reaches station 2 at 2T
    and station 3 at 3T, so the wash is drawn from 2T, all onto station 2
    during the third cycle and split over both from 3T."""
    station_list = [Station('filter', 5e4),
                    Station('wash 1', 5e4, wash=True),
                    Station('wash 2', 5e4, wash=True),
                    Station('deliquor', 8e4),
                    Station('discharge')]
    end = 5 * CYCLE
    solvent = np.array([0, 0, 0, 0, 1.0])

    gated = make_carousel(station_list=station_list)
    gated.WashInlet = wash_stream(0.004)
    run(gated, end)

    np.testing.assert_allclose(gated.inventory()['wash_used'],
                               0.004 * solvent * (end - 2 * CYCLE),
                               rtol=1e-9, atol=1e-12)

    r = gated.result
    t = np.asarray(r.time)
    wash_out = np.asarray(r.wash_filtrate_mass_flow)
    assert np.all(wash_out[t < 2 * CYCLE - 1e-6] == pytest.approx(0.0,
                                                                  abs=1e-12))
    assert wash_out[-1] > 0

    # During the third cycle only wash 1 holds a cake and gets wash.
    liquid = np.asarray(r.liquid_per_area)
    k = np.argmin(abs(t - 2.5 * CYCLE))
    assert liquid[k, 2] == pytest.approx(0.0, abs=1e-12)
    assert liquid[k, 1] > 0

    ungated = make_carousel(station_list=station_list, gate_wash=False)
    ungated.WashInlet = wash_stream(0.004)
    run(ungated, end)

    inv = ungated.inventory()
    np.testing.assert_allclose(inv['wash_used'], 0.004 * solvent * end,
                               rtol=1e-9, atol=1e-12)
    held = (inv['buffer_liquid'] + inv['chamber_liquid']
            + inv['discharged_liquid'] + inv['filtrate_liquid'])
    np.testing.assert_allclose(held, LIQUID_FLOW * LIQUID_FRAC * end
                               + inv['wash_used'], rtol=1e-9, atol=1e-12)


def test_wash_without_a_wash_station_is_rejected():
    carousel = make_carousel(station_list=stations(wash=False))
    carousel.WashInlet = wash_stream()

    with pytest.raises(ValueError, match='wash'):
        run(carousel, 2 * CYCLE)


def test_stronger_deliquoring_vacuum_dries_the_cake_more():
    weak = run(make_carousel(station_list=stations(deliquor=1e4)), 7 * CYCLE)
    strong = run(make_carousel(station_list=stations(deliquor=9e4)),
                 7 * CYCLE)

    def lod(carousel):
        record = carousel.cycle_log[-1]
        liquid = record['discharged_liquid'].sum()
        solid = carousel.cake.solids_per_area(record['discharged_crystals'])
        return liquid / (liquid + solid)

    assert lod(strong) < lod(weak)


def test_cake_constants_are_per_charge():
    fine = run(make_carousel(stream_from_flow(slurry_flow(mean=60.0))),
               2 * CYCLE)
    coarse = run(make_carousel(stream_from_flow(slurry_flow(mean=180.0))),
                 2 * CYCLE)

    alpha_fine = fine.cycle_log[0]['charge_constants'][0]
    alpha_coarse = coarse.cycle_log[0]['charge_constants'][0]

    assert alpha_coarse < alpha_fine


def test_upstream_csd_change_reaches_the_cake_one_residence_later():
    """The feed follows an upstream trajectory, as Connections hands it over.

    The CSD switches from a 100 um to a 160 um mode at t = 150 s, inside the
    third buffer cycle. The charge collected over 0-60 s leaves at the end
    of cycle 5; the one collected over 240-300 s leaves at the end of cycle 9.
    """
    before = slurry_flow(mean=100.0)
    after = slurry_flow(mean=160.0)

    template = stream_from_flow(before)
    carousel = make_carousel(template)

    liquid = template.Phases[0]
    vol_slurry = float(liquid.vol_flow) + SOLID_FLOW / DENSITY

    times = np.arange(0.0, 601.0, 1.0)
    ramp = 0.5 * (1 + np.tanh((times - 150.0) / 2.5))[:, None]
    crystal_flow = (1 - ramp) * before.crystal_flow + ramp * after.crystal_flow

    stream = carousel.inlet_connections[0].stream
    stream.y_upstream = True
    stream.time_upstream = times
    stream.y_inlet = {
        'mole_conc': np.tile(liquid.mole_conc, (len(times), 1)),
        'distrib': crystal_flow / vol_slurry,
        'temp': np.full(len(times), TEMP),
        'vol_flow': np.full(len(times), vol_slurry),
    }

    run(carousel, 600.0, points=121)

    log = {r['cycle']: r for r in carousel.cycle_log}
    old, new = mean_size(before.crystal_flow), mean_size(after.crystal_flow)

    assert mean_size(log[5]['discharged_crystals']) == pytest.approx(
        old, rel=1e-3)
    assert mean_size(log[9]['discharged_crystals']) == pytest.approx(
        new, rel=1e-3)

    # The coarser charge carries its own, lower, cake resistance.
    assert log[5]['charge_constants'][0] < log[1]['charge_constants'][0]


# ----------------------------------------------------------------------
# Solving and results
# ----------------------------------------------------------------------

def test_second_solve_continues_the_first():
    whole = run(make_carousel(), 8 * CYCLE, points=97)

    split = make_carousel()
    split.solve_unit(time_grid=np.linspace(0, 5 * CYCLE, 61), verbose=False)
    split.solve_unit(time_grid=np.linspace(5 * CYCLE, 8 * CYCLE, 37),
                     verbose=False)

    assert len(split.cycle_log) == len(whole.cycle_log)

    for a, b in zip(split.cycle_log, whole.cycle_log):
        np.testing.assert_allclose(a['discharged_liquid'],
                                   b['discharged_liquid'], rtol=1e-6,
                                   atol=1e-12)

    for key, value in whole.inventory().items():
        np.testing.assert_allclose(split.inventory()[key], value, rtol=1e-6,
                                   atol=1e-9 * max(np.max(value), 1e-30))


def test_stitched_result_runs_forward_and_keeps_the_post_index_state():
    carousel = run(make_carousel(), 4 * CYCLE, points=49)
    time = np.asarray(carousel.result.time)

    assert np.all(np.diff(time) > 0)
    assert time[0] == 0.0 and time[-1] == pytest.approx(4 * CYCLE)

    # At t = CYCLE the first charge has just landed on station 1.
    k = np.argmin(abs(time - CYCLE))
    buffer = np.asarray(carousel.result.buffer_solid)
    holdup = np.asarray(carousel.result.holdup_solid)

    assert buffer[k] == pytest.approx(0.0, abs=1e-12)
    assert holdup[k] == pytest.approx(SOLID_FLOW * CYCLE, rel=1e-9)


def test_outputs_and_outlet_carry_the_discharge():
    carousel = run(make_carousel(), 8 * CYCLE)
    record = carousel.cycle_log[-1]

    solid_rate = carousel.cake.solids_per_area(
        record['discharged_crystals']) / CYCLE
    liquid_rate = record['discharged_liquid'].sum() / CYCLE

    r = carousel.result
    assert r.cake_solid_mass_flow[-1] == pytest.approx(solid_rate, rel=1e-9)
    assert r.cake_liquid_mass_flow[-1] == pytest.approx(liquid_rate,
                                                        rel=1e-9)

    cake = carousel.Outlet['cake']
    solid = [p for p in cake.Phases if p.phase_family == 'solid'][0]
    assert float(solid.mass_flow) == pytest.approx(solid_rate, rel=1e-6)

    filtrate = carousel.Outlet['filtrate']
    assert all(p.phase_family == 'liquid' for p in filtrate.Phases)


# ----------------------------------------------------------------------
# Filtrate receivers
# ----------------------------------------------------------------------

def test_without_wash_stations_there_is_one_filtrate():
    carousel = make_carousel()

    assert carousel.receiver_names == ['filtrate']
    assert set(carousel.Outlet) == {'cake', 'filtrate'}


def test_mother_liquor_and_wash_filtrate_are_separate_streams():
    end = 9 * CYCLE
    carousel = make_carousel(station_list=stations(wash=True))
    carousel.WashInlet = wash_stream(0.004)
    run(carousel, end)

    assert carousel.receiver_names == ['filtrate', 'wash_filtrate']
    assert carousel.station_receivers == ['filtrate', 'wash_filtrate',
                                          'wash_filtrate', 'wash_filtrate']

    inv = carousel.inventory()
    mother, wash = inv['receiver_liquid']

    # The filter station only ever holds feed liquid: the mother liquor has
    # exactly the feed's composition; the wash filtrate is diluted.
    np.testing.assert_allclose(mother / mother.sum(), LIQUID_FRAC,
                               rtol=1e-9, atol=1e-12)
    assert wash[0] / wash.sum() < 0.9 * LIQUID_FRAC[0]
    assert wash.sum() > 0

    np.testing.assert_allclose(mother + wash, inv['filtrate_liquid'],
                               rtol=1e-12)

    # Each receiver has its own outlet stream and outputs.
    out = carousel.Outlet
    assert set(out) == {'cake', 'filtrate', 'wash_filtrate'}

    r = carousel.result
    for name in carousel.receiver_names:
        stream = out[name]
        assert all(p.phase_family == 'liquid' for p in stream.Phases)
        flow = float(sum(p.mass_flow for p in stream.Phases))
        assert flow == pytest.approx(getattr(r, name + '_mass_flow')[-1],
                                     rel=1e-6)

    mother_frac = np.asarray(r.filtrate_mass_frac)
    live = np.asarray(r.filtrate_mass_flow) > 0
    np.testing.assert_allclose(mother_frac[live],
                               np.tile(LIQUID_FRAC, (live.sum(), 1)),
                               rtol=1e-9, atol=1e-12)


def test_wash_filtrate_can_be_kept_with_the_mother_liquor():
    carousel = make_carousel(station_list=stations(wash=True),
                             separate_wash_filtrate=False)

    assert carousel.receiver_names == ['filtrate']
    assert set(carousel.Outlet) == {'cake', 'filtrate'}


def test_each_station_can_name_its_own_receiver():
    station_list = [Station('filter', 5e4),
                    Station('wash', 5e4, wash=True),
                    Station('deliquor', 8e4, receiver='deliquor_filtrate'),
                    Station('discharge', 0.0)]
    carousel = make_carousel(station_list=station_list)
    carousel.WashInlet = wash_stream(0.004)
    run(carousel, 7 * CYCLE)

    assert carousel.receiver_names == ['filtrate', 'wash_filtrate',
                                       'deliquor_filtrate']
    assert set(carousel.Outlet) == {'cake', 'filtrate', 'wash_filtrate',
                                    'deliquor_filtrate'}

    inv = carousel.inventory()
    assert np.all(inv['receiver_liquid'].sum(axis=1) > 0)

    fed = LIQUID_FLOW * LIQUID_FRAC * 7 * CYCLE + inv['wash_used']
    held = (inv['buffer_liquid'] + inv['chamber_liquid']
            + inv['discharged_liquid'] + inv['receiver_liquid'].sum(axis=0))
    np.testing.assert_allclose(held, fed, rtol=1e-9, atol=1e-12)


def test_cake_is_not_a_receiver_name():
    with pytest.raises(ValueError, match='cake'):
        CarouselFilter([Station('filter', 5e4, receiver='cake')],
                       chamber_diam=DIAM, cycle_time=CYCLE)


# ----------------------------------------------------------------------
# Drying stations
# ----------------------------------------------------------------------

GAS_TEMP = 340.0                                     # [K]


def drying_stations(gas_temp=GAS_TEMP, dry=True):
    last = (Station('dry', 8e4, drying=True, gas_temp=gas_temp) if dry
            else Station('deliquor 2', 8e4))
    return [Station('filter', 5e4), Station('deliquor', 8e4), last,
            Station('discharge', 0.0)]


def discharged_lod(carousel):
    record = carousel.cycle_log[-1]
    liquid = record['discharged_liquid'].sum()
    solids = float(carousel.cake.solids_per_area(
        record['discharged_crystals']))
    return liquid / (liquid + solids)


def test_drying_station_needs_a_gas_temperature():
    with pytest.raises(ValueError, match='gas_temp'):
        Station('dry', 8e4, drying=True)


def test_vapour_is_not_a_receiver_name():
    with pytest.raises(ValueError, match='vapour'):
        CarouselFilter([Station('filter', 5e4, receiver='vapour')],
                       chamber_diam=DIAM, cycle_time=CYCLE)


def test_drying_balances_close_and_vapour_is_an_outlet():
    end = 8 * CYCLE
    carousel = run(make_carousel(station_list=drying_stations()), end)
    inv = carousel.inventory()

    assert carousel.receiver_names == ['filtrate', 'vapour']
    assert set(carousel.Outlet) == {'cake', 'filtrate', 'vapour'}
    assert inv['evaporated'].sum() > 0

    fed = LIQUID_FLOW * LIQUID_FRAC * end
    held = (inv['buffer_liquid'] + inv['chamber_liquid']
            + inv['discharged_liquid'] + inv['filtrate_liquid']
            + inv['evaporated'])
    np.testing.assert_allclose(held, fed, rtol=1e-9, atol=1e-12)

    fed_n = carousel.cake.boundary['crystal_flow'] * end
    held_n = (inv['buffer_crystals'] + inv['chamber_crystals']
              + inv['discharged_crystals'])
    np.testing.assert_allclose(held_n.sum(), fed_n.sum(), rtol=1e-9)

    # The vapour outlet carries what the output reports.
    vapour = carousel.Outlet['vapour']
    np.testing.assert_allclose(
        float(np.sum(vapour.Phases[0].mass_flow)
              if hasattr(vapour, 'Phases') else vapour.mass_flow),
        carousel.result.vapour_mass_flow[-1], rtol=1e-6, atol=1e-12)


def test_drying_goes_below_the_deliquoring_floor():
    end = 8 * CYCLE
    deliquored = run(make_carousel(station_list=drying_stations(dry=False)),
                     end)
    dried = run(make_carousel(station_list=drying_stations()), end)

    eps, sat_inf = deliquored.porosity, deliquored.sat_inf
    cake = deliquored.cake
    floor_liquid = eps * sat_inf * cake.rho_liquid
    floor = floor_liquid / (floor_liquid + (1 - eps) * cake.rho_solid)

    assert discharged_lod(deliquored) >= 0.9 * floor
    assert discharged_lod(dried) < 0.1 * floor


def test_falling_rate_stops_at_the_equilibrium_lod():
    carousel = run(make_carousel(station_list=drying_stations(),
                                 lod_critical=0.06, lod_equilibrium=0.03),
                   8 * CYCLE)
    assert 0.03 - 1e-6 <= discharged_lod(carousel) < 0.035


def test_evaporation_cools_the_cake_then_the_gas_heats_it():
    carousel = run(make_carousel(station_list=drying_stations()), 8 * CYCLE)
    temps = np.asarray(carousel.result.station_temp)[:, 2]
    cake_temp = carousel.cycle_log[-1]['discharged_temp']

    assert temps.min() < TEMP - 1.0                   # evaporative cooling
    assert TEMP < cake_temp < GAS_TEMP                # then heated
    assert np.all(temps <= GAS_TEMP + 1e-6)
    assert carousel.cake_flow.temp == pytest.approx(cake_temp)

    # Stations that do not dry keep the feed temperature.
    others = np.asarray(carousel.result.station_temp)[:, :2]
    np.testing.assert_allclose(others, TEMP)


def test_gas_side_mass_transfer_limits_drying():
    fast = run(make_carousel(station_list=drying_stations()), 8 * CYCLE)
    slow = run(make_carousel(station_list=drying_stations(), hm_a=1e-6),
               8 * CYCLE)
    assert discharged_lod(slow) > discharged_lod(fast) + 0.01


def test_non_volatile_impurity_stays_in_the_cake(tmp_path, monkeypatch):
    import json
    import sys

    with open(DATA_PATH) as handle:
        database = json.load(handle)
    database['A']['p_vap'] = [0.0, 5000.0, 0.0]        # ~1e-15 Pa
    path = tmp_path / 'database.json'
    path.write_text(json.dumps(database))
    monkeypatch.setattr(sys.modules[__name__], 'DATA_PATH', str(path))

    end = 8 * CYCLE
    carousel = run(make_carousel(station_list=drying_stations()), end)
    inv = carousel.inventory()
    a = SPECIES.index('A')

    assert inv['evaporated'][a] < 1e-9 * inv['evaporated'].sum()
    fed_a = LIQUID_FLOW * LIQUID_FRAC[a] * end
    held_a = (inv['buffer_liquid'][a] + inv['chamber_liquid'][a]
              + inv['discharged_liquid'][a] + inv['filtrate_liquid'][a])
    assert held_a == pytest.approx(fed_a, rel=1e-9)

    liquid = carousel.cycle_log[-1]['discharged_liquid']
    assert liquid[a] / liquid.sum() > 5 * LIQUID_FRAC[a]
