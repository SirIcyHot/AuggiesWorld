"""Tests for NutscheFilter (NutscheFilter_Refactored).

- the same charge and steps give the carousel's discharged cake (lumped and
  depth-resolved, wet and dried);
- the cake builds up and is back at zero after the discharge step, whatever
  its length, and each cycle repeats the last;
- the cake may be discharged after any step, and leaves as a slurry that is
  drier the further through the cycle it is taken;
- a resuspend step adds liquid, and redissolves the crystals at its
  dissolution rate until the liquid reaches its solubility;
- liquid, per species, and solids balances close, redissolution included;
- only a clean step touches the cloth, which it rinses and cleans exactly as
  Fouling says; discharging the cake leaves it alone;
- in a ConcurrentVessel the feed goes to one filter at a time and all of it
  arrives; schedules that would lose feed are refused.

Run with MKL_THREADING_LAYER=SEQUENTIAL if numpy crashes on import (Windows).
"""

from PharmaPy import xp as np  # JAX sandbox: numpy outside a trace
import pytest

from PharmaPy.ConcurrentVessel import ConcurrentVessel
from PharmaPy.IntegratorBackends import ScipyBackend
from PharmaPy.MultiPhaseVessel import MultiPhaseVessel
from PharmaPy.Streams_Refactored import LiquidStream

import test_carousel_flowsheet as cryst
from CarouselFilter_Refactored import (CarouselCVode, CarouselFilter, Fouling,
                                       Station, stream_from_flow)
from NutscheFilter_Refactored import (NutscheFilter, Step, StepSchedule,
                                      check_switching, concurrent_sparsity,
                                      switch_feed)
from test_carousel_filter_mpv import (DATA_PATH, SOLID_FLOW,  # noqa: F401
                                      SPECIES, TEMP, make_carousel, quiet,
                                      slurry_flow, wash_stream)

T = 60.0


def cycle(dry=False, out=20.0, clean=10.0, fill_dP=0.0):
    """fill, filter, wash, deliquor, (dry,) discharge, clean the cloth."""
    steps = [Step('fill', T, fill_dP, fill=True), Step('filter', T, 5e4),
             Step('wash', T, 5e4, wash=True), Step('deliquor', T, 8e4)]
    if dry:
        steps.append(Step('dry', T, 8e4, drying=True, gas_temp=340.0))
    steps.append(Step('discharge', out, discharge=True))
    if clean:
        steps.append(Step('clean', clean, clean=True))
    return steps


def soak_stream(mass_flow=0.01):
    """Pure solvent, for a resuspend step."""
    frac = np.zeros(len(SPECIES))
    frac[SPECIES.index('solvent')] = 1.0
    return LiquidStream(DATA_PATH, mass_flow=mass_flow, mass_frac=frac,
                        temp=TEMP, name_solv='solvent')


def make_nutsche(steps=None, soak=None, **kwargs):
    settings = dict(chamber_diam=0.2, resist_medium=1e10, valve_time=0.05)
    settings.update(kwargs)
    unit = NutscheFilter(steps or cycle(), **settings)
    unit.Phases = list(make_carousel().Phases)
    unit.Inlet = stream_from_flow(slurry_flow())
    if any(step.wash for step in unit.steps):
        unit.WashInlet = wash_stream()
    if soak is not None:
        unit.ResuspendInlet = soak_stream(soak)
    return unit


def run(unit, cycles=1, dt=1.0):
    end = cycles * unit.schedule.cycle_time
    unit.solve_unit(time_grid=np.linspace(0, end, int(end / dt) + 1),
                    verbose=False)
    return unit


@pytest.fixture(scope='module')
def dried():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return run(make_nutsche(cycle(dry=True), fouling=Fouling(
            1e10, rinse_recovery=0.5, clean_every=2)), cycles=2)


def test_is_a_vessel_and_not_a_carousel():
    assert NutscheFilter.__bases__ == (MultiPhaseVessel,)
    assert not issubclass(NutscheFilter, CarouselFilter)


@pytest.mark.parametrize('cells', [None, 6])
def test_matches_a_carousel_chamber(cells):
    kwargs = {'axial_cells': cells}
    stations = [Station('filter', 5e4), Station('wash', 5e4, wash=True),
                Station('deliquor', 8e4), Station('discharge')]
    if cells:
        pytest.importorskip('assimulo')
        kwargs['integrator'] = CarouselCVode(options={
            'maxh': 60.0, 'rtol': 1e-6, 'atol': 1e-9, 'verbosity': 50})
    carousel = make_carousel(station_list=stations, **kwargs)
    carousel.WashInlet = wash_stream()
    carousel.solve_unit(time_grid=np.linspace(0, 6 * T, 61), verbose=False)
    last = carousel.cycle_log[-1]
    solids = carousel.cake.solids_per_area(last['discharged_crystals'])
    liquid = last['discharged_liquid'].sum()

    cake = run(make_nutsche(axial_cells=cells)).cycle_log[-1]
    # The first fill carries half a valve stroke more than one cycle's feed.
    assert cake['discharged_solids'] == pytest.approx(solids, rel=1e-3)
    assert cake['lod'] == pytest.approx(liquid / (liquid + solids), rel=1e-3)


def test_dried_cake_matches_a_carousel_chamber(dried):
    stations = [Station('filter', 5e4), Station('wash', 5e4, wash=True),
                Station('deliquor', 8e4),
                Station('dry', 8e4, drying=True, gas_temp=340.0),
                Station('discharge')]
    carousel = make_carousel(station_list=stations, fouling=Fouling(1e10))
    carousel.WashInlet = wash_stream()
    carousel.solve_unit(time_grid=np.linspace(0, 7 * T, 71), verbose=False)
    last, cake = carousel.cycle_log[-1], dried.cycle_log[0]
    assert cake['discharged_temp'] == pytest.approx(last['discharged_temp'],
                                                    abs=0.1)
    assert cake['cloth_at_discharge'] == pytest.approx(
        last['cloth_at_discharge'], rel=1e-4)
    assert cake['lod'] < 1e-5


def test_cake_builds_up_and_resets(dried):
    t = np.asarray(dried.result.time)
    w = np.asarray(dried.result.cake_solids)
    length = dried.schedule.cycle_time
    full = SOLID_FLOW * T / dried.area

    out = next(s for s in dried.steps if s.discharge)
    after_fill = next(e for s, e in zip(dried.steps, dried.schedule.ends)
                      if s.discharge) - out.duration

    for k in range(2):
        filling = (t >= k * length) & (t <= k * length + T)
        assert np.all(np.diff(w[filling]) > 0)
        # Between the fill and the discharge the cake only sits there.
        working = ((t > k * length + T + 1)
                   & (t < k * length + after_fill - 1))
        np.testing.assert_allclose(w[working], full, rtol=1e-3)
        end = int(np.argmin(np.abs(t - (k + 1) * length)))
        assert w[end] < 1e-6 * full
    first, second = dried.cycle_log
    assert second['discharged_solids'] == pytest.approx(
        first['discharged_solids'], rel=1e-3)


@pytest.mark.parametrize('seconds', [5.0, 40.0])
def test_discharge_takes_the_time_given(seconds):
    unit = run(make_nutsche(cycle(out=seconds, clean=0.0)), dt=0.5)
    t = np.asarray(unit.result.time)
    w = np.asarray(unit.result.cake_solids)
    start = unit.schedule.cycle_time - seconds
    assert w[np.searchsorted(t, start - 1e-9)] == pytest.approx(
        w.max(), rel=1e-4)
    half = w[np.searchsorted(t, start + seconds / 2 - 1e-9)] / w.max()
    assert half == pytest.approx(0.25, abs=0.01)
    assert w[-1] < 1e-6 * w.max()


def test_balances_close(dried):
    liquid, solids = dried.balance_errors()
    assert liquid < 1e-8
    assert solids < 1e-8
    # Standing feed is refused while the valve is shut.
    fed = 2 * SOLID_FLOW * T
    assert dried.inventory()['solids_fed'] == pytest.approx(fed, rel=1e-3)


def test_filtering_while_filling_gives_the_same_cake():
    steps = [Step('fill', T, 5e4, fill=True), *cycle()[2:]]
    through = run(make_nutsche(steps))
    held = run(make_nutsche())
    assert through.cycle_log[0]['lod'] == pytest.approx(
        held.cycle_log[0]['lod'], rel=1e-3)
    assert max(through.balance_errors()) < 1e-8


def test_the_clean_step_alone_touches_the_cloth(dried):
    first, second = dried.cycle_log
    r0 = dried.r_medium
    # Discharging the cake leaves the cloth as it found it: what fouling it
    # carries is still there (within solver tolerance, far below a rinse).
    for record in (first, second):
        assert abs(record['cloth_after_discharge']
                   - record['cloth_at_discharge']) < 1e-4 * (
                       record['cloth_at_discharge'] - r0)
    # The clean step that follows rinses half the fouling off, and every
    # second cycle (clean_every=2) takes it back to the clean cloth.
    assert first['cloth_after_clean'] - r0 == pytest.approx(
        0.5 * (first['cloth_at_discharge'] - r0), rel=1e-3)
    assert second['cloth_at_discharge'] > first['cloth_at_discharge']
    assert second['cloth_after_clean'] == pytest.approx(r0, rel=1e-6)


def test_a_schedule_without_a_clean_step_never_cleans():
    unit = run(make_nutsche(cycle(clean=0.0),
                            fouling=Fouling(1e10, rinse_recovery=1.0)))
    record = unit.cycle_log[-1]
    fouled = record['cloth_at_discharge'] - unit.r_medium
    assert fouled > 0
    assert record['cloth_after_clean'] is None
    # rinse_recovery=1.0 would take all of it off, had a clean step run.
    assert abs(record['cloth_after_discharge']
               - record['cloth_at_discharge']) < 1e-4 * fouled


def test_the_cake_can_leave_after_any_step():
    """A discharge step may follow any step; what leaves is a slurry, drier
    the further through the cycle it is taken."""
    before = {'filter': [Step('fill', T, fill=True), Step('filter', T, 5e4)]}
    before['wash'] = before['filter'] + [Step('wash', T, 5e4, wash=True)]
    before['deliquor'] = before['wash'] + [Step('deliquor', T, 8e4)]
    before['dry'] = before['deliquor'] + [
        Step('dry', T, 8e4, drying=True, gas_temp=340.0)]

    cakes = {}
    for name, steps in before.items():
        unit = run(make_nutsche(steps + [Step('out', 20.0, discharge=True)]))
        cakes[name] = unit.cycle_log[-1]
        assert max(unit.balance_errors()) < 1e-8

    for name, cake in cakes.items():
        # The crystals all leave whenever the discharge is taken, with the
        # liquid they still hold: a slurry, never a bare solid.
        assert cake['discharged_solids'] == pytest.approx(
            SOLID_FLOW * T, rel=2e-3), name
        assert cake['discharged_liquid'].sum() > 0, name
    assert cakes['deliquor']['lod'] < cakes['wash']['lod']
    assert cakes['dry']['lod'] < cakes['deliquor']['lod']
    assert cakes['dry']['lod'] < 1e-4


def test_resuspension_makes_a_suspension():
    """A resuspend step adds liquid and dissolves nothing by itself."""
    steps = [Step('fill', T, fill=True), Step('filter', T, 5e4),
             Step('deliquor', T, 8e4)]
    out = [Step('out', 20.0, discharge=True)]
    soak = 0.01                                          # [kg/s] for 40 s
    dry = run(make_nutsche(steps + out))
    wet = run(make_nutsche(steps + [Step('soak', 40.0, resuspend=True)] + out,
                           soak=soak))

    a, b = dry.cycle_log[-1], wet.cycle_log[-1]
    assert b['discharged_solids'] == pytest.approx(a['discharged_solids'],
                                                   rel=1e-3)
    assert b['dissolved'] == 0.0
    assert b['discharged_liquid'].sum() - a['discharged_liquid'].sum() == (
        pytest.approx(soak * 40.0, rel=1e-2))
    assert b['lod'] > 0.5
    assert max(wet.balance_errors()) < 1e-8
    assert wet.inventory()['resuspend_used'].sum() == pytest.approx(
        soak * 40.0, rel=1e-2)


@pytest.mark.parametrize('solubility, least, most', [(None, 0.9, 1.0),
                                                     (0.05, 0.05, 0.4)])
def test_redissolution_dissolves_the_crystals(solubility, least, most):
    """``dissolution_rate`` shrinks every crystal; ``solubility`` stops it
    once the liquid has taken all it holds."""
    steps = [Step('fill', T, fill=True), Step('filter', T, 5e4),
             Step('deliquor', T, 8e4),
             Step('soak', 40.0, resuspend=True, dissolution_rate=3.0,
                  solubility=solubility),
             Step('out', 20.0, discharge=True)]
    unit = run(make_nutsche(steps, soak=0.01))
    record = unit.cycle_log[-1]
    fed = unit.inventory()['solids_fed']

    assert least < record['dissolved'] / fed < most
    # What the crystals lost is what the liquid gained, so both balances
    # still close.
    assert record['discharged_solids'] == pytest.approx(
        fed - record['dissolved'], rel=2e-3)
    assert max(unit.balance_errors()) < 1e-8
    # The crystals that are left are smaller than the ones fed.
    assert np.asarray(unit.result.cake_solids)[-1] < 1e-6


def test_jacobian_pattern_covers_every_dependence():
    unit = make_nutsche(cycle(dry=True, fill_dP=5e4))
    unit.solve_unit(runtime=270.0, verbose=False)        # in the dry step
    y = np.array(unit.create_solver_init_states(), dtype=float)
    pattern = unit.jacobian_pattern().astype(bool)
    for time in (30.0, 150.0, 270.0, 310.0, 325.0):
        base = np.array(unit.unit_model(time, y))
        for j in np.flatnonzero(~pattern.any(axis=0)):
            moved = y.copy()
            moved[j] += 1.0
            np.testing.assert_array_equal(unit.unit_model(time, moved), base)


def test_schedule_refuses_nonsense():
    with pytest.raises(ValueError, match='discharge step'):
        StepSchedule([Step('fill', 10, fill=True)])
    with pytest.raises(ValueError, match='fill step'):
        StepSchedule([Step('out', 10, discharge=True)])
    with pytest.raises(ValueError, match='only empties'):
        Step('out', 10, discharge=True, clean=True)
    with pytest.raises(ValueError, match='only cleans the cloth'):
        Step('clean', 10, 5e4, clean=True)
    with pytest.raises(ValueError, match='no fill, wash, drying or deltaP'):
        Step('soak', 10, 5e4, resuspend=True)
    with pytest.raises(ValueError, match='not a resuspend step'):
        Step('deliquor', 10, 8e4, dissolution_rate=1.0)


def test_switching_needs_one_open_valve():
    steps = cycle()                                  # cycle 270 s, fill 60 s
    with pytest.raises(ValueError, match='add up to'):
        check_switching([StepSchedule(steps), StepSchedule(steps, 60.0)])
    half = [Step('fill', 60, fill=True), Step('work', 40),
            Step('out', 20, discharge=True)]
    check_switching([StepSchedule(half), StepSchedule(half, 60.0)])
    third = [Step('fill', 40, fill=True), Step('work', 60),
             Step('out', 20, discharge=True)]
    check_switching([StepSchedule(third, 40.0 * i) for i in range(3)])


# ---------------------------------------------------------------- flowsheet
@pytest.fixture(scope='module')
def pair():
    import warnings
    steps = [Step('fill', 60, 5e4, fill=True), Step('deliquor', 40, 8e4),
             Step('out', 20, discharge=True)]

    def unit(start):
        filt = NutscheFilter(steps, chamber_diam=0.15, start_time=start)
        filt.Phases = cryst.carousel_filter().Phases.Phases
        return filt

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        a, b = unit(0.0), unit(60.0)
        cv = ConcurrentVessel(
            {'CR01': cryst.crystallizer(), 'F01A': a, 'F01B': b},
            integrator=ScipyBackend(options={'maxh': a.max_step,
                                             'rtol': 1e-5}),
            sync_members=False)
        switch_feed(cv, 'CR01', ['F01A', 'F01B'])
        cv.integrator.options['jac_sparsity'] = concurrent_sparsity(cv)
        cv.solve_unit(time_grid=np.linspace(0, 180, 721), verbose=False)
    return cv


def test_feed_switches_between_the_filters(pair):
    t = np.asarray(pair.result.time)
    a, b = (np.asarray(pair.members[n].result.feed_valve)
            for n in ('F01A', 'F01B'))
    np.testing.assert_allclose(a + b, 1.0, atol=1e-9)
    assert np.all(a[(t > 2) & (t < 59)] == 1)
    assert np.all(b[(t > 62) & (t < 119)] == 1)
    assert np.all(a[(t > 122) & (t < 179)] == 1)


def test_all_the_feed_arrives(pair):
    t = np.asarray(pair.result.time)
    out = pair.CR01.outputs
    flow = np.asarray(out['distrib']) * np.asarray(out['vol_flow'])[:, None]
    sent = np.trapezoid(pair.F01A.cake.solids_per_area(flow), t)
    units = [pair.members[n] for n in ('F01A', 'F01B')]
    assert sent > 0
    assert sum(u.inventory()['solids_fed'] for u in units) == pytest.approx(
        sent, rel=1e-3)
    for u in units:
        assert max(u.balance_errors()) < 1e-6


def test_cakes_alternate_and_reset(pair):
    t = np.asarray(pair.result.time)
    a, b = (np.asarray(pair.members[n].result.cake_solids)
            for n in ('F01A', 'F01B'))
    at = lambda time: int(np.argmin(np.abs(t - time)))      # noqa: E731
    assert b[at(59)] < 1e-12 and a[at(59)] > 0
    assert a[at(120)] < 1e-6 * a.max()
    assert b[at(119)] > 0.9 * b.max()
    assert b[at(180)] < 1e-6 * b.max()
    assert [len(pair.members[n].cycle_log) for n in ('F01A', 'F01B')] == [1, 1]
