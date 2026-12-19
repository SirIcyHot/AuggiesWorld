"""Tests for the MultiPhaseVessel belt filter (continuous_filter_mpv).

What is checked:

- mass and crystal-number balances close at steady state, with and without
  a wash;
- the steady-state initialiser is the long-time limit of the dynamic model;
- in the cake-formation zone the steady filtrate follows classic cake
  filtration theory with tau = z / u, the equation the batch Filter solves;
- crystals take the belt residence time to reach the discharge;
- a CSD change in an upstream trajectory reaches the cake after that delay;
- the wash spreads evenly over the wash cells and washes the cake;
- fines below a cut-off go to the filtrate;
- the cake stream and the published outputs carry what the belt discharges.

Run with MKL_THREADING_LAYER=SEQUENTIAL if numpy's MKL crashes on import of
its threading layer (Windows fatal exception 0xc06d007f).

Units: mass flow [kg/s], size [um], length [m], time [s].
"""

import os
import warnings

from PharmaPy import xp as np  # JAX sandbox: numpy outside a trace
import pytest

from PharmaPy.DataClasses import PhaseRef
from PharmaPy.Mechanisms import OneDFVMMechanism
from PharmaPy.Phases_Refactored import LiquidPhase, SolidPhase
from PharmaPy.Streams_Refactored import LiquidStream

from continuous_filter import SlurryFlow, flow_from_stream, stream_from_flow
from continuous_filter_mpv import ContinuousFilter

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

BELT = dict(belt_length=1.0, belt_width=0.1, belt_speed=0.01, num_cells=30,
            deltaP=5e4, resist_medium=1e10)
RESIDENCE = BELT['belt_length'] / BELT['belt_speed']   # 100 s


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


def make_filter(feed=None, **kwargs):
    settings = dict(BELT)
    settings.update(kwargs)
    filt = ContinuousFilter(**settings)

    liquid = LiquidPhase(DATA_PATH, mass=1.0, mass_frac=LIQUID_FRAC,
                         temp=TEMP, name_solv='solvent')
    solid = SolidPhase(DATA_PATH, mass=0, mass_frac=SOLID_FRAC, temp=TEMP)
    solid.mechanisms = OneDFVMMechanism(
        solid, target_components='C', solvent_name='solvent',
        x_grid=X_GRID, distrib_init=np.zeros_like(X_GRID), density=DENSITY)

    filt.Phases = [liquid, solid]
    filt.Inlet = feed if feed is not None else stream_from_flow(slurry_flow())

    return filt


def wash_stream(mass_flow=0.004):
    return LiquidStream(DATA_PATH, mass_flow=mass_flow,
                        mass_frac=[0, 0, 0, 0, 1.0], temp=TEMP,
                        name_solv='solvent')


# ----------------------------------------------------------------------
# Balances and steady state
# ----------------------------------------------------------------------

def test_mass_balance_closes_at_steady_state():
    filt = make_filter(initial_belt='steady')
    filt.solve_unit(runtime=50.0)

    s = filt.summary()
    feed = s['feed_solid_kg_s'] + s['feed_liquid_kg_s']

    assert s['feed_solid_kg_s'] == pytest.approx(SOLID_FLOW, rel=1e-10)
    assert s['feed_liquid_kg_s'] == pytest.approx(LIQUID_FLOW, rel=1e-10)
    assert abs(s['mass_balance_error_kg_s']) < 1e-8 * feed
    assert s['cake_solid_kg_s'] == pytest.approx(SOLID_FLOW, rel=1e-6)
    assert 0 < s['cake_lod'] < 0.5


def test_crystal_number_is_conserved_bin_by_bin():
    filt = make_filter(initial_belt='steady', solids_loss=0.05)
    filt.solve_unit(runtime=20.0)

    feed = crystal_flow_for(SOLID_FLOW)
    cake = flow_from_stream(filt.Outlet['cake']).crystal_flow
    fines = flow_from_stream(filt.Outlet['filtrate']).crystal_flow

    np.testing.assert_allclose(cake + fines, feed, rtol=1e-6,
                               atol=1e-12 * feed.max())
    np.testing.assert_allclose(fines, 0.05 * feed, rtol=1e-6,
                               atol=1e-12 * feed.max())


def test_steady_initialiser_is_the_long_time_limit():
    steady = make_filter(initial_belt='steady')
    steady.solve_unit(runtime=10.0)

    dynamic = make_filter()
    dynamic.solve_unit(runtime=6 * RESIDENCE)

    np.testing.assert_allclose(dynamic.result.saturation[-1],
                               steady.result.saturation[0], rtol=1e-4)
    assert dynamic.result.cake_lod[-1] == pytest.approx(
        steady.result.cake_lod[0], rel=1e-4)

    # And the steady belt does not drift when integrated.
    assert steady.result.cake_lod[-1] == pytest.approx(
        steady.result.cake_lod[0], rel=1e-6)


def test_formation_zone_follows_cake_filtration_theory():
    """Steady filtrate f(z) against alpha c f**2/2 + R_m f = dP tau / mu.

    A slow, dilute slurry keeps liquid standing on the cake over a good
    length of the belt; the fine grid keeps the upwind (implicit Euler in
    tau) error small.
    """
    feed = stream_from_flow(slurry_flow(liquid_flow=0.03, solid_flow=0.002))
    filt = make_filter(feed, num_cells=400, deltaP=1e4, initial_belt='steady')
    filt.compile_structure()

    belt = filt.belt
    f = belt.FILTRATE
    filtrate = np.asarray(getattr(belt, f))

    n = np.asarray(getattr(belt, belt.DISTRIB)).reshape(belt.num_cells, -1)
    m = np.asarray(getattr(belt, belt.LIQUID)).reshape(belt.num_cells, -1)
    c = np.asarray(getattr(belt, belt.CSOLIDS))
    saturation = belt.local_physics(n, m, filtrate, c)['saturation']

    forming = saturation > 1.2
    assert forming.sum() >= 20, 'test needs a longer formation zone'

    # Cell i's value is the implicit Euler step to its downstream face.
    tau = filt.z_faces[1:] / filt.belt_speed
    alpha_c = belt.alpha * belt.boundary['csolids']
    exact = (-belt.r_medium + np.sqrt(
        belt.r_medium ** 2 + 2 * alpha_c * belt.deltaP * tau / belt.visc)
    ) / alpha_c

    np.testing.assert_allclose(filtrate[forming], exact[forming], rtol=1e-3)


# ----------------------------------------------------------------------
# Transport along the belt
# ----------------------------------------------------------------------

def test_crystals_take_the_residence_time_to_reach_the_discharge():
    filt = make_filter()
    grid = np.linspace(0, 4 * RESIDENCE, 81)
    filt.solve_unit(time_grid=grid)

    cake = np.asarray(filt.result.cake_solid_mass_flow)
    time = np.asarray(filt.result.time)

    assert cake[np.argmin(abs(time - 0.5 * RESIDENCE))] < 1e-3 * SOLID_FLOW
    assert cake[-1] == pytest.approx(SOLID_FLOW, rel=1e-3)

    # Half the feed rate is reached close to one residence time.
    t_half = time[np.argmax(cake > 0.5 * SOLID_FLOW)]
    assert 0.8 * RESIDENCE < t_half < 1.2 * RESIDENCE


def test_upstream_csd_change_reaches_the_cake_after_the_residence_time():
    """The feed follows an upstream trajectory, as Connections hands it over.

    The CSD switches from a 100 um to a 160 um mode at t = 50 s (a smooth
    5 s ramp, so the upstream interpolation does not ring). The cake keeps
    the old CSD until the new crystals have travelled the belt.
    """
    before = slurry_flow(mean=100.0)
    after = slurry_flow(mean=160.0)

    template = stream_from_flow(before)
    filt = make_filter(template, initial_belt='steady')

    liquid = template.Phases[0]
    vol_slurry = float(liquid.vol_flow) + SOLID_FLOW / DENSITY

    times = np.arange(0.0, 501.0, 1.0)
    ramp = 0.5 * (1 + np.tanh((times - 50.0) / 2.5))[:, None]
    crystal_flow = (1 - ramp) * before.crystal_flow + ramp * after.crystal_flow

    stream = filt.inlet_connections[0].stream
    stream.y_upstream = True
    stream.time_upstream = times
    stream.y_inlet = {
        'mole_conc': np.tile(liquid.mole_conc, (len(times), 1)),
        'distrib': crystal_flow / vol_slurry,
        'temp': np.full(len(times), TEMP),
        'vol_flow': np.full(len(times), vol_slurry),
    }

    filt.solve_unit(time_grid=np.linspace(0, 500, 51))

    time = np.asarray(filt.result.time)
    distrib = np.asarray(filt.result.cake_distrib)

    def mean_size(d):
        return np.sum(d * X_GRID ** 4) / np.sum(d * X_GRID ** 3)

    old, new = mean_size(before.crystal_flow), mean_size(after.crystal_flow)

    at = {t: mean_size(distrib[np.argmin(abs(time - t))])
          for t in (40, 90, 450)}

    assert at[40] == pytest.approx(old, rel=1e-3)
    assert at[90] == pytest.approx(old, rel=2e-2)       # still in transit
    assert at[450] == pytest.approx(new, rel=1e-3)

    # The solids rate is unchanged throughout: only the CSD moved.
    np.testing.assert_allclose(filt.result.cake_solid_mass_flow,
                               SOLID_FLOW, rtol=1e-3)


def test_crystal_impulse_is_fully_recovered_and_gives_the_belt_rtd():
    """A pulse of crystals on an empty belt, run until the belt is empty.

    Closes the solids balance with nothing left on the belt, and measures
    the residence time distribution of the crystals. First-order upwinding
    on N cells is N tanks in series, so the exact discrete answer is a mean
    delay of L/u and a variance of (L/u)**2 / N: the scheme's numerical
    dispersion, since the physical belt is plug flow.
    """
    pulse_mass = 0.02                                  # [kg]
    t_pulse, width = 30.0, 3.0                         # [s]

    template = stream_from_flow(slurry_flow())
    filt = make_filter(template)                       # empty belt

    liquid = template.Phases[0]
    vol_liquid = float(liquid.vol_flow)

    times = np.arange(0.0, 801.0, 1.0)
    pulse = np.exp(-0.5 * ((times - t_pulse) / width) ** 2)
    pulse /= width * np.sqrt(2 * np.pi)                 # integrates to 1 [1/s]
    solid_flow = pulse_mass * pulse                    # [kg/s]

    unit_shape = crystal_flow_for(1.0)                 # 1 kg/s of crystals
    crystal_flow = solid_flow[:, None] * unit_shape
    vol_slurry = vol_liquid + solid_flow / DENSITY

    stream = filt.inlet_connections[0].stream
    stream.y_upstream = True
    stream.time_upstream = times
    stream.y_inlet = {
        'mole_conc': np.tile(liquid.mole_conc, (len(times), 1)),
        'distrib': crystal_flow / vol_slurry[:, None],
        'temp': np.full(len(times), TEMP),
        'vol_flow': vol_slurry,
    }

    # The step cap keeps the solver from stepping over the 3 s pulse on a
    # belt that is empty until it arrives.
    filt.solve_unit(time_grid=np.linspace(0, 800, 401),
                    options={'max_step': 2.0})

    t = np.asarray(filt.result.time)
    out = np.asarray(filt.result.cake_solid_mass_flow)
    holdup = np.asarray(filt.result.holdup_solid)

    recovered = np.trapezoid(out, t)
    assert recovered == pytest.approx(pulse_mass, rel=1e-3)
    assert holdup[-1] < 1e-6 * pulse_mass
    assert holdup.max() == pytest.approx(pulse_mass, rel=1e-3)

    # Residence time distribution, from the outlet against the inlet pulse.
    e_out = out / recovered
    mean_out = np.trapezoid(t * e_out, t)
    var_out = np.trapezoid((t - mean_out) ** 2 * e_out, t)

    tanks = filt.num_cells
    assert mean_out - t_pulse == pytest.approx(RESIDENCE, rel=1e-2)
    assert var_out - width ** 2 == pytest.approx(RESIDENCE ** 2 / tanks,
                                                 rel=5e-2)


# ----------------------------------------------------------------------
# Wash zone
# ----------------------------------------------------------------------

def test_wash_is_spread_evenly_over_the_wash_cells():
    filt = make_filter(wash_zone=(0.4, 0.7), initial_belt='empty')
    filt.WashInlet = wash_stream(0.004)
    filt.compile_structure()

    belt = filt.belt
    cells = np.flatnonzero(belt.wash_mask)

    expected = (filt.z_centers >= 0.4) & (filt.z_centers <= 0.7)
    np.testing.assert_array_equal(belt.wash_mask, expected)

    # Per cell: wash flow / number of wash cells (uniform grid).
    per_cell = (belt.boundary['wash_flow'].sum() / belt.wash_area
                * filt.belt_width * filt.dz[cells])
    np.testing.assert_allclose(per_cell, 0.004 / len(cells))


def test_wash_lowers_the_cake_impurity_and_balances():
    plain = make_filter(initial_belt='steady')
    plain.solve_unit(runtime=20.0)

    washed = make_filter(wash_zone=(0.4, 0.7), initial_belt='steady')
    washed.WashInlet = wash_stream(0.004)
    washed.solve_unit(runtime=20.0)

    impurity = SPECIES.index('A')
    assert (washed.result.cake_mole_conc[-1][impurity]
            < 0.05 * plain.result.cake_mole_conc[-1][impurity])

    s = washed.summary()
    assert s['wash_kg_s'] == pytest.approx(0.004)
    assert abs(s['mass_balance_error_kg_s']) < 1e-8 * (
        s['feed_solid_kg_s'] + s['feed_liquid_kg_s'] + s['wash_kg_s'])


def test_wash_without_zone_is_rejected():
    filt = make_filter()
    filt.WashInlet = wash_stream()

    with pytest.raises(ValueError, match='wash_zone'):
        filt.compile_structure()


# ----------------------------------------------------------------------
# Fines and handover
# ----------------------------------------------------------------------

def test_fines_cut_off_goes_to_the_filtrate():
    cut = (X_GRID < 40.0).astype(float)
    filt = make_filter(initial_belt='steady', solids_loss=cut)
    filt.solve_unit(runtime=10.0)

    cake = flow_from_stream(filt.Outlet['cake'])
    filtrate = flow_from_stream(filt.Outlet['filtrate'])

    assert np.all(cake.crystal_flow[X_GRID < 40.0] == 0)
    assert filtrate.has_solids
    assert np.all(filtrate.crystal_flow[X_GRID >= 40.0] == 0)
    assert (cake.solid_mass_flow + filtrate.solid_mass_flow
            == pytest.approx(SOLID_FLOW, rel=1e-6))


def test_cake_stream_and_outputs_carry_the_discharge():
    filt = make_filter(initial_belt='steady')
    filt.solve_unit(runtime=10.0)

    belt = filt.belt
    n = np.asarray(getattr(belt, belt.DISTRIB)).reshape(belt.num_cells, -1)
    m = np.asarray(getattr(belt, belt.LIQUID)).reshape(belt.num_cells, -1)
    uw = filt.belt_speed * filt.belt_width

    cake = flow_from_stream(filt.Outlet['cake'])
    np.testing.assert_allclose(cake.crystal_flow, uw * n[-1], rtol=1e-6)
    np.testing.assert_allclose(cake.liquid_mass_j, uw * m[-1], rtol=1e-6)

    # The trajectory a flowsheet hands downstream, in the shared vocabulary.
    out = filt.outputs
    assert set(out) == {'mole_conc', 'distrib', 'temp', 'vol_flow'}
    assert filt.names_states_out == ['mole_conc', 'distrib', 'temp',
                                     'vol_flow']

    # distrib is per m3 of slurry: times vol_flow it is the crystal flow.
    np.testing.assert_allclose(out['distrib'][-1] * out['vol_flow'][-1],
                               uw * n[-1], rtol=1e-6)
    assert out['temp'][-1] == pytest.approx(TEMP)


def test_second_solve_continues_from_the_first():
    filt = make_filter()
    filt.solve_unit(runtime=RESIDENCE)
    first_end = filt.result.cake_solid_mass_flow[-1]

    filt.solve_unit(runtime=RESIDENCE)

    assert filt.result.time[0] == pytest.approx(RESIDENCE)
    assert filt.result.cake_solid_mass_flow[0] == pytest.approx(
        first_end, rel=1e-6)
