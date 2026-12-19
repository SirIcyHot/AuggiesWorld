"""End-to-end flowsheet test: MSMPR crystallizer --> belt filter.

The two units are connected by PharmaPy's own SimulationExec, so the filter
receives its feed exactly as any refactored unit does: Connections hands it
the crystallizer's Outlet as a template and the outlet trajectory
(``outputs``) as ``y_upstream``, and the vessel interpolates that trajectory,
crystal size distribution included, on every right-hand side evaluation.

The crystallizer is the one from tests/Flowsheet/FlowsheetTester.py
(stage 8), on the scipy backend.

Checks:

- the filter receives a trajectory carrying the CSD and the feed rate;
- the feed the filter resolves equals what the crystallizer discharged;
- crystals are conserved over the whole run: what came in left as cake or
  is still on the belt;
- the cake's CSD at the end is the crystallizer's from one belt residence
  time earlier.

Run with MKL_THREADING_LAYER=SEQUENTIAL if numpy's MKL crashes loading its
threading layer (Windows fatal exception 0xc06d007f).
"""

import os
import warnings

from PharmaPy import xp as np  # JAX sandbox: numpy outside a trace
import pytest

from PharmaPy.Crystallizers_Refactored import ContinuousCrystallizer
from PharmaPy.IntegratorBackends import ScipyBackend
from PharmaPy.Kinetics import CrystKinetics
from PharmaPy.Mechanisms import OneDFVMMechanism
from PharmaPy.Phases_Refactored import LiquidPhase, SolidPhase
from PharmaPy.ProcessControl_Refactored import ContinuousVesselController
from PharmaPy.SimExec import SimulationExec
from PharmaPy.Streams_Refactored import LiquidStream
from PharmaPy.Utilities import CoolingWater

from continuous_filter_mpv import ContinuousFilter

PATH = os.path.join(os.path.dirname(__file__), os.pardir, 'tests',
                    'Flowsheet', 'data', 'compound_database.json')

# Crystallizer, as FlowsheetTester stage 8.
_NUCL_BASIS_VOL = 0.06
PRIM = (3e8 * _NUCL_BASIS_VOL, 0, 3)
SEC = (4.46e10 * _NUCL_BASIS_VOL, 0, 2, 1e-5)
GROWTH = (5, 0, 1.32)
DISSOL = (1, 0, 1)
SOLUB = np.array([2.269e2, -1.88e0, 3.89e-3])

X_GR = np.geomspace(1, 1500, num=35)
MASSFRAC_SOLID = [0, 0, 1, 0, 0]
TEMP_CRYST = 278.15
CONC_CRYST = 40.0
VOL = 0.06
FEED_VOLFLOW = 1e-5
H_CONV = 10000.0
VESSEL_DIAM = 0.4

RUNTIME = 3600.0

# Belt: 1.5 m at 5 mm/s, a 300 s residence time.
BELT = dict(belt_length=1.5, belt_width=0.05, belt_speed=0.005,
            num_cells=30, deltaP=5e4, resist_medium=1e10, alpha=1e10)
RESIDENCE = BELT['belt_length'] / BELT['belt_speed']


def cryst_solid():
    solid = SolidPhase(PATH, mass=0.0, mass_frac=MASSFRAC_SOLID)
    solid.mechanisms = OneDFVMMechanism(
        solid, target_components='C', solvent_name='solvent',
        x_grid=X_GR, distrib_init=np.zeros_like(X_GR))
    return solid


def crystallizer():
    conc = np.array([0., 0., CONC_CRYST, 0., 0.])
    unit = ContinuousCrystallizer(
        integrator=ScipyBackend(), h_conv=H_CONV, diam=VESSEL_DIAM,
        controller=ContinuousVesselController(
            temp_func=lambda t: TEMP_CRYST))
    unit.Phases = [LiquidPhase(PATH, temp=TEMP_CRYST, mass_conc=conc,
                               vol=VOL, name_solv='solvent'),
                   cryst_solid()]
    unit.CrystKinetics = CrystKinetics(SOLUB, nucl_prim=PRIM, nucl_sec=SEC,
                                       growth=GROWTH, dissolution=DISSOL)
    unit.Inlet = LiquidStream(PATH, temp=TEMP_CRYST, mass_conc=conc,
                              vol_flow=FEED_VOLFLOW, name_solv='solvent')
    unit.Utility = CoolingWater(mass_flow=1, temp_in=TEMP_CRYST)
    return unit


def belt_filter():
    filt = ContinuousFilter(**BELT)
    conc = np.array([0., 0., CONC_CRYST, 0., 0.])
    filt.Phases = [LiquidPhase(PATH, temp=TEMP_CRYST, mass_conc=conc,
                               vol=VOL, name_solv='solvent'),
                   cryst_solid()]
    return filt


@pytest.fixture(scope='module')
def flowsheet():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')

        flst = SimulationExec(PATH, flowsheet='CR01 --> F01')
        flst.CR01 = crystallizer()
        flst.F01 = belt_filter()

        grid = np.linspace(0, RUNTIME, 361)
        flst.SolveFlowsheet(
            kwargs_run={'CR01': {'time_grid': grid, 'verbose': False},
                        'F01': {'time_grid': grid, 'verbose': False}},
            verbose=False)

    return flst


def crystal_flow(distrib, vol_flow):
    """Crystal number flow [#/(um s)] from a per-m3-of-slurry density."""
    return np.asarray(distrib) * np.asarray(vol_flow)[..., None]


def crystal_mass_flow(filt, flow):
    return filt.belt.solids_per_area(flow)


def mean_size(flow):
    return np.sum(flow * X_GR ** 4) / np.sum(flow * X_GR ** 3)


def test_filter_receives_the_upstream_trajectory(flowsheet):
    stream = flowsheet.F01.inlet_connections[0].stream

    arrived = getattr(stream, 'y_inlet', None)
    if not arrived:
        arrived = next(getattr(p, 'y_inlet', None) for p in stream
                       if getattr(p, 'y_inlet', None))

    assert 'distrib' in arrived
    assert 'vol_flow' in arrived
    assert np.asarray(arrived['distrib']).shape[1] == len(X_GR)


def test_resolved_feed_equals_crystallizer_discharge(flowsheet):
    cr, filt = flowsheet.CR01, flowsheet.F01
    out = cr.outputs

    # The filter's boundary at the final time, as its right-hand side sees it.
    filt.summary(time_index=-1)
    bnd = filt.belt.boundary

    discharged = crystal_flow(out['distrib'][-1], out['vol_flow'][-1])

    np.testing.assert_allclose(bnd['crystal_flow'], discharged, rtol=1e-6,
                               atol=1e-9 * discharged.max())


def test_crystals_are_conserved_over_the_run(flowsheet):
    cr, filt = flowsheet.CR01, flowsheet.F01
    out = cr.outputs

    t_cr = np.asarray(cr.result.time)
    feed_mass = crystal_mass_flow(filt, crystal_flow(out['distrib'],
                                                     out['vol_flow']))
    fed = np.trapezoid(feed_mass, t_cr)

    assert fed > 0, 'the crystallizer produced no crystals'

    t_f = np.asarray(filt.result.time)
    discharged = np.trapezoid(filt.result.cake_solid_mass_flow, t_f)
    holdup = filt.result.holdup_solid[-1] - filt.result.holdup_solid[0]

    assert discharged + holdup == pytest.approx(fed, rel=2e-3)


def test_cake_csd_is_the_crystallizer_csd_one_residence_earlier(flowsheet):
    cr, filt = flowsheet.CR01, flowsheet.F01
    out = cr.outputs

    t_cr = np.asarray(cr.result.time)
    flows = crystal_flow(out['distrib'], out['vol_flow'])

    sizes = np.array([mean_size(f) if f.sum() > 0 else np.nan
                      for f in flows])

    cake = np.asarray(filt.result.cake_distrib)[-1]
    cake_size = mean_size(cake)

    # Upwind transport is plug flow plus some numerical mixing, so the cake
    # resembles the feed of about one residence time ago, not of now. The
    # crystallizer's product is still coarsening at this point, which is
    # what makes the comparison discriminating.
    lagged = np.interp(t_cr[-1] - RESIDENCE, t_cr, sizes)
    now = sizes[-1]

    assert abs(cake_size - lagged) < abs(cake_size - now)
    assert cake_size == pytest.approx(lagged, rel=2e-3)
