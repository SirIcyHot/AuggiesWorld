"""End-to-end flowsheet test: MSMPR crystallizer --> carousel filter.

PharmaPy's own SimulationExec connects the two units, so the carousel takes
its feed exactly as any refactored unit does: Connections hands it the
crystallizer's Outlet as a template and the outlet trajectory (``outputs``)
as ``y_upstream``, and the feed buffer integrates that trajectory, crystal
size distribution included, cycle by cycle.

The crystallizer is the one from tests/Flowsheet/FlowsheetTester.py
(stage 8), on the scipy backend.

Checks:

- the carousel receives a trajectory carrying the CSD and the feed rate;
- the feed the carousel resolves equals what the crystallizer discharged;
- crystals are conserved over the whole run: what came in is in the buffer,
  the chambers, or the cake discharged so far;
- each discharged cake carries the CSD the crystallizer produced over the
  cycle in which that charge was collected.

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

from CarouselFilter_Refactored import CarouselFilter, Station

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

CYCLE = 120.0
STATIONS = [Station('filter', 5e4), Station('wash', 5e4),
            Station('deliquor', 8e4), Station('discharge', 0.0)]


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


def carousel_filter():
    unit = CarouselFilter(STATIONS, chamber_diam=0.05, cycle_time=CYCLE,
                          alpha=1e10)
    conc = np.array([0., 0., CONC_CRYST, 0., 0.])
    unit.Phases = [LiquidPhase(PATH, temp=TEMP_CRYST, mass_conc=conc,
                               vol=VOL, name_solv='solvent'),
                   cryst_solid()]
    return unit


@pytest.fixture(scope='module')
def flowsheet():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')

        flst = SimulationExec(PATH, flowsheet='CR01 --> CF01')
        flst.CR01 = crystallizer()
        flst.CF01 = carousel_filter()

        grid = np.linspace(0, RUNTIME, 361)
        flst.SolveFlowsheet(
            kwargs_run={'CR01': {'time_grid': grid, 'verbose': False},
                        'CF01': {'time_grid': grid, 'verbose': False}},
            verbose=False)

    return flst


def crystal_flow(distrib, vol_flow):
    """Crystal number flow [#/(um s)] from a per-m3-of-slurry density."""
    return np.asarray(distrib) * np.asarray(vol_flow)[..., None]


def mean_size(flow):
    return np.sum(flow * X_GR ** 4) / np.sum(flow * X_GR ** 3)


def test_carousel_receives_the_upstream_trajectory(flowsheet):
    stream = flowsheet.CF01.inlet_connections[0].stream

    arrived = getattr(stream, 'y_inlet', None)
    if not arrived:
        arrived = next(getattr(p, 'y_inlet', None) for p in stream
                       if getattr(p, 'y_inlet', None))

    assert 'distrib' in arrived
    assert 'vol_flow' in arrived
    assert np.asarray(arrived['distrib']).shape[1] == len(X_GR)


def test_resolved_feed_equals_crystallizer_discharge(flowsheet):
    cr, carousel = flowsheet.CR01, flowsheet.CF01
    out = cr.outputs

    # After the solve the boundary holds the feed at the final time.
    bnd = carousel.cake.boundary
    discharged = crystal_flow(out['distrib'][-1], out['vol_flow'][-1])

    np.testing.assert_allclose(bnd['crystal_flow'], discharged, rtol=1e-6,
                               atol=1e-9 * discharged.max())


def test_crystals_are_conserved_over_the_run(flowsheet):
    cr, carousel = flowsheet.CR01, flowsheet.CF01
    out = cr.outputs

    t_cr = np.asarray(cr.result.time)
    flows = crystal_flow(out['distrib'], out['vol_flow'])
    fed = carousel.cake.solids_per_area(np.trapezoid(flows, t_cr, axis=0))

    assert fed > 0, 'the crystallizer produced no crystals'

    inv = carousel.inventory()
    held = carousel.cake.solids_per_area(
        inv['buffer_crystals'] + inv['chamber_crystals']
        + inv['discharged_crystals'])

    assert held == pytest.approx(fed, rel=2e-3)
    assert carousel.cake.solids_per_area(inv['discharged_crystals']) > 0


def test_each_cake_carries_the_csd_of_its_collection_cycle(flowsheet):
    cr, carousel = flowsheet.CR01, flowsheet.CF01
    out = cr.outputs

    t_cr = np.asarray(cr.result.time)
    flows = crystal_flow(out['distrib'], out['vol_flow'])

    n = carousel.num_stations
    record = carousel.cycle_log[-1]

    # Discharged at the end of cycle k, collected during cycle k - n.
    k = record['cycle']
    t0, t1 = (k - n - 1) * CYCLE, (k - n) * CYCLE

    fine_t = np.linspace(t0, t1, 241)
    window = np.array([np.interp(fine_t, t_cr, flows[:, b])
                       for b in range(len(X_GR))]).T
    collected = np.trapezoid(window, fine_t, axis=0)

    # Compared with the crystallizer's product NOW, which is still
    # coarsening: the cake must look like the collection window instead.
    now = flows[-1]

    cake_size = mean_size(record['discharged_crystals'])

    assert abs(cake_size - mean_size(collected)) < abs(
        cake_size - mean_size(now))
    assert cake_size == pytest.approx(mean_size(collected), rel=2e-3)
