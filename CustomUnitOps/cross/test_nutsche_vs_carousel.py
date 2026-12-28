# -*- coding: utf-8 -*-
"""Cross-checks between the nutsche filter and the indexing carousel.

A nutsche chamber given the same charge, the same pressures and the same
sequence of steps as one carousel station should discharge the same cake:
the same solids per area, the same loss on drying, the same cloth
resistance. That is the strongest check either unit has, since the two
compute it by different routes -- a stationary chamber working through a
schedule in time against a station the carousel rotates through position.

It lives in its own file because it belongs to neither unit. Both
``test_nutsche_filter.py`` and ``test_carousel_filter_mpv.py`` stand alone
and import nothing of the other unit, so either module can be pulled out on
its own with its tests; this file is the only one that needs both, and it is
the only one that has to be left behind.

The nutsche fixtures are imported rather than rebuilt so the charge and the
step list are the same ones its own tests use, by construction.

Run with MKL_THREADING_LAYER=SEQUENTIAL if numpy crashes on import (Windows).
"""

import numpy as np
import pytest

from CarouselFilter_Refactored import (CarouselCVode, CarouselFilter,
                                       Fouling as CarouselFouling, Station)
from NutscheFilter_Refactored import NutscheFilter
from test_carousel_filter_mpv import make_carousel
# T, the step list and the charge come from the nutsche's own tests, so the
# two units are compared on identical input. quiet and dried are fixtures:
# pytest registers them by the name they are bound to here.
from test_nutsche_filter import (T, cycle, dried, make_nutsche,  # noqa: F401
                                 quiet, run, wash_stream)


def test_is_not_a_carousel():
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
    carousel = make_carousel(station_list=stations,
                            fouling=CarouselFouling(1e10))
    carousel.WashInlet = wash_stream()
    carousel.solve_unit(time_grid=np.linspace(0, 7 * T, 71), verbose=False)
    last, cake = carousel.cycle_log[-1], dried.cycle_log[0]
    assert cake['discharged_temp'] == pytest.approx(last['discharged_temp'],
                                                    abs=0.1)
    assert cake['cloth_at_discharge'] == pytest.approx(
        last['cloth_at_discharge'], rel=1e-4)
    assert cake['lod'] < 1e-5
