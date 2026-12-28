"""Shared fixtures for the flowsheet UI tests.

A model is imported at most once per process (importing one rewrites the
unit modules), so the solved lite run is a session fixture and every test
that needs a flowsheet shares it. The run is short on purpose: these tests
check the plumbing, not the chemistry.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

FLOWSHEET = Path(__file__).resolve().parents[2] / "Project work" / "Flowsheet"
sys.path.insert(0, str(FLOWSHEET))

pharmapy = pytest.importorskip("PharmaPy", reason="needs the PharmaPy env")


@pytest.fixture(scope="session")
def ui():
    import ui as package

    return package


@pytest.fixture(scope="session")
def adapter(ui):
    """A lite adapter with its model imported and its flowsheet built."""
    from ui import adapters

    made = adapters.for_model("lite")
    made.load({})
    return made


@pytest.fixture(scope="session")
def built(adapter):
    return adapter.build()


@pytest.fixture(scope="session")
def solved(adapter):
    """A very short lite solve on SciPy, so no Assimulo is needed."""
    import numpy as np
    from PharmaPy.IntegratorBackends import ScipyBackend
    from ui import runner

    cv = adapter.build()
    cv.integrator = ScipyBackend()
    cv.solve_unit(time_grid=np.linspace(0.0, 300.0, 5), verbose=False)
    return runner._wrap(adapter, cv, 0.0)


def pytest_addoption(parser):
    parser.addoption("--runslow", action="store_true",
                     help="also run the end-to-end solve (a minute or two)")


def pytest_configure(config):
    config.addinivalue_line("markers",
                            "slow: a real solve; needs --runslow")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--runslow"):
        return
    skip = pytest.mark.skip(reason="a real solve; pass --runslow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)
