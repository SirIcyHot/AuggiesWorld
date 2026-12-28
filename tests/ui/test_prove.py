"""The prover: how it decides an edit reaches the solver.

The static half (perturbation shapes, where a constant is read, aliases)
needs no flowsheet and is tested here against the real unit scripts. The
dynamic half -- perturb, rebuild, compare -- is tested in
test_hazards.py, which is the same mechanism one parameter at a time.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]
                       / "Project work" / "Flowsheet"))

from ui import models, prove                             # noqa: E402

PROJECT = models.PROJECT_DIR


# --------------------------------------------------------- perturbation
@pytest.mark.parametrize("value", [
    0.0, 1.0, -3.5, 2, True,
    (1000.0, 0.0, 2.0),
    {"D": 0.03, "E": 0.015},
    [1.0, 2.0],
])
def test_every_shape_perturbs_to_something_different(value):
    changed = prove.perturb(value)
    assert repr(changed) != repr(value), f"{value!r} perturbed to itself"


def test_zero_perturbs_away_from_zero():
    """A doubled zero is still zero, which would read as 'no effect'."""
    assert prove.perturb(0.0) != 0.0


def test_a_grid_perturbs_to_a_different_grid():
    grid = np.arange(1.0, 101.0, 10.0)
    changed = prove.perturb(grid)
    assert changed.size != grid.size or not np.allclose(changed, grid)


def test_an_empty_container_is_recognised_as_unprovable():
    for value in ({}, [], (), np.array([])):
        assert prove.empty(value)
    for value in ({"D": 1}, [1], (1,), np.array([1.0]), 0.0):
        assert not prove.empty(value)


# ------------------------------------------------------- where it is read
def test_a_closure_read_is_told_apart_from_a_body_read():
    """D01R is the case the taxonomy was built from.

    ``make_solubility_function`` reads SOLUBILITY_S0 into a local in its
    own body, and the closure it returns reads ANTISOLVENT_K_B on every
    call. One is fixed at build time, the other every time the solver
    asks -- and neither shows up in a build fingerprint.
    """
    where = prove.readers(PROJECT / "D01R" / "D01R.py")
    assert "make_solubility_function" in where["SOLUBILITY_S0"]["direct"]
    assert "make_solubility_function" in where["ANTISOLVENT_K_B"]["closure"]
    assert "make_solubility_function" not in \
        where["SOLUBILITY_S0"]["closure"]


def test_factories_are_found_by_shape_not_by_name():
    where = prove.readers(PROJECT / "D01R" / "D01R.py")
    assert "make_solubility_function" in where["__factories__"]["direct"]


def test_report_only_readers_do_not_count_as_live():
    assert prove.live_readers(["settings_rows", "print_report"]) == []
    assert prove.live_readers(["run_study", "main"]) == []
    assert prove.live_readers(["build_reactor"]) == ["build_reactor"]


def test_an_alias_is_found_and_named():
    """D02H.H_FLOW = D01H.H_FLOW -- editing the alias moves nothing."""
    found = prove.aliases(PROJECT / "D02H" / "D02H.py")
    assert found.get("H_FLOW") == "D01H.H_FLOW"


# ------------------------------------------------------------- the cache
def test_the_proof_cache_is_there_and_agrees_with_the_scripts():
    """Every key in the cache is a real constant of a real unit module."""
    cached = prove.load("lite")
    if not cached:
        pytest.skip("no proof cache; run python -m ui.prove --model lite")
    assert cached["tried"] > 100
    for key, item in cached["parameters"].items():
        unit, _, name = key.partition(".")
        assert (PROJECT / unit / f"{unit}.py").is_file(), key
        assert item["how"], f"{key} has no verdict"
        assert isinstance(item["reaches"], bool)


def test_the_cache_says_the_things_the_docs_claim():
    cached = prove.parameters("lite")
    if not cached:
        pytest.skip("no proof cache")
    # The two cases named in the README and in prove.py's docstring.
    assert cached["D01R.SOLUBILITY_S0"]["how"] == "captured-by-law"
    assert cached["D01R.ANTISOLVENT_FLOW"]["how"] == "build"
    # And the one the whole override layer exists for.
    assert cached["CR02H.FLOW_A_PUSH"]["reaches"]


def test_nothing_is_both_inert_and_reaching():
    cached = prove.parameters("lite")
    if not cached:
        pytest.skip("no proof cache")
    inert = ("unread", "absent", "no-population-balance", "alias")
    for key, item in cached.items():
        if item["how"] in inert:
            assert not item["reaches"], key
        if item["how"] in ("build", "solve-time", "captured-by-law"):
            assert item["reaches"], key
