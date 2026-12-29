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


# ------------------------------- a perturbation the model is right to reject
def test_a_composition_is_perturbed_downwards():
    """Scaling {species: mass fraction} up by 1.37 pushes the sum past
    one, and the build is right to raise. That reported CR01H.FEED_B and
    CR02H.FEED_A_PUSH as "the build fails -- Solute mass fractions sum to
    1.39643 > 1", which is a verdict on the prover, not the constant."""
    from ui.prove import perturb

    feed = {"A": 0.213, "B": 0.08}
    nudged = perturb(feed)
    assert sum(nudged.values()) <= 1.0
    assert all(nudged[k] != v for k, v in feed.items()), "nothing moved"
    assert set(nudged) == set(feed)


def test_a_mapping_that_is_not_a_composition_still_scales_up():
    from ui.prove import perturb

    flows = {"a": 5.0, "b": 2.0}
    assert all(perturb(flows)[k] > v for k, v in flows.items())


def test_an_all_zero_composition_still_moves():
    from ui.prove import perturb

    nudged = perturb({"A": 0.0, "B": 0.0})
    assert sum(nudged.values()) <= 1.0
    assert all(v > 0 for v in nudged.values())


def test_perturbing_an_array_keeps_its_length():
    """Widening a grid's step halved its size, so every CRYSTAL_SIZE_GRID
    came back as "operands could not be broadcast together with shapes
    (42,) (21,)" -- a different-shaped constant, not a different value."""
    import numpy as np

    from ui.prove import perturb

    grid = np.linspace(1.0, 100.0, 21)
    nudged = perturb(grid)
    assert nudged.shape == grid.shape
    assert np.all(np.diff(nudged) > 0), "a size grid must stay increasing"
    assert not np.allclose(nudged, grid)


def test_no_constant_is_reported_as_a_build_failure():
    """Any 'error' left in a proof cache is a perturbation the prover
    should not be making -- the five that were there were all its own."""
    import json

    from ui import models

    for path in sorted((models.FLOWSHEET_DIR / "ui" / "proof").glob("*.json")):
        cached = json.loads(path.read_text(encoding="utf-8"))
        broken = {name: item["note"]
                  for name, item in cached["parameters"].items()
                  if item["how"] == "error"}
        assert not broken, f"{path.name}: {broken}"
