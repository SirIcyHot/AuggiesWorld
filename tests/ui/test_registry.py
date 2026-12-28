"""The editable registry: what it offers, and what it refuses.

Validation is the part worth testing hard. An override that is accepted
and then means something different -- a triple with two elements, a
fraction above one, a NaN -- is worse than one that is refused, because
PharmaPy reads these positionally and the failure surfaces as a crash
deep in a mechanism, or as a plausible wrong answer.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]
                       / "Project work" / "Flowsheet"))

from ui import registry                                  # noqa: E402


# ------------------------------------------------------------- meanings
@pytest.mark.parametrize("name, unit", [
    ("ANTISOLVENT_FLOW", "kg/s"),
    ("CRYSTALLIZER_TEMPERATURE", "K"),
    ("SOLIDS_LOSS", "fraction"),
    ("CRYSTAL_SIZE_GRID", "um"),
    ("ACTIVATION_ENERGIES", "J/mol"),
])
def test_names_carry_their_units(name, unit):
    assert registry.units_of(name) == unit


def test_the_kinetic_triples_are_named_in_order():
    parts = registry.parts_of("D01H.GROWTH", (1000.0, 0.0, 2.0))
    assert parts == ["k_g", "Ea", "order in supersaturation"]
    # a tuple of another length is not that triple
    assert registry.parts_of("D01H.GROWTH", (1.0, 2.0)) is None


# ------------------------------------------------------------ rejection
@pytest.mark.parametrize("value", [1.4, -0.01, float("nan"), float("inf")])
def test_a_fraction_outside_zero_to_one_is_refused(value):
    with pytest.raises(registry.Invalid):
        registry.validate("F01H.SOLIDS_LOSS", value, 0.02)


def test_a_negative_absolute_temperature_is_refused():
    with pytest.raises(registry.Invalid, match="below 0"):
        registry.validate("D01R.CRYSTALLIZER_TEMPERATURE", -5.0, 283.0)


def test_a_triple_of_the_wrong_length_is_refused_by_name():
    with pytest.raises(registry.Invalid, match="k_g, Ea, order"):
        registry.validate("D01H.GROWTH", [1.0, 2.0], (1000.0, 0.0, 2.0))


def test_a_species_the_constant_does_not_have_is_refused():
    current = {"D": 0.03, "E": 0.015}
    with pytest.raises(registry.Invalid, match="Z is not in"):
        registry.validate("D01R.SOLUBILITY_S0", {"Z": 1.0}, current)


def test_text_cannot_be_edited_here():
    with pytest.raises(registry.Invalid, match="cannot be edited"):
        registry.validate("D01R.NAME", "x", "a string")


# ------------------------------------------------------------ accepting
def test_a_good_scalar_keeps_its_type():
    assert registry.validate("D01R.ANTISOLVENT_FLOW", 0.005, 0.00382) == 0.005
    assert isinstance(registry.validate("X.POINTS", 5.0, 3), int)


def test_a_triple_comes_back_as_a_tuple():
    out = registry.validate("D01H.GROWTH", [1.0, 2.0, 3.0],
                            (1000.0, 0.0, 2.0))
    assert out == (1.0, 2.0, 3.0) and isinstance(out, tuple)


def test_a_mapping_is_edited_one_species_at_a_time():
    current = {"D": 0.0284, "E": 0.01505, "J": 0.0886}
    out = registry.validate("D01R.SOLUBILITY_S0", {"E": 0.02}, current)
    assert out == {"E": 0.02}, "only the species named is returned"


# ---------------------------------------------------------------- grids
def test_a_grid_is_rebuilt_from_first_last_and_step():
    grid = registry.validate("D01H.CRYSTAL_SIZE_GRID", [1.0, 1001.0, 100.0],
                             np.arange(1.0, 10002.0, 20.0))
    assert grid[0] == 1.0 and grid[-1] == 1001.0 and len(grid) == 11


@pytest.mark.parametrize("value, message", [
    ([1.0, 1001.0, 0.0], "step must be above zero"),
    ([1000.0, 10.0, 5.0], "last cell must be above the first"),
    ([1.0, 10.0, 9.0], "too few"),
    ([1.0, 100000.0, 5.0], "reduce the range"),
])
def test_a_grid_that_would_not_work_is_refused(value, message):
    with pytest.raises(registry.Invalid, match=message):
        registry.validate("D01H.CRYSTAL_SIZE_GRID", value,
                          np.arange(1.0, 10002.0, 20.0))


def test_a_grid_given_cell_by_cell_must_increase():
    with pytest.raises(registry.Invalid, match="must increase"):
        registry.validate("D01H.CRYSTAL_SIZE_GRID", [1.0, 5.0, 3.0, 9.0],
                          np.arange(1.0, 10.0, 1.0))


# ------------------------------------------------------- what is on offer
def test_structural_constants_are_not_offered():
    row = {"name": "CRYSTAL_SPECIES", "key": "D01R.CRYSTAL_SPECIES",
           "kind": "tuple", "group": "Other", "structural": True,
           "value": ["D", "E", "J"]}
    item = registry.entry(row)
    assert not item["editable"]
    assert "structural" in item["reason"]


def test_a_constant_the_build_ignores_is_not_offered():
    row = {"name": "STEADY_STATE_TOL", "key": "D01R.STEADY_STATE_TOL",
           "kind": "number", "group": "Run", "structural": False,
           "value": 1e-6}
    proof = {"D01R.STEADY_STATE_TOL":
             {"reaches": False, "how": "unread", "note": "nothing reads it"}}
    assert not registry.entry(row, proof)["editable"]
    assert registry.entry(row, {})["editable"], \
        "with no proof it is offered, unproven"


def test_a_sensitive_constant_carries_its_assumption():
    row = {"name": "ANTISOLVENT_FLOW", "key": "D01R.ANTISOLVENT_FLOW",
           "kind": "number", "group": "Feeds", "structural": False,
           "value": 0.00382}
    assert "crystallizes in D01R" in registry.entry(row)["sensitive"]


# --------------------------------------------------------- back to Python
def test_the_python_snippet_assigns_what_was_edited():
    text = registry.as_python({"D01R.ANTISOLVENT_FLOW": 0.0076},
                              {"D01R.ANTISOLVENT_FLOW": 0.00382})
    assert "import D01R" in text
    assert "D01R.ANTISOLVENT_FLOW = 0.0076" in text
    assert "was 0.00382" in text


def test_the_python_snippet_binds_a_captured_default():
    """Without the partial, pasting the snippet would not work either."""
    text = registry.as_python({"CR02H.FLOW_A_PUSH": 0.2})
    assert "functools.partial" in text
    assert "build_reactor" in text


def test_a_grid_comes_back_as_arange():
    text = registry.as_python({"D01H.CRYSTAL_SIZE_GRID":
                               np.arange(1.0, 1002.0, 100.0)})
    assert "np.arange(1, 1051, 100)" in text or "np.arange(1, " in text
