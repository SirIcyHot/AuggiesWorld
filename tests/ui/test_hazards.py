"""The three hazards of ui/PLAN.md section 4, as tests.

Each one is a way an override can be accepted and then quietly not reach the
solver. These tests are the reason the UI can be trusted to mean what it
shows, so they are the first ones to keep green.
"""

from __future__ import annotations

import pytest


# ---------------------------------------------------------------- hazard A
def test_captured_defaults_finds_the_known_one(ui):
    """CR02H.FLOW_A_PUSH is a builder default, so a plain setattr is lost."""
    from ui import introspect

    found = introspect.captured_defaults()
    pairs = {(item["module"], item["constant"], item["function"])
             for item in found}
    assert ("CR02H", "FLOW_A_PUSH", "build_reactor") in pairs


def test_captured_defaults_are_all_real(ui):
    """Everything the scan reports really is a constant of that module."""
    import importlib

    from ui import introspect, models

    models.on_path()
    for item in introspect.captured_defaults():
        module = importlib.import_module(item["module"])
        assert hasattr(module, item["constant"]), item


# ---------------------------------------------------------------- hazard B
def test_the_model_rewrites_unit_constants(adapter):
    """Loading lite rewrites unit constants, and the diff finds them."""
    from ui import introspect

    contested = introspect.contested(adapter.before, adapter.after)
    assert contested, "the lite model is known to rewrite constants"
    # The size grids are the clearest case: lite inherits the full model's
    # coarse grids through the tier chain.
    assert any(key.endswith("CRYSTAL_SIZE_GRID") for key in contested)
    for value in contested.values():
        assert value["script"] != value["model"]


def test_contested_values_are_what_the_modules_hold(adapter):
    """``after`` is the live state, so it matches the modules right now."""
    from ui import introspect, models

    now = introspect.snapshot(models.unit_modules())
    for key, value in introspect.contested(adapter.before,
                                           adapter.after).items():
        assert now[key] == value["model"]


# ---------------------------------------------------------------- hazard C
def test_a_plain_override_reaches_the_build(adapter):
    """A constant read in the builder's body: setattr is enough."""
    import importlib

    from ui import introspect

    d01r = importlib.import_module("D01R")
    before = introspect.fingerprint(adapter.build())
    original = d01r.ANTISOLVENT_FLOW
    try:
        d01r.ANTISOLVENT_FLOW = original * 2.0
        after = introspect.fingerprint(adapter.build())
    finally:
        d01r.ANTISOLVENT_FLOW = original
    assert after != before, "doubling the antisolvent flow changed nothing"


def test_a_captured_default_is_lost_without_binding(adapter):
    """The hazard itself: setattr alone does not reach the build."""
    import importlib

    from ui import introspect

    cr02h = importlib.import_module("CR02H")
    before = introspect.fingerprint(adapter.build())
    original = cr02h.FLOW_A_PUSH
    try:
        cr02h.FLOW_A_PUSH = original * 2.0
        after = introspect.fingerprint(adapter.build())
    finally:
        cr02h.FLOW_A_PUSH = original
    assert after == before, (
        "CR02H.FLOW_A_PUSH is no longer a captured default -- good news, but "
        "ui/overrides.py and PLAN.md say it is; update both")


def test_the_override_layer_binds_what_setattr_cannot(adapter):
    """``overrides.apply`` binds the builder, so the edit does land."""
    import importlib

    from ui import introspect, models, overrides

    cr02h = importlib.import_module("CR02H")
    before = introspect.fingerprint(adapter.build())
    original_value = cr02h.FLOW_A_PUSH
    original_builder = cr02h.build_reactor
    try:
        notes = overrides.apply({"CR02H.FLOW_A_PUSH": original_value * 2.0},
                                models.unit_modules())
        assert notes[0]["status"] == "set and bound", notes
        after = introspect.fingerprint(adapter.build())
    finally:
        cr02h.FLOW_A_PUSH = original_value
        cr02h.build_reactor = original_builder
    assert after != before, "the bound override still did not reach the build"


def test_the_fingerprint_is_stable_across_rebuilds(adapter):
    """Two untouched builds agree, or every perturbation test is noise."""
    from ui import introspect

    assert introspect.fingerprint(adapter.build()) == \
        introspect.fingerprint(adapter.build())


@pytest.mark.parametrize("key, value", [
    ("D01R.CRYSTALLIZER_TEMPERATURE", 350.0),
    ("CR01H.FLOW_A", 2.0e-3),
    ("F01H.SOLIDS_LOSS", 0.05),
])
def test_offered_parameters_reach_the_build(adapter, key, value):
    """Every parameter the UI offers must move the built flowsheet.

    This is the shape the whole registry gets in the editing phase: perturb,
    rebuild, require the fingerprint to move. A parameter that fails here
    would be one the UI accepts and the solver never sees.
    """
    import importlib

    from ui import introspect, models, overrides

    module_name, _, attribute = key.partition(".")
    module = importlib.import_module(module_name)
    original = getattr(module, attribute)
    original_builders = {name: getattr(module, name)
                         for name in dir(module)
                         if name.startswith(("build_", "make_"))}
    before = introspect.fingerprint(adapter.build())
    try:
        overrides.apply({key: value}, models.unit_modules())
        after = introspect.fingerprint(adapter.build())
    finally:
        setattr(module, attribute, original)
        for name, builder in original_builders.items():
            setattr(module, name, builder)
    assert after != before, f"{key} does not reach the built flowsheet"
