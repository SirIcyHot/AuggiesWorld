"""The run store and the HTTP layer, neither of which needs a flowsheet."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]
                       / "Project work" / "Flowsheet"))


def test_the_config_hash_ignores_what_does_not_change_the_answer():
    from ui import runstore

    base = {"model": "lite", "runtime_s": 3600, "points": 61,
            "solver": {"rtol": 1e-6}, "overrides": {"D01R.X": 1}}
    same = dict(base, label="a note", id="whatever", started="yesterday")
    assert runstore.config_hash(base) == runstore.config_hash(same)

    for field, value in (("runtime_s", 7200), ("points", 121),
                         ("model", "med")):
        assert runstore.config_hash(dict(base, **{field: value})) \
            != runstore.config_hash(base)
    assert runstore.config_hash(dict(base, overrides={"D01R.X": 2})) \
        != runstore.config_hash(base)


def test_the_store_lists_and_forgets(tmp_path):
    from ui import runstore

    config = {"model": "lite", "runtime_s": 60.0, "points": 3,
              "status": "ok", "hash": "abc", "provenance": {"wall_s": 1.0}}
    folder = runstore.create("20260101-000000-lite-abc", tmp_path)
    runstore.write_json(folder, "run.json", config)

    listed = runstore.listing(tmp_path)
    assert [run["id"] for run in listed] == ["20260101-000000-lite-abc"]
    assert listed[0]["model"] == "lite"
    assert runstore.find_by_hash("abc", tmp_path) == listed[0]["id"]
    assert runstore.find_by_hash("nope", tmp_path) is None

    runstore.remove(listed[0]["id"], tmp_path)
    assert runstore.listing(tmp_path) == []


def test_a_half_written_run_does_not_break_the_list(tmp_path):
    from ui import runstore

    folder = runstore.create("20260101-000000-lite-abc", tmp_path)
    (folder / "run.json").write_text("{not json")
    assert runstore.listing(tmp_path) == []


@pytest.mark.parametrize("run_id", ["../etc", "a/b", "x\\y", ".."])
def test_the_server_refuses_a_run_id_that_escapes(run_id):
    from ui import server

    assert not server._safe_id(run_id)


def test_the_model_registry_is_complete_and_points_at_real_scripts():
    from ui import models, server

    listed = server.model_list()
    assert listed, "no models registered"
    for entry in listed:
        assert entry["available"], f"{entry['key']}: {entry['script']} missing"
    runnable = [m["key"] for m in listed if m["runnable"]]
    assert runnable == list(models.RUNNABLE)


def test_the_registry_agrees_with_flowsheet_profiles():
    """Both registries key models the same way, or the Assumptions tab is
    quoting another model's text."""
    from ui import assumptions, models

    profiles = assumptions.profiles()
    for key in profiles.MODELS:
        assert key in models.MODELS, (
            f"flowsheet_profiles has {key!r} and ui.models does not")


def test_the_layout_names_streams_the_runs_actually_have():
    """Every stream the plant diagram labels must exist in a stream table."""
    from ui import layout, models

    reference = json.loads(
        (models.FLOWSHEET_DIR / "full/Coupled/results"
         / "flowsheet_map_cache.json").read_text())["streams"]
    plant = layout.plant()
    named = set()
    for block in plant["blocks"]:
        named.update(block["feeds"])
        named.add(block["outlet"])
        if block.get("waste"):
            named.add(block["waste"])
    for edge in plant["edges"]:
        named.add(edge["stream"])
    missing = sorted(name for name in named if name not in reference)
    assert not missing, f"the diagram labels streams no run has: {missing}"


def _literal_from_source(path: Path, name: str):
    """Read one module-level literal without importing the module.

    Importing full/Coupled would rewrite the unit modules for the rest of
    the process, which is the thing the one-model-per-process rule exists to
    prevent -- so the constant is parsed out of the source instead.
    """
    import ast

    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if (isinstance(node, ast.Assign)
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == name):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} not found in {path}")


def test_backfill_balances_match_the_scripts_own():
    """The imported runs derive their balances from the plant layout; those
    pairs have to be the ones full/Coupled/Flowsheet.py defines, or an
    imported run would report a different closure from a solved one."""
    from ui import backfill, models

    script = models.FLOWSHEET_DIR / "full/Coupled/Flowsheet.py"
    expected = _literal_from_source(script, "UNIT_BALANCES")
    derived = backfill._unit_balances()

    assert set(derived) == set(expected)
    for unit, (ins, outs) in expected.items():
        assert set(derived[unit][0]) == set(ins), f"{unit} inlets"
        assert set(derived[unit][1]) == set(outs), f"{unit} outlets"


def test_backfill_plant_streams_match_the_script():
    from ui import backfill, layout, models

    script = models.FLOWSHEET_DIR / "full/Coupled/Flowsheet.py"
    assert set(layout.PLANT_IN) == set(_literal_from_source(script, "PLANT_IN"))
    assert set(layout.PLANT_OUT) == set(
        _literal_from_source(script, "PLANT_OUT"))
    assert backfill._stream_order()
