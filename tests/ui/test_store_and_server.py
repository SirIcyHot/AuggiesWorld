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


# --------------------------------------------------------------- editing
def _run_with_constants(tmp_path):
    """A minimal stored run, enough for the editing endpoints."""
    from ui import runstore

    folder = runstore.create("20260101-000000-lite-abc", tmp_path)
    runstore.write_json(folder, "run.json",
                        {"model": "lite", "status": "ok", "hash": "abc",
                         "runtime_s": 3600.0, "points": 11})
    runstore.write_json(folder, "units.json", {
        "contested": {},
        "units": {"D01R": {"constants": [
            {"name": "ANTISOLVENT_FLOW", "key": "D01R.ANTISOLVENT_FLOW",
             "kind": "number", "group": "Feeds", "structural": False,
             "value": 0.00382, "display": "0.00382", "comment": ""},
            {"name": "SOLIDS_LOSS", "key": "D01R.SOLIDS_LOSS",
             "kind": "number", "group": "Filter", "structural": False,
             "value": 0.02, "display": "0.02", "comment": ""},
            {"name": "CRYSTAL_SPECIES", "key": "D01R.CRYSTAL_SPECIES",
             "kind": "tuple", "group": "Other", "structural": True,
             "value": ["D", "E", "J"], "display": "...", "comment": ""},
        ]}}})
    return "20260101-000000-lite-abc"


def test_the_registry_offers_numbers_and_refuses_structure(tmp_path):
    from ui import registry, server

    run_id = _run_with_constants(tmp_path)
    server.Handler.runs_dir = tmp_path
    rows = {}
    for unit, detail in (__import__("json").loads(
            (tmp_path / run_id / "units.json").read_text())["units"]).items():
        for row in detail["constants"]:
            rows[row["key"]] = row

    built = registry.build({"D01R": list(rows.values())}, {})
    offered = {item["key"]: item["editable"]
               for item in built["units"]["D01R"]}
    assert offered["D01R.ANTISOLVENT_FLOW"]
    assert not offered["D01R.CRYSTAL_SPECIES"]
    assert built["editable"] == 2


def test_validation_refuses_before_a_process_is_started(tmp_path):
    """The point of the endpoint: say no without a solve."""
    from ui import server

    run_id = _run_with_constants(tmp_path)
    rows = {}
    for detail in (__import__("json").loads(
            (tmp_path / run_id / "units.json").read_text())["units"]).values():
        for row in detail["constants"]:
            rows[row["key"]] = row

    clean, problems = server._check({"D01R.SOLIDS_LOSS": 1.4}, rows)
    assert not clean and "above 1" in problems[0]["message"]

    clean, problems = server._check({"D01R.CRYSTAL_SPECIES": ["X"]}, rows)
    assert not clean and "structural" in problems[0]["message"]

    clean, problems = server._check({"D01R.NOPE": 1}, rows)
    assert not clean and "not a constant" in problems[0]["message"]

    clean, problems = server._check({"D01R.ANTISOLVENT_FLOW": 0.0076}, rows)
    assert clean == {"D01R.ANTISOLVENT_FLOW": 0.0076} and not problems


def test_a_grid_summary_is_rebuilt_for_validation(tmp_path):
    """units.json stores a long grid as a summary, not as its cells."""
    from ui import server

    shape = server._shape({"kind": "grid",
                           "value": {"cells": 101, "start": 1.0,
                                     "stop": 10001.0, "step": 100.0}})
    assert len(shape) == 101 and shape[0] == 1.0 and shape[-1] == 10001.0
