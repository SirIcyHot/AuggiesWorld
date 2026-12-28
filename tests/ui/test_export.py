"""The exported JSON is the contract the UI reads; this pins its shape.

The important check is the first one: the stream table the UI shows has to
be the one the scripts print, to the digit. Everything the page says rests
on that, so it is compared against the lite script's own ``save_streams``
output for the same solved run rather than against a stored copy.
"""

from __future__ import annotations

import json

import pytest


def test_streams_match_the_scripts_own_table(adapter, solved, tmp_path):
    """export.stream_payload == lite.save_streams, for the same run."""
    from ui import export

    reference = json.loads(
        adapter._lite.save_streams(solved, 0.0, tmp_path, "ref.json")
        .read_text())["streams"]
    ours = export.stream_payload(adapter, solved)["streams"]

    assert set(ours) == set(reference)
    for label, entry in reference.items():
        for phase in ("liquid", "solid"):
            for species, value in entry[phase].items():
                assert ours[label][phase][species] == pytest.approx(
                    value, rel=1e-9, abs=1e-15), f"{label}.{phase}.{species}"
        assert ours[label]["temp"] == pytest.approx(entry["temp"], rel=1e-9)
        if "holdup_L" in entry:
            assert ours[label]["holdup_L"] == pytest.approx(
                entry["holdup_L"], rel=1e-9)


def test_stream_totals_are_the_sum_of_their_parts(adapter, solved):
    from ui import export

    payload = export.stream_payload(adapter, solved)
    for label, row in payload["streams"].items():
        parts = sum(row["liquid"].values()) + sum(row["solid"].values())
        assert row["total"] == pytest.approx(parts, rel=1e-9), label
        assert row["crystals"] == pytest.approx(
            sum(row["solid"].values()), rel=1e-9), label


def test_balances_name_streams_that_exist(adapter, solved):
    """A balance that names a missing stream would silently read as zero."""
    from ui import export

    payload = export.stream_payload(adapter, solved)
    for unit, entry in payload["balances"].items():
        for label in entry["inlets"] + entry["outlets"]:
            assert label in payload["streams"], f"{unit} names {label!r}"


def test_series_cover_every_unit_and_share_a_clock(adapter, solved):
    from ui import export

    payload = export.series_payload(adapter, solved)
    assert set(payload["units"]) == set(solved.vessels)
    lengths = set()
    for unit, record in payload["units"].items():
        assert record["time_s"], unit
        lengths.add(len(record["time_s"]))
        for family in ("dissolved", "crystals"):
            for species, values in record[family].items():
                assert len(values) == len(record["time_s"]), \
                    f"{unit}.{family}.{species}"
    assert len(lengths) == 1, "units disagree on how many points were saved"


def test_units_payload_carries_what_the_grid_needs(adapter, solved):
    from ui import export

    payload = export.units_payload(adapter, solved, solved.cv)
    assert payload["fingerprint"]
    for unit, detail in payload["units"].items():
        assert detail["class"], unit
        assert detail["constants"], f"{unit} exported no settings"
        assert any(row["comment"] for row in detail["constants"]), \
            f"{unit} exported no source comments"
        # settings_rows is optional, but it must say why when it is missing
        assert detail["settings"] or detail["settings_note"], unit


def test_everything_written_is_json(adapter, solved, tmp_path):
    """numpy scalars in the payload would break the server, not the test."""
    from ui import export, runstore

    config = {"model": "lite", "runtime_s": 300.0, "points": 5,
              "solver": {"integrator": "scipy"}, "overrides": {}}
    folder = runstore.create("test-run", tmp_path)
    export.write_run(folder, config, adapter, solved, report="hello")

    for name in ("run.json", "streams.json", "series.json", "units.json",
                 "assumptions.json"):
        json.loads((folder / name).read_text())      # raises if not JSON
    loaded = runstore.load("test-run", tmp_path)
    assert loaded["run"]["status"] == "ok"
    assert loaded["report"] == "hello"


def test_a_failed_run_is_recorded_not_lost(tmp_path):
    from ui import export, runstore

    folder = runstore.create("broken", tmp_path)
    export.write_failure(folder, {"model": "lite"},
                         ValueError("the solver gave up"), log="output")
    stored = runstore.read_json(folder, "run.json")
    assert stored["status"] == "failed"
    assert "the solver gave up" in stored["error"]["message"]
    assert stored["error"]["traceback"]
