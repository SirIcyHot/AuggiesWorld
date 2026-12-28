"""Comparing two runs, and the judgement the comparison passes.

The arithmetic is the easy part. What these test is the judgement: that
the comparison says when a difference has no cause in the inputs, when
the only cause is the solver, and when one of the runs has not settled.
Those three are how a transient or a tolerance gets read as an effect,
and the page says so before it shows a single number.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]
                       / "Project work" / "Flowsheet"))

from ui import compare                                   # noqa: E402


def stored(run=None, streams=None, settling=None, units=None):
    return {
        "run": {"id": "r", "model": "lite", "runtime_s": 57600.0,
                "points": 161, "overrides": {}, "solver": {},
                "fingerprint": "aaa", **(run or {})},
        "streams": {"species": ["D", "E"],
                    "streams": streams or {}, "balances": {}},
        "series": {"settling": settling or {}},
        "units": {"units": units or {}},
    }


def stream(liquid=None, solid=None, temp=300.0):
    return {"liquid": liquid or {}, "solid": solid or {}, "temp": temp}


# ------------------------------------------------------------ the numbers
def test_both_kinds_of_difference_travel_together():
    pair = compare._pair(0.001, 0.0011)
    assert pair["delta"] == pytest.approx(0.0001)
    assert pair["relative"] == pytest.approx(0.1)
    assert pair["moved"]


def test_a_change_from_zero_has_no_relative_difference():
    """Not infinity, not a crash, and not silently zero."""
    pair = compare._pair(0.0, 0.5)
    assert pair["relative"] is None
    assert pair["moved"] and pair["delta"] == 0.5


def test_noise_is_not_a_difference():
    pair = compare._pair(1.0, 1.0 + 1e-12)
    assert not pair["moved"]


def test_rows_come_back_biggest_absolute_move_first():
    before = {"a": stream({"D": 1.0}), "b": stream({"D": 0.001})}
    after = {"a": stream({"D": 1.01}), "b": stream({"D": 0.002})}
    out = compare.streams(stored(streams=before), stored(streams=after),
                          ["D"])
    assert [row["stream"] for row in out["rows"]] == ["a", "b"]


def test_a_stream_in_only_one_run_is_reported_not_dropped():
    out = compare.streams(stored(streams={"a": stream()}),
                          stored(streams={"a": stream(), "b": stream()}),
                          ["D"])
    missing = [row for row in out["rows"] if row.get("missing")]
    assert [row["stream"] for row in missing] == ["b"]


# ----------------------------------------------------------- the judgement
def test_the_same_inputs_giving_different_answers_is_called_out():
    """The case that means a bug, not a finding."""
    verdict = compare.explained([], moved=True)
    assert verdict["state"] == "unexplained"
    assert "should not happen" in verdict["message"]


def test_a_difference_caused_only_by_the_solver_is_called_out():
    diff = [{"what": "solver.rtol", "kind": "solver",
             "before": 1e-6, "after": 1e-9}]
    verdict = compare.explained(diff, moved=True)
    assert verdict["state"] == "solver-only"
    assert "integration error" in verdict["message"]


def test_an_edit_with_no_effect_is_called_out():
    diff = [{"what": "D01R.X", "kind": "override", "before": 1, "after": 2}]
    verdict = compare.explained(diff, moved=False)
    assert verdict["state"] == "no-effect"


def test_an_ordinary_comparison_says_nothing():
    diff = [{"what": "D01R.X", "kind": "override", "before": 1, "after": 2}]
    assert compare.explained(diff, moved=True)["state"] == "ok"


def test_an_unsettled_run_is_flagged_before_the_table():
    note = compare.settling_note(
        stored(settling={"CR01H": 0.43}), stored(settling={"CR01H": 1e-6}))
    assert note and "baseline is still moving by 43.00%" in note["message"]


def test_two_settled_runs_need_no_warning():
    assert compare.settling_note(stored(settling={"CR01H": 1e-7}),
                                 stored(settling={"CR01H": 1e-8})) is None


# -------------------------------------------------------- the config diff
def test_the_overrides_are_the_headline_difference():
    diff = compare.config_diff(
        {"model": "lite", "overrides": {}},
        {"model": "lite", "overrides": {"D01R.ANTISOLVENT_FLOW": 0.0076}})
    assert diff == [{"what": "D01R.ANTISOLVENT_FLOW", "before": None,
                     "after": 0.0076, "kind": "override"}]


def test_a_different_build_is_reported_even_without_an_override():
    """Two runs of the same config whose builds differ is worth knowing."""
    diff = compare.config_diff({"fingerprint": "aaa"},
                               {"fingerprint": "bbb"})
    assert [item["kind"] for item in diff] == ["build"]


def test_constants_that_differ_between_the_builds_are_listed():
    left = {"D01R": {"constants": [{"key": "D01R.X", "display": "1"},
                                   {"key": "D01R.Y", "display": "2"}]}}
    right = {"D01R": {"constants": [{"key": "D01R.X", "display": "9"},
                                    {"key": "D01R.Y", "display": "2"}]}}
    out = compare.units(stored(units=left), stored(units=right))
    assert out == [{"key": "D01R.X", "before": "1", "after": "9"}]


def test_the_whole_report_hangs_together():
    before = stored(streams={"out": stream({"D": 1.0}, {"E": 0.5})})
    after = stored(run={"overrides": {"D01R.ANTISOLVENT_FLOW": 0.0076},
                        "fingerprint": "bbb"},
                   streams={"out": stream({"D": 0.9}, {"E": 0.6})})
    report = compare.report(before, after)
    assert report["verdict"]["state"] == "ok"
    assert report["streams"]["moved"]
    assert report["after"]["overrides"]
    row = report["streams"]["rows"][0]
    assert row["species"]["D"]["delta"] == pytest.approx(-0.1)
    assert row["species"]["E"]["delta"] == pytest.approx(0.1)


def test_comparing_with_a_run_that_never_finished_says_so():
    """Not "no effect": a cancelled run has no stream table, and
    reporting zero movement from a missing file is a statement about the
    chemistry made from nothing."""
    unfinished = stored(run={"id": "cancelled-one"}, streams={})
    finished = stored(run={"id": "good-one",
                           "overrides": {"D01R.X": 2}},
                      streams={"out": stream({"D": 1.0})})
    report = compare.report(unfinished, finished)
    assert report["verdict"]["state"] == "no-table"
    assert "cancelled-one" in report["verdict"]["message"]
    # and the other way round
    assert compare.report(finished, unfinished)["verdict"]["state"] \
        == "no-table"


def test_two_finished_runs_still_get_a_real_verdict():
    both = compare.report(stored(streams={"out": stream({"D": 1.0})}),
                          stored(streams={"out": stream({"D": 1.0})}))
    assert both["verdict"]["state"] != "no-table"
