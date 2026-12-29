"""The exported file: one page, no server, no network.

"Self-contained" is a claim that is easy to make and easy to get wrong --
one forgotten asset and the file works on the machine that made it and
nowhere else. These check the claim the way it will fail.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]
                       / "Project work" / "Flowsheet"))

from ui import runstore, standalone                      # noqa: E402


@pytest.fixture
def exported(tmp_path):
    """A small but complete run, exported."""
    folder = runstore.create("20260101-000000-lite-abc", tmp_path)
    runstore.write_json(folder, "run.json", {
        "id": "20260101-000000-lite-abc", "model": "lite", "status": "ok",
        "runtime_s": 57600.0, "points": 11, "hash": "abc",
        "label": "a run with </script> in its label",
        "solver": {"integrator": "scipy"}, "overrides": {}})
    runstore.write_json(folder, "streams.json", {
        "species": ["D"], "order": ["out"],
        "streams": {"out": {"liquid": {"D": 1.0}, "solid": {},
                            "temp": 300.0, "total": 1.0, "crystals": 0.0}},
        "balances": {}})
    runstore.write_json(folder, "series.json",
                        {"units": {}, "settling": {}})
    runstore.write_json(folder, "units.json", {
        "species": ["D"], "order": ["D01R"], "contested": {},
        "captured_defaults": [], "fingerprint": "abc",
        "units": {"D01R": {"class": "X", "module": "D01R", "mixins": [],
                           "phases": [], "solids": [], "reactions": None,
                           "utility": None, "settings": [],
                           "settings_note": "", "constants": []}}})
    runstore.write_json(folder, "assumptions.json",
                        {"written": {}, "derived": [], "argued_with": []})
    (folder / "report.txt").write_text("a report", encoding="utf-8")
    return standalone.build("20260101-000000-lite-abc", tmp_path)


def test_it_fetches_nothing(exported):
    """No link, no script src, no font, no image: it must open offline."""
    for pattern in (r'<link[^>]+href=', r'<script[^>]+src=',
                    r'@import\b', r'url\(\s*["\']?https?:'):
        assert not re.search(pattern, exported), \
            f"the export still reaches for something: {pattern}"


def test_the_page_and_its_assets_are_all_there(exported):
    assert "<style>" in exported
    assert "lineChart" in exported, "chart.js was not inlined"
    assert "renderStreams" in exported, "app.js was not inlined"
    assert 'id="inlined-run"' in exported


def test_the_module_syntax_is_gone(exported):
    """Inlined in a plain script, an import or export line is a syntax
    error and the whole page is blank."""
    body = exported[exported.index('id="inlined-run"'):]
    assert "\nimport {" not in body
    assert "\nexport function" not in body
    assert "\nexport const" not in body


def test_the_data_survives_being_embedded(exported):
    blob = re.search(
        r'<script id="inlined-run" type="application/json">(.*?)</script>',
        exported, re.S).group(1)
    data = json.loads(blob.replace("<\\/", "</"))
    assert data["run"]["run"]["model"] == "lite"
    assert data["run"]["streams"]["streams"]["out"]["liquid"]["D"] == 1.0
    assert data["plant"]["blocks"], "the plant layout is missing"
    assert data["models"], "the model registry is missing"


def test_a_closing_tag_in_the_data_cannot_end_the_script(exported):
    """The label holds "</script>" on purpose: unescaped it ends the tag
    early and the rest of the page becomes visible garbage."""
    blob = re.search(
        r'<script id="inlined-run" type="application/json">(.*?)</script>',
        exported, re.S).group(1)
    assert "</script>" not in blob
    assert "<\\/script>" in blob
    data = json.loads(blob.replace("<\\/", "</"))
    assert data["run"]["run"]["label"] == "a run with </script> in its label"


def test_the_title_names_the_run(exported):
    title = re.search(r"<title>(.*?)</title>", exported, re.S).group(1)
    assert "20260101-000000-lite-abc" in title


def test_it_refuses_a_run_that_is_not_there(tmp_path):
    with pytest.raises(SystemExit, match="no run"):
        standalone.build("nope", tmp_path)


@pytest.fixture
def small_run(tmp_path):
    """The same minimal run as `exported`, but left on disk so payload()
    can be called against it directly."""
    folder = runstore.create("20260101-000000-lite-abc", tmp_path)
    runstore.write_json(folder, "run.json", {
        "id": "20260101-000000-lite-abc", "model": "lite", "status": "ok",
        "runtime_s": 57600.0, "points": 11, "hash": "abc", "label": "",
        "solver": {"integrator": "scipy"}, "overrides": {}})
    for name, body in (("streams.json", {"species": [], "order": [],
                                         "streams": {}, "balances": {}}),
                       ("series.json", {"units": {}, "settling": {}}),
                       ("units.json", {"species": [], "order": [],
                                       "contested": {},
                                       "captured_defaults": [],
                                       "fingerprint": "abc", "units": {}}),
                       ("assumptions.json", {"written": {}, "derived": [],
                                             "argued_with": []})):
        runstore.write_json(folder, name, body)
    return "20260101-000000-lite-abc", tmp_path


def test_the_export_says_which_build_made_it(small_run):
    """A page carries the run's provenance.git_commit, which is the
    commit the run was SOLVED at. A page can be exported from a later
    commit, so that does not identify the build in front of you -- and
    with several exports side by side that is the thing you need."""
    run_id, runs = small_run
    data = standalone.payload(run_id, runs)
    assert data["exported"], "no export timestamp"
    assert "ui_commit" in data and "ui_dirty" in data
    assert isinstance(data["ui_dirty"], bool)


def test_a_page_built_mid_edit_does_not_claim_a_clean_commit(
        small_run, monkeypatch):
    """git rev-parse HEAD answers the same whether or not the tree has
    changes on top of it, so the stamp has to ask separately."""
    from ui import export

    run_id, runs = small_run
    monkeypatch.setattr(export, "git_dirty", lambda repo=None: True)
    assert standalone.payload(run_id, runs)["ui_dirty"] is True
    monkeypatch.setattr(export, "git_dirty", lambda repo=None: False)
    assert standalone.payload(run_id, runs)["ui_dirty"] is False


def test_the_build_stamp_is_rendered_not_only_stored():
    app = (Path(__file__).resolve().parents[2] / "Project work" / "Flowsheet"
           / "ui" / "static" / "app.js").read_text(encoding="utf-8")
    assert "'Page built'" in app
    assert "'From UI commit'" in app
    assert "uncommitted changes" in app
