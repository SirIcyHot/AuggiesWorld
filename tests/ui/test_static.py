"""The page's own files: they have to parse, and say what they serve.

``node --check`` on a file with ``import`` at the top parses it as a script
and passes, which is how an unterminated template literal in app.js reached
a browser once. These check the files the way the browser loads them.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]
                       / "Project work" / "Flowsheet"))

from ui import models                                    # noqa: E402

STATIC = models.FLOWSHEET_DIR / "ui" / "static"
NODE = shutil.which("node")


@pytest.mark.skipif(NODE is None, reason="needs node to parse the modules")
@pytest.mark.parametrize("name", ["app.js", "chart.js"])
def test_the_modules_parse_as_modules(name):
    source = (STATIC / name).read_text(encoding="utf-8")
    finished = subprocess.run(
        [NODE, "--input-type=module", "--check"], input=source,
        text=True, capture_output=True, timeout=60)
    assert finished.returncode == 0, finished.stderr


def test_the_page_loads_what_the_folder_holds():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    for name in ("app.js", "style.css"):
        assert name in html, f"index.html never loads {name}"
    assert 'type="module"' in html, "app.js imports, so it must be a module"


def test_every_tab_has_a_panel_and_a_renderer():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    tabs = ["flowsheet", "units", "streams", "plots", "assumptions", "solver"]
    for tab in tabs:
        assert f'id="panel-{tab}"' in html, f"no panel for {tab}"
        assert f'id="tab-{tab}"' in html, f"no nav button for {tab}"
        assert f"{tab}: render" in app or f"render{tab.capitalize()}" in app, \
            f"no renderer for {tab}"


def test_the_ids_the_run_panel_drives_are_the_ones_it_builds():
    """The Run panel repaints itself by id; a renamed id fails silently."""
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    for element in ("run-cost", "run-go", "run-again", "run-stop",
                    "run-job", "run-log"):
        assert f"'{element}'" in app, f"{element} is never built"
        assert f"#{element}" in app, f"{element} is built but never read"


# ---------------------------------------------------- phase 4 additions
def test_everything_on_screen_can_be_downloaded():
    """A number you can see and cannot get out is a number you will
    retype, and retyping is where the transcription errors come from."""
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    for builder in ("streamsCsv", "seriesCsv", "unitsCsv",
                    "assumptionsCsv", "diffCsv"):
        assert f"{builder}(" in app, f"no CSV for {builder}"
        assert f"download(\n" in app or "download(" in app


def test_csv_cells_are_quoted():
    """The assumptions are prose, and prose has commas in it."""
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "function csvCell(" in app
    assert 'replace(/"/g, \'""\')' in app


def test_the_offline_page_hides_what_needs_a_server():
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "function startOffline(" in app
    body = app[app.index("function startOffline("):]
    body = body[:body.index("\n}\n")]
    for hidden in ("#export", "#baseline-picker"):
        assert f"$('{hidden}').hidden = true" in body, \
            f"{hidden} still works offline, where it cannot"
    assert "state.offline" in app
    # and the Run button and the edit boxes are behind the same flag
    assert "if (state.offline) {\n    host.appendChild(offlineNote());" in app
    assert "item.editable && !state.offline" in app


def test_the_baseline_picker_cannot_offer_the_run_being_viewed():
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    picker = app[app.index("function fillBaselinePicker("):]
    picker = picker[:picker.index("\n}\n")]
    assert "if (run.id === state.runId) continue;" in picker
    # and it is filled after loadRun has set state.runId, not before
    assert app.index("fillBaselinePicker();") > app.index("setSummary();")
