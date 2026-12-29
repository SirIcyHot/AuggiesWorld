"""The page's own files: they have to parse, and say what they serve.

``node --check`` on a file with ``import`` at the top parses it as a script
and passes, which is how an unterminated template literal in app.js reached
a browser once. These check the files the way the browser loads them.
"""

from __future__ import annotations

import re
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


# --------------------------------------------------- the review's fixes
def test_no_table_sets_its_alignment_on_the_cells_alone():
    """The bug: an inline text-align:left on each <td> left every <th>
    right-aligned by the global rule, so each header sat over the wrong
    edge of its column. Alignment belongs to the table or to a class
    both the header and the cell carry."""
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "text-align:left" not in app, \
        "an inline alignment is back; use table.prose or the wrap class"
    css = (STATIC / "style.css").read_text(encoding="utf-8")
    assert "table.prose th, table.prose td" in css
    assert "td.wrap, th.wrap" in css


def test_headerRow_can_give_a_header_its_column_class():
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "Array.isArray(label)" in app


def test_the_explanations_are_behind_an_info_button():
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "function heading(" in app
    assert app.count("appendChild(heading(") >= 8, \
        "the subtitles should be folded into (i) popovers"
    # reachable without a mouse
    body = app[app.index("function heading("):]
    body = body[:body.index("\nfunction headerRow")]
    assert "aria-expanded" in body and "addEventListener('click'" in body
    assert "button.type = 'button'" in body


def test_the_fonts_are_not_the_system_defaults():
    """Every family the page had before is gone, so the page reads the
    same on the machine that solved it and the one it was mailed to."""
    css = (STATIC / "style.css").read_text(encoding="utf-8")
    for old in ("ui-monospace", "SF Mono", "Cascadia", "Menlo", "Consolas",
                "ui-sans-serif", "system-ui", "Segoe UI", "Roboto",
                "Helvetica", "Arial"):
        assert old not in css, f"{old} is still in the stack"
    assert "JetBrains Mono" in css and "Inter" in css


def test_nothing_is_fetched_for_a_font():
    """An @font-face or an import would break the offline export."""
    css = (STATIC / "style.css").read_text(encoding="utf-8")
    assert "@font-face" not in css
    assert "@import" not in css
    assert "fonts.googleapis" not in css and "http" not in css


def test_the_reactions_have_a_panel_of_their_own():
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "function reactionsPanel(" in app
    # and the header line no longer tries to print the parameters
    summary = app[app.index("['Reactions', unit.reactions"):][:300]
    assert "regions[0].params" not in summary


def test_the_transfer_law_is_expanded_not_just_named():
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "function transferLaw(" in app
    assert "first order in the moving mass" in app
    assert "zero order in the moving mass" in app


# ------------------------------------------------- the second review
def test_the_popover_is_placed_by_measurement():
    """It opened below-left and ran off the window on a long heading.
    A CSS rule cannot fix that: how close an (i) sits to the edge
    depends on the length of the heading it follows."""
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "function positionPop(" in app
    assert "getBoundingClientRect" in app
    assert "pointerenter" in app, "hover must place it too, not only click"
    css = (STATIC / "style.css").read_text(encoding="utf-8")
    assert "left: calc(100% + 8px)" in css, "it should open beside the i"
    assert ".info-wrap.flip .info-pop" in css
    assert ":last-of-type .info-pop" not in css, \
        "the old guess-by-sibling-position rule is back"


def test_a_node_valued_row_is_appended_not_stringified():
    """String(node) is "[object HTMLSpanElement]", which is what the
    Transfer law row printed once its value grew a tooltip."""
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "function dd(value)" in app
    assert "value instanceof Node" in app
    assert "make('dd', null, String(value))" not in app


def test_only_the_proof_column_keeps_a_coloured_badge():
    """Everywhere else the words stay and the coloured oval goes, so
    the reader draws the conclusion rather than reading a verdict."""
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "function badge(kind, text)" in app
    assert "function flagFor(kind, text)" in app
    # flagFor must not produce a .flag any more
    body = app[app.index("function flagFor(kind, text)"):]
    body = body[:body.index("function badge(")]
    assert "'annot'" in body and "flag ${kind}" not in body
    # and badge() is used only in the settings table
    assert app.count("badge('warn', 'model sets this')") == 1
    assert app.count("badge(kind, label)") == 1


def test_the_log_axis_is_floored_a_fixed_number_of_decades_down():
    """CR02R's E crystals pass through 1.5e-315 on the way up from
    zero. Scaling to that gives a 300-decade axis whose labels overlap
    into a smear and whose data is one line at the top."""
    chart = (STATIC / "chart.js").read_text(encoding="utf-8")
    assert "const DECADES = 6" in chart
    assert "yMax / Math.pow(10, DECADES)" in chart
    # and a log axis is no longer refused just because a series starts at 0
    assert "options.logY && yMin > 0" not in chart


def test_the_log_axis_thins_its_labels():
    chart = (STATIC / "chart.js").read_text(encoding="utf-8")
    body = chart[chart.index("function logTicks("):]
    body = body[:body.index("\n}")]
    assert "const most = 8" in body


def test_the_border_is_round_the_plot_area_not_the_panel():
    """On .chart-body it fenced in the axis labels, the title and the
    legend, which makes a card rather than a chart."""
    css = (STATIC / "style.css").read_text(encoding="utf-8")
    body = css[css.index(".chart-body {"):]
    body = body[:body.index("}")]
    assert "border:" not in body, "the outer box should carry no border"
    assert ".plot-frame { fill: none; stroke: var(--text-primary)" in css
    chart = (STATIC / "chart.js").read_text(encoding="utf-8")
    frame = chart[chart.index("class: 'plot-frame'"):]
    frame = frame[:frame.index("}")]
    assert "x: pad.left" in frame and "y: pad.top" in frame
    assert "width: plotWidth" in frame and "height: plotHeight" in frame


def test_the_plots_headings_use_the_info_button():
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    for title in ('Crystals discharged, per unit', 'Temperature',
                  'Dissolved species, per unit'):
        assert f"heading('{title}'" in app, title
        assert f"make('h3', null, '{title}'" not in app, title


def test_the_settings_table_has_one_value_column():
    """It printed the unit script's value beside an input holding the
    same number: 302 of 319 rows saying one thing twice."""
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "headerRow(['setting', 'this model uses', 'comment'])" in app
    assert "'unit script'," not in app
    assert "['c-name', 'c-model', 'c-comment']" in app
    assert "cell.colSpan = 3" in app
    css = (STATIC / "style.css").read_text(encoding="utf-8")
    assert "col.c-value" not in css


def test_the_script_value_survives_where_it_differs():
    """The 17 rows that differ are the ones worth seeing: D01H and D02H
    have growth and primary nucleation switched off."""
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "'annot was'" in app
    assert ".py says ${row.script_value}" in app


def test_the_transfer_law_explains_itself_in_a_popover():
    """"exponential" says nothing, and the explanation was in a title=
    tooltip, which is slow, invisible on a touch screen, and unfound."""
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    body = app[app.index("function transferLaw(note) {"):]
    body = body[:body.index("\n}\n")]
    assert "info('the transfer law'" in body
    assert "span.title =" not in body, "not a title= tooltip"
    # The prose is wrapped and concatenated across source lines, so
    # join the pieces before looking for a phrase.
    prose = re.sub(r"'\s*\+\s*'", "", body)
    prose = " ".join(prose.split())
    for idea in ("no population balance", "m is the mass free to move",
                 "f is the driving force", "It is zero at saturation",
                 "stops at that unit"):
        assert idea in prose, idea


def test_the_info_button_can_be_attached_to_a_value():
    app = (STATIC / "app.js").read_text(encoding="utf-8")
    assert "function info(about, explanation)" in app
    assert "host.appendChild(info(title, explanation))" in app, \
        "heading() should use the same builder"
