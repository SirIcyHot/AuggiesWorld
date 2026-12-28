"""Phase 2's acceptance test: a run started the way the page starts one.

The page posts a config, the server starts ``ui.runner`` as a subprocess,
and a run folder appears. This drives exactly that path -- the job runner,
not a function call -- and then checks the answer against the results the
repository already holds, which were solved on CVode on another machine.

Two integrators agreeing to five digits is the strongest statement
available here about whether the UI changes the answer: it does not.

    python -m pytest tests/ui/test_endtoend.py --runslow -q
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]
                       / "Project work" / "Flowsheet"))

pytest.importorskip("PharmaPy", reason="needs the PharmaPy env")

#: The saved CVode run this is checked against.
REFERENCE = "lite/Coupled/results/flowsheet_lite_concurrent_streams.json"

#: Measured: 0.0009 % on the worst of 163 values, median 0.00003 %. The
#: bound is loose enough for another machine's LSODA and far tighter than
#: anything the reports quote (they give four figures).
TOLERANCE = 0.002


@pytest.mark.slow
def test_a_run_started_as_the_page_starts_one_reproduces_the_saved_results(
        tmp_path):
    from ui import jobs as jobs_mod, models

    runner = jobs_mod.JobRunner(tmp_path / "runs")
    job = runner.start({
        "model": "lite", "runtime_s": 16 * 3600.0, "points": 161,
        "solver": {"integrator": "scipy"},
        "label": "the end-to-end test",
    })
    deadline = time.time() + 20 * 60
    while job.live and time.time() < deadline:
        time.sleep(2.0)
    assert job.status == "done", f"{job.status}: {job.message}\n{job.log()}"

    folder = runner.runs_dir / job.run_id
    ours = json.loads((folder / "streams.json").read_text())["streams"]
    saved = json.loads(
        (models.FLOWSHEET_DIR / REFERENCE).read_text())["streams"]

    assert set(saved) <= set(ours), "the run is missing streams the saved "\
        "results have"

    worst, where = 0.0, ""
    for label, reference in saved.items():
        for phase in ("liquid", "solid"):
            for species, value in reference[phase].items():
                if abs(value) < 1e-9:
                    continue
                mine = ours[label][phase].get(species, 0.0)
                relative = abs(mine - value) / abs(value)
                if relative > worst:
                    worst, where = relative, f"{label}.{phase}.{species}"
        assert ours[label]["temp"] == pytest.approx(
            reference["temp"], rel=1e-5), f"{label} temperature"

    assert worst < TOLERANCE, (
        f"worst disagreement {worst * 100:.4f} % at {where}; the saved run "
        f"was solved on CVode and this one on {job.config['solver']}")


def _solve(tmp_path, label, overrides, hours=16.0, points=41):
    """One solve through the job runner, as the page starts one."""
    import time

    from ui import jobs as jobs_mod, runstore

    runner = jobs_mod.JobRunner(tmp_path / "runs")
    job = runner.start({
        "model": "lite", "runtime_s": hours * 3600.0, "points": points,
        "solver": {"integrator": "scipy"}, "overrides": overrides,
        "label": label,
    })
    deadline = time.time() + 20 * 60
    while job.live and time.time() < deadline:
        time.sleep(2.0)
    assert job.status == "done", f"{label}: {job.message}\n{job.log()}"
    return runstore.load(job.run_id, runner.runs_dir)


@pytest.mark.slow
def test_an_edit_changes_the_answer_in_the_direction_it_should(tmp_path):
    """Phase 3's acceptance case: more antisolvent, less left dissolved.

    D01R's B flow sets how much of D, E and J comes out of solution there.
    Doubling it has to leave less dissolved -- and the baseline already
    crystallizes about 99 % of the three, so the headroom is small and the
    measure has to be the dissolved tail rather than the crystal mass,
    where a 5 % change hides inside a 0.04 % one.
    """
    from ui import models

    models.on_path()
    import D01R

    base = _solve(tmp_path, "baseline", {})
    more = _solve(tmp_path, "doubled",
                  {"D01R.ANTISOLVENT_FLOW": D01R.ANTISOLVENT_FLOW * 2})

    def outlet(stored):
        return stored["streams"]["streams"]["D01R out"]

    # The edit landed: the antisolvent really is in the stream.
    b_before = outlet(base)["liquid"]["B"]
    b_after = outlet(more)["liquid"]["B"]
    assert b_after > b_before * 1.8, (
        f"B in D01R's outlet went {b_before:.4g} -> {b_after:.4g}; the "
        "override did not reach the solver")

    # And it did what the assumption says it does.
    dissolved_before = sum(outlet(base)["liquid"][s] for s in "DEJ")
    dissolved_after = sum(outlet(more)["liquid"][s] for s in "DEJ")
    assert dissolved_after < dissolved_before, (
        f"dissolved D+E+J went {dissolved_before:.4g} -> "
        f"{dissolved_after:.4g}; more antisolvent should leave less in "
        "solution")

    # J is the most soluble of the three, so it has the most to gain.
    assert outlet(more)["solid"]["J"] > outlet(base)["solid"]["J"]

    # The run records what was done, including that it was bound where
    # binding was needed.
    assert more["run"]["overrides"]["D01R.ANTISOLVENT_FLOW"] > 0
    assert more["run"]["override_notes"][0]["status"].startswith("set")
    assert more["run"]["fingerprint"] != base["run"]["fingerprint"]


@pytest.mark.slow
def test_a_refused_override_fails_the_run_instead_of_quietly_solving(
        tmp_path):
    """A bad value must stop the run, not be coerced into a plausible one."""
    import time

    from ui import jobs as jobs_mod, runstore

    runner = jobs_mod.JobRunner(tmp_path / "runs")
    job = runner.start({
        "model": "lite", "runtime_s": 600.0, "points": 3,
        "solver": {"integrator": "scipy"},
        "overrides": {"F01H.SOLIDS_LOSS": 1.4},
    })
    deadline = time.time() + 10 * 60
    while job.live and time.time() < deadline:
        time.sleep(1.0)
    assert job.status == "failed"
    stored = runstore.read_json(runner.runs_dir / job.run_id, "run.json")
    assert stored["status"] == "failed"
    assert "above 1" in stored["error"]["message"]
