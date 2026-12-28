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
