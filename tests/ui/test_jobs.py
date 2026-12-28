"""Starting, watching and stopping a solve.

These drive the job runner against a stub solver rather than PharmaPy: what
is being tested is the plumbing -- that a job is tracked, that its output
reaches the page, that a cap and a cancel both actually kill the process,
and that a crash is reported rather than left spinning. A real solve is
slow and would make these tests useless as a quick check; one end-to-end
run through the same path is in test_runner_endtoend.
"""

from __future__ import annotations

import sys
import textwrap
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]
                       / "Project work" / "Flowsheet"))


def waiting_for(check, timeout=20.0, step=0.05):
    """Poll until check() is true, or give up."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if check():
            return True
        time.sleep(step)
    return False


def solver_is(monkeypatch, script: Path, body: str):
    """Point the job runner at a stub instead of ui.runner."""
    from ui import jobs as jobs_mod

    script.write_text(textwrap.dedent(body).strip() + "\n", encoding="utf-8")
    monkeypatch.setattr(jobs_mod.JobRunner, "_command",
                        lambda self, job, folder: [sys.executable,
                                                   str(script)])
    return jobs_mod


def test_the_cap_is_generous_against_every_measured_time():
    """A cap that could kill a healthy solve is worse than no cap."""
    from ui import jobs as jobs_mod, models

    for key, model in models.MODELS.items():
        cap = jobs_mod.cap_minutes(key, 16 * 3600.0)
        assert cap >= jobs_mod.CAP_FLOOR_MINUTES
        if model.wall_min:
            assert cap >= model.wall_min * 2, (
                f"{key}: {cap:.0f} min cap against a measured "
                f"{model.wall_min} min is too tight")


def test_the_cap_scales_with_the_plant_time_asked():
    """An hour of plant should not wait out a sixteen-hour cap.

    Only above the floor: lite solves in a minute or two, so every lite cap
    is the ten-minute floor however much plant is asked for, and the
    scaling is visible on a model that costs real time.
    """
    from ui import jobs as jobs_mod

    expensive = "full_recycle"
    full = jobs_mod.cap_minutes(expensive, 16 * 3600.0)
    short = jobs_mod.cap_minutes(expensive, 3600.0)
    assert full > short >= jobs_mod.CAP_FLOOR_MINUTES
    assert jobs_mod.cap_minutes("lite", 3600.0) \
        == jobs_mod.CAP_FLOOR_MINUTES


def test_an_unknown_or_view_only_model_is_refused(tmp_path):
    from ui import jobs as jobs_mod, models

    runner = jobs_mod.JobRunner(tmp_path)
    with pytest.raises(ValueError, match="unknown model"):
        runner.start({"model": "not-a-model"})

    # The sequential scripts cannot be driven: no build_flowsheet, and the
    # integrator is created inside run_flowsheet. The refusal has to say
    # that rather than "not supported".
    blocked = [key for key, model in models.MODELS.items() if model.blocked]
    assert blocked, "every model is runnable; this test has nothing to check"
    for key in blocked:
        with pytest.raises(ValueError, match="one vessel at a time"):
            runner.start({"model": key})


def test_every_runnable_model_has_a_script_and_a_cost(tmp_path):
    """The Run button offers these, so each has to be real."""
    from ui import jobs as jobs_mod, models

    for key in models.RUNNABLE:
        model = models.MODELS[key]
        assert model.exists, f"{key}: no script at {model.script}"
        assert model.mode == "Coupled", \
            f"{key} is {model.mode}; only coupled scripts can be driven"
        assert jobs_mod.estimate_minutes(key, 16 * 3600.0) > 0, key


def test_a_second_start_joins_the_running_job(tmp_path, monkeypatch):
    """A double click must not start two solves of the same thing."""
    from ui import jobs as jobs_mod

    started = []

    def fake_run(self, job, folder):
        started.append(job.id)
        job.status = "running"
        time.sleep(1.0)
        job.status = "done"
        job.finished = time.time()

    monkeypatch.setattr(jobs_mod.JobRunner, "_run", fake_run)
    runner = jobs_mod.JobRunner(tmp_path)
    config = {"model": "lite", "runtime_s": 60.0, "points": 3}
    first = runner.start(dict(config))
    assert waiting_for(lambda: first.status == "running")
    second = runner.start(dict(config))
    assert second.id == first.id
    assert len(started) == 1


def test_output_reaches_the_log_as_it_arrives(tmp_path, monkeypatch):
    from ui import jobs as jobs_mod

    solver_is(monkeypatch, tmp_path / "chatty.py", """
        import time
        for i in range(3):
            print(f"step {i}", flush=True)
            time.sleep(0.2)
    """)
    runner = jobs_mod.JobRunner(tmp_path / "runs")
    job = runner.start({"model": "lite", "runtime_s": 60.0, "points": 3})
    assert waiting_for(lambda: "step 0" in job.log())
    assert waiting_for(lambda: not job.live)
    assert job.status == "done"
    assert "step 2" in job.log()
    assert job.returncode == 0


def test_a_crash_is_reported_not_left_spinning(tmp_path, monkeypatch):
    from ui import jobs as jobs_mod

    solver_is(monkeypatch, tmp_path / "broken.py", """
        import sys
        print("about to fail")
        sys.exit(3)
    """)
    runner = jobs_mod.JobRunner(tmp_path / "runs")
    job = runner.start({"model": "lite", "runtime_s": 60.0, "points": 3})
    assert waiting_for(lambda: not job.live)
    assert job.status == "failed"
    assert job.returncode == 3
    assert "about to fail" in job.log()
    assert job.message


def test_cancel_actually_kills_it(tmp_path, monkeypatch):
    from ui import jobs as jobs_mod

    solver_is(monkeypatch, tmp_path / "forever.py", """
        import time
        while True:
            time.sleep(0.2)
    """)
    runner = jobs_mod.JobRunner(tmp_path / "runs")
    job = runner.start({"model": "lite", "runtime_s": 60.0, "points": 3})
    assert waiting_for(lambda: job.status == "running")
    runner.cancel(job.id)
    assert waiting_for(lambda: not job.live, timeout=20)
    assert job.status == "cancelled"
    assert job.process.poll() is not None, "the subprocess is still alive"


def test_the_cap_stops_a_solve_that_will_not_finish(tmp_path, monkeypatch):
    """The reason the cap exists: a stalled solve looks like a slow one."""
    from ui import jobs as jobs_mod

    solver_is(monkeypatch, tmp_path / "stalled.py", """
        import time
        while True:
            time.sleep(0.2)
    """)
    monkeypatch.setattr(jobs_mod, "cap_minutes", lambda *a, **k: 1.5 / 60)
    runner = jobs_mod.JobRunner(tmp_path / "runs")
    job = runner.start({"model": "lite", "runtime_s": 60.0, "points": 3})
    assert waiting_for(lambda: not job.live, timeout=30)
    assert job.status == "timed out"
    assert job.process.poll() is not None
    assert "cap" in job.message


def test_a_finished_job_is_forgotten_but_its_run_is_not(tmp_path,
                                                        monkeypatch):
    from ui import jobs as jobs_mod

    solver_is(monkeypatch, tmp_path / "quick.py", 'print("done")')
    runner = jobs_mod.JobRunner(tmp_path / "runs")
    folders = []
    for index in range(4):
        job = runner.start({"model": "lite", "runtime_s": 60.0 + index,
                            "points": 3})
        assert waiting_for(lambda: not job.live)
        folders.append(runner.runs_dir / job.run_id)
    runner.forget_finished(keep=2)
    assert len(runner.listing()) == 2
    assert all(folder.is_dir() for folder in folders), \
        "forgetting a job must not delete its run folder"


def test_the_estimate_matches_what_a_solve_actually_took():
    """Measured here: a 1 h lite check took 0.55 min, 16 h took 1.19.

    An estimate linear in plant time said 0.09 min for the hour, which is
    the kind of wrong that makes people distrust the number and stop
    reading it. Startup does not scale, so it is a separate term.
    """
    from ui import jobs as jobs_mod

    assert jobs_mod.estimate_minutes("lite", 3600.0) == \
        pytest.approx(0.556, abs=0.08)
    assert jobs_mod.estimate_minutes("lite", 16 * 3600.0) == \
        pytest.approx(1.4, abs=0.3)
    # it is never below the startup cost, however little plant is asked
    assert jobs_mod.estimate_minutes("lite", 60.0) >= jobs_mod.STARTUP_MINUTES
