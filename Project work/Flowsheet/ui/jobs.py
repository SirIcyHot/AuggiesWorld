"""Solves in flight: start one, watch it, stop it.

A job is one ``python -m ui.runner`` subprocess. The server never solves in
its own process, for the reason ``runner`` exists at all -- a model script
rewrites the unit modules when it imports -- and for two more that only
matter once there is a button: a solve that wedges must not take the page
with it, and a solve must be stoppable. ``full`` is an hour and
``full_recycle`` over three, so "stoppable" is not a nicety.

Each job owns the run folder the runner will write, so the page can link to
the result before it exists, and streams the subprocess's stdout into memory
and into ``log.txt`` as it arrives. A wall-clock cap kills a solve that has
stopped making progress: the docstrings record real cases of that
(unpreconditioned GMRES stalling at ``k_d = 5e5 um/s``, a hard saturation
kink taking 25.6 h of wall for 16 h of plant), and a stalled solve is
otherwise indistinguishable from a slow one.

Jobs live in memory. A finished run is on disk and survives a restart; a job
record does not, which is the right way round -- nothing is lost but the
progress log of something already written.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time as clock
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import models, runstore

#: How long a solve may run before it is stopped, by model. Generous against
#: the measured wall times in ``models.MODELS`` -- the cap is for a solve
#: that has stalled, not for one that is merely slow.
DEFAULT_CAP_MINUTES = 90.0
CAP_FACTOR = 4.0          # of the model's measured wall time
CAP_FLOOR_MINUTES = 10.0

#: Importing PharmaPy, importing the model script and building the
#: flowsheet, before the integrator is asked for anything. Measured at
#: about half a minute here, and it does not scale with the plant time, so
#: an estimate without it is badly wrong for a short run: a 1 h lite check
#: takes 0.55 min of which 0.5 is this.
STARTUP_MINUTES = 0.5


def estimate_minutes(model_key: str, runtime_s: float | None = None) -> float:
    """How long this solve should take: startup, then the solving itself."""
    model = models.MODELS.get(model_key)
    measured = model.wall_min if model and model.wall_min else None
    if measured is None:
        return 0.0
    share = (float(runtime_s) / (16 * 3600.0)) if runtime_s else 1.0
    return STARTUP_MINUTES + max(measured - STARTUP_MINUTES, 0.0) * share

#: Keep the last of the subprocess's output in memory for the live log.
LOG_LINES = 400


def cap_minutes(model_key: str, runtime_s: float | None = None) -> float:
    """A wall-clock cap for this model, scaled to how much plant was asked."""
    model = models.MODELS.get(model_key)
    measured = (model.wall_min if model and model.wall_min
                else DEFAULT_CAP_MINUTES)
    estimate = estimate_minutes(model_key, runtime_s) or measured
    return max(estimate * CAP_FACTOR, CAP_FLOOR_MINUTES)


@dataclass
class Job:
    """One solve, running or finished."""

    id: str
    run_id: str
    config: dict[str, Any]
    cap_minutes: float
    status: str = "starting"     # starting | running | done | failed
                                 # | cancelled | timed out
    started: float = field(default_factory=clock.time)
    finished: float | None = None
    returncode: int | None = None
    message: str = ""
    lines: list[str] = field(default_factory=list)
    process: subprocess.Popen | None = field(default=None, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def note(self, text: str) -> None:
        with self._lock:
            self.lines.append(text.rstrip("\n"))
            if len(self.lines) > LOG_LINES:
                del self.lines[:-LOG_LINES]

    def log(self) -> str:
        with self._lock:
            return "\n".join(self.lines)

    @property
    def elapsed_s(self) -> float:
        return (self.finished or clock.time()) - self.started

    @property
    def live(self) -> bool:
        return self.status in ("starting", "running")

    def summary(self) -> dict:
        return {
            "id": self.id, "run_id": self.run_id, "status": self.status,
            "model": self.config.get("model"),
            "runtime_s": self.config.get("runtime_s"),
            "elapsed_s": round(self.elapsed_s, 1),
            "cap_s": round(self.cap_minutes * 60.0, 1),
            "returncode": self.returncode, "message": self.message,
            "live": self.live,
            "overrides": self.config.get("overrides") or {},
        }


class JobRunner:
    """Starts and tracks solves. One per server."""

    def __init__(self, runs_dir: Path | None = None,
                 python: str | None = None):
        self.runs_dir = runs_dir or runstore.RUNS_DIR
        self.python = python or sys.executable
        self.jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------ starting
    def cached(self, config: dict) -> str | None:
        """An identical config already solved, if there is one."""
        return runstore.find_by_hash(runstore.config_hash(config),
                                     self.runs_dir)

    def running_for(self, config: dict) -> Job | None:
        """A live job for the same config, so a double click starts one."""
        digest = runstore.config_hash(config)
        with self._lock:
            for job in self.jobs.values():
                if job.live and runstore.config_hash(job.config) == digest:
                    return job
        return None

    def start(self, config: dict[str, Any]) -> Job:
        model_key = config.get("model")
        if model_key not in models.MODELS:
            raise ValueError(f"unknown model {model_key!r}")
        if model_key not in models.RUNNABLE:
            raise ValueError(f"{model_key} cannot be run from here. "
                             + (models.MODELS[model_key].blocked
                                or "No reason recorded, which is itself a "
                                   "bug in ui/models.py."))
        existing = self.running_for(config)
        if existing is not None:
            return existing

        config = dict(config)
        config.setdefault("overrides", {})
        config.setdefault("solver", {})

        # A solver setting sent at the top level is what anyone writing
        # against this by hand does first, and silently ignoring it hands
        # back a run that says "scipy" in the request and solved on CVode.
        # Lift them, and refuse a collision rather than pick a winner.
        for key in ("integrator", "rtol", "atol", "maxh", "maxkrylov"):
            if key not in config:
                continue
            loose = config.pop(key)
            nested = config["solver"].get(key)
            if nested is not None and nested != loose:
                raise ValueError(
                    f"{key} was sent twice and they disagree: {loose!r} at "
                    f"the top level, {nested!r} under 'solver'. Send it "
                    f"once, under 'solver'.")
            config["solver"][key] = loose
        run_id = runstore.new_id(config)
        config["id"] = run_id
        folder = runstore.create(run_id, self.runs_dir)
        (folder / "config.json").write_text(
            json.dumps(config, indent=1, default=str), encoding="utf-8")

        job = Job(id=uuid.uuid4().hex[:12], run_id=run_id, config=config,
                  cap_minutes=cap_minutes(model_key, config.get("runtime_s")))
        with self._lock:
            self.jobs[job.id] = job
        threading.Thread(target=self._run, args=(job, folder),
                         daemon=True).start()
        return job

    # ------------------------------------------------------------ the work
    def _command(self, job: Job, folder: Path) -> list[str]:
        """The solve, as a command. Its own method so a test can stand in
        for the solver without a PharmaPy environment."""
        return [self.python, "-m", "ui.runner", str(folder / "config.json"),
                "--runs-dir", str(self.runs_dir)]

    def _run(self, job: Job, folder: Path) -> None:
        command = self._command(job, folder)
        job.note(f"$ {' '.join(command)}")
        job.note(f"wall-clock cap {job.cap_minutes:.0f} min")
        try:
            process = subprocess.Popen(
                command, cwd=str(models.FLOWSHEET_DIR),
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1, universal_newlines=True)
        except OSError as error:
            job.status = "failed"
            job.message = f"could not start the solver: {error}"
            job.finished = clock.time()
            job.note(job.message)
            return

        job.process = process
        job.status = "running"
        watchdog = threading.Timer(job.cap_minutes * 60.0,
                                   self._time_out, args=(job,))
        watchdog.daemon = True
        watchdog.start()
        try:
            for line in process.stdout:
                job.note(line)
            process.wait()
        finally:
            watchdog.cancel()
            job.finished = clock.time()
            job.returncode = process.returncode

        if job.status in ("cancelled", "timed out"):
            pass
        elif process.returncode == 0:
            job.status = "done"
            job.message = f"solved in {job.elapsed_s / 60:.2f} min"
        else:
            job.status = "failed"
            stored = runstore.read_json(folder, "run.json") or {}
            error = stored.get("error") or {}
            kind = error.get("type") or "the solver"
            detail = error.get("message") or f"exit code {process.returncode}"
            job.message = f"{kind}: {detail}"
        job.note(job.message)
        try:
            (folder / "log.txt").write_text(job.log(), encoding="utf-8")
        except OSError:
            pass

    def _time_out(self, job: Job) -> None:
        if not job.live:
            return
        job.status = "timed out"
        job.message = (f"stopped after {job.cap_minutes:.0f} min: the cap for "
                       "this model. A solve that passes its cap has usually "
                       "stalled rather than slowed; the log above is where it "
                       "stopped.")
        self._stop(job)

    def cancel(self, job_id: str) -> Job | None:
        job = self.jobs.get(job_id)
        if job is None or not job.live:
            return job
        job.status = "cancelled"
        job.message = f"cancelled after {job.elapsed_s / 60:.2f} min"
        self._stop(job)
        return job

    def _stop(self, job: Job) -> None:
        process = job.process
        if process is None or process.poll() is not None:
            return
        job.note(job.message)
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            job.note("it did not stop; killing it")
            process.kill()

    # ------------------------------------------------------------ reading
    def listing(self) -> list[dict]:
        with self._lock:
            jobs = list(self.jobs.values())
        jobs.sort(key=lambda job: job.started, reverse=True)
        return [job.summary() for job in jobs]

    def get(self, job_id: str) -> Job | None:
        return self.jobs.get(job_id)

    def forget_finished(self, keep: int = 20) -> None:
        with self._lock:
            done = sorted((job for job in self.jobs.values() if not job.live),
                          key=lambda job: job.finished or 0.0)
            for job in done[:-keep] if len(done) > keep else []:
                self.jobs.pop(job.id, None)
