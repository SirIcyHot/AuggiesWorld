"""The local UI server: stdlib only.

    conda activate PharmaPy
    cd "Project work/Flowsheet"
    python -m ui.server                 # serves and opens the browser
    python -m ui.server --no-browser --port 8765

Nothing here imports PharmaPy or a flowsheet. The server reads run folders
from ``ui/runs/`` and the plain-data registries (``flowsheet_profiles``,
``ui.models``), so it starts instantly and keeps running whatever a solve
does. Solving happens in ``ui.runner``, in its own process, started and
watched by ``ui.jobs`` -- so a solve that wedges cannot take the page with
it, and one that stalls can be stopped.

Endpoints
---------
``GET /api/runs``            the run list, newest first
``GET /api/runs/<id>``       one run, every file in one payload
``DELETE /api/runs/<id>``    forget a run
``GET /api/models``          the model registry, with each model's cost
``GET /api/flowsheet``       the plant layout: blocks, streams, wash blocks
``GET /api/assumptions/<model>``  the written assumptions for a model
``GET /api/jobs``            solves started this session
``POST /api/jobs``           start one; the body is a run config
``GET /api/jobs/<id>``       status, elapsed, and the live log
``POST /api/jobs/<id>/cancel``   stop it
``POST /api/plan``           what a config would cost, and whether it is
                             already solved -- no solve started
``GET /api/parameters/<run>``    what can be edited in that run's model,
                             with the proof that each edit reaches the solver
``POST /api/validate``       check a set of edits without solving: bounds,
                             shapes, and which assumptions they argue with
``POST /api/python``         the same edits as a Python snippet
``GET /api/compare/<a>/<b>`` two runs side by side: what changed in the
                             configuration, and what changed in the answer
``GET /api/export/<run>``    the run as one self-contained HTML file

Bound to 127.0.0.1 only: it reads the repository and will later start
solves, so it is not something to expose on a network.
"""

from __future__ import annotations

import argparse
import json
import traceback
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from . import assumptions as assumptions_mod
from . import jobs as jobs_mod
from . import compare as compare_mod
from . import layout, models, prove, registry, runstore
from . import standalone

STATIC_DIR = Path(__file__).resolve().parent / "static"
CONTENT_TYPES = {".html": "text/html; charset=utf-8",
                 ".js": "text/javascript; charset=utf-8",
                 ".css": "text/css; charset=utf-8",
                 ".json": "application/json; charset=utf-8",
                 ".svg": "image/svg+xml", ".png": "image/png",
                 ".ico": "image/x-icon"}


class Handler(BaseHTTPRequestHandler):
    server_version = "FlowsheetUI/0.2"
    runs_dir: Path = runstore.RUNS_DIR
    runner: jobs_mod.JobRunner | None = None

    # ------------------------------------------------------------ plumbing
    def log_message(self, fmt: str, *args) -> None:        # quieter default
        if self.path.startswith("/api/"):
            print(f"  {self.command} {self.path}")

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, payload, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, separators=(",", ":"),
                          default=runstore._plain).encode()
        self._send(status, body, "application/json; charset=utf-8")

    def _error(self, status: int, message: str) -> None:
        self._json({"error": message}, status)

    # ------------------------------------------------------------ routing
    def do_GET(self) -> None:                              # noqa: N802
        path = unquote(urlparse(self.path).path)
        if not path.startswith("/api/"):
            return self._static(path)
        try:
            return self._api(path)
        except Exception as error:                         # noqa: BLE001
            # Whatever went wrong, the page gets an answer. Letting it
            # raise closes the connection with nothing in it, and the
            # browser reports ERR_EMPTY_RESPONSE -- which says only that
            # something broke, not what, and not where to look.
            traceback.print_exc()
            return self._error(HTTPStatus.INTERNAL_SERVER_ERROR,
                               f"{type(error).__name__}: {error}")

    do_HEAD = do_GET

    def do_POST(self) -> None:                             # noqa: N802
        path = unquote(urlparse(self.path).path)
        try:
            body = self._body()
        except ValueError as error:
            return self._error(HTTPStatus.BAD_REQUEST, str(error))

        # A ValueError from reading the body is the caller's mistake, so
        # it is a 400 with the reason in it. Without this the handler
        # raises, the connection closes with no response at all, and the
        # page reports a network error for what is a typo in the request.
        try:
            if path == "/api/jobs":
                return self._start_job(body)
            if path == "/api/plan":
                return self._plan(body)
            if path == "/api/validate":
                return self._validate(body)
            if path == "/api/python":
                return self._python(body)
        except ValueError as error:
            return self._error(HTTPStatus.BAD_REQUEST, str(error))
        if path.startswith("/api/jobs/") and path.endswith("/cancel"):
            job_id = path[len("/api/jobs/"):-len("/cancel")].strip("/")
            job = self.runner.cancel(job_id)
            if job is None:
                return self._error(HTTPStatus.NOT_FOUND, f"no job {job_id}")
            return self._json(job.summary())
        return self._error(HTTPStatus.NOT_FOUND, "no such endpoint")

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if not length:
            return {}
        if length > 1_000_000:
            raise ValueError("body too large")
        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(f"body is not JSON: {error}") from error

    #: Solver settings, which the page sends nested under "solver" and
    #: anyone writing a request by hand sends at the top level. Both are
    #: accepted; see _config_from.
    SOLVER_KEYS = ("integrator", "rtol", "atol", "maxh", "maxkrylov")

    def _config_from(self, body: dict) -> dict:
        """A run config from the page's form, with the types it forgot.

        Only known keys are copied, so a stray field in the body cannot
        reach the solver. The cost of that is that a solver setting sent
        at the top level -- the obvious thing to write by hand -- used to
        vanish without a word, and the run came back saying CVode when
        the request said SciPy. So they are lifted, and a top-level key
        that disagrees with its nested twin is refused rather than
        silently resolved.
        """
        body = dict(body)
        nested = dict(body.get("solver") or {})
        for key in self.SOLVER_KEYS:
            if key not in body:
                continue
            loose = body.pop(key)
            if nested.get(key) not in (None, "") and nested[key] != loose:
                raise ValueError(
                    f"{key} was sent twice and the two disagree: "
                    f"{loose!r} at the top level, {nested[key]!r} under "
                    f"'solver'. Send it once.")
            nested[key] = loose
        body["solver"] = nested

        config = {
            "model": body.get("model") or "lite",
            "runtime_s": _number(body.get("runtime_s")),
            "points": int(body["points"]) if body.get("points") else None,
            "label": str(body.get("label") or "")[:200],
            "overrides": dict(body.get("overrides") or {}),
            "solver": {},
        }
        solver = body.get("solver") or {}
        if solver.get("integrator"):
            config["solver"]["integrator"] = str(solver["integrator"])
        for key in ("rtol", "atol", "maxh", "maxkrylov"):
            if solver.get(key) not in (None, ""):
                config["solver"][key] = _number(solver[key])
        return config

    def _compare(self, before_id: str, after_id: str) -> None:
        runs = {}
        for run_id in (before_id, after_id):
            if not _safe_id(run_id):
                return self._error(HTTPStatus.BAD_REQUEST,
                                   f"bad run id {run_id!r}")
            try:
                stored = runstore.load(run_id, self.runs_dir)
            except FileNotFoundError:
                stored = None
            if not stored:
                return self._error(HTTPStatus.NOT_FOUND, f"no run {run_id}")
            runs[run_id] = stored
        return self._json(compare_mod.report(runs[before_id],
                                             runs[after_id]))

    def _export(self, run_id: str) -> None:
        if not _safe_id(run_id):
            return self._error(HTTPStatus.BAD_REQUEST, "bad run id")
        try:
            page = standalone.build(run_id, self.runs_dir)
        except SystemExit as error:
            return self._error(HTTPStatus.NOT_FOUND, str(error))
        body = page.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Content-Disposition",
                         f'attachment; filename="{run_id}.html"')
        self.end_headers()
        self.wfile.write(body)

    # ------------------------------------------------- editing a run
    def _run_constants(self, run_id: str) -> tuple[dict, dict, dict]:
        """``(run, {key: row}, proof)`` for a stored run.

        The rows come from the run's own ``units.json``, so what the page
        offers to edit is what that run was actually built with, not what
        the scripts say today.
        """
        if not _safe_id(run_id):
            raise KeyError(run_id)
        stored = runstore.load(run_id, self.runs_dir)
        if not stored:
            raise KeyError(run_id)
        rows: dict[str, dict] = {}
        for unit, detail in _units_of(stored).items():
            for row in detail.get("constants") or []:
                rows[row["key"]] = row
        model_key = (stored.get("run") or {}).get("model") or ""
        return stored, rows, prove.parameters(model_key)

    def _parameters(self, run_id: str) -> None:
        try:
            stored, rows, proof = self._run_constants(run_id)
        except KeyError:
            return self._error(HTTPStatus.NOT_FOUND, f"no run {run_id}")
        by_unit: dict[str, list[dict]] = {}
        for unit, detail in _units_of(stored).items():
            by_unit[unit] = detail.get("constants") or []
        built = registry.build(by_unit, proof)
        model_key = (stored.get("run") or {}).get("model") or ""
        built["model"] = model_key
        built["proved"] = bool(proof)
        built["proof_note"] = "" if proof else (
            f"No proof cache for {model_key}: run "
            f"`python -m ui.prove --model {model_key}` to find out which "
            f"edits reach the solver. Until then every editable constant "
            f"is offered unproven.")
        return self._json(built)

    def _validate(self, body: dict) -> None:
        run_id = str(body.get("run") or "")
        try:
            stored, rows, proof = self._run_constants(run_id)
        except KeyError:
            return self._error(HTTPStatus.NOT_FOUND, f"no run {run_id}")
        patch = dict(body.get("overrides") or {})
        current = {key: row.get("value") for key, row in rows.items()}
        clean, problems = _check(patch, rows)
        contested = (stored.get("units", {}).get("contested") or {})
        from . import assumptions as assumptions_mod

        return self._json({
            "ok": not problems,
            "problems": problems,
            "count": len(clean),
            "argued_with": assumptions_mod.argued_with(clean, contested),
            "unproven": [
                {"key": key,
                 "how": proof.get(key, {}).get("how", "unknown"),
                 "note": proof.get(key, {}).get("note", "")}
                for key in sorted(clean)
                if proof.get(key, {}).get("how") not in ("build", None)],
            "current": {key: current.get(key) for key in clean},
        })

    def _python(self, body: dict) -> None:
        run_id = str(body.get("run") or "")
        try:
            stored, rows, _proof = self._run_constants(run_id)
        except KeyError:
            return self._error(HTTPStatus.NOT_FOUND, f"no run {run_id}")
        patch = dict(body.get("overrides") or {})
        clean, problems = _check(patch, rows)
        if problems:
            return self._error(HTTPStatus.BAD_REQUEST, problems[0]["message"])
        current = {key: rows[key].get("value") for key in clean}
        return self._json({"python": registry.as_python(clean, current)})

    def _plan(self, body: dict) -> None:
        """What this config would cost, and whether it is already solved."""
        config = self._config_from(body)
        model = models.MODELS.get(config["model"])
        if model is None:
            return self._error(HTTPStatus.BAD_REQUEST,
                               f"unknown model {config['model']!r}")
        estimate = jobs_mod.estimate_minutes(config["model"],
                                             config["runtime_s"])
        return self._json({
            "hash": runstore.config_hash(config),
            "cached": self.runner.cached(config),
            "runnable": config["model"] in models.RUNNABLE,
            "estimate_min": round(estimate, 2),
            "measured_min": model.wall_min,
            "measured_on": model.wall_on,
            "cap_min": round(jobs_mod.cap_minutes(config["model"],
                                                  config["runtime_s"]), 1),
            "states": model.states,
            "integrator": model.integrator,
        })

    def _start_job(self, body: dict) -> None:
        config = self._config_from(body)
        if not body.get("force"):
            cached = self.runner.cached(config)
            if cached:
                return self._json({"cached": cached, "started": False,
                                   "hash": runstore.config_hash(config)})
        try:
            job = self.runner.start(config)
        except ValueError as error:
            return self._error(HTTPStatus.BAD_REQUEST, str(error))
        self.runner.forget_finished()
        return self._json({**job.summary(), "started": True},
                          HTTPStatus.ACCEPTED)

    def do_DELETE(self) -> None:                           # noqa: N802
        path = unquote(urlparse(self.path).path)
        if path.startswith("/api/runs/"):
            run_id = path[len("/api/runs/"):].strip("/")
            if not _safe_id(run_id):
                return self._error(HTTPStatus.BAD_REQUEST, "bad run id")
            runstore.remove(run_id, self.runs_dir)
            return self._json({"deleted": run_id})
        return self._error(HTTPStatus.NOT_FOUND, "no such endpoint")

    def _api(self, path: str) -> None:
        if path == "/api/runs":
            return self._json({"runs": runstore.listing(self.runs_dir)})
        if path.startswith("/api/runs/"):
            run_id = path[len("/api/runs/"):].strip("/")
            if not _safe_id(run_id):
                return self._error(HTTPStatus.BAD_REQUEST, "bad run id")
            try:
                return self._json(runstore.load(run_id, self.runs_dir))
            except FileNotFoundError:
                return self._error(HTTPStatus.NOT_FOUND, f"no run {run_id}")
        if path == "/api/models":
            return self._json({"models": model_list(),
                               "integrators": integrator_list(),
                               "default_model": models.DEFAULT_MODEL,
                               "runnable": list(models.RUNNABLE)})
        if path == "/api/flowsheet":
            return self._json(layout.plant())
        if path == "/api/jobs":
            return self._json({"jobs": self.runner.listing()})
        if path.startswith("/api/compare/"):
            parts = [p for p in path[len("/api/compare/"):].split("/") if p]
            if len(parts) != 2:
                return self._error(HTTPStatus.BAD_REQUEST,
                                   "compare wants two run ids")
            return self._compare(*parts)
        if path.startswith("/api/export/"):
            run_id = path[len("/api/export/"):].strip("/")
            if run_id.endswith(".html"):
                run_id = run_id[:-len(".html")]
            return self._export(run_id)
        if path.startswith("/api/parameters/"):
            run_id = path[len("/api/parameters/"):].strip("/")
            return self._parameters(run_id)
        if path.startswith("/api/jobs/"):
            job_id = path[len("/api/jobs/"):].strip("/")
            job = self.runner.get(job_id)
            if job is None:
                return self._error(HTTPStatus.NOT_FOUND, f"no job {job_id}")
            return self._json({**job.summary(), "log": job.log()})
        if path.startswith("/api/assumptions/"):
            key = path[len("/api/assumptions/"):].strip("/")
            return self._json(assumptions_mod.written(key))
        return self._error(HTTPStatus.NOT_FOUND, "no such endpoint")

    def _static(self, path: str) -> None:
        if path in ("/", ""):
            path = "/index.html"
        target = (STATIC_DIR / path.lstrip("/")).resolve()
        if not str(target).startswith(str(STATIC_DIR.resolve())):
            return self._error(HTTPStatus.FORBIDDEN, "outside the static root")
        if not target.is_file():
            return self._error(HTTPStatus.NOT_FOUND, f"no file {path}")
        content = CONTENT_TYPES.get(target.suffix, "application/octet-stream")
        self._send(HTTPStatus.OK, target.read_bytes(), content)


def _check(patch: dict, rows: dict) -> tuple[dict, list]:
    """Validate a patch against a run's stored constants.

    The server has no flowsheet, so "what shape is this constant" comes
    from the exported row rather than from the module. The runner
    validates again against the real object before it applies anything;
    this pass is so the page can say no without starting a process.
    """
    clean: dict = {}
    problems: list[dict] = []
    for key, value in patch.items():
        row = rows.get(key)
        if row is None:
            problems.append({"key": key,
                             "message": f"{key}: not a constant of this run"})
            continue
        if not registry.entry(row).get("editable", False):
            problems.append({"key": key, "message":
                             f"{key}: {registry.entry(row)['reason']}"})
            continue
        try:
            clean[key] = registry.validate(key, value, _shape(row))
        except registry.Invalid as error:
            problems.append({"key": key, "message": str(error)})
    return clean, problems


def _shape(row: dict):
    """A stand-in for the live constant, in the right shape.

    ``units.json`` abbreviates a long grid to ``{cells, start, stop,
    step}``; validation needs something array-shaped to compare against,
    so the grid is rebuilt from that summary.
    """
    import numpy as np

    value = row.get("value")
    if row.get("kind") == "grid" and isinstance(value, dict):
        start = float(value.get("start", 0.0))
        step = float(value.get("step") or 1.0)
        return np.arange(start, float(value.get("stop", start)) + step * 0.5,
                         step)
    if row.get("kind") in ("array", "grid") and isinstance(value, list):
        return np.asarray(value, dtype=float)
    if row.get("kind") == "tuple" and isinstance(value, list):
        return tuple(value)
    return value


def _number(value) -> float | None:
    """A form field as a number, or None; the page sends strings."""
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_id(run_id: str) -> bool:
    """Run ids are the store's own names; nothing with a separator in it."""
    return bool(run_id) and "/" not in run_id and "\\" not in run_id \
        and ".." not in run_id


def _units_of(stored: dict) -> dict:
    """The run's units, for a run that may not have finished writing.

    A solve that was cancelled, capped or killed leaves a folder with
    some files and not others, and ``units.json`` is one of the later
    ones. ``stored["units"]`` is then None rather than absent, so
    ``.get("units", {})`` hands back None and the next ``.get`` raises.
    """
    units = stored.get("units") or {}
    return units.get("units") or {}


def _installed(package: str) -> bool:
    """Is an optional dependency here? Asked once per model list, so the
    Solver tab can grey out what this machine cannot load rather than
    offering it and failing at the import."""
    if not package:
        return True
    import importlib.util

    try:
        return importlib.util.find_spec(package) is not None
    except (ImportError, ValueError):
        return False


#: The integrator choices, and what each needs installed. Sent with the
#: model list so the dropdown can grey out what this machine cannot
#: load, rather than offering it and failing after the click.
INTEGRATORS = (
    ("", "the script's default", ""),
    ("cvode", "CVode (Assimulo, ODE)", "assimulo"),
    ("ida", "IDA (Assimulo, DAE)", "assimulo"),
    ("scipy", "LSODA (SciPy, no Assimulo)", ""),
    ("jax", "BDF on a JAX-compiled RHS, exact Jacobian", "jax"),
    # Both: the compiled right-hand side is JAX's, the integrator is
    # Assimulo's.
    ("jax_cvode", "CVode on a JAX-compiled RHS", "jax,assimulo"),
    ("casadi", "CVODES (CasADi)", "casadi"),
)


def integrator_list() -> list[dict]:
    """Each choice, and whether this machine can actually run it.

    `requires` may name more than one package, comma separated: a
    backend is offered only when every one of them is importable.
    """
    out = []
    for value, text, needs in INTEGRATORS:
        wanted = [name for name in needs.split(",") if name]
        missing = [name for name in wanted if not _installed(name)]
        out.append({"value": value, "text": text,
                    "requires": " and ".join(missing) or needs,
                    "available": not missing})
    return out


def model_list() -> list[dict]:
    """The registry as the Solver tab shows it, cost included."""
    out = []
    for key, model in models.MODELS.items():
        out.append({
            "key": key, "tier": model.tier, "mode": model.mode,
            "module": model.module, "adapter": model.adapter,
            "integrator": model.integrator, "notes": model.notes,
            "wall_min": model.wall_min, "states": model.states,
            "script": str(model.script.relative_to(models.FLOWSHEET_DIR)),
            "available": model.exists,
            "runnable": key in models.RUNNABLE,
            "blocked": model.blocked,
            "requires": model.requires,
            "recommended": model.recommended,
            "wall_on": model.wall_on,
            "scipy_impractical": model.scipy_impractical,
            "is_default": key == models.DEFAULT_MODEL,
            "requires_met": _installed(model.requires),
            # What 16 plant hours would cost, so the Solver tab can rank
            # the models by price without starting any of them.
            "cost_min": round(jobs_mod.estimate_minutes(key, 16 * 3600.0), 1),
        })
    return out


def serve(port: int = 8765, runs_dir: Path | None = None,
          open_browser: bool = True) -> None:
    Handler.runs_dir = runs_dir or runstore.RUNS_DIR
    Handler.runs_dir.mkdir(parents=True, exist_ok=True)
    Handler.runner = jobs_mod.JobRunner(Handler.runs_dir)
    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}/"
    print(f"Flowsheet UI on {url}")
    print(f"  runs:   {Handler.runs_dir}")
    print(f"  solver: {Handler.runner.python}")
    print(f"  can run: {', '.join(models.RUNNABLE)}")
    print(f"  static: {STATIC_DIR}")
    print("  Ctrl-C to stop")
    if open_browser:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        httpd.server_close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--runs-dir", type=Path, default=None)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)
    serve(args.port, args.runs_dir, not args.no_browser)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
