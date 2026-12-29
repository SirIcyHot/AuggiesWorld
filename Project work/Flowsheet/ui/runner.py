"""Solve one flowsheet, in one process, and write the run folder.

    python -m ui.runner config.json
    python -m ui.runner --model lite --runtime 3600 --points 61

A process per solve, for three reasons. The model scripts rewrite the unit
modules when they import, so a process that has loaded one model cannot be
trusted with another (PLAN.md section 4, hazard B). PharmaPy's vessels carry
solver state that a second build would inherit. And a solve that stalls can
be killed without taking the server with it.

The config is the JSON the UI posts:

    {"model": "lite", "runtime_s": 57600, "points": 481,
     "solver": {"integrator": "cvode", "rtol": 1e-6, "atol": 1e-8,
                "maxh": 120.0, "maxkrylov": 25},
     "overrides": {"D01R.ANTISOLVENT_FLOW": 0.005}}

Everything it writes goes under ``ui/runs/<id>/``; stdout is both streamed
(so a caller can tail it) and captured into ``log.txt``.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import time as clock
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import adapters, export, models, runstore


class Tee(io.TextIOBase):
    """Write to the real stream and keep a copy for ``log.txt``."""

    def __init__(self, stream):
        self.stream = stream
        self.buffer_text = io.StringIO()

    def write(self, text: str) -> int:
        self.buffer_text.write(text)
        self.stream.write(text)
        self.stream.flush()
        return len(text)

    def flush(self) -> None:
        self.stream.flush()

    def value(self) -> str:
        return self.buffer_text.getvalue()


def default_config(model: str = models.DEFAULT_MODEL) -> dict[str, Any]:
    return {"model": model, "runtime_s": None, "points": None,
            "solver": {}, "overrides": {}, "label": ""}


def apply_solver(module, solver: dict[str, Any]) -> dict[str, Any]:
    """Put the solver choices onto the model before it builds.

    Tolerances and step limits go into the script's own ``SOLVER_OPTIONS``,
    which every backend reads. ``integrator`` picks the backend: ``cvode``
    (Assimulo, as the scripts ship), ``ida`` (Assimulo's DAE solver) or
    ``scipy`` (LSODA, no Assimulo needed -- the escape hatch for an
    environment without sundials, and how this was developed).
    """
    chosen: dict[str, Any] = {}
    options = getattr(module, "SOLVER_OPTIONS", None)
    if options is None and hasattr(module, "lite"):
        options = getattr(module.lite, "SOLVER_OPTIONS", None)
    if isinstance(options, dict):
        for key in ("rtol", "atol", "maxh", "maxkrylov"):
            if solver.get(key) is not None:
                options[key] = solver[key]
                chosen[key] = solver[key]
    integrator = (solver.get("integrator") or "").lower()
    if integrator:
        chosen["integrator"] = integrator
    return chosen


#: Every integrator backend_for knows. Kept beside it so the CLI and
#: the server cannot drift apart: the server greys out the ones this
#: machine has no package for, but both offer the same set.
INTEGRATORS = ("", "cvode", "ida", "scipy", "jax", "jax_cvode", "casadi")


def backend_for(integrator: str, options: dict):
    """The integrator object, or a refusal that says what to install.

    Assimulo is an optional dependency of PharmaPy: it needs SUNDIALS and
    a Fortran toolchain, so a plain ``pip install pharmapy-org`` leaves
    you with SciPy only. Without this the failure is "No module named
    'assimulo'" from four frames inside PharmaPy, which reads like a
    broken install rather than a choice you can change in the dropdown.
    """
    import importlib.util

    from PharmaPy.IntegratorBackends import (AssimuloBackend,
                                             AssimuloDAEBackend,
                                             ScipyBackend)

    # The traced backends compile the vessel's right-hand side with JAX
    # and hand the integrator an EXACT Jacobian, in place of the
    # difference quotients the others build one column per state. That
    # is the cost that stops full and full_recycle on plain SciPy, so
    # jax is not a nicety here, it is the one route to those models that
    # does not need SUNDIALS.
    if integrator in ("jax", "casadi", "jax_cvode"):
        need = "casadi" if integrator == "casadi" else "jax"
        if importlib.util.find_spec(need) is None:
            raise RuntimeError(
                f"the {integrator} integrator needs {need}, which is not "
                f"installed. It is a plain wheel -- pip install {need} "
                f"(CPU is enough) -- and unlike Assimulo it needs no "
                f"SUNDIALS and no Fortran compiler.")
        from PharmaPy.TracedBackends import (CasadiBackend, JaxAssimuloBackend,
                                             JaxBackend)
        if integrator == "jax":
            return JaxBackend(options=dict(options))
        if integrator == "casadi":
            # CasadiBackend.OPTION_ALIASES translates atol, rtol, maxh,
            # maxsteps, inith and maxord from Assimulo's names, but not
            # maxkrylov -- which every full SOLVER_OPTIONS carries, and
            # which CasADi spells max_krylov. Without this the run dies
            # at once on "RuntimeError: Unknown option: maxkrylov".
            casadi_options = dict(options)
            if "maxkrylov" in casadi_options:
                casadi_options["max_krylov"] = casadi_options.pop("maxkrylov")
            return CasadiBackend(options=casadi_options)
        if importlib.util.find_spec("assimulo") is None:
            raise RuntimeError(
                "jax_cvode is CVode on the JAX-compiled right-hand side, "
                "so it still needs Assimulo. Choose jax for the same "
                "exact Jacobian on scipy's BDF.")
        return JaxAssimuloBackend(options=dict(options))

    # PharmaPy imports Assimulo at solve time, not at construction, so
    # the object builds happily and the failure arrives half an hour in,
    # several frames deep, as "No module named 'assimulo'". Ask now.
    if (integrator not in ("scipy",)
            and importlib.util.find_spec("assimulo") is None):
        raise RuntimeError(
            f"the {integrator or 'cvode'} integrator needs Assimulo, which "
            f"is not installed in this environment. Assimulo wants "
            f"SUNDIALS and a Fortran compiler; conda-forge has a build "
            f"(conda install -c conda-forge assimulo). Choose SciPy LSODA "
            f"in the dropdown to solve without it -- slower, and not an "
            f"option for the DAE model, which needs IDA.")
    if integrator in ("", "cvode", "assimulo"):
        return AssimuloBackend(options=dict(options))
    if integrator == "ida":
        return AssimuloDAEBackend(options=dict(options))
    if integrator == "scipy":
        return ScipyBackend()
    raise ValueError(f"unknown integrator {integrator!r}; expected one of "
                     "cvode, ida, scipy, jax, jax_cvode, casadi")


def solve(config: dict[str, Any], runs_dir: Path | None = None) -> dict:
    """Run one config end to end and return its stored run.json."""
    model_key = config["model"]
    if model_key not in models.MODELS:
        raise SystemExit(f"unknown model {model_key!r}; expected one of "
                         f"{', '.join(models.MODELS)}")

    config = {**default_config(model_key), **config}
    config["started"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    run_id = config.get("id") or runstore.new_id(config)
    folder = runstore.create(run_id, runs_dir)
    config["id"] = run_id

    tee = Tee(sys.stdout)
    adapter = adapters.for_model(model_key)
    try:
        with contextlib.redirect_stdout(tee):
            print(f"model {model_key}: loading {adapter.model.script}")
            module = adapter.load(config.get("overrides") or {})
            config["solver_applied"] = apply_solver(module,
                                                    config.get("solver") or {})

            runtime = config.get("runtime_s") or _default_runtime(module)
            points = config.get("points") or _default_points(module)
            config["runtime_s"], config["points"] = float(runtime), int(points)

            integrator = (config.get("solver") or {}).get("integrator", "")
            if integrator:
                print(f"integrator: {integrator}")

            print(f"solving {runtime / 3600:.2f} h at {points} saved points")
            start = clock.time()
            run = _solve_with(adapter, integrator, runtime, points)
            wall = clock.time() - start
            run.wall_s = getattr(run, "wall_s", None) or wall
            print(f"solved in {wall / 60:.2f} min")

            report = adapter.report(run, run.wall_s)
            stored = export.write_run(folder, config, adapter, run,
                                      report=report, log=tee.value())
        (folder / "log.txt").write_text(tee.value(), encoding="utf-8")
        return stored
    except BaseException as error:                      # record, then re-raise
        stored = export.write_failure(folder, config, error, log=tee.value())
        print(f"\nrun {run_id} failed: {type(error).__name__}: {error}",
              file=sys.stderr)
        raise


def _solve_with(adapter, integrator: str, runtime: float, points: int):
    """Build, swap the backend if asked, and solve."""
    if not integrator:
        return adapter.solve(runtime, points)

    import numpy as np

    module = adapter.module
    options = getattr(module, "SOLVER_OPTIONS", None)
    if options is None and hasattr(module, "lite"):
        options = getattr(module.lite, "SOLVER_OPTIONS", {})
    cv = adapter.build()
    cv.integrator = backend_for(integrator, options or {})
    start = clock.time()
    cv.solve_unit(time_grid=np.linspace(0.0, float(runtime), int(points)),
                  verbose=False)
    wall = clock.time() - start
    return _wrap(adapter, cv, wall)


def _wrap(adapter, cv, wall: float):
    """A solved ConcurrentVessel in the shape the adapter expects."""
    from types import SimpleNamespace

    vessels = dict(cv.members)
    run = SimpleNamespace(cv=cv, vessels=vessels, wall_s=wall,
                          walls={"whole flowsheet": wall},
                          units={"whole flowsheet": cv})
    if adapter.model.adapter == "lite":
        lite = getattr(adapter.module, "lite", adapter.module)
        run.records = {unit: lite.LiteOutlet(v) for unit, v in vessels.items()}
    return run


def _default_runtime(module) -> float:
    for holder in (module, getattr(module, "lite", None)):
        value = getattr(holder, "RUNTIME", None)
        if value:
            return float(value)
    return 16 * 3600.0


def _default_points(module) -> int:
    for holder in (module, getattr(module, "lite", None)):
        value = getattr(holder, "REPORT_POINTS", None)
        if value:
            return int(value)
    return 481


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", nargs="?", type=Path,
                        help="a run config as JSON; omit to use the flags")
    parser.add_argument("--model", default="lite",
                        choices=sorted(models.MODELS),
                        help="which flowsheet model to solve")
    parser.add_argument("--runtime", type=float, default=None,
                        help="simulated time [s]; default the script's")
    parser.add_argument("--points", type=int, default=None,
                        help="saved time points; default the script's")
    parser.add_argument("--integrator", default="",
                        choices=INTEGRATORS,
                        help="backend; scipy needs no Assimulo")
    parser.add_argument("--override", action="append", default=[],
                        metavar="MODULE.CONST=VALUE",
                        help="a parameter override, repeatable")
    parser.add_argument("--label", default="", help="a note for the run list")
    parser.add_argument("--runs-dir", type=Path, default=None,
                        help="where to write the run folder")
    args = parser.parse_args(argv)

    if args.config:
        config = json.loads(args.config.read_text(encoding="utf-8"))
    else:
        config = default_config(args.model)
        config["runtime_s"] = args.runtime
        config["points"] = args.points
        config["label"] = args.label
        config["solver"] = {"integrator": args.integrator} if args.integrator else {}
        config["overrides"] = dict(_parse_override(o) for o in args.override)

    stored = solve(config, args.runs_dir)
    print(f"\nrun {stored['id']} written to "
          f"{runstore.path_for(stored['id'], args.runs_dir)}")
    return 0


def _parse_override(text: str) -> tuple[str, Any]:
    key, _, value = text.partition("=")
    if not key or not value:
        raise SystemExit(f"--override wants MODULE.CONST=VALUE, got {text!r}")
    try:
        return key.strip(), json.loads(value)
    except json.JSONDecodeError:
        return key.strip(), value


if __name__ == "__main__":
    raise SystemExit(main())
