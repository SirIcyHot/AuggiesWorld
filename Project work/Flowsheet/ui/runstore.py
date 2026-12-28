"""Where a run's results live on disk.

One folder per run under ``ui/runs/``:

    run.json        the config it was asked for, plus provenance and status
    streams.json    every stream at the final time, and the mass balances
    series.json     each unit's discharge vs time
    units.json      what each unit op is, and the kinetics it was built with
    assumptions.json  written, derived, and argued with by the overrides
    report.txt      the script's own report, captured verbatim
    log.txt         stdout and stderr of the solve

A run is named for when it started and what it is, and carries the hash of
its config. Two requests with the same config hash are the same run, so the
UI can answer from the store instead of solving again -- which is what makes
comparing cases bearable when a solve costs minutes.

The store is plain files on purpose: no database, no lock, nothing to
migrate, and a run folder can be zipped and sent to someone.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

RUNS_DIR = Path(__file__).resolve().parent / "runs"

FILES = ("run.json", "streams.json", "series.json", "units.json",
         "assumptions.json", "report.txt", "log.txt")


def config_hash(config: dict[str, Any]) -> str:
    """A stable digest of the parts of a config that change the answer."""
    material = {
        "model": config.get("model"),
        "runtime_s": config.get("runtime_s"),
        "points": config.get("points"),
        "solver": config.get("solver") or {},
        "overrides": config.get("overrides") or {},
    }
    text = json.dumps(material, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def new_id(config: dict[str, Any], when: datetime | None = None) -> str:
    when = when or datetime.now(timezone.utc)
    return (f"{when:%Y%m%d-%H%M%S}-{config.get('model', 'run')}"
            f"-{config_hash(config)}")


def path_for(run_id: str, runs_dir: Path | None = None) -> Path:
    return (runs_dir or RUNS_DIR) / run_id


def create(run_id: str, runs_dir: Path | None = None) -> Path:
    folder = path_for(run_id, runs_dir)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def write_json(folder: Path, name: str, payload: Any) -> Path:
    """Write one result file, compactly but still readable."""
    path = folder / name
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(payload, separators=(",", ":"), default=_plain),
                   encoding="utf-8")
    os.replace(tmp, path)
    return path


def _plain(value: Any):
    """Last resort for numpy scalars and arrays that slipped through."""
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def read_json(folder: Path, name: str) -> Any | None:
    path = folder / name
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def listing(runs_dir: Path | None = None) -> list[dict]:
    """Every run, newest first, as the index needs it."""
    folder = runs_dir or RUNS_DIR
    if not folder.is_dir():
        return []
    runs = []
    for entry in sorted(folder.iterdir()):
        if not entry.is_dir():
            continue
        config = read_json(entry, "run.json")
        if config is None:
            continue
        runs.append({
            "id": entry.name,
            "model": config.get("model"),
            "status": config.get("status", "unknown"),
            "runtime_s": config.get("runtime_s"),
            "points": config.get("points"),
            "wall_s": (config.get("provenance") or {}).get("wall_s"),
            "started": (config.get("provenance") or {}).get("started"),
            "hash": config.get("hash"),
            "overrides": config.get("overrides") or {},
            "source": config.get("source", "solved"),
            "has_series": (entry / "series.json").is_file(),
        })
    # Newest first, by when the run started rather than by folder name: an
    # imported run is named for its model, not for a time, so sorting by
    # name would bury the run just solved underneath all of them.
    runs.sort(key=lambda run: (run["started"] or "", run["id"]), reverse=True)
    return runs


def find_by_hash(digest: str, runs_dir: Path | None = None) -> str | None:
    """The newest finished run with this config hash, if there is one."""
    for run in listing(runs_dir):
        if run["hash"] == digest and run["status"] == "ok":
            return run["id"]
    return None


def load(run_id: str, runs_dir: Path | None = None) -> dict:
    """Every file of one run, for the UI to render in one request."""
    folder = path_for(run_id, runs_dir)
    if not folder.is_dir():
        raise FileNotFoundError(run_id)
    report = folder / "report.txt"
    log = folder / "log.txt"
    return {
        "id": run_id,
        "run": read_json(folder, "run.json"),
        "streams": read_json(folder, "streams.json"),
        "series": read_json(folder, "series.json"),
        "units": read_json(folder, "units.json"),
        "assumptions": read_json(folder, "assumptions.json"),
        "report": report.read_text(encoding="utf-8") if report.is_file() else "",
        "log": log.read_text(encoding="utf-8") if log.is_file() else "",
    }


def remove(run_id: str, runs_dir: Path | None = None) -> None:
    folder = path_for(run_id, runs_dir)
    if folder.is_dir():
        shutil.rmtree(folder)
