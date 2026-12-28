"""The local UI server: stdlib only, read-only in this phase.

    conda activate PharmaPy
    cd "Project work/Flowsheet"
    python -m ui.server                 # serves and opens the browser
    python -m ui.server --no-browser --port 8765

Nothing here imports PharmaPy or a flowsheet. The server reads run folders
from ``ui/runs/`` and the plain-data registries (``flowsheet_profiles``,
``ui.models``), so it starts instantly and keeps running whatever a solve
does. Solving happens in ``ui.runner``, as its own process; the Run button
that drives it is the next phase, and ``/api/models`` already tells the page
which models are runnable so the button can be wired without a reload.

Endpoints
---------
``GET /api/runs``            the run list, newest first
``GET /api/runs/<id>``       one run, every file in one payload
``GET /api/models``          the model registry, with each model's cost
``GET /api/flowsheet``       the plant layout: blocks, streams, wash blocks
``GET /api/assumptions/<model>``  the written assumptions for a model
``DELETE /api/runs/<id>``    forget a run

Bound to 127.0.0.1 only: it reads the repository and will later start
solves, so it is not something to expose on a network.
"""

from __future__ import annotations

import argparse
import json
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from . import assumptions as assumptions_mod
from . import layout, models, runstore

STATIC_DIR = Path(__file__).resolve().parent / "static"
CONTENT_TYPES = {".html": "text/html; charset=utf-8",
                 ".js": "text/javascript; charset=utf-8",
                 ".css": "text/css; charset=utf-8",
                 ".json": "application/json; charset=utf-8",
                 ".svg": "image/svg+xml", ".png": "image/png",
                 ".ico": "image/x-icon"}


class Handler(BaseHTTPRequestHandler):
    server_version = "FlowsheetUI/0.1"
    runs_dir: Path = runstore.RUNS_DIR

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
        if path.startswith("/api/"):
            return self._api(path)
        return self._static(path)

    do_HEAD = do_GET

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
                               "runnable": list(models.RUNNABLE)})
        if path == "/api/flowsheet":
            return self._json(layout.plant())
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


def _safe_id(run_id: str) -> bool:
    """Run ids are the store's own names; nothing with a separator in it."""
    return bool(run_id) and "/" not in run_id and "\\" not in run_id \
        and ".." not in run_id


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
        })
    return out


def serve(port: int = 8765, runs_dir: Path | None = None,
          open_browser: bool = True) -> None:
    Handler.runs_dir = runs_dir or runstore.RUNS_DIR
    Handler.runs_dir.mkdir(parents=True, exist_ok=True)
    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}/"
    print(f"Flowsheet UI on {url}")
    print(f"  runs:   {Handler.runs_dir}")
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
