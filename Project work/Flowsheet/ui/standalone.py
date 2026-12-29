"""One run as a single HTML file, with nothing to install and no server.

    python -m ui.standalone --run 20261228-193104-lite-444d6344bbfa
    python -m ui.standalone --run latest --out ~/Desktop

The page is the same page: the same ``app.js``, the same charts, the same
stream table. What changes is where the data comes from -- a JSON blob in
a ``<script>`` tag instead of ``/api/...`` -- and that the parts needing a
server are gone. You cannot solve or edit in an exported file, because
there is nothing behind it to solve with; everything you can read, you can
read.

That is the point of exporting at all: a run is an argument about what the
plant does, and an argument that only opens on the machine that made it is
hard to make. This one opens by double-clicking, from an email, on a
machine with no Python.

The file is self-contained in the strict sense -- no network, no fonts, no
CDN -- so it also works offline and in five years, which matters more for
a result than it does for a web page.
"""

from __future__ import annotations

import argparse
import html
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from . import export, layout, models, prove, registry, runstore, server

STATIC = Path(__file__).resolve().parent / "static"


def payload(run_id: str, runs_dir: Path | None = None) -> dict:
    """Everything the page would have fetched, in one object."""
    try:
        stored = runstore.load(run_id, runs_dir)
    except FileNotFoundError:
        stored = None
    if not stored:
        raise SystemExit(f"no run {run_id} in {runs_dir or runstore.RUNS_DIR}")

    model_key = (stored.get("run") or {}).get("model") or ""
    by_unit = {unit: detail.get("constants") or []
               for unit, detail
               in ((stored.get("units") or {}).get("units") or {}).items()}
    built = registry.build(by_unit, prove.parameters(model_key))
    built["model"] = model_key
    built["proved"] = bool(prove.parameters(model_key))
    built["proof_note"] = ""
    return {
        "run": stored,
        "models": server.model_list(),
        "plant": layout.plant(),
        "registry": built,
        "exported": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        # The commit of the code that BUILT this page, which is not the
        # run's provenance.git_commit -- that is the commit the run was
        # solved at, and the page can be exported from a later one. With
        # several exports in a folder this is the only way to tell which
        # build of the UI you are looking at.
        "ui_commit": export.git_commit() or "",
        "ui_dirty": export.git_dirty(),
    }


def _inline(name: str) -> str:
    return (STATIC / name).read_text(encoding="utf-8")


def build(run_id: str, runs_dir: Path | None = None) -> str:
    """The whole page as one string."""
    data = payload(run_id, runs_dir)
    page = _inline("index.html")

    # The three asset tags become the assets. Replacing the tags rather
    # than appending keeps the order the page expects: styles before the
    # body renders, the module last.
    page = page.replace(
        '<link rel="stylesheet" href="style.css">',
        "<style>\n" + _inline("style.css") + "\n</style>")
    blob = json.dumps(data, separators=(",", ":"))
    # "</script>" inside a JSON string would end the tag early; the
    # backslash form means the same thing to JSON and nothing to the HTML
    # parser. Same for the comment openers, which can also end a script.
    blob = (blob.replace("</", "<\\/")
                .replace("<!--", "<\\u0021--"))
    chart = _inline("chart.js").replace("export ", "")
    app = (_inline("app.js")
           .replace("import { lineChart, seriesTable, seriesCsv, "
                    "formatValue, hideTooltip }\n  from './chart.js';", "")
           .replace("import { lineChart, seriesTable, seriesCsv, "
                    "formatValue, hideTooltip } from './chart.js';", ""))
    script = (f'<script id="inlined-run" type="application/json">{blob}'
              f'</script>\n<script>\n{chart}\n{app}\n</script>')
    page = page.replace('<script type="module" src="app.js"></script>',
                        script)

    label = (data["run"].get("run") or {}).get("label") or ""
    title = f"{run_id}{' - ' + label if label else ''}"
    page = re.sub(r"<title>.*?</title>",
                  f"<title>{html.escape(title)}</title>", page,
                  count=1, flags=re.S)
    if f"<title>{html.escape(title)}</title>" not in page:
        raise RuntimeError("index.html has no <title> to replace; the "
                           "export would be named after whatever the "
                           "template says")
    return page


def write(run_id: str, out: Path, runs_dir: Path | None = None) -> Path:
    page = build(run_id, runs_dir)
    out = out / f"{run_id}.html" if out.is_dir() else out
    out.write_text(page, encoding="utf-8")
    return out


def latest(runs_dir: Path | None = None) -> str:
    listed = runstore.listing(runs_dir)
    solved = [run for run in listed if run.get("source") != "imported"]
    if not (solved or listed):
        raise SystemExit("no runs to export")
    return (solved or listed)[0]["id"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", default="latest",
                        help="a run id, or 'latest'")
    parser.add_argument("--out", type=Path, default=Path("."),
                        help="a folder, or a filename")
    parser.add_argument("--runs-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    models.on_path()
    run_id = latest(args.runs_dir) if args.run == "latest" else args.run
    path = write(run_id, args.out, args.runs_dir)
    size = path.stat().st_size
    print(f"{run_id} -> {path} ({size / 1_000_000:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
