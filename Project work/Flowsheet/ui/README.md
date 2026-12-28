# Flowsheet UI

A local page for the flowsheets in `Project work/Flowsheet`: the plant, each
unit op and the kinetics it uses, the stream table, the time profiles, the
assumptions behind the run, and the solver settings — six tabs over one
solved run.

Phases 0 to 2 of [`PLAN.md`](PLAN.md) are in: the export, the six tabs, and
the Run button. Editable parameter cells, run comparison and the
self-contained HTML export are the next phases.

## Running it

```bash
conda activate PharmaPy
cd "Project work/Flowsheet"
python -m ui.server
```

It opens `http://127.0.0.1:8765/`. Nothing is installed: the server is
`http.server` from the standard library, and the page is plain HTML, CSS and
ES modules with no bundler and no dependency.

First time, fill it with the results the repository already has:

```bash
python -m ui.backfill
```

That imports every model's saved stream table — the real CVode and IDA runs
— as a view-only run. They hold the final time only, because the repository
saves its profiles as PNGs; solve a model to get the time series.

## Solving

The Solver tab has the form: model, plant time, saved points, integrator,
tolerances. It shows what the solve should cost before you click, streams
the solver's own output into the page while it runs, and stops a solve that
passes its cap. A config already solved opens its run instead of solving it
again — `Solve again anyway` overrides that.

The same thing from a shell:

```bash
python -m ui.runner --model lite
```

Either way it is one solve, one process, one run folder under `ui/runs/`. A
process per solve is not tidiness: the model scripts rewrite the unit
modules as they import, so a process that has loaded one model cannot be
trusted with another. The server never solves in its own process, which is
also what lets a stuck solve be killed without taking the page down.

```bash
python -m ui.runner --model lite --runtime 3600 --points 61   # wiring check
python -m ui.runner --model lite --integrator scipy           # no Assimulo
python -m ui.runner --model lite --override D01R.ANTISOLVENT_FLOW=0.005
```

`--integrator scipy` is the escape hatch for an environment without
sundials; it is also how this was developed and tested, since the container
it was written in cannot build Assimulo. CVode and IDA timings have to come
from your machine.

## What is where

| File | What it does |
|---|---|
| `server.py` | the stdlib HTTP server; imports no flowsheet |
| `jobs.py` | solves in flight: start, watch, cap, cancel |
| `runner.py` | one solve, one process, one run folder |
| `backfill.py` | imports the repository's saved results as runs |
| `models.py` | the model registry: scripts, adapters, measured cost |
| `adapters.py` | one adapter per family of script, so the exporter sees one shape |
| `export.py` | a solved flowsheet → `streams.json`, `series.json`, `units.json` |
| `introspect.py` | reads a built flowsheet; guards the three hazards |
| `overrides.py` | applies a parameter patch without touching your `.py` files |
| `assumptions.py` | written, derived, and argued-with by the overrides |
| `layout.py` | the plant diagram, as the repository's maps draw it |
| `runstore.py` | run folders on disk, and the config hash that caches them |
| `static/` | `index.html`, `app.js`, `chart.js`, `style.css` |

## The three hazards

An override layer can be accepted and then quietly not reach the solver in
three ways. Each is handled by something derived from your code rather than
a list kept by hand, and each is a test in `tests/ui/test_hazards.py`:

- **A constant captured as a builder's default argument** is bound at import,
  so assigning it later does nothing. `introspect.captured_defaults()` finds
  these with an AST pass over the unit scripts — currently one that matters,
  `CR02H.FLOW_A_PUSH` — and `overrides.apply` binds the value onto the
  builder instead.
- **The model scripts rewrite the unit modules on import** (the lite model
  rewrites 17 constants: the size grids it inherits through the tier chain,
  and the nucleation and growth it zeroes in D01H, D02H and D03R). The
  adapter snapshots the constants either side of that import, so the UI can
  show both values, and overrides are applied *after* it.
- **An edit that never reaches the model** is caught by fingerprinting the
  built flowsheet — inlet flows, phase state, every kinetic parameter, the
  jacket, and the link separators where the filter settings live — then
  perturbing each parameter and requiring the fingerprint to move.

## Tests

```bash
python -m pytest tests/ui -q
```

```bash
python -m pytest tests/ui -q --runslow
```

Forty-six tests, in about fourteen seconds; `--runslow` adds the real solve
and takes a minute or so more. They skip themselves if PharmaPy is not
importable.

Two matter more than the rest:

- `test_streams_match_the_scripts_own_table` compares the stream table the
  page shows against the lite script's own `save_streams` for the same
  solved run, to the digit. Everything else the UI says rests on that.
- `test_a_run_started_as_the_page_starts_one_reproduces_the_saved_results`
  solves 16 h through the job runner — the path the button takes — and
  checks it against `flowsheet_lite_concurrent_streams.json`, which was
  solved on CVode. Worst disagreement across 163 values: 0.0009 %, median
  0.00003 %. Two integrators agreeing to five digits is the strongest
  statement available here that the UI does not change the answer.

## Colour

Charts follow the repository's own palette. The four product species keep
the colours `Flowsheet.SPECIES_COLORS` fixes for them, so a species is the
same colour in every panel; the eight vessels have their own eight-slot
scale. Both were checked with a palette validator for lightness, chroma,
colour-vision separation and contrast. Four slots sit below 3:1 against the
light surface, so every chart also carries direct labels at the line ends
and a table view — that is why those are there, not decoration.

Eleven species carry flow and eleven distinguishable hues do not exist, so
the solvents and intermediates are drawn as small multiples, one panel per
species in one ink, rather than cycling colours. Their flows differ by four
orders of magnitude anyway, which one shared axis would hide.
