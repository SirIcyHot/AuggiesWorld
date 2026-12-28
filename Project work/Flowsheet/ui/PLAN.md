# Flowsheet UI — plan

A local, Aspen/Excel-flavoured front end for the flowsheets in
`Project work/Flowsheet`: see every unit op and the kinetics it uses, edit the
numbers, pick the solver, press Run, and read the stream table, the time
profiles and the assumptions that went with that run.

Decisions taken (2026-12-28): stdlib-only server, edits as a JSON override layer
with a "copy as Python" export, **lite model first** for the Run button, and a
self-contained HTML export per run.

---

## 1. What the UI rests on (already in your code)

The scripts are unusually well set up for this; most of the data layer is
reading what is already there rather than inventing it.

| Need | Already exists |
|---|---|
| Unit list, classes, solids per unit, links, separator settings | `full/Coupled/results/flowsheet_map_cache.json` (`streams`/`units`/`links`/`balances`/`system`) |
| Model registry: title, tier, summary, source script, solver, run time, states | `flowsheet_profiles.py` → `MODELS`, `FULL_PB_SCRIPTS` |
| Assumptions, per model and per unit | `flowsheet_profiles.py` → `SHARED_ASSUMPTIONS`, `changes`, `units`, `PB_UNITS`, `LITE_UNITS` |
| Stream table at the final time | `Flowsheet.stream_table()`, `holdups()`, `stream_volume.py` |
| Mass closure and plant balance | `UNIT_BALANCES`, `PLANT_IN`, `PLANT_OUT`, `print_report()` |
| Per-unit settings as (group, setting, value) rows | `settings_rows()` in all 11 unit scripts |
| Diagnostics worth surfacing | `settling()`, `check_filter()`, `steady_state_gap()`, the `CAKE_LIQUID_DESIGN` warning |
| Saved streams per model | each model's `streams` JSON |

**Genuinely new work:** a time-series export (today the profiles exist only as
PNGs), the parameter registry, the run engine, and the HTML itself.

---

## 2. Architecture

```
Project work/Flowsheet/ui/
  server.py        stdlib http.server, serves static/ and /api/*
  runner.py        `python -m ui.runner config.json` — one solve, one process
  models.py        model registry: scripts, solver knobs, cost, loader
  parameters.py    the editable-parameter registry (see §4)
  export.py        solved flowsheet -> streams.json, series.json, units.json
  assumptions.py   assumptions text + which edits invalidate which assumption
  runstore.py      runs/<id>/ on disk, cache keyed by config hash
  static/
    index.html  app.js  style.css  uplot.min.js (vendored, MIT, ~50 kB)
  runs/            one folder per run (gitignored)
```

- **No new packages.** `http.server` + `json` + the PharmaPy env you already
  have. Start it with `python -m ui.server` from the activated env; it opens
  `http://127.0.0.1:8765` in your browser. Windows-safe: no symlinks, no
  POSIX-only calls, `webbrowser.open`, paths via `pathlib`.
- **One subprocess per run.** The model scripts and unit scripts mutate module
  globals at import (§4), and PharmaPy objects are not re-entrant, so a solve
  can only be trusted in a fresh interpreter. It also means a stalled solve
  can be killed without taking the UI with it, and that stdout streams back as
  a live log.
- **Every run is kept.** `runs/<id>/` holds `config.json` (model, solver,
  overrides, git commit, PharmaPy version), `streams.json`, `series.json`,
  `units.json`, `report.txt`, `log.txt`. A config hash means an identical
  request redisplays instantly instead of re-solving, and two runs can be
  compared.
- **Static export.** `runs/<id>/report.html` — one file with its data inlined,
  openable by double-click, no Python. Same renderer as the live app.

---

## 3. The tabs

**1 · Flowsheet.** The plant as blocks and streams, laid out like
`flowsheet_visual.py` already draws it (CR01H → CR02H → F01H → W02H → D01H →
CR02R → D01R → F01R → W02R → D03R), each block badged with its solids model
and each stream labelled with its phases. Click a block to jump to its unit-op
page; click a stream to highlight its row in the stream table. Filters are
drawn as link steps, not vessels, and the wash blocks stay single blocks
(W02H = D02H + F02H, W02R = D02R + F02R) exactly as the map does today.

**2 · Unit ops.** The Excel-like grid, one page per unit, rows grouped the way
`settings_rows()` already groups them — Initial conditions, Feeds, Kinetics,
Jacket, Grid, Run. Each row: label, editable value, units, and the comment
from the source as a tooltip (`ANTISOLVENT_FLOW`'s "was 20 g/s", and so on).
Kinetics are written out rather than dumped as tuples:

- nucleation `k_b`, `E_a`, order `b`; growth `k_g`, `E_a`, order `g`;
  dissolution `k_d`, `E_a`, order — per species where the unit keeps a dict
  (CR02R, D01R, D02R, D03R), as plain tuples where it does not (CR01H, D01H).
- the solubility law named and spelled out: two-segment linear (CR01H),
  `S0` + antisolvent `exp(-K_B · w_B)` (D01R), Apelblat (CR02R, D03R), with
  its basis (`mole_per_volume_solution` / `mass_per_mass_solvent`).
- reactions as written, with `k(T_ref)`, `E_a`, `ΔH_rxn`, and the
  mass-closing variants flagged (`CR01H.set_produce_b`,
  `R02R.set_mass_closing_h`).
- derived values shown read-only beside the inputs: residence time, `U·A`,
  vessel volume, grid cell count and span.

**3 · Streams.** The stream table, rows in process order, columns = T, total,
crystals, L/s, holdup L, then one column per species — the full matrix, not
`print_report`'s "main components" truncation. Frozen header and first column,
sortable, g/s ⇄ kg/s toggle, crystal/dissolved split toggle, select-and-copy,
CSV export. Below it the mass-closure block (per unit from `UNIT_BALANCES`,
then the plant) and the `F01H` link-vs-`ContinuousFilter` check, each with a
pass/warn marker instead of a bare number.

**4 · Plots.** Time on x, in hours. Panels, each with a series picker:
discharge per unit (dissolved and crystal mass flow per species), temperatures,
holdups, crystallized share, and the plant mass gap vs time. Linear/log y,
zoom, hover readout, CSV of the plotted series. Size distributions get their
own panel, labelled clearly as size-on-x snapshots at chosen times, not time
series — they are the one thing that cannot share the axis.

**5 · Assumptions.** Three parts:
- the model's own: `SHARED_ASSUMPTIONS` + its `changes` + the per-unit solids
  lines, rendered as the map's assumption list;
- derived from the run: grid overrides and why, the fixed `S0` from
  `CAKE_LIQUID_DESIGN`, what dissolves inside links, the folded top cell, which
  units have zeroed nucleation/growth in this model, tear count and whether it
  iterated;
- **invalidated by your edits**: editing `CR02H`'s temperature or feeds moves
  the mother liquor that `CAKE_LIQUID_DESIGN` fixes `S0` from, so the UI says
  so and shows the live gap against the design value; editing `D02H.GROWTH` in
  a model that zeroes it says the model overrides this edit. This is the part
  that keeps the UI honest, and the reason the tab is not just static text.

**6 · Solver.** Everything the scripts already expose, as controls with their
known cost written next to them so you see what you are asking for:
- model: `lite`, `lite_recycle`, `med`, `full`, `full_mom`, `full_direct`,
  `full_recycle` — each with its states and measured wall time from
  `MODELS[...]["scripts"]` (lite 1.4 min / 195 states … full_recycle 203 min);
- coupling: Coupled (one `ConcurrentVessel`) or Sequential (per unit);
- integrator: CVode (Assimulo), IDA, IDA with algebraic links, Julia
  `rodas5p`/`fbdf` via diffeqpy, SciPy LSODA;
- linear solver: GMRES with `maxkrylov` (default 25, with the note on why not
  5) or dense;
- `rtol`, `atol`, `maxh`, runtime, saved points;
- DirectTransfer law for med/lite (`exponential` / `linear`) with
  `DIRECT_TRANSFER_RATE`, and `KINK_WIDTH` for lite/Coupled;
- recycle fraction and tear mode for the recycle models.

Unavailable combinations are disabled with the reason ("IDA needs Assimulo",
"moments model has no filter check"), and combinations known to stall are
marked from the docstrings (plain GMRES at `k_d = 5e5 µm/s`, the hard
saturation kink costing 25.6 h for 16 h).

---

## 4. Editing parameters — the three hazards

This is where a naive implementation would quietly lie to you, so it gets a
registry and a test rather than `setattr` and hope.

**Hazard A — constants captured as default arguments.** `CR02H.build_reactor`
takes `flow_a_push: float = FLOW_A_PUSH`, bound at import. Setting
`CR02H.FLOW_A_PUSH` later changes nothing. Builders that read the global in the
body (`CR01H.build_reactor`, `D01R.build_crystallizer`, …) do respond. The
registry records, per parameter, whether it applies by `setattr` or must be
passed as a builder kwarg.

**Hazard B — the model scripts mutate the unit modules at import.**
`med/Sequential/Flowsheet.py` zeroes nucleation and growth in D02H, D01H, D02R
and D03R and reassigns `D01R.SOLID_SPECIES`; `full/Coupled/Flowsheet.py`
reassigns the size grids and calls `set_produce_b`/`set_mass_closing_h`. So the
order is fixed: **import the model script → apply the UI overrides → build →
solve.** Any override that the model script itself sets is flagged in the UI as
contested, with what the model will do to it.

**Hazard C — an accepted edit that has no effect.** Each registry entry carries
a check: perturb the value, rebuild, assert the built object actually moved
(the kinetics constant, the inlet flow, the grid length). Run as a test over
the whole registry, so an edit can never be accepted silently without reaching
the model. A second test asserts every `^[A-Z_]+ =` constant in each unit
script is either registered or explicitly excluded, so the registry cannot
drift as you add settings.

Overrides are a JSON patch — `{"D01R.ANTISOLVENT_FLOW": 0.005}` — stored with
the run, never written into your `.py` files. "Copy as Python" emits the
snippet for the cases you want to keep.

Editable in v1: flows, temperatures, charges and compositions; nucleation,
growth, dissolution and their orders; solubility coefficients; reaction rate
constants, activation energies and heats; jacket settings; filter solids loss
and cake moisture; size grids as start/stop/step; runtime, points and every
solver knob. Not editable: species lists, the reaction stoichiometry, phase
topology, the compound database — those change the model's shape, not a number,
and belong in the scripts.

---

## 5. Phases

Each phase ends with something you can look at, and I will not start the next
until the previous one is verified.

**Phase 0 — data contract.** `export.py` + `series.py`: turn a solved
flowsheet into `streams.json`, `units.json`, `series.json` and `report.txt`,
reusing the `flowsheet_map_cache.json` shape so the existing visual script and
the UI read one format. Backfill the exporter over the saved runs so there is
data to build against. *Verified by:* schema test, plus the exported streams
matching `print_report` to the last digit.

**Phase 1 — read-only UI.** All six tabs over a saved run, no Run button.
Already useful: the stream table, the profiles and the assumptions in one
place. *Verified by:* it renders the saved `full` run and the saved `lite` run,
and the numbers match the saved JSON.

**Phase 2 — the Run button, lite only.** `runner.py`, the job queue, live log,
cancel, run store and cache. Lite solves in ~1.4 min on CVode, which makes the
edit-rerun loop real. *Verified by:* a lite run started from the UI reproduces
`lite/Coupled/results/flowsheet_lite_concurrent_streams.json`.

**Phase 3 — parameter editing.** The registry, the override layer, the
contested/invalidated flags, "copy as Python", and the effect tests of §4.
*Verified by:* the registry tests, plus an end-to-end case — raise
`D01R.ANTISOLVENT_FLOW`, rerun, see more D/E/J crystallized.

**Phase 4 — the rest.** Compare two runs with deltas in the stream table,
self-contained HTML export, CSV everywhere, and the other models behind the
Run button (med and mom as ordinary background jobs, full with a cost warning).

Formatting is deliberately plain throughout — your palette
(`SPECIES_COLORS`, `TEXT_PRIMARY`, `GRID_COLOR`) and layout, nothing clever, so
restyling later touches `style.css` and not the markup.

---

## 6. Risks, and what I will do about them

- **Solve time.** full is ~60 min, full+recycle ~203 min. Nothing in the UI
  changes that. Mitigation is honesty plus caching: predicted cost before you
  press Run, background jobs with a live log, every result kept, and lite as
  the default loop. A "wiring check" preset (`--runtime 3600`) for structural
  edits.
- **Edits that break the solve.** The docstrings record real cases
  (`k_d = 5e5 µm/s` stalling plain GMRES; the hard kink taking 25.6 h). The UI
  gets a wall-clock cap per run, a cancel button, and a failure panel that
  shows the traceback and the last solver output rather than a spinner.
- **Assimulo is not in this container.** PharmaPy 0.3.3 installs here, and I
  confirmed the lite flowsheet builds and solves on `ScipyBackend` (0.5 h of
  plant in 48 s), so I can develop and test the whole stack here. But CVode/IDA
  timings and any Assimulo-specific behaviour have to be confirmed on your
  machine. I will keep a `--backend scipy` escape hatch for exactly this.
- **Windows.** Your interpreter path says Windows + conda. No symlinks, no
  shell pipelines in the runner, `sys.executable` for subprocesses, and
  `127.0.0.1` rather than `0.0.0.0`.
- **Drift.** `flowsheet_profiles.py` is typed in by hand from the docstrings;
  if a script's assumptions change, the UI will quote stale text. The registry
  drift test covers the numbers; for the prose the UI shows the source script
  and its git commit next to the assumption list, so a mismatch is visible.

---

## 7. What I need from you

Nothing to start — Phases 0 and 1 are reading and rendering, and I can test
them here. At Phase 2 I will need one confirmation from your machine: that
`python -m ui.server` starts in the activated PharmaPy env and that a lite run
from the UI matches a lite run from the command line.
