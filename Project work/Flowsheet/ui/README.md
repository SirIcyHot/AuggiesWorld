# Flowsheet UI

A local page for the flowsheets in `Project work/Flowsheet`: the plant, each
unit op and the kinetics it uses, the stream table, the time profiles, the
assumptions behind the run, and the solver settings — six tabs over one
solved run.

Phases 0 to 3 of [`PLAN.md`](PLAN.md) are in: the export, the six tabs, the
Run button, and editable parameters. Run comparison and the self-contained
HTML export are what is left.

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

## Editing

Every constant in the Unit ops grid that can be changed is an input. Type a
value and it joins a queue at the top of the page; `Solve with these edits`
starts a run with them, `Copy as Python` gives you the same edits as a
snippet to paste into a script. **Your `.py` files are never written to** —
the edits are applied to the imported modules after the model script has
run and before the flowsheet is built, which is the only window in which
they stick.

A value is refused before anything starts if it is not finite, outside its
bounds (a mass fraction above one, a negative absolute temperature), or the
wrong shape — a growth triple is `k_g, Ea, order`, and PharmaPy reads those
three positionally, so a pair would be a crash deep inside a mechanism
rather than a message. The same check runs again in the solving process
against the real objects, because that is the one holding the actual tuple.

### Which edits reach the solver

```bash
python -m ui.prove --model lite
```

This perturbs every constant, rebuilds the flowsheet, and watches the build
fingerprint — hazard C of `PLAN.md` applied to all 219 of them at once. It
takes about half a minute and writes `ui/proof/<model>.json`, which the grid
reads to badge each row. For lite, of 219 constants: **94 proven at the
build, 9 read while the solver runs, 29 unproven, 10 with nothing to
perturb, 20 aliases, 5 whose perturbation breaks the build, and 51 that
this model never reads** (27 dead, 24 belonging to units lite does not
have).

The categories exist because a silent fingerprint does not mean an inert
parameter, and treating it as one would be hazard C in reverse:

| badge | what it means |
|---|---|
| reaches the solver | perturbing it changed the built flowsheet |
| read while solving | a law handed to the solver reads it on every call — `D01R.ANTISOLVENT_K_B` inside the solubility closure |
| read into a law | fixed when the flowsheet is built, then held inside a function — `D01R.SOLUBILITY_S0` |
| unproven | a builder reads it and the build did not change; allowed, flagged |
| alias | the script copies it from somewhere else, so edit that instead |
| not read | nothing reads it outside its reports and its standalone run |

Running the prover found three things worth knowing about the scripts, none
of which is visible from reading one unit file: the lite model never reads
51 of its units' constants; `D02H`, `F02H`, `F02R` and `CR02R` take twenty
of their settings from another unit by assignment, so editing the copy does
nothing; and the fingerprint I had been trusting was blind to vessel
geometry, phase composition and the lite transfer laws, which made 43 live
parameters look dead until it was widened.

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
from your machine. If Assimulo is missing, the refusal comes before the
solve rather than half an hour in: PharmaPy imports it lazily, so without
that check the failure is a traceback four frames deep that reads like a
broken install.

### Which models the Run button drives

Every **Coupled** script: `lite`, `lite_recycle`, `full`, `full_mom`,
`full_direct`, `full_recycle`, `full_dae`. Each exposes `build_flowsheet()`,
so the override layer has a build to act on and the integrator can be chosen
from outside. Cost at 16 plant hours is quoted in the dropdown, from 1.4 min
for lite to 203 min for full+recycle.

`full_dae` is the exception that is not a refusal: it runs where Assimulo
runs, and its script imports `assimulo.exception` at module level, so
without Assimulo it cannot even be loaded. The dropdown greys it out and
says `needs assimulo` rather than offering it and failing at the import.
There is no SciPy fallback for it; a DAE needs IDA.

Four builder signatures exist across the nine scripts, so `Adapter.build`
reads the signature rather than assuming one. Most take nothing.
`full/Coupled/Flowsheet_recycle` takes the base module it wraps, plus a tear
mode — it does not patch the base, it builds the base's flowsheet and adds
the recycle around it — and `lite/Coupled/Flowsheet_recycle` takes keyword
flags with usable defaults.

The three **Sequential** scripts — `lite_sequential`, `med`,
`full_sequential` — are read from saved results only. They solve one vessel
at a time, with each unit's `ConcurrentVessel` and its integrator created
inside `run_flowsheet()`: there is no single build for an override to act on
and no way to choose the integrator from outside. The UI says so where you
would otherwise wonder, and each has a coupled sibling doing the same
chemistry.

A variant (`Flowsheet_mom`, `Flowsheet_direct`) does not redefine the
flowsheet. It ends with `import Flowsheet as base`, patches that base —
`apply_moments(base, ...)` swaps every population balance for its moments —
and drives the base's own builder. Two consequences, both handled in
`models.load` and `adapters.Adapter`: the base is loaded through the tier
loader and aliased under the bare name (a second import would be a second
copy, rewriting the unit constants twice), and every model function and
constant is resolved through the variant and then its base.

## What a unit panel says

Six panels per unit, in the order you would ask the questions.

**The header** — class, solid species, phases, jacket. One line each.

**Kinetics, as the vessel was built** — crystallization: nucleation,
growth, dissolution, with the parameters the solver was handed, not the
ones in the script. On a lite model this is the two-way DirectTransfer
table instead.

**Reactions** — each reaction written out: stoichiometry, rate law,
rate constant, activation energy, heat of reaction, and the two
reference temperatures. Three readings here are deliberately awkward and
worth knowing about:

- The exponents are `params_f`, not the stoichiometry. `Kinetics.py` line
  537 passes `params_f` straight into `elem_f_model` as the exponent
  matrix, and PharmaPy fills it from `|stoich|` only when the script
  gives no orders. CR01H does give them: its stoichiometry is
  `2 A + C -> B + F` and its rate is **first order in A**. Reading the
  order off the arrow would state the wrong exponent, so where the two
  disagree the row says *not elementary*.
- The rate constant and activation energy are `phi_1` and `phi_2`, the
  two `temp_term` actually uses — not the keys of `params`, which are
  `k_1` and `E_{a, 1}` for one reaction and `k_1` and `k_2` for three,
  where the second is the activation energies.
- `temp_ref` and `tref_hrxn` are different numbers. The rate constants
  are quoted at one (CR02R: 333.15 K) and the heat of reaction at the
  other (298.15 K). Both are shown, labelled.

**How this unit was built** — geometry, what each phase was charged with
at t = 0, and every stream in with where it comes from (`from CR02R`, or
`feed 2 (external)`). Read off the vessel, so every unit of every model
has one. Outlets are left out: at build time an outlet stream is a copy
of the vessel's own phase, so its "flow" is the holdup in kg wearing a
kg/s label.

**`<unit>.settings_rows()`** — the unit script's own summary, where it
can be called. Only CR01H and CR02H can: the rest want the `profiles`
and `balance` of a standalone run of that script, and both of those read
`result.distrib_solid0`, the finite-volume crystal distribution, which
the moments model does not have and lite never built. Where it cannot be
called the panel says which arguments are missing rather than showing
nothing.

**Settings in `<unit>.py`** — every constant the script defines, with its
comment, its proof badge, and an editable box.

## What SciPy cannot carry

`full`, `full_recycle` and `full_dae` are marked `scipy_impractical` in
the registry, and the Solver tab says so before you click Run. This was
measured here, not inferred:

| | |
|---|---|
| `full_recycle` build | 0.8 s — the whole cost is the solve |
| `full_recycle`, 300 s of plant | not finished in 69 min (stopped) |
| `full_recycle`, **10 s** of plant | not finished in 25 min (killed) |
| `full`, 300 s of plant | not finished in 30 min (killed) |
| `full_direct`, 300 s of plant | **1.3 min** |
| `full_mom`, 300 s of plant | **1.6 min** |
| `lite_recycle`, 2 h of plant | **1.2 min** |

Ten seconds of plant time costing more than twenty minutes is the tell:
the floor is not the plant time, it is the first Jacobian. PharmaPy's
`ScipyBackend` docstring names the mechanism — scipy's implicit methods
always do a *direct* linear solve, so `set_linear_solver("krylov")` is
ignored and a dense finite-difference Jacobian is built instead, one
extra right-hand-side evaluation per state. `full/Coupled/Flowsheet.py`
asks for CVode with unpreconditioned GMRES (`maxkrylov: 25`) precisely
to avoid that. At 1024 states each Jacobian is ~1024 flowsheet
evaluations, and `tear_mode="iterate"` runs a Wegstein sweep over the
whole flowsheet inside every one of them.

Asking for Krylov is not by itself the problem: `full_direct` asks for
it too and has 965 states, but its `DirectTransfer` removes the stiff
dissolution kinetics, so LSODA needs few Jacobians and finishes in
minutes. The models that fail are the ones that keep those kinetics at
~1024 states.

The way out that PharmaPy names is `jac_sparsity` through the backend
options. It is **not** wired up: `solver_state_collection` does not
exist until solve time, so the pattern would have to be assembled there,
and a pattern that misses a coupling makes the answer quietly wrong
rather than slow — the one failure mode this UI exists to prevent. The
honest options today are CVode (`conda install -c conda-forge assimulo`)
or `full_mom`, which answers the same mass question in minutes as
moments rather than a size distribution.

## The imported reference runs

`python -m ui.backfill` imports each model's saved final-time stream
table from the JSON next to its script, so the UI has something to show
for a model nobody has solved here. One of those files is not what it
claims.

`full/Coupled/results_recycle/` holds two runs' artifacts. The scripts
pass **one** `wall` to both `print_report` and `save_streams`, so a
folder's log and its JSON must agree, and these do not:

| | |
|---|---|
| `run_full.log` | CVode, 1025 states, 16.0 h, **570.1 min**, 3 tears |
| `flowsheet_streams.json` | `wall_s` = **191 s** |

Stream by stream, the specified feeds match the log to the digit —
Feed C 0.2070, A push 0.1000, Feed B 3.8200, Feed L 1.5280 — and
everything downstream is wrong:

| stream | log | the JSON |
|---|---|---|
| `F01H cake` | 0.4343 g/s | 0.0642 |
| `W02H cake` | 0.4345 | 0.0045 |
| `F01R cake` | 0.5227 | **0** |
| `W02R cake` | 0.4710 | **0** |
| `W02H wash H makeup` | 0.0576 | **0** |

The whole R train carries no solid at all: 11 of 31 streams have any,
0.18 g/s in total, where `CR01H out` alone has 0.31 g/s in the log.
Inputs right, nothing crystallized — that is a short `--runtime` check
that never reached steady state, not a noisy run.

So `backfill` compares the JSON's own `wall_s` against the wall time in
a log **in the same folder** (the registry's quoted time is only the
fallback where there is no log). More than a factor of two apart and the
run is imported with `status: "unverified"` and a `provenance.mismatch`
that the Solver tab prints. The status matters as much as the message:
`runstore.find_by_hash` only offers an `"ok"` run as "this exact config
is already solved", and handing back a run with empty cakes as the
answer to a 16 h request is the worst thing this UI could do.

Checked against every import, so the flag means something:
`full_direct`, `full_mom`, `lite`, `lite_recycle` and `med` all agree
with their folders. `full_recycle` is the only one flagged.

**To fix it properly**, re-run on a machine with Assimulo —
`python Flowsheet_recycle.py --no-show`, about 9.5 h on CVode — which
overwrites the JSON from the same timer as the log. It cannot be
reconstructed from `run_full.log`: that prints only the main components
of each stream at 4 significant figures, where the JSON stores every
species.

## Integrators

| | needs | |
|---|---|---|
| CVode / IDA | Assimulo | SUNDIALS + a Fortran toolchain; conda-forge has a build |
| LSODA (SciPy) | nothing | always there; a dense finite-difference Jacobian |
| **jax** | `pip install jax` | scipy's BDF on a JAX-compiled RHS, **exact** Jacobian |
| jax_cvode | jax **and** Assimulo | CVode on the compiled RHS |
| casadi | `pip install casadi` | CasADi's CVODES |

The Solver tab greys out whatever this machine has no package for, and
a choice needing two packages is offered only when both are there.

`jax` is the interesting one. What stops `full` and `full_recycle` on
plain SciPy is the Jacobian: scipy's implicit methods always do a direct
linear solve and build it column by column, one extra right-hand-side
evaluation per state. The traced backends hand the integrator an exact
Jacobian instead, and they need no SUNDIALS and no compiler.

### What works, measured here (no Assimulo)

| model | backend | 16 h |
|---|---|---|
| full | **casadi** | **6.6 min** (481 points) |
| full | CVode | 60 min, on your machine |
| full | scipy | 60 **seconds** of plant unfinished in 25 min |
| full | jax | scipy's BDF gives up at t = 0 |
| full_recycle | jax | refused outright |
| full_recycle | casadi | compiles and steps, dies at t = 1.7e-4 s |

`casadi` is the headline: `full` is no longer a model you need Assimulo
for. Its H-side mass closure matches the repository's own IDA run digit
for digit -- CR01H in 1.2350, out 1.2583, gap -1.88% in both.

Its stream table differs from `ui/runs/imported-full` on species J, and
that is the reference being stale, not the solver: J moves from 3.3e-5
kg/s dissolved to 3.2e-5 kg/s solid, and commit 7cc2975 ("Stop J
dissolving in the B wash", 18 Dec) says in its own message that the old
code handed in "0.033 g/s" of J as dissolved liquid. The cache was last
committed on 10 Dec, eight days before. The R-side totals also differ,
but they differ between the repository's own stored runs too -- the R
side was rescaled in 5088a50 -- so settling those needs a CVode run of
today's code, which needs Assimulo.

### Why full_recycle still does not run on a traced backend

JAX never will. PharmaPy refuses an iterated tear outright, because how
many sweeps it takes depends on the values, and points at
`tear_mode='algebraic'`; but both JAX backends are ODE-only, so they
cannot solve the differential-algebraic system that produces. That is
architectural.

CasADi can, in principle: it declares `supports_algebraic` and hands
IDAS a semi-explicit DAE. The 1148-state algebraic-tear recycle now
compiles, the Callback wires in, consistent initial values are found,
and IDAS integrates -- then stops at t = 1.7e-4 s with a NaN in the ODE
at row 341, `D01H.mass_j_liquid0`.

That NaN is routine on this flowsheet rather than new.
`Flowsheet_dae.py` wraps the residual so a non-finite value raises
`AssimuloRecoverableError`, and IDA rejects the step and retries
smaller; the run logs report how often, and `results_recycle_dae_alg`
finished 16 h that way in 263.5 min. `CasadiBackend` has no equivalent,
so IDAS retries blindly and gives up. Giving it the same guard is the
next thing to try.

### lite and the JAX backends

`lite` does not trace. Two blockers are fixed (`smooth_ramp` took
`float()` of a tracer; `two_way_rate` is ported), and the last is
`LiteOutlet.at`, which interpolates with `int(np.searchsorted(...))` --
a data-dependent index no trace can take. It is not worth fixing:
`lite` solves 16 h in about three minutes on plain scipy.

### Upstream gap

`CasadiBackend.OPTION_ALIASES` translates `atol`, `rtol`, `maxh`,
`maxsteps`, `inith` and `maxord` from Assimulo's names, but not
`maxkrylov`, which every full `SOLVER_OPTIONS` carries and which CasADi
spells `max_krylov`. `ui/runner.backend_for` translates it; any other
Assimulo-tuned setup using a Krylov solver hits it immediately. Worth
reporting.

## Comparing two runs

Pick a baseline in the header, next to the run picker. The Streams tab then
shows both differences for every stream, species and temperature: absolute
and relative, sorted by the size of the move, unmoved rows greyed at the
bottom.

The point is the judgement above the table, not the arithmetic in it:

| It says | It means |
|---|---|
| *not settled* | one of the runs is still moving over its last tenth, so a difference between them may just be two points on the way to the same place |
| *solver-only* | the only thing that differs is a tolerance or an integrator, so what you are looking at is integration error |
| *unexplained* | the inputs are identical and the answers are not — a bug, not a finding |
| *no-effect* | an edit was applied and nothing moved |
| *no table* | one of the runs was cancelled or capped before it wrote a stream table, so there is nothing to compare — not "nothing changed" |

It also lists every constant that differs between the two builds, which is
not the same list as the overrides: a constant one model rewrites on import
and the other does not is the real difference when the two runs are of
different models.

## Swapping the NutscheFilter in

The plant's four filters are `ContinuousFilter`s today: a steady-state
split evaluated inside a link, with no state of its own, which is why
they are drawn dashed and why they are not in `cv.members`. A
`NutscheFilter` is a different kind of thing — a cake, a cycle of steps,
a state — so it is an ordinary member of the `ConcurrentVessel`.

That turns out to need nothing from the Unit ops panel.
`tests/ui/test_unit_detail.py::test_the_unit_panel_reads_a_nutsche_flowsheet`
runs the introspection over `Project work/NutscheDemo/nutsche_switching.py`,
the one flowsheet here that already wires two nutsches around a shared
crystallizer, and every unit comes back with its class read correctly and
its settings table filled. The exporter asks each filter module what it
builds rather than assuming `ContinuousFilter`.

What a real nutsche plant model *would* need:

| | |
|---|---|
| `ui/models.py` | one `Model(...)` entry: tier, mode, script stem, adapter, measured wall time |
| `ui/layout.py` | `BLOCKS` and `EDGES` for the diagram, and the filter out of `LINK_UNITS` if it is a member now |
| the model script | `build_flowsheet()` and a `stream_table()`, as the coupled scripts have — that is what makes it runnable rather than view-only |
| `python -m ui.prove --model <key>` | a proof cache, about 40 s |

Nothing in `introspect.py`, `export.py`, `compare.py` or the page.

## Taking it away

`Export` in the header writes one `.html` with everything inlined — no
server, no network, no fonts, no CDN. It opens by double-clicking, from an
email, on a machine with no Python, and it still opens in five years. You
cannot solve or edit in it, because there is nothing behind it; everything
you can read, you can read. About 0.7 MB for a 161-point lite run.

```bash
python -m ui.standalone --run latest --out ~/Desktop
```

Every table has a CSV button: the stream table, each profile, every unit's
settings and constants in one file (with where each came from and whether it
is proved to reach the solver), every assumption, and the comparison.

## What is where

| File | What it does |
|---|---|
| `server.py` | the stdlib HTTP server; imports no flowsheet |
| `jobs.py` | solves in flight: start, watch, cap, cancel |
| `registry.py` | what can be edited, in what units, within what bounds |
| `prove.py` | which edits reach the solver, found by trying them |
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
| `compare.py` | two runs side by side, and whether the difference is real |
| `standalone.py` | one run as a single HTML file, with nothing behind it |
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

148 tests, in about eighteen seconds; `--runslow` adds three real solves
and takes four minutes more. They skip themselves if PharmaPy is not
importable.

Three matter more than the rest:

- `test_streams_match_the_scripts_own_table` compares the stream table the
  page shows against the lite script's own `save_streams` for the same
  solved run, to the digit. Everything else the UI says rests on that.
- `test_a_run_started_as_the_page_starts_one_reproduces_the_saved_results`
  solves 16 h through the job runner — the path the button takes — and
  checks it against `flowsheet_lite_concurrent_streams.json`, which was
  solved on CVode. Worst disagreement across 163 values: 0.0009 %, median
  0.00003 %. Two integrators agreeing to five digits is the strongest
  statement available here that the UI does not change the answer.
- `test_an_edit_changes_the_answer_in_the_direction_it_should` doubles
  D01R's antisolvent flow and requires the B in its outlet to double and
  the dissolved D+E+J to fall. Worth reading for what it found: the
  baseline already crystallizes about 99 % of the three, so doubling the
  antisolvent moves the crystal mass by 0.04 % and the dissolved tail by
  5.7 %. If you are looking for the effect of that parameter, the tail is
  where it is.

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
