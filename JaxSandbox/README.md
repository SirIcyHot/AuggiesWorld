# JAX sandbox

A copy of `AuggiesWorld/Project work` (code, databases and JSON only; no
figures) used to find out whether PharmaPy's traced backends can run these
flowsheets. It started as a throw-away sibling of the repo and was vendored
into it on 2026-12-19 so the work survives a move to another machine.

Nothing here feeds the real project: edit the originals if a change is
worth keeping. It is a snapshot, so the project has moved on since - most
of all D02R / D03R, where J no longer dissolves in the B wash (commit
7cc2975). Re-copy before trusting any number from it.

Every script finds its own copy through `Path(__file__).parent`, so the
folder can live anywhere.

## What a traced backend needs

`PharmaPy.TracedBackends` compiles a vessel's right-hand side with JAX and
hands the solver exact derivatives instead of difference quotients:

- `JaxBackend` - scipy `solve_ivp` on the compiled right-hand side
- `JaxAssimuloBackend` - CVode on it, with exact Jacobian-vector products
  under Krylov
- `CasadiBackend` - CVODES on the same function, through a
  `casadi.Callback` that hands CasADi the exact Jacobian

The two JAX backends are ODE-only. `CasadiBackend` is **not**: it sets
`supports_algebraic = True` and sends a vessel whose recycle is carried as
algebraic tear streams to IDAS as a semi-explicit DAE, computing consistent
initial algebraic values first. It refuses two things rather than faking
them: it cannot stop at a terminal event, and it will not compute
sensitivities alongside algebraic states or located events.

Code on the right-hand-side path must import
`PharmaPy.xp` in place of numpy, write with `set_at` / `add_at` instead of
in place, and branch only through `where`, never on a computed value.

## What was changed here

1. `import numpy as np` -> `from PharmaPy import xp as np` in all 87 modules
   (outside a trace `xp` *is* numpy, so numeric results are unchanged).
2. `Flowsheet/full/Coupled/Flowsheet.py`, the link machinery only:
   - `resolve_inlets`: `float(t.vol_flow or 0.0)` -> `0.0 if ... is None`,
     and `float(...)` on the recomputed solid mass -> `np.as_float`.
   - `SlurryShape.absolute` / `.crystal_mass`, `live_outlet`: `float(...)`
     -> `np.as_float`, `max(float(x), 0)` -> `np.maximum`.
   - `split_cake`, `live_values`: the `if available > 0` and
     `if cake_flow > 0` branches rewritten as `where`.
   - `fold_top_cell`: in-place writes -> `np.add_at` / `np.set_at`.
   - `AlgebraicInlet.live_values`: the dissolve loop rewritten the same way.
3. `Flowsheet/med/Sequential/Flowsheet.py`, `transfer_rate`:
   `max(float(mass), 0)` and `min(max(float(driving), 0), 1)` -> `np.maximum`
   / `np.minimum`, so the clips pass a tracer through.
4. `Flowsheet/lite/Sequential/Flowsheet.py`, `two_way_rate`: the
   saturation branches rewritten as `where` factors over safe denominators,
   and the in-place `flows[law.j] +=` writes -> `np.add_at`.

## Result (full base flowsheet, no recycle, 10 min simulated)

    CVode      158.2 s
    JAX+CVode   82.4 s    1.92x, agreeing to 8.0e-04 relative

Measured while a 16 h run was using the machine, so both are inflated.
`jax_compare.py` runs both; `jax_sandbox.py` runs the traced one alone.

## CasADi

`casadi_compare.py` runs the full base on all three backends;
`casadi_dae.py` runs the lite recycle with **algebraic** tears on IDA and
on CasADi's IDAS.

### Speeds, 2026-12-27, on a quiet machine

| case | reference | CasADi | ratio | worst stream-scale gap |
|---|---|---|---|---|
| full base, 10 min | CVode 132.2 s | 31.9 s | 4.14x | 5.7e-03 per element |
| lite, no recycle, 2 h | CVode 20.2 s | 7.1 s | 2.83x | 1.7e-04 |
| lite recycle (algebraic tears), 2 h | IDA 365.4 s | 14.8 s | 24.7x | 3.7e-06 |

All three are trustworthy as of the fix below. Before it, the third case
was fast only because the recycle had been silently decoupled; the history
is kept here because the failure is an easy one to reintroduce.

### The bug: a filtrate closure left behind by a deep copy

A `RecycleFeed`'s tear residual is `z - h(x)`, where `h` is built by
calling `self.filtrate()` - a closure capturing a `LiveOutlet` on the
source vessel. `copy.deepcopy` treats a function as atomic, and
`RecycleFeed.__deepcopy__` deliberately kept it:

```python
elif name == "filtrate":
    copied.filtrate = value  # bound to the live source
```

A trace deep-copies the flowsheet. `source` was remapped through `memo` to
the copied vessel, but the closure stayed on the **original** vessel, whose
`_last_evaluation` holds plain numbers from before the trace. So `h(x)`
came out a constant, and the traced residual was `z - constant`.

Measured, in `casadi_tear_origin.py` / `casadi_tear_seq.py`: inside a
traced `_evaluate`, `self.source._last_evaluation` is TRACED, while the
closure's `outlet.vessel` is a *different* object (a different `id`, which
changes again on the next trace) whose `completed_state` is plain. Every
value from `filtrate()` is then plain - 0 traced of 15 calls - and
`_pack_tear` receives plain numbers on all 12 calls.

The symptom that found it (`casadi_jac_blocks.py`): the traced model's
**d(alg)/dx was exactly zero**, 0 of 7644 entries, against 125 nonzero
entries up to 4.3 on the stock numpy path. d(alg)/dz was the identity in
both. Consequences, all explained by the one cause: the tear states never
moved (bit-for-bit equal at every output time), the stock right-hand side
judged CasADi's answer to miss the tear equations by 0.295 against IDA's
1e-11, no tolerance change moved the answer, and it was ~27x faster
because the expensive part was gone.

### The fix

- `recycles._rebound` rebuilds a filtrate closure over cells remapped
  through `memo`, recursing into a nested closure (`wash_part` wraps the
  filtrate closure in another one). `RecycleFeed.__deepcopy__` uses it in
  place of the line above.
- `LiveOutlet.__deepcopy__` (`lite/Coupled/Flowsheet.py`) follows the
  vessel into a joint copy that already holds it, and keeps the original
  when copied alone - the previous behaviour for every other case.

After the fix, traced and stock agree exactly on the structure
(`casadi_jac_blocks.py`):

```
traced       max |d(alg)/dx| 4.3169e+00   nonzero entries 125 of 7644
stock numpy  max |d(alg)/dx| 4.3169e+00   nonzero entries 125 of 7644
```

and on the answer (`casadi_dae.py`, `casadi_tear_check.py`):

| | before | after |
|---|---|---|
| max relative difference, final states | 8.823e-01 | 1.868e-05 |
| of 192 numbers, differing by >1e-3 | 71 | 0 |
| worst stream-scale gap (solids) | 1.9e-01 - 3.7e-01 | 3.7e-06 |
| CasADi tear residual | 2.95e-01 | 7.8e-16 |
| speed-up over IDA | 27x (meaningless) | 24.7x |

`casadi_norecycle.py` is unchanged by the fix (2.81x, liquid 7.365e-06,
solid 1.668e-04), as it must be - it has no tears.

The tolerance sweep (`casadi_dae_tol.py`) is the independent confirmation.
Before the fix, every gap was identical to four significant figures across
four orders of tolerance - a structural error, which solver precision
cannot touch. After it, the gap falls with the tolerance the way ordinary
integration error does:

| atol / rtol | IDA | CasADi | ratio | liquid gap | solid gap |
|---|---|---|---|---|---|
| 1e-8 / 1e-6 | 358.9 s | 14.6 s | 24.7x | 1.433e-06 | 3.654e-06 |
| 1e-12 / 1e-8 | 707.0 s | 18.5 s | 38.2x | 8.291e-10 | 1.740e-08 |

Three orders tighter on the answer for four orders of tolerance, and the
ratio grows with tolerance because IDA's finite-difference Jacobian costs
more per step while the exact traced Jacobian does not.

### Ruled out before the cause was found

Each has a probe kept in this folder, and each is worth re-reading before
blaming a backend for a structural gap of this shape:
- a shifted output grid (`casadi_dae_grid.py`): identical grids, exact
  agreement at t=0, CasADi's endpoint matches IDA's endpoint best;
- loose tolerances (`casadi_dae_tol.py`): no movement over 4 orders -
  which is itself the signature of a structural, not numerical, error;
- the traced right-hand side in general (`casadi_norecycle.py`): 1.7e-04
  with no tears, so the vessel models and the trace-safety rewrites are
  faithful;
- CasADi's Callback-plus-IDAS machinery (`casadi_minimal_dae.py`): a toy
  semi-explicit DAE built exactly the way `_casadi_dae` builds one tracks
  `z` correctly and even corrects a deliberately wrong `z0`.

`xp.of_time` on `LiteLink` was the prime suspect and was **not** the cause.
`RecycleFeed` inherits `CoupledInlet.follows_state = True`, so the guard
PharmaPy provides for that mistake was in place throughout.

Two mistakes in the probes themselves, both of which produced a false
reading first:
- `casadi_jac_blocks.py` held a reference to `unit_model`'s reused rate
  buffer as its finite-difference baseline, so the next call overwrote it
  and every stock-path difference came out zero. It now copies.
- `casadi_trace_leak.py` kept only the last call per stage, hiding that
  `LiveOutlet.at` does receive tracers. It now counts traced against plain.

### The full recycle flowsheet: CasADi is NOT fastest

Two things make the full tier a different problem from the lite one.

First, **CasADi cannot run the formulation the 646-minute reference ran.**
That run closed the recycles by iteration inside each right-hand side, which
a trace cannot follow, so CasADi needs `tear_mode='algebraic'`: 1148 states
(1109 differential + 39 algebraic) as a semi-explicit DAE, against a
1109-state ODE on a Krylov solver. Any comparison is between formulations,
not backends.

Second, and decisive: `CasadiBackend.translate_options` switches to GMRES
only on the non-algebraic path - *"The DAE path (IDAS) stays direct"* - so
with algebraic tears a 1148-state system pays a **dense 1148x1148
factorisation at every linear setup**. Stock IDA has no such restriction and
uses `LINEAR_SOLVER = "krylov"`. That is the whole result:

| backend, algebraic tears, 600 s simulated | linear solver | wall |
|---|---|---|
| stock IDA (`DAEBackend`) | GMRES (krylov) | **219.5 s** |
| CasADi+IDAS, no 120 s step cap | dense LU | 470.7 s |
| CasADi+IDAS, atol 1e-6 | dense LU | 829.3 s |

**On the same equations, stock IDA is ~2.1x faster than CasADi here.** The
trace removes the cost of *building* a Jacobian; the algebraic formulation
adds the cost of *factorising* it densely, and at 1148 states the second
dominates. The lite tier never shows this because 235 states factorise for
almost nothing.

Everything else CasADi needs on the full tier does work, and was fixed to
get this far:
- `Flowsheet_dae.py` had never been traced - only `Flowsheet.py` had. Nine
  trace-safety hunks were ported across (`float()` calls, branches that
  needed `where()`, in-place array writes in `fold_top_cell` and the
  algebraic link step).
- the full tier's two filtrate closures built their fines with
  `mass_j[j] += max(float(m), 0.0)`; now `add_at` and `maximum`.
- `recycles._rebound` passes modules through, since the full tier's closures
  capture their base flowsheet module and `deepcopy` refuses to pickle one.

It then traces in 9.4 s and the recycle is genuinely coupled:

```
d(alg)/dx   shape (39, 1109)   max |.| 1.0416e+02   nonzero 1153 of 43251
d(alg)/dz   rank 39 of 39, no zero algebraic rows, all entries finite
```

Options that do NOT integrate it, for the record: the backend's default
`csparse` (`IDA_LSETUP_FAIL` at t = 3e-4), CasADi's sparse `qr`
(`IDA_CONV_FAIL`), a tiny first step or `calc_ic` off (`IDA_REP_RES_ERR`),
and GMRES forced onto the DAE path (`IDA_ERR_FAIL`) - that last being the
one that would have attacked the dominant cost.

A side observation worth following up separately: stock IDA with algebraic
tears ran 2.73 s simulated per second of wall clock, which over 16 h
extrapolates to roughly 6 h - against the 10.8 h the iterated-tear
reference took. Early transients dominate, so that figure is soft, but
algebraic tears on IDA+krylov may be the faster way to run the full
flowsheet regardless of CasADi.

### A real backend gap: maxkrylov

The trace of the 1025-state right-hand side builds, the `casadi.Callback`
builds, and the exact Jacobian wires in. The first full-base attempt got as
far as `ca.integrator(...)` and failed only on `RuntimeError: Unknown
option: maxkrylov`. `CasadiBackend.OPTION_ALIASES` translates `atol`,
`rtol`, `maxh`, `maxsteps`, `inith` and `maxord` from Assimulo's names but
not `maxkrylov`, which `SOLVER_OPTIONS` carries; CasADi spells it
`max_krylov`. `casadi_compare.py` translates it itself. Worth reporting
upstream - any Assimulo-tuned setup using a Krylov solver hits it
immediately.

## What JAX cannot do here

Iterated tears cannot be traced at all: the sweep count depends on the
values, so PharmaPy refuses and points at `tear_mode='algebraic'`. That
leaves the recycle flowsheets out of reach for the two JAX backends, since
they cannot solve the DAE the algebraic alternative produces. CasADi is
the only way in.
