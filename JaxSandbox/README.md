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
on CasADi's IDAS, which is the case no other traced backend can take.
Neither has produced a timing yet - the machine was busy both times they
were due to run.

What the first attempt did establish: the trace of the 1025-state
right-hand side builds, the `casadi.Callback` builds, and the exact
Jacobian wires in. It got as far as `ca.integrator(...)` and failed only on
`RuntimeError: Unknown option: maxkrylov`. `CasadiBackend.OPTION_ALIASES`
translates `atol`, `rtol`, `maxh`, `maxsteps`, `inith` and `maxord` from
Assimulo's names but not `maxkrylov`, which `SOLVER_OPTIONS` carries;
CasADi spells it `max_krylov`. `casadi_compare.py` translates it itself.
Worth reporting upstream - any Assimulo-tuned setup using a Krylov solver
hits it immediately.

## What JAX cannot do here

Iterated tears cannot be traced at all: the sweep count depends on the
values, so PharmaPy refuses and points at `tear_mode='algebraic'`. That
leaves the recycle flowsheets out of reach for the two JAX backends, since
they cannot solve the DAE the algebraic alternative produces. CasADi is
the only way in.
