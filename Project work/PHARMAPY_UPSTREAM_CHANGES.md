# Changes needed in PharmaPy core

For the PharmaPy maintainer. Written 2026-12-18 from work on a nutsche filter
unit operation built on `MultiPhaseVessel`, running two filters and a holdup
tank inside one `ConcurrentVessel`.

Nothing here is a complaint about the architecture — in both cases the
architecture already anticipates what is wanted and a single assumption
blocks it. Two requests, independent of each other, plus one defect found on
the way.

Everything below was read from `pharmapy_org` 0.3.3 as installed; line numbers
are from that copy.

---

## 1. A `ConcurrentVessel` link can only draw a member's FIRST outlet

### What we want to do

A filter has several outlets: the cake, and one filtrate receiver per
destination (mother liquor, wash filtrate, vapour). We want the cake to go to
one holdup member and the filtrate to another, so the flowsheet accounts for
the whole outlet rather than the cake alone.

### What stops it

`ConcurrentVessel.add_link` picks the stream to copy with a hard index
(`ConcurrentVessel.py:507`):

```python
stream = copy.deepcopy(source.outlet_connections[0].stream)
```

and the live values the sink actually integrates come from
`CoupledInlet.live_values` → `source.outlet_values()` →
`MultiPhaseVessel._outlet_fields()` (`MultiPhaseVessel.py:595`), which is
single-valued: one unit, one set of outlet fields. So even if the right
stream were copied, the running coupling would keep serving the default
outlet.

The unit side is already in place. Our filter builds
`outlet_connections = [cake] + filtrates`, exposes `Outlet` as a dict keyed
`'cake'` plus one entry per receiver, and carries `<receiver>_mass_flow` and
`<receiver>_mass_frac` as outputs. Only the coupling cannot address them.

### Suggested change

**`PharmaPy/ConcurrentVessel.py`**

- `StreamLink` gains an `outlet` field: `None` (today's behaviour, the first
  connection) or a key naming one of the source's outlets.
- `add_link` resolves that key against the source — a dict `Outlet` gives the
  natural lookup — instead of indexing `[0]`, and reports the available keys
  when it misses.
- `CoupledInlet.__init__` takes the same key and passes it on in
  `live_values`. The `frozen` / `override` / clipping behaviour is unchanged.

**`PharmaPy/MultiPhaseVessel.py`**

- `_outlet_fields()` and `outlet_values()` take an optional outlet name,
  defaulting to today's behaviour so every single-outlet unit is unaffected.
  A multi-outlet unit overrides `_outlet_fields(name)` and returns that
  outlet's state keys.

Rough size: ~40 lines in `ConcurrentVessel.py`, ~15 in `MultiPhaseVessel.py`,
and the signature change is additive throughout.

### Note on which member a flowsheet then sees

With two terminal members, `ConcurrentVessel.exit` (line 1728) walks
`reversed(order)` and returns the last member with
`product_fraction_of(name) > 1e-12`, so the choice would otherwise depend on
evaluation order. It is already pinnable — `ConcurrentVessel(..., exit='TK01')`
sets `self._exit` (line 418) and short-circuits that search — so nothing more
is needed here. Worth documenting, as the keyword is easy to miss.

---

## 2. `SimulationExec` wires each unit to the next node in topological order rather than to its successor

This one we think is a defect rather than a missing feature.

### What we found

`SolveFlowsheet` fetches a node's real successors and then ignores them
(`SimExec.py:129-134`):

```python
neighbors = self.graph[name]
if len(neighbors) > 0 and self.execution_names[ind + 1] in pick_units:
    uo_next = self.execution_names[ind + 1]
    connection = Connection(
        source_uo=getattr(self, name),
        destination_uo=getattr(self, uo_next))
```

`neighbors` is used only to test that there is at least one. The destination
is `execution_names[ind + 1]`, the next node in topological order. The same
pattern repeats in the already-solved branch at line 153.

Two consequences:

1. **A branching flowsheet silently loses a branch.** One crystallizer feeding
   two filters wires only one of them; the second filter is solved with no
   feed and reports a clean, plausible, empty result.
2. **A unit can be connected to a node that is not its successor.** Topological
   order is not unique. Two independent chains interleaved in the ordering
   will be wired across each other — `A1 → B2` instead of `A1 → A2` — with no
   error, because the guard only checks membership in `pick_units`.

The second is the worrying one: it produces a wrong flowsheet rather than an
incomplete one, and nothing in the result says so.

### Suggested change

**`PharmaPy/SimExec.py`**

- Build a `Connection` per edge in `self.graph[name]`, not one per position in
  `execution_names`.
- Where a destination has several sources, let the destination accumulate
  inlets rather than having the last writer win (`add_link` in
  `ConcurrentVessel` already does the equivalent by appending to
  `inlet_connections`).
- If supporting several destinations per source is out of scope for now,
  **raise** when `len(neighbors) > 1` or when `execution_names[ind + 1]` is
  not in `neighbors`, rather than connecting the wrong pair. A clear refusal
  would be a large improvement on the present silence.

### Why this matters for the work here

It is the reason our two filters and the holdup tank are members of one
`ConcurrentVessel` rather than separate flowsheet nodes. That turned out well
— the vessel integrates them as one system, which the switching feed needs
anyway — but it should be a modelling choice, not a workaround. Note that
`ConcurrentVessel` is already a first-class `SimulationExec` node by design:
it declares `material_from_upstream`, `default_output`, `bipartite` and
`names_upstream`, and `Connection._outlet_mode` / `_inlet_mode` explicitly
accommodate it ("A ConcurrentVessel receives through one member and
discharges through another").

### Related, lower priority

`SolveFlowsheet` raises `PharmaPyNonImplementedError` for any recycle
(`SimExec.py:45-47`) while `ConcurrentVessel` solves recycles internally by
tearing. A flowsheet-level tear using the same machinery looks reachable, but
we have not needed it.

---

## 3. Small one: the package claims Python 3.9 but needs 3.10

`Requires-Python: >=3.9` in the metadata, but
`Crystallizers_Refactored.py:24` annotates with

```python
def CrystKinetics(self, instance: pk.CrystKinetics|list):
```

and the file has no `from __future__ import annotations`. On 3.9 that
annotation is evaluated at definition time and raises `TypeError`, so the
module will not import. Either add the future import, write
`Union[CrystKinetics, list]`, or raise the floor to 3.10.

Our unit operation is written to the declared 3.9 floor (`Optional[...]`,
no PEP 604 unions), so it works either way.

---

## 4. Already written up separately

Two defects in `Crystallizers_Refactored` found while using a
`SemiBatchCrystallizer` as a slurry holdup, both triggered by having no
`CrystKinetics`: a missing `owning_phase_ref` that crashes on any slurry
inlet, and — worse — a silent loss of every arriving crystal once that crash
is worked around. Details, reproducers and suggested fixes are in
`PHARMAPY_BUGS.md` alongside this file.

---

## What we are not asking for

The nutsche filter itself needs none of the above. It runs today as a
`ConcurrentVessel` member with its cake routed to a holdup, and it is being
prepared as a standalone pull request that touches no existing PharmaPy file.
Items 1 and 2 would let the same flowsheet account for the filtrate as well,
and would make a branching flowsheet safe for everyone else.

## 5. A unit cannot tell a traced backend that its own constants changed

`TracedBackend.check_compiled_model` (TracedBackends.py:1062) decides whether
to trace again by `TracedModel.matches(unit, time, states)`, and the warning
it raises names what it looks at: "a kinetic constant set with set_params, a
controller setting, a feed or the utility". A unit that keeps its own
piecewise constants as attributes is not covered.

Our carousel filter is the case. Each rotation sets a new specific cake
resistance, irreducible saturation, threshold pressure, crystal size
distribution and set of active stations on the cake mechanism. None is a
declared parameter, so `matches` returns True and the compiled right-hand
side silently keeps the cake of whichever cycle it was traced in. Traced on
an empty carousel, where sat_inf and p_thresh are nothing, it drains every
chamber to dryness: we measured a reported saturation of 8e-06 against the
correct 0.3375, and 2.9 per cent more filtrate collected, with NO warning
and no error. Tightening rtol from 1e-6 to 1e-12 does not move it, which is
what makes it dangerous - it looks like a converged answer.

We work around it by calling `integrator.retrace(...)` ourselves after each
rotation, which means reaching into the backend from the unit and paying for
a full retrace per cycle.

What would help, roughly in order of preference:

1. A documented hook a unit can implement, say `compiled_model_key(self)`,
   returning whatever its right-hand side closes over that is not a state, a
   declared parameter or a function of time. `matches` compares it. A unit
   then declares its own staleness in its own terms.
2. Failing that, a public `invalidate_compiled_model()` on the traced
   backends, so a unit can say "trace again" without touching `model` or
   calling `retrace` with arguments it has to assemble itself.
3. At minimum, say so in the docstring: a right-hand side that reads mutable
   attributes is not safe to compile, and `matches` will not catch it.

Point 1 would also let `xp.of_time` stay for things that really are
functions of time, rather than being the only escape hatch for anything that
changes between solves.

## 6. `upwind_fvm` will not trace as written

`PharmaPy/CakePhysics.py:86` builds its augmented profile as

    f_aug = np.concatenate(([boundary_cond], f))

and `high_resolution_fvm` just above it does the same with
`([boundary_cond]*2, f, [f_extrap])`. numpy accepts a nested sequence there;
`jax.numpy.concatenate` raises `TypeError: concatenate requires ndarray or
scalar arguments, got <class 'list'> at position 0`. We hit exactly this in
our own belt filter and fixed it with `np.atleast_1d(boundary_cond)`.

The same file is the one named in section 5's note about plain numpy: it
imports `numpy as np` rather than `PharmaPy.xp as np`, so `get_alpha` and
`get_sat_inf` raise on a tracer and we carry our own copies. Moving
`CakePhysics` to the xp shim would fix both, and the only edits the
functions themselves need are these `concatenate` calls - everything else in
them is already array arithmetic and `np.where`.
