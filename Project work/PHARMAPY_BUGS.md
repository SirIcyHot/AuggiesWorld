# PharmaPy bug reports

Found 2026-12-17 while wiring a native slurry holdup tank (`TK01`) downstream of
two nutsche filters inside a `ConcurrentVessel`
(`Project work/NutscheDemo/nutsche_switching.py`).

Both concern a **refactored crystallizer used as a holdup rather than as a
crystallizer** — that is, with no `CrystKinetics` set. That is a reasonable
thing to want: the population balance is the only native state that carries a
crystal size distribution, so a vessel that merely *holds* slurry wants the
crystallizer's machinery with none of its kinetics.

Version: `pharmapy_org` 0.3.3, `PharmaPy/Crystallizers_Refactored.py`,
`PharmaPy/Mechanisms.py`.

---

## Bug 1 — a crystallizer with no kinetics crashes on any slurry inlet

**`AttributeError: 'OneDFVMMechanism' object has no attribute 'owning_phase_ref'`**

### Where

`Mechanisms.py:1181`

```python
def _flow_state_key(self):
    return StateKey(self.flow_state_name, self.owning_phase_ref)
```

reached from `get_inlet_contributions` -> `_flow_state_key`.

`owning_phase_ref` is assigned in exactly one place in the whole package:

```
$ grep -rn "owning_phase_ref" PharmaPy/
Crystallizers_Refactored.py:73:            pbm.owning_phase_ref = solidphase_ref
Mechanisms.py:985
Mechanisms.py:1181
Mechanisms.py:1870
Mechanisms.py:2233
```

Line 73 sits inside `_create_default_phase_connections`, which only ever runs
from the `CrystKinetics` **setter**. The three other sites all *read* it.

### Why it is a bug

The attribute is a structural fact about the mechanism — which phase owns this
population — not a kinetic one. It is needed by anything that moves a
population across a boundary, including a pure inlet term. Routing it through
the kinetics setter means the mechanism is only ever fully constructed as a
side effect of declaring kinetics, so a vessel that holds crystals without
growing them cannot accept a feed at all.

### Reproducer

```python
unit = SemiBatchCrystallizer(adiabatic=True)
unit.Phases = (liquid_phase, solid_phase_with_OneDFVMMechanism)
# no unit.CrystKinetics = ...
unit.Inlet = slurry_stream          # mass_conc, vol_flow, temp, distrib
unit.solve_unit(runtime=100.0)      # AttributeError at Mechanisms.py:1181
```

### Suggested fix

Set `owning_phase_ref` where the mechanism is attached to its phase, or default
it in `PopulationBalanceMechanism.__init__` / resolve it lazily from the owning
phase, rather than in the `CrystKinetics` setter. Failing that,
`_flow_state_key` should raise something that names the real cause.

---

## Bug 2 — working around bug 1 silently discards every arriving crystal

This is the worse of the two, because **it does not fail**.

### What happens

Setting the missing attributes by hand —

```python
pbm.owning_phase_ref = PhaseRef('solid', 0)
pbm.liquid_phase_ref = PhaseRef('liquid', 0)
unit._bind_population_balance_liquid()
unit.nomenclature(overwrite=True)
```

— makes the run succeed with exit code 0 and no warning. But the unit's states
come out liquid-only:

```
states_di -> ['mass_j_liquid0', 'global_temp', 'vessel_vol']
```

and the inventory check gives

```
tank solid mass    = 0.000000 kg
filters discharged = 0.360    kg
```

Every crystal fed in over the run vanished. Nothing in the result, the log or
the solver reports it.

### Why

`_BaseCrystallizer.default_diff_states_from_phases`
(`Crystallizers_Refactored.py:104`) marks **only** the basis state of
`PhaseRef('liquid', 0)` as differential:

```python
for phasestatevar in self.phase_states:
    if (phasestatevar.state.name == self.basis
            and phasestatevar.phaseref == PhaseRef("liquid", 0)):
        phasestatevar.state.update_variable('state_type', 'diff')
```

The solid's distribution becomes a solver state only through the
`phase_connections` that `_create_default_phase_connections` builds — and that,
again, runs only from the `CrystKinetics` setter (which also calls
`nomenclature(overwrite=True)`). With no kinetics there is no connection, the
distribution is never registered, and the inlet's population term has nowhere
to accumulate.

### Why it is a bug independent of bug 1

Even granting that kinetics are the intended route, a solid phase that is
present, carries a population balance mechanism, and is being fed crystals
should never be dropped without a word. A mass balance that silently loses
100 % of a phase is the failure mode hardest to catch in a flowsheet, because
every other number stays plausible — in our case the liquid volume, the
temperature and the liquid species balances all closed to 1e-15 while the
solids went to zero.

### Suggested fix

Either register the population as a differential state whenever the solid
phase carries a `PopulationBalanceMechanism`, or raise at `solve_unit` time if
an inlet delivers a state the unit has not registered. A check that every
inlet state key resolves to a registered state would catch this class of bug
generally, not just for crystallizers.

---

## Workaround we used

Give the holdup **zero-rate** `CrystKinetics`:

```python
unit = SemiBatchCrystallizer(adiabatic=True)
unit.Phases = phases(vol=TANK_VOL)
unit.CrystKinetics = CrystKinetics(np.array([1e3, 0.0, 0.0]),
                                   nucl_prim=(0, 0, 1), growth=(0, 0, 1),
                                   dissolution=(0, 0, 1))
```

The population balance is kept, so crystals are held with their size
distribution intact, but nothing grows, nucleates or dissolves. `states_di`
then becomes `['mass_j_liquid0', 'distrib_solid0']` and the solids close:

```
TK01 holds       370.4353 g
filters discharged 370.4627 g       (7.4e-05 relative)
```

The cost is that the zero-rate kinetics object looks like decoration and reads
as removable. Anyone tidying it away gets bug 1, and anyone who then patches
around bug 1 gets bug 2.

## Also noticed, not filed

Minor, and local to plotting rather than to the physics:

- The refactored crystallizers define no `fstates_di`, and `states_di` is a
  read-only property — but `PharmaPy.Plotting.plot_function` does
  `{**uo.states_di, **uo.fstates_di}` (line 227), so it raises `AttributeError`
  on any refactored crystallizer. `result.di_fstates` carries the same metadata
  and can be borrowed onto the instance.
- `result` metadata labels `Total_m_in_vessel` as `kg s^-1`; it is a mass, in kg.
- `mu_n` carries one unit per moment, so a single shared ylabel renders
  `\mu_0 (m^n)`.
