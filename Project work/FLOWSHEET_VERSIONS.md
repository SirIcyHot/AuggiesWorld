# Flowsheet versions

Every script in this project that solves (or draws) the whole process, what
each one is for, and how they relate. When you add, retire or change a
version, update this file and add a line to the change log at the bottom.

## The process (all versions)

```
FEED_A --+              A_PUSH --+           WASH_H --+           FEED_H --+
         +--> CR01H --> CR02H ---+--> [F01H] ---> W02H(D02H -> [F02H]) ---+--> D01H --+
FEED_C --+                              |                  |                          |
                                        +--> filtrate 1    +--> wash filtrate H       |
                                                                                      |
   +----------------------------------------------------------------------------------+
   |
   +--> CR02R --> D01R --> [F01R] ---> W02R(D02R -> [F02R]) ---> D03R --> product
         ^         ^         |           ^         |             ^
CR02R makeup   FEED_B        |        WASH_B       |           FEED_L
                             +--> filtrate 2       +--> wash filtrate B
```

Eight vessels (CR01H, CR02H, D02H, D01H, CR02R, D01R, D02R, D03R) and four
steady-state filters (F01H, F02H, F01R, F02R). Every vessel comes from its
own unit folder's builder with that unit's settings; the flowsheet scripts
only connect them. The filters are never vessels: PharmaPy's
ConcurrentVessel only accepts MultiPhaseVessel members, so each filter is an
algebraic step inside the feed of the unit after it (checked against a real
`ContinuousFilter` at the final time).

## Folder layout

All flowsheets live under `Flowsheet/`, sorted by **model resolution** and
then by **coupling**:

```
Flowsheet/
  flowsheet_tiers.py          load() — imports another folder's script (see below)
  flowsheet_visual.py         the flowsheet maps, one per model, plus an overview
  flowsheet_profiles.py       what each model assumes (read by flowsheet_visual.py)
  recycles.py                 the recycle streams, shared by both *_recycle scripts
  full/                       every vessel with its own population balances
    Coupled/                  all 8 vessels in ONE ConcurrentVessel
      Flowsheet.py            main version (finite volumes, CVode)
      Flowsheet_direct.py     fed crystals dissolve by DirectTransfer
      Flowsheet_dae.py        Flowsheet.py on IDA
      Flowsheet_alg.py        links as algebraic states, on IDA
      Flowsheet_mom.py        method of moments instead of finite volumes
      Flowsheet_mom_dae.py    moments on IDA
      Flowsheet_mom_alg.py    moments, links as algebraic states, on IDA
      Flowsheet_recycle.py    Flowsheet.py with the recycle streams
      Flowsheet_recycle_dae.py  the same on IDA (Flowsheet_dae.py)
      algebraic_links.py      shared by the two *_alg scripts
      Flowsheet_preconditioned_archive.py   archived
    Sequential/               one ConcurrentVessel per unit, solved in order
      Flowsheet.py            full/Coupled/Flowsheet.py's model
      Flowsheet_direct.py     full/Coupled/Flowsheet_direct.py's model
  med/                        crystals form only in the crystallizers
    Sequential/
      Flowsheet.py
  lite/                       no size distributions: one mass-based solid
    Sequential/
      Flowsheet.py
    Coupled/
      Flowsheet.py
      Flowsheet_recycle.py    with the recycle streams
      Flowsheet_recycle_dae.py  the same on IDA
```

- **Coupled:** all eight vessels are members of one ConcurrentVessel on one
  integrator, so every unit advances through each time step together and
  reads the live outlet of the unit feeding it.
- **Sequential:** each vessel is wrapped in its own one-member
  ConcurrentVessel with its own integrator, and the units are solved one after
  another in process order, each over the full 16 h. A unit's feed is the
  upstream unit's recorded outlet, interpolated linearly between the saved
  points, then passed through the same filter and species steps as the coupled
  version. ConcurrentVessels cannot be nested, which is why the per-unit
  vessels are chained rather than placed inside one big one.

The base plant has no recycle, so the coupled and sequential versions of a tier
solve the same model and should agree; any difference beyond ~0.1 % means
something is wrong. There is no `med/Coupled` yet. The recycles exist
only as Coupled `*_recycle` scripts (a sequential run cannot close a loop).

Each folder's results go to `results/` next to its script (variants:
`results_<variant>/`, e.g. `results_direct/`, `results_linear/`).

### Importing across folders

The main script of every folder is called `Flowsheet.py`, so a plain
`import Flowsheet` would pick up whichever folder is first on `sys.path`
(usually the importer's own). Scripts that build on another folder load it by
tier and mode instead:

```python
sys.path.insert(0, str(HERE.parents[1]))      # Project work/Flowsheet
from flowsheet_tiers import load
base = load("full", "Coupled")                 # full/Coupled/Flowsheet.py
from Flowsheet_full_coupled import SOLVER_OPTIONS
```

`load` registers each module once under `<name>_<tier>_<mode>`
(`Flowsheet_full_coupled`, `Flowsheet_direct_full_coupled`,
`Flowsheet_med_sequential`, ...), so every importer shares one copy. Scripts
inside `full/Coupled` still import each other by plain name (they share a
folder), and `CR02R_D01R` puts `Flowsheet/full/Coupled` on `sys.path`.

## Versions

**At a glance: how each script uses ConcurrentVessel**

| Script (under `Flowsheet/`) | ConcurrentVessel setup |
|---|---|
| `full/Coupled/Flowsheet.py` | **Whole flowsheet:** all 8 vessels in one |
| `full/Coupled/Flowsheet_direct.py` | **Whole flowsheet:** all 8 vessels in one |
| `full/Coupled/Flowsheet_dae.py` | **Whole flowsheet:** all 8 vessels in one (IDA solver) |
| `full/Coupled/Flowsheet_alg.py` | **Whole flowsheet:** all 8 vessels in one, links as algebraic states (IDA) |
| `full/Coupled/Flowsheet_mom.py`, `_mom_dae.py`, `_mom_alg.py` | **Whole flowsheet:** all 8 vessels in one, on moments |
| `full/Coupled/Flowsheet_preconditioned_archive.py` | **Whole flowsheet:** all 8 vessels in one (archived) |
| `full/Coupled/Flowsheet_nutsche.py` | **Whole flowsheet:** 10 members -- the 8 vessels less D02H and D02R, plus two Nutsche pairs |
| `full/Coupled/Flowsheet_cfilter.py`, `Flowsheet_recycle_cfilter.py` | **Whole flowsheet:** all 8 vessels in one, frozen with ContinuousFilter (archived) |
| `flowsheet_visual.py` | Not a model: draws each model's map from its saved streams (re-solves `full/Coupled/Flowsheet.py` only with `--solve`) |
| `full/Sequential/Flowsheet.py` | **Individual:** one per unit, 8 in sequence |
| `full/Sequential/Flowsheet_direct.py` | **Individual:** one per unit, 8 in sequence |
| `med/Sequential/Flowsheet.py` | **Individual:** one per unit, 8 in sequence |
| `lite/Sequential/Flowsheet.py` | **Individual:** one per unit, 8 in sequence |
| `full/Coupled/Flowsheet_recycle.py`, `_recycle_dae.py` | **Whole flowsheet:** all 8 vessels in one, plus the recycle streams (one tear) |
| `lite/Coupled/Flowsheet.py` | **Whole flowsheet:** the 8 lite vessels in one |
| `lite/Coupled/Flowsheet_recycle.py`, `_recycle_dae.py` | **Whole flowsheet:** the 8 lite vessels in one, plus the recycle streams (one tear) |
| `CR02R_D01R/CR02R_D01R.py` (project folder) | **Two units coupled:** CR02R and D01R in one, CR02R's slurry feeding D01R live (a control study; see [CONTROL.md](CONTROL.md)) |
| `R02R/R02R_control.py`, `R02R/R02R_state_space.py`, `CR02R/CR02R_control.py`, `CR02R/CR02R_plant_id.py` (project folders) | **Individual, one unit only:** a one-member ConcurrentVessel on fixed feeds, for control studies (not flowsheets; see [CONTROL.md](CONTROL.md)) |

### full

#### `full/Coupled/Flowsheet.py` — main version
- **Coupling:** one ConcurrentVessel. **Solids:** population balances.
- **Solver:** CVode, plain GMRES (krylov), `maxkrylov` 25; 1024 states.
- **Run time:** ~60 min for 16 h simulated.
- **Results:** `full/Coupled/results/` (`Flowsheet_profiles.png`,
  `Flowsheet_streams.png`).
- **Owner:** the other session ("Pharmapy flowsheet script"); it is the
  reference the other versions copy or import.

#### `full/Coupled/Flowsheet_direct.py` — DirectTransfer, coupled (was `Flowsheet_simplified.py`)
- **Coupling:** one ConcurrentVessel. **Solids:** DirectTransfer.
- Every solid fed to CR02H, D02H, D01H, CR02R, D01R and D03R goes onto an
  extra feed-solid phase that `DirectTransfer.first_order(0.1 /s)` turns into
  liquid; each vessel keeps its own nucleation and growth, so anything beyond
  saturation crystallizes again. CR02R's F and D01R's J solids are dropped
  (they only ever dissolved).
- **Exception:** D02R (the W02R wash) takes the F01R cake's crystals straight
  into its own D and E population balances, with zero nucleation, growth and
  dissolution. Giving it D01R's kinetics made it extremely stiff (~15 min per
  simulated hour for D02R alone) for a ~0.001 % change.
- **Run time:** ~25-28 min; 965 states.
- **Results:** `full/Coupled/results_direct/` (figures and
  `flowsheet_simplified_streams.json`, the name it had when it was saved).
- **Owner:** the other session.

#### `full/Coupled/Flowsheet_dae.py` — main version on the DAE solver
- **Coupling:** one ConcurrentVessel. **Solids:** population balances.
- A copy of `Flowsheet.py` that integrates with `AssimuloDAEBackend`
  (Sundials IDA, residual form) instead of CVode. Same model; with no recycle
  and no algebraic states IDA solves the same ODE. GMRES subspace is
  Sundials' default 5 (IDA has no `maxkrylov` in Assimulo); `LINEAR_SOLVER`
  picks krylov or dense.
- **Results:** `full/Coupled/results_dae/` (figures,
  `flowsheet_dae_streams.json`).
- A full copy, not an import: it does not follow changes to `Flowsheet.py`.

#### `full/Coupled/Flowsheet_alg.py` — links as algebraic states (IDA)
- **Coupling:** one ConcurrentVessel. **Solids:** population balances.
- `Flowsheet_dae.py` with every link's stream a solver state of its own
  (`state_type='alg'`), solved together with the vessels as one index-1 DAE.
  The machinery is in `algebraic_links.py`.
- **Run time:** 729 min for 16 h (1822 states, 798 of them link states;
  dense linear solver).
- **Results:** `full/Coupled/results_alg/`.
- **Owner:** the other session.

#### `full/Coupled/Flowsheet_mom.py`, `Flowsheet_mom_dae.py`, `Flowsheet_mom_alg.py` — method of moments
- **Coupling:** one ConcurrentVessel. **Solids:** moments mu_0..mu_3 instead
  of finite-volume size distributions (exact for the size-independent growth
  every unit uses; a self-similar closure for dissolution, see
  `Flowsheet_mom.py`).
- `Flowsheet_mom.py` is `Flowsheet.py` on moments (CVode); `_mom_dae.py` is
  the same on IDA; `_mom_alg.py` adds the algebraic links.
- **Run time** for 16 h: `_mom` 8.5 min (159 states), `_mom_dae` 21.0 min,
  `_mom_alg` 19.4 min (303 states).
- **Results:** `full/Coupled/results_mom/`, `results_mom_dae/`,
  `results_mom_alg/`.
- **Owner:** the other session.

#### `full/Coupled/Flowsheet_recycle.py`, `Flowsheet_recycle_dae.py` — with the recycle streams
- **Coupling:** one ConcurrentVessel. **Solids:** population balances.
- `Flowsheet.py` (or `Flowsheet_dae.py` for `_recycle_dae`) plus the
  recycles of `Flowsheet/recycles.py` (see "The recycle streams" below),
  wrapped without editing either base script.
- Filtrate 1 → CR01H is one tear (CR01H is evaluated before CR02H),
  iterated inside each right-hand side; `_recycle_dae.py --tear algebraic`
  carries it as 13 algebraic states instead.
- **Run time** for 16 h: CVode 203 min; IDA iterated 437 min; IDA algebraic
  264 min (1037 states, krylov); 0 IDA rejections. `--recycle-fraction 0`
  (recycle wired but empty) 82 min.
- **Check (2026-12-01):** IDA vs CVode within 0.02 % on every stream;
  `--recycle-fraction 0` matches `Flowsheet.py`'s 16 h run to the 4 printed
  digits (≤ 6e-5); plant gap −0.07 %.
- **Results:** `full/Coupled/results_recycle/`, `results_recycle_dae/`,
  `results_recycle_dae_alg/`, `results_recycle_fraction0/` (figures,
  `flowsheet_streams.json`, `run_full.log`).

#### `full/Coupled/Flowsheet_preconditioned_archive.py` — archived
- **Coupling:** one ConcurrentVessel.
- `Flowsheet.py` as of 2026-11-14 with the per-vessel block preconditioner
  (`BlockPreconditionedCVode`) switched on. It handled very fast dissolution
  (k_d = 5e5 um/s) where plain GMRES stalled, but at the current settings it
  was slower than plain GMRES.
- **Not maintained.** It predates CR02R (it still has R02R) and does not
  follow `Flowsheet.py`. Results would go to `results_preconditioned/`.

#### `full/Coupled/Flowsheet_nutsche.py` — Nutsche filters instead of ContinuousFilters
- **Coupling:** one ConcurrentVessel. **Solids:** population balances.
- Patches `Flowsheet.py` and drives its `build_flowsheet`, as the other
  variants do. Ten members: `CR01H, CR02H, N01HA, N01HB, D01H, CR02R, D01R,
  N01RA, N01RB, D03R`.
- **All four ContinuousFilters are gone.** No `build_filter()` call survives.
  `F01H` and `F01R` are still imported, but only for database lookups
  (`solid_density`, `mixed_density`, `solid_densities`,
  `crystal_number_flow`).
- **Two chambers per position**, offset by one fill, so the feed never stops:
  `switch_feed` on the H pair, and the R pair hand-wired (below). D02H and
  D02R are gone with their filters -- a Nutsche washes the cake it just made,
  so there is no intermediate cake and no separate wash vessel.
- **D01H and D03R stay.** Folding them in as `resuspend` steps was considered
  and only half of it works. D01H would fit: it dissolves 0.14 % of the F it
  carries (0.3567 g/s solid in, 0.3562 out), so it is a resuspension already.
  D03R cannot: it dissolves D and E while J stays solid, and a `resuspend`
  step carries ONE `dissolution_rate` for the ONE solid phase a Nutsche has.
  Keeping D01H also keeps CR02R's buffer -- without it CR02R would take a
  pulse every 300 s.
- **The R side needs two couplings, the H side none.** D01R carries three
  solid phases and a Nutsche carries one, so::

      D01R (3 solids) --merge--> N01R (1 mixed) --split--> D03R (3 solids)

  `MergedCakeInlet` merges, `MixedCakeInlet` splits. The split is
  `D03R.split_cake`'s own formula, `n_i = n_mix . w_i . rho_mix / rho_i`,
  whose factors sum to 1.000 so the cake's volume is unchanged and each
  species carries its share of the mass. The merge is `n_mix = sum_i n_i
  rho_i / rho_mix`, which keeps the total crystal mass exact.
  `MergedCakeInlet` subclasses `SlurryInlet`, not `SwitchedInlet`, because a
  vessel's `outlet_values()` publishes solid 0 only -- a plain
  `SwitchedInlet` on D01R would silently drop E and J -- and it applies the
  feed valve itself through `xp.of_time`, with `check_switching` still called
  on the pair.
- **Reports every 30 s (`REPORT_STEP`), not 120 s.** The base's 120 s grid
  puts five points in a 600 s cycle and either lands on a spike or misses it;
  30 s gives twenty, and matches `maxh = 15 s` at two integrator steps per
  reported point.
- **The discharge pulse is REAL, and a bigger charge does not absorb it.**
  A vessel fed by a Nutsche does not run steadily: D01H's outlet sits at
  0.502 g/s between discharges and spikes to 1.44 g/s at one, twice a cycle
  as the two chambers alternate. Measured, with D01H charged as built and at
  ten times that:

  | D01H charge | `vessel_vol` swing | outlet flow swing |
  |---|---|---|
  | 1 kg (as built) | 1.85 % | 185.3 % |
  | 10 kg | 0.61 % | 164.6 % |

  Ten times the charge moves the pulse only from 186 % to 165 %, and the
  first column says why: the vessel holds its VOLUME nearly constant, so
  whatever enters leaves, and the outlet flow is slaved to the inlet. A
  bigger tank damps composition, not flow. Damping the flow needs surge
  volume with the level free to rise and fall -- a different vessel
  configuration, not a larger charge -- so **increasing the dissolver
  charge is not the fix**, and the pulse propagates downstream by design.
- **Rates are cycle means, and this is a reporting choice that must be read
  as one.** At steady state a cycle mean MUST equal the base's steady rate
  or mass is not conserved, so it is the quantity to compare -- but it hides
  the pulse, which is the thing that makes this flowsheet different. So
  `pulse_stats()` reports `peak`, `trough`, `swing_pct` and `peak_over_mean`
  beside the mean. Compare on the mean; **size equipment on the peak.** A
  downstream vessel sized on the mean alone is undersized by `peak / mean`.
- **What the first 10 h checkpoint's "+76.61 % on D01H out" actually was.**
  Not a mechanism: a peak compared against a mean. It breaks down as
  +0.7045 g/s, being +0.3130 g/s of solid F (0.6692 against 0.3562) and
  +0.3913 g/s of dissolved H (0.9471 against 0.5558) -- the cake and its
  held wash solvent, each roughly doubled, which is exactly one discharge
  passing through. Every checkpoint fell on a multiple of 7200 s, twelve
  whole cycles, so every one sampled just after a discharge, measured at
  +100.5 % of the cycle mean.
- **Its own `stream_table`, `UNIT_BALANCES`, `PLANT_IN` and `PLANT_OUT`**, since
  the base's call `filter_streams` on the four filters. Cake rows come from
  `cycle_log`'s last complete cycle (cycle-exact, no startup); filtrate rows
  from the cumulative receiver totals divided by elapsed time (exact
  integrals, but averaged over the whole run, startup included). Read a
  filtrate row against its balance, not on its own.
- **Solves on casadi; SciPy cannot carry it** (still inside two cycles after
  10 min). 1556 states. Measured 10 h of plant in 105 min. **No run has yet
  reached 16 h** -- it needs about 2.8 h, past the limit available here.
- Chamber closure is machine-precision: balances 1e-14 to 1e-16, and crystal
  mass across the couplings closes to -2.2e-13 g on the H pair and
  +4.3e-16 g on the R pair.
- **First comparable run: 10 h, finished 2026-12-31.** 10 h of plant in
  76.7 min on casadi, 1556 states, no errors, every chamber closing between
  8e-14 and 2e-11. Reported on the 30 s grid with cycle means, so this run
  supersedes the 10 h checkpoint that preceded the averaging fix. **Balances
  close:** Plant +0.242 %, against +6.007 % before the fix.

  | balance | nutsche 10 h |
  |---|---|
  | CR01H | +1.885 % (the base's own reaction closure, to the digit) |
  | CR02H | +0.007 % |
  | N01H | +0.551 % |
  | D01H | **-11.602 %** -- a reporting artifact, see below |
  | CR02R | +1.462 % |
  | D01R | +0.032 % |
  | N01R | +0.237 % |
  | D03R | +0.870 % |
  | Plant | **+0.242 %** |

  Against the base's 16 h run, CR01H and CR02H agree to **+0.00 %**, CR02R to
  -1.09 % and D01R to -0.51 %.

- **The product is cleaner, and that is the swap's real effect.** D03R
  product, nutsche 10 h against base 16 h:

  | | nutsche | base | |
  |---|---|---|---|
  | liquid B | 0.0262 | 0.1312 | **-80.0 %** |
  | liquid H | 0.0000 | 0.0155 | **-100 %** |
  | liquid A | 0.0000 | 0.0026 | -100 % |
  | liquid D | 0.1597 | 0.1516 | +5.4 % |
  | liquid E | 0.1776 | 0.1685 | +5.4 % |
  | solid J | 0.0331 | 0.0315 | +5.1 % |

  The mother liquor is essentially gone from the cake. That follows from the
  cake itself: the R cake comes out at LOD 0.0666 where `F01R.CAKE_MOISTURE`
  assumed 0.30, so it carries about 4.5x less liquid, and a real displacement
  wash with a deliquoring step removes what a fixed-moisture split left
  behind. **J stays solid**, which is the whole reason D03R kept its three
  phases. The +5 % on D, E and J is the right order for losing two
  `SOLIDS_LOSS = 0.01` stages (about +2 %) on top of a run not yet settled.

- **Why the product lost its H: two mechanisms, not one.** The cake going
  into D03R, nutsche 10 h against the base's W02R cake:

  | cake liquid | nutsche | base |
  |---|---|---|
  | B | 99.99 % | 87.37 % |
  | H | **0.01 %** | 10.29 % |
  | A | 0.00 % | 1.76 % |
  | I, G | 0.00 % | 0.57 % |
  | liquid per solid | 0.0713 | 0.4286 (**0.166x**) |

  The COMPOSITION is the wash: every species but the wash solvent is
  displaced, H from 10.29 % to 0.01 %, on a wash ratio of 1.37 kg B per kg
  of solid. That is the right reading of "no H in the product".

  The AMOUNT is not the wash, and reading it that way inverts the
  mechanism: B falls 80 % because the cake is six times drier per kg of
  solid, and B is the wash solvent, so a *better* wash leaves MORE of it,
  not less. The drop comes from the deliquoring step and from
  `F01R.CAKE_MOISTURE = 0.30` having been an assumption rather than a
  measurement -- the cake really comes out at LOD 0.0666.

  **What this rests on.** 99.99 % displacement is the wash model behaving
  exactly as designed: a dilution wash, `r = exp(-V_w / (eps H_c))`, on a
  2.5 mm cake, with no channelling and no axial dispersion. A real cake of
  that depth would do worse, and how much worse is precisely the open
  "1D wash with axial dispersion (Destro phase 2)" item on the Carousel
  TODO. So the mechanism is right and the number is optimistic; treat it as
  an upper bound on wash performance until that item is closed.

- **The pulse attenuates downstream.** Peak over cycle mean at 10 h: D01H
  2.22x (swing 261 %), D03R 1.35x, CR02R 1.25x, D01R 1.12x, and CR02H and
  CR01H 1.00x as they are upstream of any chamber. So D01H takes the brunt
  and by D01R it is modest; D03R's 1.35x is its own chamber's discharge, not
  something propagated. A vessel sized on the mean alone is undersized by
  that factor.

- **CORRECTED by the 16 h run -- D01H's -11.6 % is a reporting artifact, not
  accumulation.** This section first read the gap as the vessel still filling
  (0.0622 g/s of liquid H and 0.0446 g/s of solid F, both about 12 %) and told
  the reader to treat D01H and everything downstream as not yet converged.
  That was wrong, and it was wrong because the gap was read as accumulation
  without ever checking the holdup over time. **D01H's holdup is identical at
  10 h and 16 h** -- liquid H 0.000947 kg, solid F 0.000669 kg, unchanged to
  every digit stored -- so no mass is accumulating anywhere in it.

  With a constant holdup, conservation forces outlet = inlet. The balance rows
  are `N01H cake` 0.4309 + `Feed H` 0.5000 = 0.9309 g/s in, against
  `D01H out` 0.8229 g/s. The cake row is exact `cycle_log` bookkeeping and
  `Feed H` is a specified constant, so **`D01H out` is the row that is wrong,
  by 11.6 %**, and the true cycle mean must be 0.9309 g/s. D01H is the one
  unit with a 2.22x discharge pulse and the table averages it on the 30 s
  `REPORT_STEP` grid, which is the obvious suspect. The fix is in the
  reporting layer, not the flowsheet.

- **Nutsche TODO** (opened 2026-12-30):
  - [ ] **Solids loss.** Both ContinuousFilters assumed `SOLIDS_LOSS = 0.01`
        where a Nutsche loses none, so the swap changes the product rate by
        about 1 %. Decide whether the Nutsche should lose fines through the
        cloth (the Carousel TODO's phase 4 asks the same question) or whether
        the filters' 1 % was always an allowance rather than a measurement.
  - [ ] **Averaging level control, and how much of the pulse it buys.**
        PharmaPy already has the mechanism: a continuous vessel's outlet is
        set by `DefaultContinuousVesselVolume`, which requests `inlet + K (V
        - V_target)` with `tau = 0.01 x residence_time` by default -- tight
        level control, which is why the outlet tracks the inlet. Passing
        `tau` explicitly turns it into averaging level control, so this is a
        tuning change, not new code:
        `unit.controller = DefaultContinuousVesselVolume(tau=...)`.

        **Over 12 cycles (7200 s), with a cycle-on-cycle drift column so a
        case that has not settled says so, the default reads:**

        | vessel | level swing | peak/mean | outlet swing | drift per cycle |
        |---|---|---|---|---|
        | D01H | 2.20 % | 2.22x | 260.8 % | **+5.21 %** |
        | D03R | 0.19 % | 1.16x | 22.9 % | +1.92 % |

        Two things follow. D01H is **still settling at 12 cycles**, so any
        `tau` comparison on it has to be read against that drift rather than
        as a steady-state number. And **the two vessels do not have the same
        problem**: D03R is five times the volume on a comparable throughput,
        its level barely moves (0.19 %), and it passes only 1.16x. It may
        need no tuning at all, and tuning both together may be the wrong
        move.

        **Half the `tau` values tried do not solve at all**, failing with
        CVODES `CV_TOO_MUCH_WORK`:

        | `tau` | charge | outcome |
        |---|---|---|
        | default (~10 s) | 1 kg | solves 7200 s |
        | 300 s | 1 kg | **fails** t = 1918 s (500 steps) / t = 2708 s (50000) |
        | 600 s | 1 kg | **fails** t = 2413 s |
        | 600 s | 10 kg | **fails** t = 2220 s |
        | 1200 s | 1 kg | solves 7200 s |

        **It is not a step shortage.** Raising `max_num_steps` from 500 to
        50000, a hundred times the budget, moved the 300 s failure only from
        t = 1918 s to t = 2708 s.

        **And it is not monotonic in `tau`**, which is what makes it strange:
        ~10 s works, 300 s and 600 s fail, 1200 s works again. A weaker
        level loop ought to be *less* stiff, not more, so "weak control is
        harder to integrate" does not survive the 1200 s row either. Every
        failure lands between t = 1900 s and t = 2700 s -- cycles 4 to 5 of a
        600 s cycle -- so whatever it is, it is a feature of that window and
        not of `tau` alone. This is NOT understood.
        - [ ] Find out why a weak level loop breaks the solve. The obvious
              suspect is the positivity limiter engaging as a level wanders,
              which would make the right-hand side non-smooth, but that is a
              guess and has not been checked.
        - [ ] Order any future sweep with the promising cases FIRST: this one
              lost its three remaining cases because the failing case burned
              the wall budget before dying.

        **The answer on the engineering question: averaging level control
        does not fix the discharge pulse.** `tau` = 1200 s is the only
        working alternative, measured over the same 12 cycles:

        | D01H | level swing | peak/mean | outlet swing | mean | drift/cycle |
        |---|---|---|---|---|---|
        | default | 2.20 % | **2.22x** | 260.8 % | 0.8224 g/s | +5.21 % |
        | `tau` = 1200 s | 7.19 % | **2.18x** | 160.8 % | 0.9773 g/s | +0.37 % |

        The outlet swing looks much better -- 260.8 % down to 160.8 % -- and
        that is the number not to be fooled by. **Peak/mean goes 2.22x to
        2.18x: essentially unchanged.** Since swing here is
        (max - min)/min, back out the ends and the reason is plain: the
        trough rises from 0.506 to 0.817 g/s while the peak does not fall at
        all (1.826 to 2.131 g/s). The level loop fills in the quiet part of
        the cycle; it does not touch the discharge spike. Equipment is sized
        on the peak, so there is nothing here to size on.

        **Why, and it is structural rather than a limit of averaging.**
        `DefaultContinuousVesselVolume` says it in its own docstring: "The
        outlet request is `inlet + K * (V - V_target)`". The *instantaneous*
        inlet is fed forward to the outlet, and `tau` scales only K, the level
        trim. So the discharge pulse reaches the outlet through the
        feedforward path by construction, and no value of `tau` can attenuate
        it -- which is exactly what the 2.22x-to-2.18x measurement shows.

        **The swings are NOT too big for a vessel to absorb.** Integrating
        (inlet - mean) over a cycle from the 5 s trace, holding the outlet
        exactly constant at the cycle mean needs the vessel to store a swing
        of only **40.78 g** -- a **4.08 %** level swing on D01H's 1 kg charge.
        `tau` = 1200 s already produces a 7.19 % level swing, so the headroom
        is there with room to spare; the level simply is not being used to
        absorb the pulse.

        So an averaging controller of the right *shape* would work: replace
        the instantaneous inlet feedforward with a running average of past
        inlets and keep the level term, i.e. `<inlet> + K (V - V_target)`.
        That is a different controller, not a retuning of this one.
        - [ ] Implement and test it. The storage arithmetic says 4.08 % of
              level buys a constant outlet, against 7.19 % already available,
              so it should work -- but that is arithmetic on one startup
              cycle, not a solved result, and the CV_TOO_MUCH_WORK cliff sits
              near this vessel.

        **RETRACTED -- the earlier 2400 s table.** It read `tau` = 600 s at
        142.2 % outlet swing and called one cycle of `tau` a clear
        improvement. That run ended at t = 2400 s and the 600 s case is now
        known to fail at t = 2413 s, thirteen seconds later: the measurement
        stopped inside the window where the solve was already coming apart,
        so the number is not trustworthy and the conclusion drawn from it was
        wrong. The 3000 s row of that table was already flagged as unsettled
        and is likewise dropped. Only the 12-cycle numbers above should be
        quoted.
        - [ ] Decide `tau` against the real trade: a long time constant also
              means the vessel takes that long to settle, and approaching
              steady state is already what the 16 h run spends its wall time
              on.
        - [ ] Pair it with headroom -- **at 1200 s, the only `tau` that
              solves**. Charge AND `tau` together was tried at `tau` = 600 s
              with a 10 kg charge and did not solve (failed t = 2220 s), so
              that combination is still unmeasured rather than ruled out. The
              earlier finding that a 10x charge alone does nothing (1.85 % to
              0.61 % volume, 186 % to 165 % flow) stands. Note the prize is
              smaller than it looked: `tau` = 1200 s alone leaves peak/mean
              at 2.18x against the default's 2.22x, so headroom would have to
              do nearly all the work for "surge capacity" to mean anything
              here.
  - [x] **A 16 h run -- done, and it answers the question by showing there
        was nothing to settle.** 16.00 h in 111.8 min, 1556 states, zero
        errors, 96/95 discharges per chamber pair, chamber balances 5e-14 to
        1e-11. It fitted inside the 2 h limit only because the segments speed
        up as the plant settles (993.7 s for the first 2 h of plant down to
        752.7 s by 12 h); extrapolating the 10 h run's average rate predicted
        123 min and was pessimistic for exactly that reason.

        **CORRECTION: "every balance is identical to three decimals against
        the 10 h run" was too strong.** CR01H, CR02H, D01H, CR02R and D01R
        are (D01H -11.602 % both times, CR01H +1.885 % both times), and so is
        every pulse figure. But **N01H moved 0.551 % to 0.345 %** and N01R
        0.237 % to 0.353 %, which was visible in the very table I wrote that
        sentence under. The conclusion that the plant was at cyclic steady
        state by 10 h survives -- see the convergence study below, which is
        what settled it -- but the sentence overstated the evidence.

        **How long does a run need? Measured, by keeping all five
        checkpoints of a 10 h run instead of overwriting one file:**

        | elapsed | worst holdup vs 10 h | median | worst balance | wall |
        |---|---|---|---|---|
        | 2 h | 100.00 % | 12.728 % | 3.693 % (Plant) | 23.6 min |
        | 4 h | 37.23 % | 0.965 % | 1.644 % (D03R) | 43.8 min |
        | **6 h** | **5.28 %** (D03R solid D) | **0.250 %** | 0.372 % (N01H) | **63.1 min** |
        | 8 h | 2.47 % (D03R solid D) | 0.031 % | 0.142 % (N01H) | 81.2 min |
        | 10 h | - | - | - | 98.9 min |

        And 10 h against the separate 16 h run: worst holdup **0.638 %**,
        median 0.013 %. So 10 h is settled; the question is only how much
        less will do.

        **6 h is enough for everything except the R-side crystal inventory.**
        The H side is finished by 6 h -- CR01H, CR02H and D01H identical, and
        the H cake identical at 109.289 g and LOD 0.1545. What is still
        moving is D03R's and CR02R's solids, 2-5 %, which is the product. So
        6 h for H-side work and quick iteration (saves 36 min, 36 %); 8 h if
        the product matters (2.5 %, saves 18 min); 10 h to quote a number.

        **N01H's residual is a reporting artifact, not slow convergence.** It
        decays as **1/elapsed almost exactly** -- against 0.551 x 10/t
        anchored at 10 h, the six measured points land within 0.9 % across an
        eightfold span of time:

        | h | 2 | 4 | 6 | 8 | 10 | 16 |
        |---|---|---|---|---|---|---|
        | measured | 2.730 % | 1.383 % | 0.923 % | 0.693 % | 0.551 % | 0.345 % |
        | 1/t fit | 2.755 % | 1.378 % | 0.918 % | 0.689 % | 0.551 % | 0.344 % |

        That is the signature of a cumulative average carrying a fixed
        startup transient, and `pair_streams` builds the filtrate rows
        exactly that way -- cumulative `receiver_liquid` divided by elapsed.
        So N01H is steady; the residual simply never reaches zero, it decays
        as 1/t forever. Do NOT read it as the filter still settling, and do
        not wait for it.
        - [ ] Average the filtrate rows over a window rather than
              cumulatively from t = 0, so a startup transient stops being
              carried for the whole run. The cake rows already do this (last
              whole cycle from `cycle_log`); only the filtrates do not.
  - [ ] **Fix `D01H out`, and distrust every pulse figure measured at 30 s.**
        Tested by solving 1800 s at a 5 s report grid and recomputing the same
        cycle mean on coarser subsamples of that one trajectory:

        | grid | peak | cycle mean | peak/mean | swing |
        |---|---|---|---|---|
        | 5 s | 2.4039 | 0.6608 g/s | **3.64x** | 380.3 % |
        | 10 s | 2.4039 | 0.6584 g/s | 3.65x | 380.3 % |
        | 15 s | 2.3126 | 0.6523 g/s | 3.55x | 362.1 % |
        | **30 s** | **1.2465** | **0.6192 g/s** | **2.01x** | 149.0 % |

        The discharge rises from 0.50 to 2.40 g/s in **15 s** and spends only
        50 s of the 600 s cycle above twice the mean. **A 30 s grid cannot
        sample a 15 s rise** -- at best one point lands on it -- so it halves
        the apparent peak, 2.4039 to 1.2465 g/s.

        Two consequences, and the second is the bigger one:
        - The cycle mean reads **6.3 % low** at 30 s. That is the right sign
          for the balance but only about half the 11.6 % conservation
          requires, so the grid is confirmed as *a* cause and not yet the
          whole of it. The residual may simply be that this test ran 3 cycles
          from startup rather than at the 16 h operating point, where a larger
          cake makes a sharper pulse; settling that needs the same test on a
          settled run, which costs a full re-solve.
        - **Every peak/mean quoted anywhere above is a 30 s figure and
          understates the peak by about 1.8x.** D01H's reported 2.22x is
          really nearer 3.6x. The tau sweep's 2.22x against 2.18x was
          therefore comparing two aliased numbers, and no conclusion about
          `tau` should rest on either. Size on ~3.6x, not 2.2x.
        - [ ] Do not simply drop `REPORT_STEP` to 5 s: that solve ran at
              0.17 s wall per s plant against 0.128 at 30 s, which puts 16 h
              near 150 min and over the limit. Either report D01H alone on a
              fine grid, or integrate its discharge analytically from
              `cycle_log`, which is already exact.
        - [ ] Have `pulse_stats` state the grid it measured on, so a peak read
              off it is never mistaken for the real one.
  - [ ] **`CV_TOO_MUCH_WORK` is NOT about `tau`.** Reproduced at the *default*
        controller on a 5 s report grid, which rules out the weak-level-loop
        framing recorded under the tau sweep above. The common factor across
        every failure now looks like the report grid or plain proximity to a
        stiffness cliff, not the controller. `max_num_steps` 200000 is the
        working mitigation; CVODES defaults to 500.
  - [ ] **`F01R.CAKE_MOISTURE`.** The R cake comes out at LOD 0.0666 against
        the 0.30 assumed, about 4.5x too wet, on a 2.5 mm cake.
  - [ ] **Re-export the R-side CSD.** `W01R/design_feed_csd.json` recorded
        J's shape when J was effectively absent, before `7cc2975`.

#### `full/Coupled/Flowsheet_cfilter.py`, `Flowsheet_recycle_cfilter.py` — archived, ContinuousFilter
- **Coupling:** one ConcurrentVessel. Frozen copies of `Flowsheet.py` and
  `Flowsheet_recycle.py` as they stood at `33536ea`, kept so the
  ContinuousFilter pair survives the Nutsche swap.
- They sit in the SAME directory as the live pair on purpose: `HERE =
  Path(__file__).resolve().parent` and `PROJECT = HERE.parents[2]`, so a
  subfolder would break every unit import.
- `Flowsheet_recycle_cfilter.py` loads the ARCHIVED base, not the live one,
  so the pair stays self-consistent. Verified to carry the same eight
  members, the same `RUNTIME`, `SOLVER_OPTIONS` and `UNIT_BALANCES` as the
  live pair.

#### `full/Sequential/Flowsheet.py` — population balances, sequential (was `Flowsheet_sequential/Flowsheet_sequential.py`)
- **Coupling:** one ConcurrentVessel per unit. **Solids:** population balances.
- Imports everything except the coupling from `full/Coupled/Flowsheet.py`
  (builders, grids, inlet templates, solver options, report, figures).
- **Run time:** 36.8 min for 16 h (CR02R and D01R ~12 min each).
- **Check (2026-11-17):** every stream within 0.03 % of the coupled version;
  plant gap 0.51 %.
- **Results:** `full/Sequential/results/` (figures, `run_full.log`).

#### `full/Sequential/Flowsheet_direct.py` — DirectTransfer, sequential (was `Flowsheet_sequential/Flowsheet_sequential_direct.py`)
- **Coupling:** one ConcurrentVessel per unit. **Solids:** DirectTransfer.
- Imports the model from `full/Coupled/Flowsheet_direct.py`; only the
  coupling differs.
- **Run time:** 8.1 min for 16 h (953 states in all; no unit over 2.1 min).
- **Check (2026-11-18):** every stream within 0.006 % of the coupled version;
  W02R balances; plant gap 0.52 %.
- **Results:** `full/Sequential/results_direct/` (figures, `run_full.log`).

### med

#### `med/Sequential/Flowsheet.py` — medium resolution, sequential (was `Flowsheet_medium/Flowsheet_medium.py`)
- **Coupling:** one ConcurrentVessel per unit (`full/Sequential`'s
  coupling). **Solids:** population balances in the crystallizers.
- `full/Coupled/Flowsheet.py` with a set of simplifying assumptions (see its
  docstring):
  - Only the crystallizers (CR01H, CR02H, CR02R, D01R) make crystals;
    nucleation and growth are zero in D02H, D01H, D02R and D03R.
  - D01R dissolves J, and D03R dissolves D and E, by DirectTransfer from a
    feed solid, limited by each unit's solubility law. `--law linear`
    makes this zero order.
- **Run time:** 15.1 min for 16 h (1006 states).
- **Results:** `med/Sequential/results/` (figures,
  `flowsheet_medium_streams.json`, `run_full.log`); the `--law linear`
  results are in `results_linear/`.
- **Owner:** the other session (added 2026-11-18).

### lite

#### `lite/Sequential/Flowsheet.py` — no size distributions, sequential (was `Flowsheet_medium/Flowsheet_lite.py`)
- **Coupling:** one ConcurrentVessel per unit. **Solids:** no population
  balances at all. Each vessel has one mass-based solid holding every
  species, exchanging with the liquid by a two-way DirectTransfer limited by
  the unit's solubility law.
- Imports `med/Sequential/Flowsheet.py`.
- **Run time:** 1.1 min for 16 h (195 states).
- **Results:** `lite/Sequential/results/`, and `results_linear/` for the
  linear law.
- **Owner:** the other session (added 2026-11-18).

#### `lite/Coupled/Flowsheet.py` — lite, coupled (was `Flowsheet_medium/Flowsheet_lite_concurrent.py`)
- **Coupling:** one ConcurrentVessel (whole flowsheet). **Solids:** the lite
  mass-based solid, as in `lite/Sequential`.
- The eight `lite/Sequential` vessels, linked live (`LiveOutlet`,
  `LiveLiteLink`) instead of through recorded outlets. With no recycle it
  solves the same equations as the sequential lite run; its report compares
  the two stream by stream against `lite/Sequential/results/`.
- The transfer law's kink at saturation is smoothed (softplus,
  `KINK_WIDTH = 1e-3`); with the hard kink a 16 h run took 25.6 h, now
  1.4 min.
- **Results:** `lite/Coupled/results/`.
- **Owner:** the other session (added 2026-11-20).

#### `lite/Coupled/Flowsheet_recycle.py`, `Flowsheet_recycle_dae.py` — lite with the recycle streams
- **Coupling:** one ConcurrentVessel. **Solids:** the lite mass-based solid.
- `lite/Coupled/Flowsheet.py` plus the recycles of `Flowsheet/recycles.py`.
  CVode iterates the Filtrate 1 tear; `_recycle_dae.py` runs on IDA (dense)
  with the tear as algebraic states (208 states).
- **Run time** for 16 h: CVode 2.8 min, IDA 6.5 min (0 rejections).
- **Check (2026-11-30):** IDA vs CVode within 1.4e-7; `--no-recycle` and
  `--recycle-fraction 0` reproduce `lite/Coupled/Flowsheet.py` exactly
  (0.0000 %) on both solvers.
- **Results:** `lite/Coupled/results_recycle/`, `results_recycle_dae/`,
  `results_norecycle*/`, `results_recycle_fraction0*/`.

### The recycle streams (`Flowsheet/recycles.py`)

Used by both tiers' `*_recycle` scripts. Assumptions: a recycle stays at its
filter's temperature; Feed C's B is untouched.

- **Filtrate 1 → CR01H, whole and unaltered.** All of Filtrate 1 (A, B, a
  trace of C and F, its F fines counted as F because the Feed A inlet is a
  liquid inlet) returns through the Feed A inlet; the fresh **"Feed A
  makeup"** buys only the A and B the recycle does not bring. No G, H or I
  reaches CR01H: Filtrate 1 never carries them. Nothing is purged unless the
  filtrate carries more A or B than Feed A feeds (start-up, while CR02H
  still holds its charge); then Filtrate 1 splits into two streams of the
  same composition: "Filtrate 1 recycle" (share s) back to CR01H and
  "Filtrate 1 purge" (1 - s), which leaves the plant. s is the largest
  share that keeps every species at or below Feed A. Without that cap the
  excess circles the loop with a gain near 1 and the tear did not converge
  at t = 0. The run logs s over time: the report prints the split at the
  end, its lowest value and when, how long the purge ran and how much it
  took; `filtrate_1_split` in `flowsheet_streams.json` stores the same, and
  `filtrate1_split.png` plots the split and both flows against time
  (`filtrate1_split.csv` holds the raw log). The log includes the solver's
  trial evaluations, so the summary and plot use a 9-point rolling median,
  and the purge counts as running while under 99.9 % is recycled.
- **Build-up check.** The report flags a purge at the end of the run, any
  species whose Filtrate 1 flow exceeds the no-recycle run's by over 20 %
  (`BUILDUP_TOL`), and CR01H/CR02H still changing by over 1 %.
- **W02H / W02R filtrates: split, not recycled.** After F02H and F02R an
  ideal splitter makes "<block> filtrate A+B" (all dissolved A and B) and
  "<block> filtrate H+rest" (H, every other dissolved species and the
  fines). All four leave the plant; both washes are all fresh again (the
  95 % wash recovery and the wash makeups are gone). Bookkept.
- **Filtrate 2: TODO**, not recycled yet.

**Results (lite CVode, 16 h, 2026-12-04):** fresh Feed A down 90.5 % (A
0.219 → 0.084, B 0.809 → 0.014 g/s); CR01H's mixed feed 1.0324 g/s at
281.1 K (0.0035 g/s of it F fines); no purge and nothing building up at
16 h; every vessel settled (≤ 0.05 %). Downstream the recycle adds ~1.3 %
to every cake (more F crystallizes in CR01H) and +0.07 % to the D03R
product. W02H filtrate splits 0.054 A+B / 0.451 H+rest g/s, W02R 0.455 /
0.049 g/s. Filtrate 1 split during start-up (lite, 2026-12-07 re-run):
lowest 64.6 % recycled / 35.4 % purged at 0.01 h; purging until 1.10 h;
0.688 kg purged of 54.4 kg filtrate over 16 h (1.26 %); 100 % / 0 % from
then on.

**Results (full CVode, 16 h, 2026-12-07, 312 min wall):** fresh Feed A
down 90.1 % (1.028 → 0.102 g/s; A 0.084, B 0.018); CR01H's mixed feed
1.0344 g/s at 281.2 K; no purge and nothing building up at 16 h; every
vessel settled (≤ 0.52 %, CR02R). Against the base full `Flowsheet.py`
(`compare_recycle.py --tier full`): cakes +2.3 to +2.4 %, D01H out
+1.1 %, CR01H/CR02H out +0.6 %, D03R product +0.13 %, Filtrate 1 −0.18 %.
W02H filtrate splits 0.058 A+B / 0.447 H+rest g/s, W02R 0.453 / 0.052
g/s. CR01H's closure gap (−2.0 %) is the base full model's own (−1.9 %
there), not the recycle's. Filtrate 1 split (2026-12-08 re-run, same
streams): about 65 % recycled for the first 0.1 h, then a brief Filtrate 1
pulse at 0.12 h (1.29 → 1.93 g/s for ~40 s, a real model transient, cause
not looked into) takes it to its lowest, 44.9 % recycled / 55.1 % purged.
Purging until 1.07 h; 0.719 kg purged of 54.4 kg filtrate (1.32 %).

**Why Filtrate 1 can carry more B than Feed A.** B enters the H loop from
Feed A, Feed C (0.013 g/s) and CR01H's reaction (2 A + C → F + B, ~0.025
g/s), and leaves only in the F01H cake moisture. At steady state Filtrate
1 carries 0.795 g/s of B against Feed A's 0.809 (a 1.8 % margin). During
start-up CR01H and CR02H flush their pure-B charges, so the filtrate's B
exceeds Feed A for the first hour or so; the cap then purges part of the
filtrate and the report flags it.

**Comparing with the base flowsheet.** Each tier's `Flowsheet.py` stays the
plant without recycles, under its own name. `Flowsheet/compare_recycle.py
--tier lite|full` reads both runs' saved streams and writes
`<tier>/Coupled/results_recycle/recycle_vs_base.png` and `.csv` (stream
and species changes; renamed feeds paired, recycle-only streams listed).
Changes are the base run relative to the recycle run: (base − recycle) /
recycle. So Feed A reads +907 % (0.102 → 1.028 g/s) and the cakes about
−2.3 % (full).

### The flowsheet maps (`flowsheet_visual.py`, not a model)

One map per **model** (plant and assumptions), not per script: scripts that
only change the solver or the coupling share a map, listed in its header.

| Model key | Map shows | Streams from | Map in |
|---|---|---|---|
| `full` | population balances; classes read from a solve | `full/Coupled/Flowsheet.py` (cached solve) | `full/Coupled/results/` |
| `full_direct` | DirectTransfer for fed crystals | `full/Coupled/Flowsheet_direct.py` | `full/Coupled/results_direct/` |
| `full_mom` | method of moments | `full/Coupled/Flowsheet_mom.py` | `full/Coupled/results_mom/` |
| `full_recycle` | full + recycle layer | `full/Coupled/Flowsheet_recycle.py` | `full/Coupled/results_recycle/` |
| `med` | crystals only in the crystallizers | `med/Sequential/Flowsheet.py` | `med/Sequential/results/` |
| `lite` | one mass-based solid per vessel | `lite/Coupled/Flowsheet.py` | `lite/Coupled/results/` |
| `lite_recycle` | lite + recycle layer | `lite/Coupled/Flowsheet_recycle.py` | `lite/Coupled/results_recycle/` |

- Each map has the same layout, a badge on every vessel naming its solids
  model (population balance, moments, PB + DirectTransfer, DirectTransfer,
  mass solid, pass-through), the model's own assumptions (M1, M2, ...), the
  assumptions every model shares (S1-S4), and checks against the intended
  process as warnings. The recycle layer draws Filtrate 1 → CR01H (wired)
  and the recovered wash solvent (dashed: bookkept, not wired), with the
  purge and waste streams.
- `flowsheet_versions_overview.{png,svg,pdf}` (in `Flowsheet/`): every model
  in one table, each vessel's solids model, recycle, the D03R result and
  the scripts with solver, coupling and run time.
- Drawing reads each model's saved streams JSON; no solve. The moments model
  saves none of its own, so its JSON (`results_mom/flowsheet_mom_streams.json`)
  came from a separate 16 h run on 2026-12-01.
- **Keep `flowsheet_profiles.py` up to date:** the assumptions and badges are
  typed in there. The script warns when a model's saved streams are not all
  on its map (a new or renamed stream), but cannot see a changed setting.
- **Outputs** in each model's folder: `flowsheet_map.{png,svg,pdf}`,
  `flowsheet_stream_table.{png,svg,pdf}` (SVG/PDF have editable text).
- `python flowsheet_visual.py --no-show` draws everything;
  `--model lite_recycle` one model; `--solve --model full` re-solves the
  full model's classes (~60 min).

### Outside `Flowsheet/`

#### `CR02R_D01R/CR02R_D01R.py` — two units coupled (control study)
- **Coupling:** one ConcurrentVessel with two members, CR02R and D01R.
  **Solids:** population balances.
- Not a flowsheet version: the two units from their own builders (CR02R on
  its standalone design feed, D01R charged with B), linked by
  `full/Coupled/Flowsheet.py`'s `SlurryInlet` exactly as in the full
  flowsheet. A −2 K move on CR02R at 10 h shows how a change on CR02R reaches
  D01R inside one solve.
- Imports `full/Coupled/Flowsheet.py` for the link classes, then restores
  CR02R's standalone F grid; the product grid is the flowsheet's 50 um one (or
  the standalone 20 um with `--fine`).
- **Run time:** 128.7 min for 16 h (642 + 138 states, default flowsheet
  tolerances).
- **Results:** `CR02R_D01R/results/`. Details in [CONTROL.md](CONTROL.md).

## Which files import which

```
full/Coupled/Flowsheet.py ──imported by──> full/Sequential/Flowsheet.py
                          ──imported by──> med/Sequential/Flowsheet.py (also imports full/Sequential)
                          ──imported by──> full/Coupled/Flowsheet_mom.py
                          ──imported by──> flowsheet_visual.py (only with --solve)
                          ──imported by──> CR02R_D01R/CR02R_D01R.py (link classes only)
                          ──copied into──> Flowsheet_dae.py, Flowsheet_direct.py,
                                           Flowsheet_preconditioned_archive.py
                                           (copies don't follow later edits)

full/Coupled/Flowsheet_dae.py ──imported by──> Flowsheet_alg.py, Flowsheet_mom_dae.py, Flowsheet_mom_alg.py

full/Coupled/Flowsheet_direct.py ──imported by──> full/Sequential/Flowsheet_direct.py

med/Sequential/Flowsheet.py ──imported by──> lite/Sequential/Flowsheet.py ──imported by──> lite/Coupled/Flowsheet.py

full/Coupled/Flowsheet.py, Flowsheet_dae.py ──imported by──> full/Coupled/Flowsheet_recycle.py (+ _recycle_dae.py)
lite/Coupled/Flowsheet.py ──imported by──> lite/Coupled/Flowsheet_recycle.py (+ _recycle_dae.py; IDA backend from full/Coupled/Flowsheet_dae.py)
Flowsheet/recycles.py ──imported by──> both *_recycle.py
```

**Watch out:**
- The imported model is read once, when a run starts. If
  `full/Coupled/Flowsheet.py` or `Flowsheet_direct.py` is edited during a
  run, the run keeps the version it loaded. (This caused a false 1.3 % D02R
  mass gain on 2026-11-17: the sequential run loaded an older
  `Flowsheet_simplified.py`, now `Flowsheet_direct.py`, with D01R's kinetics
  on D02R, and was compared against results from the newer one.)
- Never import `full/Coupled/Flowsheet.py` and `full/Coupled/Flowsheet_direct.py`
  into the same Python process: both change settings on the shared unit
  modules (size grids, dissolution rates, solid species) when imported.
- A change to a unit folder (e.g. `D01R/D01R.py`) affects every version.

### The unit scripts

Each unit folder's script (`CR01H/CR01H.py`, `F01H/F01H.py`, ...) simulates
only the unit it is named after. A unit fed by another unit does not run
it: it carries a `DESIGN_FEED` (temperature, liquid mass flow per species,
and crystals as mass flow + mass-weighted mean/std), taken from the 16 h
full/Coupled run without recycle, and `run_unit(feed)` runs it on any other
feed. The helpers are in `CustomUnitOps/design_feed.py`. The crystals'
size distribution is the real one from that run, stored beside each unit
in `design_feed_csd.json` and interpolated onto the unit's own grid. No
two-number shape worked: a Gaussian this wide leaves mass at ~1 um, a
huge count of fines (D01H's crystal and liquid balances disagreed by
56 %, CR02R's F balance by 5 %); a lognormal has no fines, and D01R,
with no seed surface, nucleated so hard its solver crawled. Sister units share
settings by import (D02H uses D01H's vessel; F02H/F02R use F01H's/F01R's
filter settings; CR02H uses CR01H's kinetics; CR02R uses R02R's reactions
and D01R's kinetics; D02R uses D01R's solubility; D01H uses CR01H's F
kinetics), and R01H/R02R are imported for database helpers; nothing is run.
The flowsheets only use the units' builders, constants and helpers, so they
are unaffected (checked 2026-12-02: lite/Coupled 0.0000 %, full/Coupled
16 h stream snapshot identical, 0 difference).

## Running

From the activated environment (otherwise LAPACK fails to load), in the
script's own folder, e.g. `Flowsheet/lite/Coupled`:

```bash
conda activate PharmaPy
```

```bash
python Flowsheet.py --no-show
```

Every model script takes the same options: `--no-show` (save figures without
opening windows), `--runtime 600` (a short wiring check, in seconds),
`--points N` (saved time points, default 481). A full 16 h run stalls if the
PC sleeps, so keep it awake.

## Change log

- **2026-11-14** — Block preconditioner removed from `Flowsheet.py`; kept as
  `Flowsheet_preconditioned_archive.py`.
- **2026-11-16** — `flowsheet_visual.py` added (map and stream table,
  editable SVG/PDF export).
- **2026-11-16/17** — R02R replaced by CR02R in the main flowsheet (other
  session; exact date not recorded).
- **2026-11-17** — `Flowsheet_sequential.py` added (one ConcurrentVessel per
  unit, population balances); matches `Flowsheet.py` within 0.03 %.
- **2026-11-17** — `Flowsheet_simplified.py`: D02R back to zero kinetics
  (other session).
- **2026-11-18** — `Flowsheet_sequential_direct.py` added (one ConcurrentVessel
  per unit, DirectTransfer); matches `Flowsheet_simplified.py` within 0.006 %.
- **2026-11-18** — `Flowsheet_medium.py` and `Flowsheet_lite.py` added (other
  session; one ConcurrentVessel per unit).
- **2026-11-19** — Single-unit control scripts added (`R02R_control.py`,
  `CR02R_control.py`, `CR02R_plant_id.py`); see `CONTROL.md`.
- **2026-11-20** — `Flowsheet_lite_concurrent.py` added (other session; the
  lite flowsheet in one ConcurrentVessel).
- **2026-11-20** — `CR02R_D01R/CR02R_D01R.py` (CR02R and D01R in one
  ConcurrentVessel) and `R02R/R02R_state_space.py` (+ notebook) added; see
  `CONTROL.md`.
- **2026-11-30** — Flowsheets reorganised into `Flowsheet/<tier>/<mode>/`
  (tiers full, med, lite; modes Coupled, Sequential), each main script named
  `Flowsheet.py`, results in `results/`. Renamed: `Flowsheet/Flowsheet.py` →
  `full/Coupled/Flowsheet.py`; `Flowsheet_simplified.py` →
  `full/Coupled/Flowsheet_direct.py`; `Flowsheet_sequential.py` →
  `full/Sequential/Flowsheet.py`; `Flowsheet_sequential_direct.py` →
  `full/Sequential/Flowsheet_direct.py`; `Flowsheet_medium.py` →
  `med/Sequential/Flowsheet.py`; `Flowsheet_lite.py` →
  `lite/Sequential/Flowsheet.py`; `Flowsheet_lite_concurrent.py` →
  `lite/Coupled/Flowsheet.py`. Cross-folder imports go through
  `Flowsheet/flowsheet_tiers.py`. The alg and moments variants (other
  session) are listed here for the first time.
- **2026-11-30** — `lite/Coupled/Flowsheet.py`: transfer-law kink smoothed
  (`KINK_WIDTH`), 16 h run 25.6 h → 1.4 min.
- **2026-12-01** — Recycle streams added: `Flowsheet/recycles.py` and
  `full/Coupled/Flowsheet_recycle.py`, `_recycle_dae.py`,
  `lite/Coupled/Flowsheet_recycle.py`, `_recycle_dae.py` (Filtrate 1 →
  CR01H, cleaned wash filtrates → W02H / W02R; makeup streams renamed "Feed
  A makeup", "W02H wash H makeup", "W02R wash B makeup"). Filtrate 2 recycle
  is TODO. Base scripts and unit files unchanged.
- **2026-12-01** — `flowsheet_visual.py` moved to `Flowsheet/` and rewritten
  to draw one map per model (full, full_direct, full_mom, full_recycle, med,
  lite, lite_recycle) from saved streams, plus `flowsheet_versions_overview`;
  assumptions in the new `flowsheet_profiles.py`. The old CR01H "F should
  stay liquid" check was dropped (every model crystallizes F in CR01H), and
  the D03R dissolved share counts only D and E.
- **2026-12-02** — Unit scripts made standalone: none runs its upstream
  units any more (the old chains started from R01H / R02R, which the plant
  no longer uses). Each fed unit has a `DESIGN_FEED` from the full/Coupled
  16 h run (no recycle) and `run_unit(feed)`; new
  `CustomUnitOps/design_feed.py`. F01H's invented crystallization of R01H's
  outlet and F01R's `outlet_flow` were removed; D01H/D02H's standalone grid
  is now 20 um up to 10 mm (the design crystals are ~2.5 mm). Each fed
  unit's crystal size distribution is the real one, in its
  `design_feed_csd.json` (CR02R's too). D03R's standalone grid is now
  10 um, because its crystals dissolve completely and 20 um cells miss the
  balance by 0.27 %. Unit tests updated. Flowsheet results unchanged.
- **2026-12-04** — Docstrings only in full/Coupled `Flowsheet.py` and
  `Flowsheet_dae.py` (the standalone filters no longer invent crystals;
  they filter their `DESIGN_FEED`). D01R's tank `fraction_crystallized`
  is now exactly crystal mass / (crystal + dissolved mass); both D01R
  fractions are labelled as by mass. Flowsheet results unchanged.
- **2026-12-04** — Recycles changed (`Flowsheet/recycles.py`, both
  `*_recycle.py`, `flowsheet_profiles.py`, `flowsheet_visual.py`): all of
  Filtrate 1 returns to CR01H unaltered (one share, capped so no species
  exceeds Feed A; build-up check added); the wash filtrates split into A+B
  and H+rest and leave the plant (wash recovery and wash makeups removed);
  Filtrate 2 still TODO. New `Flowsheet/compare_recycle.py` (recycle run vs
  the base `Flowsheet.py`). D01R gains G + B → 2 H (first order in each,
  k 5e-5 L/(mol s) at 25 C, Ea 50 kJ/mol, ΔH −60 kJ/mol) and a cooling
  jacket; the charge stays 80 kg (tau 34 min), converting 77 % of the G,
  tank +5.8 K over the coolant. `D01R/residence_study.py` maps conversion
  against residence time. Every flowsheet that builds D01R (all tiers, and
  `CR02R_D01R`) picks this up.
- **2026-12-07** — Full/Coupled `Flowsheet_recycle.py` re-run for 16 h
  with the new recycles (results in `full/Coupled/results_recycle/`, with
  `recycle_vs_base.png`/`.csv` from `compare_recycle.py --tier full`). No
  code changes.
- **2026-12-07** — `compare_recycle.py` flipped: changes are now base
  relative to recycle. `recycles.py` logs the Filtrate 1 recycle/purge
  split over the run (`split_summary`, `print_split`, `plot_split`). Both
  `Flowsheet_recycle.py` scripts report it, save it to their streams JSON
  and plot `filtrate1_split.png`. `D01R/residence_study.py` plot: each
  panel has its own axis titles and ticks; the y-axis reads "Conversion of
  G [%]"; the ideal-tank curve is labelled with its formula.
- **2026-12-08** — Full/Coupled `Flowsheet_recycle.py` re-run with the
  split log (streams unchanged). `recycles.py`: the split summary and plot
  smooth the trial evaluations away (`SPLIT_SMOOTH`, `PURGE_TOL`), and
  `log_from_csv` re-reads a saved split. Both tiers' split summaries and
  plots were redone from their CSVs.
- **2026-12-08** — Stream tables report volume flow [L/s] for liquid and
  slurry streams (wet cakes left blank), from the steady-state (final-time)
  stream at PharmaPy's density: ideal mixing of the database's constant
  pure-component densities, liquid and crystal each their own (new
  `Flowsheet/stream_volume.py`). Added to the printed tables of
  full/Coupled `Flowsheet.py`, `_dae`, `_direct`, lite `Flowsheet.py`
  (both lite tiers) and `recycles.py` (both `*_recycle.py`), the full
  `Flowsheet_streams.png` table, and every `flowsheet_visual.py` stream
  table (redrawn). Densities are not reported. Results unchanged.
- **2026-12-08** — Stream tables also report each vessel's holdup [L], on
  the row of the stream it discharges: the final-time residence time
  (vessel volume / outlet volume flow) times that stream's L/s, so liquid
  plus crystals at the same densities. D02H and D02R discharge into their
  filters inside W02H and W02R, so theirs shows on the block's filtrate
  row (`stream_volume.HOLDUP_ROWS`). Saved streams JSONs carry `holdup_L`
  per row from now on. Lite base and recycle were re-run and their maps
  redrawn; the full maps get the column on their next solve.
- **2026-12-09** — Full/Coupled base `Flowsheet.py` and `Flowsheet_recycle.py`
  re-solved with the holdup column (D01R still at 20 C; streams unchanged).
  That recycle run is kept as `full/Coupled/results_recycle_D01R20C/`.
- **2026-12-09** — D01R's jacket fluid and charge raised from 20 C to 60 C
  (`D01R.CRYSTALLIZER_TEMPERATURE`), from the new `D01R/temperature_study.py`
  (80 kg charge, jacket 20-80 C: 77.0 / 85.8 / 91.3 / 94.6 / 96.6 / 97.8 /
  98.6 % of the G converted). The tank now runs at 61.6 C and converts
  96.6 % of the G (G out of D01R 1.80 → 0.27 g/s, H 13.25 → 15.05 g/s); the
  jacket takes 1.24 kW (was 4.6 kW). The model's solubilities and
  crystallization kinetics have no temperature term, so D and E still
  crystallize ~99.6 % / ~100 %; a real D/E solubility that rises with
  temperature would lose more to Filtrate 2. D02R and D03R are held at
  their cake's temperature, so the F01R/W02R cakes and the D03R product
  now leave at ~60 C (was 20 C), with their amounts unchanged. Every tier
  picks this up. Re-run: D01R standalone, `residence_study.py` (99 % now
  needs ~320 kg, was ~4000 kg; the 20 C table kept as
  `residence_study_20C.csv`), lite Sequential, Coupled and recycle (maps and
  `compare_recycle.py --tier lite` redone; Feed A −90.5 % and the Filtrate 1
  purge as before), and the full base `Flowsheet.py` (map and figures).
- **2026-12-09** — Carousel filter trains added beside the flowsheet (not
  wired in; F01H/F01R and every flowsheet unchanged). `W01H/W01H.py` filters
  the CR02H outlet and washes with H; `W01R/W01R.py` filters the D01R outlet
  (the 60 C base-run stream; F01R still carries the 2026-12-02 20 C one) and
  washes with B. Both use `CustomUnitOps/CarouselFilter_Refactored.py`, with
  the mother liquor and wash filtrate as separate streams.
  `CarouselSizing/carousel_sizing.py` sizes stations, chambers and chamber
  diameter from slurry flow and stage time, using the same cake law, and
  lists each input's source and the experiments still needed (`--verify`
  simulates the recommended design). Shared plumbing is in
  `CarouselSizing/carousel_train.py`. Placeholder-based results: W01R 4
  chambers, D 0.22 m (set by the liquid: 0.9 wt% solids, 2.5 mm cakes);
  W01H 6 chambers, D 0.065 m, LOD 0.124 (a 0.10 target would need 70
  stations, being close to F's 0.091 floor). Every cake constant is
  estimated or assumed until the leaf, deliquoring and wash tests are done.
- **2026-12-09** — R side scaled down by `R_SIDE_SCALE = 0.191` (0.357 g/s of F
  reaching CR02R in the flowsheet / 1.868 g/s in R02R's standalone feed), so
  the R vessels are sized for the F they actually get. CR02R: makeup and
  charge × 0.191 (makeup 3.463 g/s, charge 15.28 kg), diameter × 0.191^(1/3);
  its invented Apelblat solubilities retuned so it still crystallizes ~20 %
  of D, E and J (the old constants are kept in a comment). D01R: Feed B,
  charge and diameter scaled the same way (Feed B 3.82 g/s, 15.28 kg) and its
  `DESIGN_FEED` / `design_feed_csd.json` regenerated from standalone CR02R at
  the new scale. D03R: L, charge and diameter scaled (L 1.528 g/s, 5.92 kg).
  D02R unchanged. R02R's orders in F differ (0.29 / 0.21 / 0.5), so the
  product split shifts with concentration: CR02R now makes D 0.155, E 0.172,
  J 0.033 g/s (was 0.121 / 0.226 / 0.028 at the same F). CR02R's closure gap
  is now −0.31 % (was −0.03 %; cause not found). Holdups: CR02R 14.6 L,
  D01R 15.3 L, D03R 5.4 L. D01R converts 95.9 % of the G at 60 C (τ 0.52 h).
  Re-run: D01R standalone, `temperature_study.py` and `residence_study.py`
  (unscaled tables kept as `*_unscaled.csv`), lite Sequential, Coupled and
  recycle, full base and recycle (maps, figures, `compare_recycle.py` both
  tiers). Full results: D03R product 1.987 g/s (base) / 1.997 g/s (recycle),
  plant gap −0.33 % / −0.38 % (mostly CR01H's pre-existing gap), Feed A
  −90.1 %, Filtrate 1 purged until 1.07 h (0.719 kg). Still at the old scale:
  the standalone design feeds of F01R, D02R and D03R, the CR02R_D01R control
  study, and the W01R carousel's D01R stream.
- **2026-12-10** — Hot-gas drying stations in the carousel filter
  (`CustomUnitOps/CarouselFilter_Refactored.py`; lumped after Destro et al.
  2021). `Station(..., drying=True, gas_temp=...)` blows inert gas through the
  chamber at the station's dP: gas flux from Darcy with a Brooks-Corey gas
  relative permeability, evaporation per species = Raoult x Antoine vapour
  pressure, limited by the lower of gas-side mass transfer (hM a, given or
  from a packed-bed correlation on d32) and what the gas can carry, with a
  falling-rate factor between `lod_critical` and `lod_equilibrium`. Each
  chamber now carries a temperature (evaporative cooling, then heating
  towards the gas; dH_vap from Antoine). New `'vapour'` outlet (condensed),
  `inventory()['evaporated']`, outputs `station_temp`, `cake_temp`,
  `drying_gas_flow`; the cake outlet leaves at the cake temperature.
  31 tests pass (8 new). The sizing calculator adds drying stations when
  deliquoring alone cannot meet the LOD target (new inputs: gas temperature,
  drying dP, max product temperature, hM a, critical / equilibrium LOD; new
  experiment E7, drying test). W01H now has filter, wash, deliquor 1,
  dry 1-3 at 333 K (7 chambers): LOD 0.072 simulated (calculator, which
  ignores drainage during drying, says 0.100), cake leaves at 329 K,
  0.027 g/s condensate. W01R unchanged (deliquoring already reaches 0.06).
  Every drying constant is assumed or estimated until E7 is done.
- **2026-12-10** — CR02H's 1 L charge is now 22.5 wt% A in B
  (`CR02H.CHARGE_COMPOSITION`, was pure B), from the new
  `Flowsheet/charge_study.py` on the lite recycle flowsheet (results in
  `lite/Coupled/results_charge_study/`). The charge flushes into Filtrate 1
  at start-up; a B-rich one makes B the species that caps the recycle, an
  A-rich one makes A. Purge over the run against the charge's A fraction:
  0 → 0.688 kg, 0.1 → 0.629, 0.2 → 0.573, 0.225 → 0.561 (minimum),
  0.25 → 0.563, 0.3 → 0.603, 0.5 → 0.919, 1 → 1.83 kg. The minimum sits at
  about Feed A's own A fraction (0.213), and the purge still runs to
  ~1.1 h, so most of the remaining 0.56 kg does not come from CR02H's
  charge. The volume is held at 1 L, so an A-rich charge weighs more
  (0.997 kg pure B, 1.20 kg at 50 % A). The final state is unchanged (D03R
  product, cakes and Feed A makeup identical at every point). Lite recycle
  re-run, map and `compare_recycle.py --tier lite` redone (Feed A −90.5 %,
  purge 0.561 kg until 1.14 h). The full recycle is being re-solved.
- **2026-12-10** — Both start-up charges now carry A: CR01H 30 wt% A
  (`CR01H.CHARGE_COMPOSITION`, new; was pure B) and CR02H 10 wt% A (was the
  22.5 % above). `Flowsheet/charge_study.py` became a two-variable study
  (26 lite recycle runs, grid 0-0.5 A in CR01H × 0-0.3 A in CR02H) with two
  objectives: the Filtrate 1 purge and the F crystallized in CR01H + CR02H
  in the first 5 min. Rule: purge first (within 5 % of the lowest), then
  least early F. Result: purge 0.462 kg (pure B in both 0.688 kg; lowest
  0.449 kg at 0.25/0.15 with 53 g early F), ending at 0.96 h; early F 34 g
  (pure B: none until 6.7 min). Any A in CR01H starts F crystallizing within
  ~1 min; early F peaks at 0.1-0.2 A in CR01H and falls above (cause not
  traced). End state unchanged at every point. The CR02H-only sweep is kept
  in `results_charge_study/cr02h_only/`. Lite recycle re-run (0.462 kg,
  map and compare redone). Report: "CR01H and CR02H start-up charge
  optimization" (Claude Docs). Full recycle being re-solved.
- **2026-12-10** — Interim charges: CR01H back to pure B and CR02H 20 wt%
  A. The full (population-balance) CR01H does not integrate with 0.2 A or
  more in its charge (standalone scipy BDF step collapse at 690-1450 s; the
  full recycle at 0.3/0.1 stopped at 1204 s in CVode); 0 and 0.1 A solve.
  CR01H 0 / CR02H 0.2 is the best lite pair the full model can run (purge
  0.573 kg, −17 %; early F 15 g). The lite 0.3/0.1 optimum stays the target
  once CR01H's full model is fixed (note in CR01H.py). Lite recycle re-run
  at the interim pair (0.573 kg until 1.13 h; map and compare redone); full
  recycle being re-solved.
- **2026-12-10** — CR01H charge limited to what the full model integrates
  (0-0.1 A), so CR01H pure B / CR02H 20 wt% A is the design, not an interim
  setting. CR01H 0.1 / CR02H 0.2 would purge 0.515 kg but crystallize 76 g
  of F in the first 5 min (against 15 g), so pure B in CR01H is kept.
- **2026-12-10** — Wash filtrate recycles (`recycles.WASH_RECYCLE`, on).
  W02H filtrate H+rest now returns to D02H's wash inlet and "W02H wash H
  makeup" buys only the H it lacks; W02R filtrate A+B returns to D02R's
  wash inlet and "W02R wash B makeup" buys only the B. W02H filtrate A+B
  and W02R filtrate H+rest still leave. Each loop is a RecycleFeed on the
  washer's own wash inlet, registered as a self-link (ConcurrentVessel's
  add_link refuses those, so `attach_feed_recycle` adds it by hand; the
  evaluation order makes it a tear). The recycle is capped only on the wash
  species (H, B); any excess leaves as "<block> filtrate <part> purge"
  (start-up only). Other species ride along and leave only with the cake.
  Mass balances, plant in/out, map (cards tagged TO WASH, empty wash purges
  not drawn) and profile texts updated; `WASH_RECYCLE = False` restores the
  old layout. Lite recycle result: fresh wash H 0.5 → 0.050 g/s (−90 %),
  wash B 0.5 → 0.049 g/s (−90 %); every unit closes; settled ≤ 0.5 %.
  Build-up: dissolved F in the W02H loop 8.8× the no-recycle filtrate
  (0.031 g/s), so the W02H cake keeps ~0.005 g/s more F crystals; A in the
  W02R loop 5.3× (0.042 g/s), so the D03R product carries 0.010 g/s A (was
  0.002). Full recycle wired and checked on a 120 s run; the 16 h solve is
  running.
- **2026-12-10** — Product and wash specs decided, in `design_specs.py`
  (Project work; read by the sizing calculator and both carousel trains, and
  the reference for the flowsheet's filter units):
  - LOD 0.10 (wet basis) suggested, advisory: no unit is sized to it
    (`SIZE_TO_LOD = False`).
  - Minimise B in the cake: B in the discharged cake at most 1e-3 of the B in
    a saturated cake's mother liquor. H side: the H wash removes it. R side
    (wash is B): drying removes it.
  - Other mother-liquor impurities (R side A, G, H, I): 0.01, not decided.
  - Max cake temperature 80 C (353.15 K), to check; the drying gas is set to
    it.
  Sizing now: W01H 4 chambers (filter, wash, deliquor 1), H wash 1.62 g/s
  (was 1.1), B left 1.3e-5, LOD 0.142 (above the suggested 0.10; the drying
  stations are dropped, as nothing requires them). W01R 5 chambers (adds
  dry 1 at 80 C), B left 3e-6, cake leaves dry at 80 C. Residuals in the
  reports are now mass left vs a saturated cake (was a concentration ratio,
  meaningless for a dried cake). Drying clips negative species masses
  before the vapour pressure. `Conductivity/test_wash_sweep.py` now fails
  one test: its W01H drying sweep expects a 333.15 K base and W01H drying.
  Follow-up (same day): `Conductivity/wash_sweep.py`'s drying handles moved
  from W01H to W01R (gas 323-353 K, base 353.15 K; dP_dry unchanged). The
  44 cached W01H / W01R sweep runs were moved to
  `Conductivity/results/sweep/stale_2026-12-09/` and re-solved; the
  Conductivity tests pass (8).
- **2026-12-13** — Full recycle solved with the wash loops (CR01H pure B,
  CR02H 0.2 A): 16 h in 651 min on CVode, settled ≤ 0.13 %. Fresh wash H
  0.5 → 0.058 g/s (−88.5 %), wash B 0.5 → 0.052 g/s (−89.6 %), Feed A
  makeup −90.1 %; wash purges empty at the end. Filtrate 1 purge 0.607 kg,
  purging until 1.10 h. Build-up: A in the W02R loop 5.0× (D03R product A
  0.011 g/s); the W02H loop carries little dissolved F in the full model
  (0.0005 g/s; D02H kinetics). Every unit closes except the CR01H -2.0 %
  gap already in the earlier full recycle run (plant -0.41 %). full_recycle
  map, overview and recycle_vs_base redrawn; run log in
  full/Coupled/results_recycle/run_full.log.
- **2026-12-14** — Lite DAE on Julia: `Flowsheet_recycle_dae.py --julia
  fbdf|rodas5p` swaps IDA for PharmaPy's DiffeqpyBackend
  (DifferentialEquations.jl via diffeqpy 2.6, Julia 1.13.5 in
  %LOCALAPPDATA%\julias; mass-matrix DAE, finite-difference Jacobian, same
  rtol/atol/maxh). Same answer as IDA and CVode (0.573 kg purge, D03R
  1.9704 g/s), but slower: 16 h in 26.0 min on FBDF (870 steps, 5691 calls,
  16 Jacobians) against 4.96 min on IDA; Rodas5P needed 5.9 min for the
  first 10 min alone (a Jacobian every step). Results in
  results_recycle_dae_julia_fbdf/. IDA stays the default.
- **2026-12-14** — Carousel filter (`CustomUnitOps/CarouselFilter_Refactored.py`),
  all opt-in, defaults unchanged: (1) depth-resolved cake,
  `axial_cells=N` (Destro et al. 2021, Eqs. 19-24: Brooks-Corey p_c on
  p_th, Darcy between layers, layers thinnest at the cloth), with
  `deliquoring_pressure='full'|'cake_share'`; the supernatant and wash
  stand on the cake as their own state per chamber. (2) Cloth fouling,
  `fouling=Fouling(rate, rinse_recovery, clean_every, clean_downtime)`:
  each chamber's R_m is a state that travels with it, grows with the
  filtrate (dR_m/dt = rate q), is rinsed at discharge and reset every
  `clean_every` discharges; `availability` gives the cleaning downtime.
  W01H / W01R gained `AXIAL_CELLS`, `DELIQUORING_PRESSURE`, `FOULING`
  (None). Importing the module caps scipy's finite-difference Jacobian
  step (it grew without limit on idle states and broke long runs).
  Tests: 31 existing + 9 (1D) + 8 (fouling) pass. Finding: in W01H/W01R
  the assumed cloth (R_m0 1e10 1/m) is ~250-500x the cake (alpha w
  2-4e7 1/m), so the cloth sets the filtration rate; filtration would
  fill the 300 s cycle at R_m ~16x (W01H) / ~11x (W01R) R_m0.
  1D stays off by default in W01H / W01R.
- **2026-12-15** — Carousel 1D cake made usable: it now solves on CVode with
  an exact (complex-step) Jacobian, `CarouselCVode`, set by
  `carousel_train.build_carousel`. The slow chamber was the wash chamber:
  the finite-difference Jacobian was too inaccurate for the very stiff
  saturated layers, so layer compositions drifted and the solver crawled
  (W01R, 6 layers: ~1,000 s per cycle on scipy) or failed (10+ layers).
  Whole runs, `deliquoring_pressure='full'`, discharge LOD:
  W01H lumped 0.142, 10 layers 0.235 (53 s), 20 layers 0.236 (157 s);
  W01R lumped 5.8e-7, 10 layers 7.6e-7 (129 s), 20 layers 7.6e-7 (473 s).
  With 'cake_share' (20 layers) the cake stays saturated: W01H 0.39, W01R
  0.28 (it does not dry), because the assumed cloth takes nearly all the
  pressure drop. Tests: 31 + 13 (1D, incl. 4 on the Jacobian) + 8.
- **2026-12-15** — Cloth resistance sweep, `CarouselSizing/cloth_sweep.py`
  (R_m0 1e7-1e11 1/m, 46 cases; csv and png beside it). 1D, 'full' drop:
  W01H LOD 0.23-0.24 over the whole range (held by capillarity, p_th ~25
  kPa against 80 kPa); W01R dries up to 3e10 but not at 1e11 (LOD 0.12).
  'cake_share' stops draining from ~5e7 (W01H) / 1-2e8 (W01R).
- **Carousel TODO** (parked 2026-12-16):
  - [ ] W01H: sweep deliquoring pressure and time (1D LOD 0.235 against the
        advisory 0.10).
  - [ ] Porosity: sensitivity to crystal size and spread; a CSD-based value
        only if the spread matters (now 0.4 assumed).
  - [ ] R_m0: replace the assumed 1e10 1/m with a clean-cloth flow test.
  - [ ] 1D wash with axial dispersion (Destro phase 2).
  - [ ] 1D drying (phase 3).
  - [ ] Solids escape: dissolution, fines through the cloth, or both -
        to be decided (phase 4).
  - [ ] Rewire sizing, W01H / W01R, Conductivity and the design doc to the
        1D cake (phase 5).
- **2026-12-16** — J crystallizes in D01R again. J was carried as a
  dissolve-only solid (flat `J_SOLUBILITY` = 0.1 mol/L, nucleation and
  growth off); it now sits in `CRYSTAL_SPECIES` with the same antisolvent
  law as D and E, `S0 exp(-0.2 [B])` at `S0 = 0.0886 mol/L` (the value it
  had before commit 2d2ca1f turned it off). `SOLID_SPECIES` is unchanged
  (D, E, J), so no downstream unit changed shape; the lite tier's override
  re-adding J as a solid was dropped. Standalone D01R: J 97.9 % held as
  crystals, 98.1 % of the mass fed (was 0; D and E stay ~99.9 %).
  Lite recycle: F01R cake carries J 0.031 g/s (was 3.9e-05), the cake grows
  0.447 -> 0.491 g/s, and D03R product solids rise 0.0023 -> 0.0330 g/s,
  nearly all solid J, because D03R dissolves only D and E
  (`D03R.CRYSTAL_SPECIES`); its total goes 1.970 -> 2.014 g/s. Filtrate 1
  purge, the H side and the wash loops are unchanged. D01R tests updated
  (J crystallizes; the held-fraction bound is 97 % for J's higher
  solubility). Two D01R test failures are PRE-EXISTING, confirmed against
  commit 5088a50: `test_g_conversion_matches_an_msmpr` (bound 0.6-0.9,
  actual 0.959 at the 60 C jacket) and `test_exotherm_is_mild` (bound
  >1 kW, actual 0.775 kW after the R-side scale).
  Decision: D03R keeps dissolving only D and E, so the J crystals leave as
  solid in the product (SHARED_ASSUMPTIONS and `product_dissolved` say so;
  the quoted dissolved shares are D's and E's). lite_recycle map and the
  overview redrawn. The full tier still holds pre-J results.

**2026-12-16 - NutscheFilter, two filters on one feed.** New unit
`CustomUnitOps/NutscheFilter_Refactored.py` (child of MultiPhaseVessel, the
carousel's settings, a `Step` schedule instead of stations). The cake is a
solver state: it builds up in the fill and empties over a discharge step, so
it works as a ConcurrentVessel member. `switch_feed` sends one source to
whichever filter is filling. Demo: `NutscheDemo/nutsche_switching.py`
(crystallizer -> F01A / F01B, 35 min simulated in ~350 s); feed closes to
2e-8. Matches a carousel chamber: wet LOD 0.0979 both; 1D within 0.2 %.
- Needs `CarouselFilter_Refactored.py` beside it (shared cake physics): move both
  into the PharmaPy repo together. Not copied there yet.
- Equipment settings in the demo are placeholders [CHECK].
- `fouling.clean_downtime` is not simulated; the clean step's length is fixed.
- 1D cake (`axial_cells`) tested standalone only, not in the two-filter flowsheet.
- Not wired into the Coupled flowsheet or W01H / W01R.

**2026-12-16 - Nutsche: discharge, resuspend and clean are separate steps.**
Three step flags replace the one step that used to empty the chamber and
clean the cloth together.
- `discharge`: the chamber empties into the `'cake'` outlet over the step, as
  a slurry (the crystals with the liquid they still hold). It may follow any
  step, and the further through the cycle it is taken the drier the slurry:
  after the wash LOD 0.188, after the deliquor 0.098, after drying < 1e-4. It
  does NOT touch the cloth.
- `resuspend`: liquid from a new `ResuspendInlet` runs onto the cake, nothing
  drains (deltaP must be 0), and the crystals dissolve by shrinking at
  `dissolution_rate` [um/s] (Delta-L, as `continuous_dissolver`) - upwind
  advection down the size grid. The dissolved mass is taken from the number
  rates themselves, so both balances still close (1e-13 / 1e-15 in the demo).
  Optional `solubility` [kg crystal species / kg solvent] stops dissolution
  smoothly as the liquid fills up: in a check at 0.05 kg/kg it stopped at
  0.0199 kg of 0.120 kg.
- `clean`: the cloth only, rinsed and fully cleaned every `clean_every`-th
  cycle. Nothing else moves it, so `cycle_log` reports `cloth_at_discharge`,
  `cloth_after_discharge` (equal to it) and `cloth_after_clean`.
- The demo now runs the two routes side by side: F01A dries and discharges
  115.8 g at LOD 2e-7; F01B resuspends, redissolves 108.7 g of 115.7 g and
  discharges 7.0 g of crystals in 1122 g of liquid (LOD 0.994).
- 21 tests in `CustomUnitOps/test_nutsche_filter.py` pass (~4 min).
- Dissolution is NOT tested with `axial_cells`: in a 1D cake the resuspension
  liquid stands on the cake as supernatant and does not mix down into the
  layers (no axial dispersion yet).
- Solubility is a plain mass ratio over the solvent in the chamber, not the
  `ContinuousDissolver`'s `solubility(temp, conc)`; the two are not linked.

**2026-12-17 - Nutsche: native plots, and both units copied to the fork.**
`NutscheFilter.plot_profiles(mark_steps=True, **fig_kwargs)` added, in the
carousel's idiom: it feeds `PharmaPy.Plotting.plot_function` a
states/fig_map/ylabels triple, so the panels carry the library's latexified
labels, units and tab10 styling. Six panels - filtrate (one line per
receiver), cake (`cake_solids` with `chamber_lod` on a twin axis),
cake saturation, cloth resistance, chamber temperature (only when a drying
step exists) and feed valve - with discharge steps shaded and clean steps
marked. Leftover axes of the subplot grid are removed, and every panel gets
its own title, x label and minor ticks.
- `NutscheDemo/nutsche_switching.py` gained `plot_each`, which writes
  `nutsche_F01A.png` and `nutsche_F01B.png`, one figure per filter.
- Chamber saturation goes well above 1 whenever liquid stands on the cake
  (to ~320 during F01B's resuspension); a reference line is drawn at S = 1.
  Read the 0-1 behaviour off the LOD trace instead.
- `NutscheFilter_Refactored.py` and `CarouselFilter_Refactored.py` copied to
  `C:\Users\17asi\Coding\PharmaPyCustomFork\` (which is still not a git repo,
  and holds no other PharmaPy source). The CustomUnitOps copies remain the
  working ones; the fork copies are byte-identical as of this entry and will
  drift unless re-copied.
- 21 tests still pass (~3.5 min).

**2026-12-17 - Full recycle re-solved with J crystallizing.** 16 h on CVode,
~3.5 h wall clock; log at `Flowsheet/full/Coupled/results_recycle/run_full.log`.
Fresh feed saved is unchanged: Feed A makeup -90.1 %, W02H wash H -88.5 %,
W02R wash B -91.5 %; Filtrate 1 purges until 1.10 h, 0.607 kg of 54.4 kg
(1.12 %), 100 % recycled at the end. Unlike the lite tier, J does NOT leave
as solid in the full product: F01R cake carries solid J 0.0328 g/s, but W02R's
pure-B wash dissolves it (W02R now dissolves 8.97 % of the crystals fed to it,
was 0.00 %), so the W02R filtrate carries dissolved J 0.0263 g/s and the D03R
product solids stay D 0.0010 / E 0.0012 g/s with no solid J. The difference is
the full tier's washer dissolution kinetics plus J's higher S0; the lite tier
passes solids through D02R untouched. New build-up warning: J at 56.8x the
no-recycle run in the W02R A+B loop (C 9.0x and A 5.8x as before). Mass closure:
CR01H -2.02 % (pre-existing) and W02R +2.62 % at the final time - W02R is the
one unit the settle table does not cover and its holdup is still taking up
dissolved J. Every other unit closes to <=0.32 %, plant -0.12 %. full_recycle
map, overview and `compare_recycle.py --tier full` redrawn; that comparison
still measures against a PRE-J full base run (`full/Coupled/results`), so its
J rows (F01R cake -11.98 %, W02R filtrate -11.61 %) are a J-vs-no-J difference,
not a recycle effect.

**2026-12-17 - J no longer dissolves in the B wash; lite and full agree.**
J was missing from `D02R.CRYSTAL_SPECIES` and `D03R.CRYSTAL_SPECIES`, so the
full tier had no solid phase to put it in: the flowsheet handed W02R's and
D03R's inlet J in as dissolved liquid (the D02R docstring called it "a J
trace", true only while J did not crystallize). Now
`D02R.CRYSTAL_SPECIES = D01R.CRYSTAL_SPECIES` (D, E, J), where every rate is
zero, so the wash changes no phase and J passes through as solid; D03R carries
J as a solid with zero nucleation, growth and dissolution, with the dissolving
pair split out as `D03R.DISSOLVING_SPECIES` (D, E), which the dissolved-share
reports now read (`Flowsheet.py`, `Flowsheet_dae.py`, `Flowsheet_direct.py`,
`flowsheet_profiles.py`). `SOLUBILITY_APELBLAT["J"]` is a placeholder (D's
coefficients) that no rate reads. `cake_template_r` now asks
`F01R.solid_densities` for its own species, which used to default to (D, E)
and raised KeyError on J.
Lite, 16 h: the J build-up warning is gone (W02R filtrate J 0.0003 g/s, the
liquid carry-over, against 0.031 g/s of solid J in the cake), the D03R product
leaves with solid J 0.0307 g/s, every unit closes to 0.00 % except CR02R
-0.31 %, plant -0.14 %, purge 0.573 kg until 1.14 h. Remaining build-up:
C 10.2x and F 8.8x in the H+rest loop, A 4.9x in the A+B loop. Full re-solve
running.

**2026-12-17 - TK01, a native holdup tank after the filters.** Both cakes now
land in one native PharmaPy holdup, added to `NutscheDemo/nutsche_switching.py`.
- The tank is a `SemiBatchCrystallizer` with every kinetic rate set to zero
  (`CrystKinetics([1e3, 0, 0], nucl_prim=(0,0,1), growth=(0,0,1),
  dissolution=(0,0,1))`, `adiabatic=True`). It keeps the population balance,
  so the crystals are held with their size distribution, and nothing grows,
  nucleates or dissolves. Verified: 370.4353 g held against 370.4627 g
  discharged by the two filters, 7.4e-5 relative.
- The zero-rate kinetics are REQUIRED, not decoration. With no kinetics at
  all the solid phase is never registered as a solver state and the arriving
  crystals are dropped silently (tank solid mass 0.0 against 0.36 kg
  discharged, in a check). Before that it does not even run: a slurry inlet
  raises `AttributeError: 'OneDFVMMechanism' object has no attribute
  'owning_phase_ref'` (Mechanisms.py:1181), because `owning_phase_ref` is
  only ever set inside the `CrystKinetics` setter
  (Crystallizers_Refactored.py:73). Setting it by hand clears the crash but
  NOT the silent loss.
- The tank is a ConcurrentVessel MEMBER, not a downstream SimulationExec
  node. `ConcurrentVessel.Outlet` / `.outputs` come from one exit member
  (`_exit_name()`), so a tank placed after the CV would receive one filter's
  cake and never see the other's. As a member fed by `add_link('F01A',
  'TK01')` and `add_link('F01B', 'TK01')` it gets both, and the CV's own
  `exit` then becomes TK01, so a further downstream unit would receive the
  tank.
- `DynamicCollector` and `ContinuousHoldup` (Containers.py) are the legacy
  holdup units and were NOT used: `ContinuousHoldup` is liquid-only
  (mass_frac + temp, fixed mass), and `DynamicCollector`, though it accepts a
  crystallizer-type inlet, is not a `MultiPhaseVessel`, so a ConcurrentVessel
  refuses it as a member.
- Cost: the demo went from ~350 s to ~1380 s with the tank in the system.
  The tank adds the 35-bin CSD plus the liquid species, and the slurry inlet
  is stiff.
- `plot_tank` draws TK01 through `plot_function`. The refactored
  crystallizers define no `fstates_di` (and `states_di` is read-only), so the
  demo borrows `result.di_fstates` onto the instance first; it also corrects
  two wrong unit labels there - `Total_m_in_vessel` is given as kg/s, and
  `mu_n` carries one unit per moment so the shared label is wrong for mu_0.

## 2026-12-17 - Two PharmaPy bugs written up

`PHARMAPY_BUGS.md` holds the write-up of the two faults the TK01 work turned
up, both in a refactored crystallizer used as a holdup (no `CrystKinetics`):

1. `AttributeError: 'OneDFVMMechanism' object has no attribute
   'owning_phase_ref'` at `Mechanisms.py:1181`, on any slurry inlet. The
   attribute is set in exactly one place in the package,
   `Crystallizers_Refactored.py:73`, inside the `CrystKinetics` setter, and
   read in three others.
2. Worse, and the reason the write-up exists: patching around (1) by hand lets
   the run finish clean while silently discarding every arriving crystal.
   `default_diff_states_from_phases` marks only the liquid-0 basis state as
   differential, and the solid's distribution is registered only through the
   `phase_connections` that the kinetics setter builds. Measured 0.0 kg held
   against 0.36 kg discharged, with no warning anywhere.

The zero-rate `CrystKinetics` in `holdup_tank` is the workaround for both,
which is why its comment says it is not decoration. Three smaller plotting /
metadata faults are listed at the end of the file but not filed as bugs.

## 2026-12-18 - The nutsche filter stands on its own

`NutscheFilter_Refactored.py` no longer imports anything from
`CarouselFilter_Refactored.py`, so it can be pull-requested by itself. What
moved in (1418 -> 2275 lines):

- `FilterCakeMechanism`, a new base class holding the chamber-local physics
  that the two units share: geometry, cake and cloth resistance, the filtrate
  flux, the 1D saturation profile and the drying front. It declares NO solver
  states and knows nothing of when anything happens; `NutscheCakeMechanism`
  adds the state layout and the timetable. Carried over from the carousel's
  `CarouselCakeMechanism` were only the 12 chamber-local methods
  (`local_physics`, `formation_flux`, `axial_physics`, `axial_jacobian`,
  `drying_physics`, `drying_jacobian`, `solids_per_area`, `charge_csolids`,
  `sauter_diameter`, `gas_temp_safe`, `empty_boundary`, `get_overrides`):
  ~390 lines of the parent's 754. The station and rotation machinery
  (`rotate`, `layered_charge`, the feed buffer, `receiver_matrix`,
  `active_wash_mask`) was left behind, since the nutsche overrode all of it.
- `Fouling`, `SlurryFlow`, `stream_from_flow`, `LIQUID_REF`, `SOLID_REF`,
  `VOLUME_UNIT_FACTOR` and the four smoothing helpers, verbatim.
- The 16 methods the class used to borrow as class attributes
  (`Inlet`, `WashInlet`, `Outlet`, `cake`, `_resolve_outlets`,
  `_build_outlet_streams`, `_slurry_flow`, `_drying_constants`,
  `_assign_receivers`, ...) are now real methods on `NutscheFilter`.

Notes on the split:

- `num_stations` became `num_chambers` (= 1); the physics is still written
  over an array of chambers so it reads the same in both modules.
- The `fouling` argument is now checked by its fields, not by `isinstance`:
  with two modules each defining a `Fouling`, an identical dataclass from the
  other one should not be refused over its identity. This is the one place
  where the duplication is visible to a user who has both.
- The demo imports `Fouling` from the nutsche module now.
- `test_nutsche_filter.py` still imports the carousel, but only for the tests
  that deliberately compare the two (`test_matches_a_carousel_chamber`,
  `test_dried_cake_matches_a_carousel_chamber`) plus its fixtures.

Cost of the split: the cake physics now exists twice. A change to the cake
law has to be made in both files. The alternative - a shared
`FilterCakePhysics` module that both import - keeps one copy but means a
nutsche pull request carries a new module the carousel would then have to be
changed to use, which is a bigger ask of the upstream repo.

Demo re-run after the split (1181 s, was 1244 s): solids sent 810.4297 g,
F01A 463.0918 g, F01B 347.3379 g, split difference 7.3e-09; balance errors
1e-15 to 2e-14; TK01 holds 370.4363 g against 370.4461 g discharged
(2.7e-05). All five artefacts written.

The per-cycle cake masses agree with the pre-split run to about 1e-4
relative, not bit for bit (e.g. F01A cycle 2: 115.7233 g against
115.7355 g). Nothing physical changed - the right-hand side is the same
arithmetic - but the methods are now resolved on the class rather than
borrowed, and the mechanism no longer allocates the station state block, so
the adaptive solver takes a slightly different path. The checks that do not
depend on that path are unchanged: the balances still close to round-off and
the feed split to 7e-09.

## 2026-12-18 - Pre-PR pass on the nutsche filter

Dead code removed from the standalone module (2282 -> 2194 lines):

- `axial_jacobian` (48 lines) and `drying_jacobian` (24 lines). They served
  the carousel's exact Jacobian through `CarouselCVode`; the nutsche supplies
  a sparsity pattern (`jacobian_pattern`) and lets the solver difference the
  rest, so both were copied in and never called.
- `charge_csolids` (15 lines). The nutsche computes c inline from
  `chamber_liquid_fed`, since its charge accumulates rather than arriving
  whole.

Carousel vocabulary gone: `num_stations` -> `num_chambers`, the base class's
unused `station_liquid` / `station_filtrate` state-name defaults ->
`chamber_*`, `_assign_receivers(stations)` -> `(steps)` including its error
message, and the docstrings. A stale `jacobian_sparsity` reference became
`jacobian_pattern`. The only "station" left in the file is the word
"stationary" in line 5.

Checked and clean: no undefined names, no unused imports, every line under
80 characters, CRLF to match the repo, `Optional[...]` rather than PEP 604
unions so the declared 3.9 floor holds, and `PharmaPy/__init__.py` is empty
so there is no registry to update.

Known and deliberate, to decide before the PR:

- `test_nutsche_filter.py` still imports the carousel, for its phase fixtures
  and the two tests that deliberately compare the units
  (`test_matches_a_carousel_chamber`, `test_dried_cake_matches_a_carousel_chamber`).
- `reset_filter` is public and has no test.
- `PharmaPyCustomFork/NutscheFilter_Refactored.py` is now the pre-split copy
  and is stale.
- `Fouling`, `SlurryFlow` and `stream_from_flow` exist in both modules. Only
  visible to a user holding both; the `fouling` argument is matched on its
  fields for that reason.

`PHARMAPY_UPSTREAM_CHANGES.md` written for the PharmaPy maintainer: the
ConcurrentVessel / MultiPhaseVessel change that a filtrate holdup needs, the
SimulationExec wiring defect, and the 3.9-vs-3.10 metadata mismatch.

## 2026-12-18 - The nutsche tests stand alone, and a hidden dependency found

`test_nutsche_filter.py` no longer needs the carousel to run. It carries its
own fixtures (`DATA_PATH`, the species and fractions, `slurry_flow`,
`make_phases`, `wash_stream`) and its own `crystallizer` / `cryst_phases` for
the ConcurrentVessel tests, instead of importing
`test_carousel_filter_mpv` and `test_carousel_flowsheet`. The carousel import
is now in a try/except behind a `needs_carousel` skip mark, used by the three
tests that deliberately compare the two units. `test_is_a_vessel_in_its_own_right`
reads the module source and asserts no carousel name appears in it.

Proved by copying only `NutscheFilter_Refactored.py`, the test file and the
compound database into an empty directory and running pytest there.

THAT RUN FOUND A REAL BUG, which every in-place run had hidden:

`CarouselFilter_Refactored.py:210` calls `_cap_scipy_jacobian_steps()` at
import. It monkey-patches `scipy.integrate._ivp.bdf.num_jac` (and radau) in
process to cap the relative step of the finite-difference Jacobian. The
nutsche filter has been relying on that patch all along and getting it for
free, because the test file imported the carousel. Without it the three
ConcurrentVessel tests died with `ValueError: sat_inf must lie in [0, 1)` -
scipy grows the step without limit on columns that look inert, and a nutsche
chamber has whole blocks of frozen state for most of a cycle (an empty
chamber before the fill, the crystals while the valve is shut, the
temperature unless a drying step runs), so the solver walked into states
that are not physical.

The function is now in the nutsche module too, called at import, and guards
on either marker (`_step_capped` or the carousel's `_carousel_capped`) so
whichever module is imported first does the wrapping and the other no-ops.

Results: 22 passed in place (both modules present), 18 passed and 4 skipped
in isolation (no carousel). The skip path is therefore exercised, not just
assumed.

A pull request without this would have passed the author's tests and failed
for everyone else.

## 2026-12-18 - Demo re-run, and the earlier drift explained

Demo with the Jacobian cap now in the nutsche module: the numbers are
IDENTICAL to the pre-split run, to all 17 digits
(F01A cycle 1 solids 115.83502694987328 g both times; solids sent
810.4289 g; split difference 4.5e-09; TK01 370.4353 g against 370.4627 g).

So the ~1e-4 drift logged earlier today was NOT the refactor and not the
adaptive solver taking a different path through the same arithmetic, as
that entry said. It was the missing `_cap_scipy_jacobian_steps`: between
the split and this fix the demo imported only the nutsche module, which did
not yet apply the patch, so it ran with scipy's uncapped Jacobian step. The
refactor itself is bit for bit faithful.

Integrator backends, one filter, one 330 s cycle, dry route:

    ScipyBackend         7.4 s    solids 120.049694 g   lod 1.066e-07
    AssimuloBackend      9.3 s    solids 120.049964 g   lod 1.058e-07
    JaxBackend           fails
    JaxAssimuloBackend   fails

assimulo 3.8.0 and jax 0.12.1 are both installed and CVode runs. The two
traced backends fail at trace time with `ConcretizationTypeError`, first at
`NutscheFilter_Refactored.py:1794`:

    self._cake.now = float(time)

`time` is a JAX tracer there. That one line is not the whole story: the
schedule picks a `Step` object by time and then branches on it in Python
(`now.step.discharge`, `.clean`, `.resuspend`, `.drying`), which a trace
cannot record. Making this unit traceable means expressing the timetable as
array arithmetic - smooth gates over time, as `_smooth_step` already does
for the feed valve - and importing `PharmaPy.xp as np` instead of numpy, as
the PharmaPy core modules do. That is a design change, not a patch.

Wall time 1649 s for this run, against 1181 s earlier today and 1244 s
yesterday, on a machine also running an unrelated Flowsheet_recycle.py
(9176 s of CPU by then). The three are not comparable; the arithmetic is.

## 2026-12-18 - Assimulo is ~10x faster on the whole vessel

Both backends run back to back in one process, same machine, same grid
(3 cycles, dt 2 s), the 4 h crystallizer warm-up included in each:

                        total     vessel solve   F01A cycle 1 cake
    ScipyBackend        1484 s        1469 s     115.8350269499 g
    AssimuloBackend      155 s         140 s     115.8350256111 g

The warm-up is the same work either way and takes 14.9 s on its own, so the
vessel solve alone is 10.5x faster on CVode. Feed accounting is identical to
the digit printed (810.4289 g sent, F01A 463.0914 g, F01B 347.3376 g) and the
cake agrees to 1.2e-08 relative. The worst per-filter balance error is in
fact BETTER on assimulo: 3.4e-15 against 5.1e-14.

Settings used: `AssimuloBackend(options={'maxh': min(max_step), 'rtol': 1e-5,
'atol': 1e-8, 'verbosity': 50})`. No `jac_sparsity` - assimulo's options are
applied with `setattr` straight onto the CVode solver, so only its own names
belong there, and CVode forms its own Jacobian.

One thing is slightly worse. The TK01 closure is 2.6e-04 on assimulo against
7.4e-05 on scipy (370.5695 g held vs 370.4719 g discharged). That is the
tank's accumulated crystal mass against the filters' logged discharges, so it
is sensitive to absolute tolerance on a state that only grows; the 1e-8 atol
was a guess and is worth tightening before reading anything into it.

The demo still defaults to ScipyBackend.

## 2026-12-18 - Demo defaults to CVode; what JAX/CasADi would still need

`nutsche_switching.py` now has `BACKEND = 'assimulo'` and `build(...,
backend=...)`. On 'scipy' it still attaches `jac_sparsity`; on 'assimulo' it
does not, since assimulo applies its options with `setattr` onto the CVode
solver.

Probe of the three traced backends (scratchpad/trace_probe.py):

    crystallizer alone        JaxBackend OK   JaxAssimulo OK   Casadi OK
    ConcurrentVessel(cryst)   JaxBackend OK   JaxAssimulo OK   Casadi OK
    nutsche filter            all three FAIL, ConcretizationTypeError

So the ConcurrentVessel traces fine today and nothing is needed in PharmaPy
core. The whole blockage is in `NutscheFilter_Refactored.py`. (CasADi fails
with the same JAX error because the compiled backends share
`TracedModel.discover`, which traces with JAX first whatever the target.)

What has to change for the filter to trace, counted in the current file:

1. The schedule is the real one. `StepSchedule.at(t)` returns a `Step`
   OBJECT and the rates then branch on it in Python - `now.step.discharge`,
   `.clean`, `.resuspend`, `.drying`, `.duration`, `.deltaP`, `.gas_temp`.
   Under a trace `t` is a tracer and no object can be picked. The timetable
   has to become arrays of step boundaries and per-step values, read with
   `where` chains. Those reproduce the present hard switches EXACTLY, so
   this need not change any number; it is a rewrite, not an approximation.
2. `self._cake.now`, set from `complete_state` with `float(time)`
   (line 1794), is a mutable side channel the trace cannot see. Time has to
   be passed into the rates instead.
3. `self._cache`, memoised on `cached['time'] == self.now`, is keyed on a
   Python float.
4. 82 `float()` calls, of which ~15 sit in the right-hand-side path.
5. 29 in-place array writes; a traced array is immutable, so these become
   `set_at` / `add_at`.
6. `import numpy as np` becomes `from PharmaPy import xp as np`, as every
   PharmaPy core module on the RHS path does. 176 `np.` calls ride on that.

Not started. Items 4-6 are mechanical; items 1-3 are a redesign of how the
unit knows what time it is, and every result in this file would need
re-checking afterwards.

## 2026-12-18 - Converting to a traceable schedule, via xp.of_time

Correcting the previous entry's plan. It said the timetable had to be
rewritten as array arithmetic. It does not. `PharmaPy/xp.py` already carries
`of_time(function, time)` for exactly this case: a function of TIME ALONE
that a trace cannot look inside. It runs the function on the host and feeds
the result into the compiled right-hand side as an input (or a
`jax.pure_callback`), and - the point - "the derivative with respect to the
state is unaffected". Our schedule depends on time alone, so it can stay
Python. That is a much smaller change than a rewrite, and it cannot shift a
number, because the same `at()` still decides what the schedule says.

Landed: `StepSchedule.values_at(time)`, which returns every setting as plain
floats and a one-hot array - what `of_time` can flatten - where `at()`
returns a `Step` object the rates branch on. Smoke-tested against a 5-step
schedule with a start offset: valve ramp, deltaP, the drying gas temperature
and the step flags all come out right, and every value is a float or an
array.

Still to do, and the demo and tests are untouched so far:
- route the mechanism's rates through `of_time` and take the schedule
  dict instead of the namespace: `discharge_rate`, `dissolution`,
  `cloth_rate`, `feed_drawn`, `wash_drawn`, `resuspend_drawn`, `profiles`;
- drop `self.now` and the `_cache` keyed on it;
- `xp.as_float` for the state-dependent floats, `xp.set_at` for the
  in-place writes, `from PharmaPy import xp as np` for the module;
- `charge_constants`. This one is NOT a function of time, so `of_time`
  cannot carry it: alpha, sat_inf and p_thresh are derived from the live
  CSD, through `PharmaPy.CakePhysics`, which imports plain numpy. It also
  branches on the state (`per_area < MIN_SOLIDS`) and raises from inside
  the right-hand side (`sat_inf must lie in [0, 1)`). Traceable copies of
  `get_alpha` and `get_sat_inf` have to live in the module, the branch has
  to become a `where`, and the validation has to move out of the RHS.

So the earlier claim that nothing is needed in PharmaPy core holds only
because we would carry our own copies of those two correlations.

## 2026-12-18 - The filter traces: JAX, JAX+CVode and CasADi all solve it

Converted outright, as asked. One filter, one 330 s dry cycle, rtol 1e-6:

    ScipyBackend          7.5 s   solids 120.049694 g   lod 1.066e-07
    AssimuloBackend       9.0 s   solids 120.049936 g   lod 1.134e-07
    JaxBackend            3.0 s   solids 120.048765 g   lod 1.072e-07
    JaxAssimuloBackend    2.9 s   solids 120.049993 g   lod 9.975e-08
    CasadiBackend         3.3 s   solids 120.049649 g   lod 1.107e-07

The untraced path still gives 120.049694 g to the last digit printed - the
same number as before any of this - so the conversion did not move the
physics. The traced backends sit within 1e-5 relative of it, which is what
different integrators at the same tolerance do.

What the conversion actually is:

- `StepSchedule.values_at` returns the settings as plain numbers, and
  `NutscheCakeMechanism.schedule_values` adds the discharge and cloth rates,
  which also depend on nothing but the schedule. The rates read that dict.
  `xp.of_time` carries the whole thing into a trace as an input.
- `self.now` survives only for the outlet path, which is handed no time of
  its own; that path goes through `of_time` too.
- The module imports `PharmaPy.xp as np`, as every core module on the
  right-hand side does.
- Data branches became selects: the three-way `csolids`, the wash gate on
  an empty chamber, the solubility limit, the empty-layer correction in the
  axial feed, and the thin-cake fall-back in `charge_constants`.
- `np.flatnonzero` had to go: its length depends on the state, and no trace
  can carry a shape it cannot know. It is a boolean mask now.
- In-place writes became `xp.set_at` / `xp.add_at` or concatenation.
- `_alpha_of` and `_sat_inf_of` are copies of `PharmaPy.CakePhysics`'s
  `get_alpha` and `get_sat_inf`, arithmetic for arithmetic, on the xp shim,
  because that module imports plain numpy and raises on a tracer. `_share_of`
  is the one deliberate difference: upstream divides by a bare sum, which is
  nan on an empty cake, and a nan in the arm of a `where` that is discarded
  still poisons a derivative.
- `sat_inf` is still validated, but only off the traced path.

Two things to know. The smooth wash gate tried first was a mistake, and an
instructive one: `_smooth_step(held / least - 1)` let a trickle of wash
through near the threshold, which changed the physics AND made the solver
crawl - a 330 s cycle went from 7 s to over four minutes. `np.where` on the
same hard threshold is both exact and traceable. And the cache in `profiles`
is keyed on a time, so its guard tests the operands of its own comparison.

Still to do: the same treatment for CarouselFilter_Refactored and the
continuous units. The user has parked that - not the focus for now.

## 2026-12-18 - The whole vessel traces: JAX and CasADi solve the demo

Three cycles, dt 2 s, the 4 h warm-up included, against the two numerical
backends measured earlier the same way:

    ScipyBackend         1484 s   sent 810.4289 g  F01A 463.0914  F01B 347.3376
    AssimuloBackend       155 s   sent 810.4289 g  F01A 463.0914  F01B 347.3376
    JaxBackend             99.7 s sent 810.4298 g  F01A 463.0913  F01B 347.3377
    CasadiBackend          78.5 s sent 810.4290 g  F01A 463.0913  F01B 347.3376

CasADi is the fastest of the five, about 19x scipy and twice CVode, and its
feed accounting sits within 1e-7 relative of the reference. JAX is within
1e-6. Both are tolerance, not physics: the untraced path still reproduces
the reference numbers exactly.

Getting the vessel there needed three things the single filter did not:

- `SwitchingInlet.evaluate_inputs` asks the schedule for the valve opening,
  and in a vessel that runs inside the traced right-hand side. It goes
  through `of_time` now, like the rates.
- The `compute` closure behind every reported state set `_cake.now` with
  `float(time)`.
- `output_value` itself is evaluated while tracing, so its "meaningless
  without a cake, report 0" cases became selects, with the divisions they
  guard floored so the discarded arm stays finite. That covers saturation,
  chamber_lod, cake_mole_conc, cake_distrib and the receiver mass fractions.

JaxAssimuloBackend was the one that did not work at first: CVode collapsed
to h = 1e-14 at t = 560 s and gave up on mxstep. That was not tracing - the
trace had carried it 560 s in - but a missing `maxh`, which the untraced
CVode run had and this one did not.

Confirmed: with `maxh` set as the other CVode run has it, JaxAssimuloBackend
solves the vessel in 114.1 s, sent 810.4289 g, F01A 463.0913, F01B 347.3377.
So all five backends now solve the demo, fastest first:

    CasadiBackend          78.5 s
    JaxBackend             99.7 s
    JaxAssimuloBackend    114.1 s
    AssimuloBackend       155   s
    ScipyBackend         1484   s

A traced backend needs `maxh` here for the same reason the numerical ones
do: the schedule changes what the chamber is doing at each step boundary,
and nothing stops a solver stepping straight over one.

Regression after the whole conversion: 22 tests pass (240.67 s), and the
demo on its CVode default reproduces the pre-conversion numbers exactly -
810.4289 g sent, F01A 463.0914 g, F01B 347.3376 g, balance errors at 1e-15,
TK01 370.5695 g against 370.4719 g discharged. 170 s against 158 s before,
which is run-to-run on a machine with another job on it.

The TK01 closure of 2.6e-04 is the assimulo atol question from earlier in
the day, not a consequence of any of this: the figure is unchanged.

## 2026-12-18 - The carousel traces too, and a trap worth knowing

The module conversion was small - six edits - because the carousel's
crystals are NOT a solver state. They are per-cycle, set by `rotate`, so
`occupied`, `active_wash_mask` and `wash_per_area` are constants within a
segment and their `.any()` tests need no change, and `charge_constants`
runs in `rotate`, outside the right-hand side. What was needed:
`PharmaPy.xp as np`; `xp.add_at` for the vapour receiver and the two wash
additions; `xp.as_float` on the gas flow, the cake solids and the outlet
volumetric flow.

Then the traced backends gave 1.19999909 kg of filtrate against the
numerical ones' 1.16599158, and tightening rtol from 1e-6 to 1e-12 moved
neither. Two converged answers, 2.9 per cent apart - so not tolerance.

The cause: a rotation changes alpha, sat_inf, p_thresh, the crystals and the
station masks, and those are plain attributes of the mechanism rather than
declared parameters. A traced backend's own staleness check,
`check_compiled_model` -> `TracedModel.matches`, cannot see them move, so
the compiled right-hand side kept the cake of the cycle it was built in -
the FIRST one, where the carousel is empty and sat_inf and p_thresh are
nothing. With no irreducible saturation to stop it, every chamber drained to
dryness: saturation 8e-06 against 0.3375, and `liquid_per_area` 1.5e-05
against 0.648. Forcing a retrace before each segment reproduced the
numerical answer exactly, which is what confirmed it.

`CarouselFilter._invalidate_compiled_model`, called in the segment loop
after `_apply_due_rotations`, now retraces when the backend has a compiled
model. All six backends agree:

    ScipyBackend         1.63 s  1.165992001  sat 0.337534 0.226477
    AssimuloBackend      1.52 s  1.165991584  sat 0.337540 0.226478
    CarouselCVode        1.45 s  1.165991584  sat 0.337540 0.226478
    JaxBackend           2.21 s  1.165992191  sat 0.337534 0.226474
    JaxAssimuloBackend   1.30 s  1.165991585  sat 0.337540 0.226478
    CasadiBackend        1.40 s  1.165989442  sat 0.337576 0.226478

Worth being honest about the speed: tracing buys the carousel little, and
JaxBackend is slower than scipy here, because the retrace per cycle is the
cost and three cycles is not enough to earn it back. The nutsche needs no
retrace at all - its cake is a solver state and its schedule goes through
`of_time` - which is why it gained 2-19x and the carousel does not. A long
carousel run with many steps per cycle may still come out ahead; three
60 s cycles do not.

This is also an upstream point, added to PHARMAPY_UPSTREAM_CHANGES.md: a
unit has no supported way to tell a traced backend that its own per-cycle
constants have changed.

Both suites together after the carousel fix: 49 passed (27 carousel,
22 nutsche), 434.28 s. The continuous units are still untouched.

## 2026-12-18 - The continuous units: only one of the three has a solver

Checked before converting anything. Of the three "continuous" modules only
`continuous_filter_mpv.py` is a dynamic unit:

- `continuous_dissolver.py` - `ContinuousDissolver` is a plain class with a
  `solve()` that bins, shrinks and roots-finds on flow objects. No
  `get_solver_state_rates`, no integrator.
- `continuous_filter.py` - likewise, `ContinuousFilter` with no right-hand
  side; the steady-state belt.
- `continuous_filter_mpv.py` - `BeltCakeMechanism(Mechanism)` and
  `ContinuousFilter(MultiPhaseVessel)`, with a real
  `get_solver_state_rates`.

The first two have nothing for JAX or CasADi to compile, so they are left
alone. Converting them would be busywork; their `flatnonzero` and in-place
writes sit in setup and root-finding, which never see a tracer.

The belt filter took six edits: `PharmaPy.xp as np`; `xp.add_at` for the
wash addition (the wash cells are belt geometry, so the branch stays);
`xp.as_float` on the outlet volumetric flow and the empty-belt csolids; the
three-way feed `csolids` as a select, since the feed is a live inlet and so
a state; and the `or 0.0` on an inlet's volumetric flow tested against None
instead, which otherwise asks a traced value for its truth.

One real difference between the array libraries turned up here, which the
other two modules did not hit: `np.concatenate([[0.0], f[:-1]])` is fine in
numpy, which takes a nested sequence, and a TypeError in jax.numpy, which
wants arrays. The upwind boundary values now use `np.zeros(1)` and
`np.atleast_1d(...)`. PharmaPy's own `upwind_fvm` has the same
`([boundary_cond], f)` shape, so it will hit this too if it is ever traced.

Backends on a 50 s run, 30 cells:

    ScipyBackend          2.79 s  cake_solids 29.999285298  sat 7.424971987
    AssimuloBackend       2.62 s  cake_solids 29.999285299  sat 7.424971725
    JaxBackend           12.31 s  cake_solids 29.999285298  sat 7.424971987
    JaxAssimuloBackend    0.87 s  cake_solids 29.999285299  sat 7.424971735
    CasadiBackend         4.82 s  cake_solids 29.999285263  sat 7.424948445

All within 3e-6. No staleness trap here: the belt does not rotate, so
nothing the right-hand side closes over changes between solves, and no
forced retrace is needed. JaxAssimulo is 3.2x scipy; plain JaxBackend is
slowest, the compile dominating a run this short.

All nine suites after the continuous work: 141 passed, 767.56 s. Three
modules now trace - NutscheFilter_Refactored, CarouselFilter_Refactored and
continuous_filter_mpv - and nothing is committed.

**2026-12-30 - Nutsche filters wired into the full flowsheet.** New
`full/Coupled/Flowsheet_nutsche.py`: both pairs in, all four
ContinuousFilters out, D01H and D03R kept. New `N01H/` and `N01R/` hold the
standalone chamber studies the wiring was built on, and
`Flowsheet_cfilter.py` / `Flowsheet_recycle_cfilter.py` archive the
ContinuousFilter pair at `33536ea`.

The R side turned out to need a pair of couplings rather than one, because
D01R carries three solid phases and a Nutsche carries one: `MergedCakeInlet`
on the way in, `MixedCakeInlet` on the way out. Collapsing D03R to one mixed
population instead would have undone `7cc2975`, since each species carries
its own `CrystKinetics` and that is what keeps J solid.

Two measurements worth keeping. The chambers reproduce the standalone
studies: N01H 109.289 g per cake at LOD 0.1545 against phase 0's 109.2897 g
and 0.1502, N01R at LOD 0.0666 against 0.0667 -- so `F01H.CAKE_MOISTURE =
0.15` is vindicated by cake physics while `F01R`'s 0.30 is about 4.5x too
wet. And a vessel fed by a Nutsche spikes: D01H's outlet swings 130 % of its
own cycle mean. The first 10 h checkpoint reported D01H 77 % above the base
purely because every checkpoint fell on a multiple of 7200 s -- twelve whole
cycles -- and so sampled just after a discharge every time, measured at
+100.5 % of the mean. The balances caught it; the fix was to cycle-average
the vessel outlets as the cakes already were, and to report every 30 s.

Everything upstream of the chambers agrees with the base to 0.03 %, CR01H's
closure matching the repository's own IDA run digit for digit. Downstream is
not yet comparable: no run has reached 16 h, which needs about 2.8 h of wall
against the 2 h available, and the 10 h checkpoint predates the averaging
fix. 192 UI tests and 7 coupling tests pass.
