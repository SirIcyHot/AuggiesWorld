# Nutsche startup plan — a holdup drum after D01H

**Scope: `Flowsheet_nutsche.py` only**, and any future nutsche variant. The
base `Flowsheet.py`, `Flowsheet_recycle.py` and the archived `*_cfilter.py`
pair are not touched. Nothing here changes a controller: the whole point is to
replace tuning with an operating procedure.

## Why a drum rather than a controller

`DefaultContinuousVesselVolume` requests `inlet + K * (V - V_target)` — the
*instantaneous* inlet is fed forward to the outlet, so D01H's discharge pulse
reaches CR02R through the feedforward path whatever `tau` is. Measured:
2.22x peak/mean at the default, 2.18x at `tau` = 1200 s. A drum with its level
loop **off** and a *fixed* outlet breaks that path outright: the outlet is a
number, not a function of the inlet.

## The numbers this is built on

All measured, not assumed.

| quantity | value | where from |
|---|---|---|
| base `D01H out`, total | **0.9196 g/s** | base 16 h run, balance closes to 1.7e-6 |
| base `D01H out`, solid | 0.3562 g/s (**38.7 %**) | same |
| ~~base `D01H out`, volumetric~~ | ~~0.86486 mL/s~~ **WRONG IN KIND** | `record_volume` DERIVES it from mass and densities |
| D01H `outlet_vol_flow` | **0.4766 mL/s = 1.7158 L/h** | measured, 900 s of the nutsche flowsheet |
| nutsche D01H true throughput | **0.9309 g/s** | conservation; holdup constant 10 h to 16 h |
| storage to flatten the pulse | **40.78 g ≈ 0.040 L** | integral of (inlet − mean) over a cycle, 5 s trace |

**The volumetric figure was wrong in kind and the fill times double.** The
UI's `volume_Ls` is a reporting construct computed from mass and densities;
the model acts on `outlet_vol_flow`, which is a different quantity and 1.82x
smaller. What fills the drum is D01H's actual discharge, 0.4766 mL/s:

| drum target | fill time | R side operating in a 10 h run |
|---|---|---|
| 0.5 L | 0.29 h (17 min) | 9.7 h |
| 1 L | 0.58 h (35 min) | 9.4 h |
| **5 L** | **2.91 h** | **7.1 h** |
| **10 L** | **5.83 h** | **4.2 h** |

That makes the fill cost materially worse than this plan first said: a 10 L
drum would spend more of a 10 h run filling than operating.

## Phases

### Phase 0 — decide the setpoint (no code) *(done, and corrected)*
"Whatever D01H's outlet was before nutsche addition", as the model means it:
**0.4766 mL/s**, not the 0.86486 mL/s this plan first gave. Take any
volumetric setpoint from `outlet_vol_flow`, never from the UI's `volume_Ls`.

### Phase 1 — the drum *(built; DOES NOT HOLD ITS LEVEL)*
`Flowsheet_nutsche_drum.py`. V01H builds, solves at 1669 states, and holds
its outlet exactly — but the level runs 5.0 L to 6.23 L in 900 s (+4.9 L/h).
Instrumented over 300 s: in 0.4766, out 0.8649, dV/dt **+1.3719 mL/s** where
the flows account for only **−0.3882**, leaving **+1.76 mL/s** of volume
source inside the vessel.

Leading hypothesis, NOT a conclusion: `_outlet_fields` says a population
crosses as a number **density per m3 of slurry**, and the drum is 5.2x
D01H's volume, so a density sized for 0.95 L applied to a 5 L vessel would
deposit several times the crystals actually sent. Magnitude is roughly
consistent (~0.25 mL/s of solids in, ~5x is ~1.3 against 1.76 observed) but
not exactly, so it is unproven. **If it holds, inserting any
differently-sized vessel into this flowsheet has the same trap.**
- [ ] Settle this before phase 2. Correcting the setpoint alone does not fix
      it: at 0.4766 mL/s the outlet roughly matches the inlet, so the source
      remains and the drum still fills.
- [ ] Check it directly by comparing the crystal mass leaving D01H against
      the crystal mass arriving in V01H over the same window. If they differ
      by the volume ratio, the hypothesis is confirmed.

### Phase 1 — the drum, ungated
`V01H`, a `MultiPhaseVessel` between D01H and CR02R, `controller=None`, outlet
set by `OperatingKey("vol_flow", connection=…, port='outlet')` held at the
Phase 0 value.
- Report `holdup_L` and its rate of change, as asked.
- **Risk: starting empty.** A vessel at zero volume is where the positivity
  limiter and the `CV_TOO_MUCH_WORK` cliff live, and that cliff is already
  known to sit near these units. Start from a small non-zero charge and say
  what it is.
- Check: level climbs at 3.1135 L/h with the outlet shut, then drifts at
  +0.038 L/h once open.

### Phase 2 — the gate
Open the outlet at `t_fill = V_target / 3.1135 L/h` (1.61 h for 5 L, 3.21 h
for 10 L).
- **It must be a time gate, not a level gate.** `xp.py` forbids branching on a
  computed value inside a trace (`branch on a computed value only when not
  is_traced(value)`), so "once 5 L is reached" cannot be read off the state
  directly. Either precompute `t_fill` from the known fill rate — which is
  exact here, because the inlet rate is known — or route it through the unit's
  `get_events` machinery. The precomputed time is far simpler and is what this
  plan assumes.
- Reuse the existing pattern: `xp.of_time(schedule.feed_opening, time)`, which
  `MergedCakeInlet` already uses for the R-side valve.

### Phase 3 — hold the downstream off
Gate to zero before `t_fill`: **CR02R, D01R, N01RA, N01RB, D03R** — D01H feeds
CR02R (`StreamLink("D01H", "CR02R")`), so "downstream" is the entire R side,
including where the final product comes from.
- **This saves no wall time.** Those states still integrate while idle; the
  solve costs the same. The gate changes the operating story, not the cost.
- **Risk:** vessels sitting at zero throughput for hours are a new regime for
  this flowsheet and are exactly the kind of thing that trips the stiffness
  cliff. Expect to need `max_num_steps` well above the CVODES default of 500.

### Phase 4 — reporting
- Add drum rows to `stream_table`, and the level trace.
- **The R-side rows must read "not operating" before `t_fill`, not zero.** A
  `cycle_mean` taken over a window straddling `t_fill` averages dead time with
  live operation and is meaningless. Every R-side average must be computed
  over `t > t_fill` only.
- Keep reporting the peak beside the mean, and state the grid: peaks measured
  on the 30 s `REPORT_STEP` understate the real peak by about 1.8x.

### Phase 5 — validate
- Mass closure with the drum in place.
- Compare the R-side product against the base over the post-`t_fill` window
  only, and say how long that window actually was.

## Two things to weigh before building

1. **The drum is 125x to 250x larger than pulse damping needs.** Flattening
   the discharge takes 0.040 L; 5 L buys nothing more in damping and costs
   1.61 h of fill, 10 L costs 3.21 h. If the inventory is wanted for its own
   sake — a real surge drum, a sampling point, decoupling the sides — that is
   a good reason and 5–10 L is right. If the only goal is a constant outlet to
   CR02R, **0.5 L does it in 10 minutes** and leaves 9.8 h of a 10 h run
   usable. Worth deciding which it is before the fill time is paid.

2. **D01H's outlet is 38.7 % solids.** A 5–10 L drum holding settling crystals
   is not a plain buffer: left quiescent it stratifies, and then the outlet
   composition is not the inlet composition and solids accumulate. The drum
   needs an agitation assumption stated explicitly — and settling in D01H is
   already an open item in `FLOWSHEET_VERSIONS.md`, so this compounds it rather
   than introducing it.
