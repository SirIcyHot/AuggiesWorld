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
| base `D01H out`, volumetric | **0.86486 mL/s = 3.1135 L/h** | same |
| nutsche D01H true throughput | **0.9309 g/s** | conservation; holdup constant 10 h to 16 h |
| storage to flatten the pulse | **40.78 g ≈ 0.040 L** | integral of (inlet − mean) over a cycle, 5 s trace |

Fill time at 3.1135 L/h, which is what gates the whole run:

| drum target | fill time | R side operating in a 10 h run |
|---|---|---|
| 0.5 L | 0.16 h (10 min) | 9.8 h |
| 1 L | 0.32 h (19 min) | 9.7 h |
| **5 L** | **1.61 h** | **8.4 h** |
| **10 L** | **3.21 h** | **6.8 h** |

## Phases

### Phase 0 — decide the setpoint (no code)
The outlet is to be "whatever D01H's outlet was before nutsche addition":
**0.86486 mL/s**. Note this is 1.2 % *below* the nutsche's own throughput
(0.9196 against 0.9309 g/s), so the drum level does not sit still — it ramps
at about **+0.038 L/h**, roughly **0.6 L over a 16 h run**. That is within a
5–10 L drum but it must be reported, not mistaken for a leak. If a flat level
matters more than comparability with the base, set 0.87550 mL/s (the nutsche's
own rate) instead; the two objectives are different and only one can be had.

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
