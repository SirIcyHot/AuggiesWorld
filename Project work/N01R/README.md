# N01R — phase 0 for the R side

A Nutsche filter pair in place of `F01R` + `W02R`, on the real D01R
outlet. Standalone: nothing in the flowsheet changes.

    python N01R.py              # with the drying step
    python N01R.py --no-dry     # without it

## The verdict: it works, and it disagrees with the flowsheet

Pair-equivalent rates, g/s:

| stream | dried | not dried | F01R + W02R today |
|---|---|---|---|
| cake solids | 0.35754 | 0.35739 | 0.3503 |
| cake liquid | 0.00000 | 0.02555 | 0.1501 |
| &nbsp;&nbsp;of which B | 0.00000 | 0.02554 | 0.1312 |
| &nbsp;&nbsp;of which H | 0.00000 | 0.00001 | 0.0154 |
| filtrate (Filtrate 2) | 7.82735 | 7.82735 | 7.7046 |
| wash filtrate | 0.50521 | 0.50663 | 0.5015 |
| **vapour** | **0.02697** | — | **no such stream** |
| cake LOD | 0.0000 | 0.0667 | 0.3000 |
| cake temperature | 353.15 K | 333.84 K | 333.15 K |
| solids lost | 0.00 % | 0.00 % | 1.00 % |

Mass closes to 5.9e-9 (dried) and 1.7e-14 (not), solids exactly. Steady
from the second cycle. 48 s to solve four cycles.

### The headline: `CAKE_MOISTURE = 0.30` is about 4.5x too wet

`F01R.CAKE_MOISTURE` is a specified 0.30. Cake physics on this feed says
**0.0667** without drying and **0.0000** with it. The H side is the
opposite: there `CAKE_MOISTURE = 0.15` and the Nutsche computes 0.1502,
so that assumption is vindicated almost exactly.

The reason is geometry. The R cake is 2.5 mm deep on a 0.22 m plate —
the chamber is sized by the 10.96 L of liquor it must hold per charge,
not by the cake — so deliquoring takes 3.5 s. The H cake is 50 mm on a
0.065 m plate and takes 15,900 s to reach its floor. A thin cake on a
big plate dewaters almost for free.

So this swap is not cosmetic: today 0.1501 g/s of liquid rides into D03R
with the cake, of which 0.1312 g/s is B. A Nutsche sends 6x less
undried, or essentially none dried.

### Two things the wiring has to answer

**A vapour stream.** Drying evaporates 0.027 g/s, almost all B. The
flowsheet has no vapour outlet at this position — `PLANT_OUT` lists
`Filtrate 1, W02H filtrate, Filtrate 2, W02R filtrate, D03R product` and
nothing else — so wiring a drying Nutsche adds a plant outlet, and the
mass balance will not close until it does.

**Cake temperature.** The dried cake leaves at 353.15 K, because the
drying gas is at `design_specs.DRYING_GAS_TEMP`, which *is*
`MAX_CAKE_TEMP` — the 80 C product limit, marked "to check (melting,
form change, degradation)". The cake reaches it exactly, with no margin,
and hands D03R an 80 C feed where it sees 60 C today. Running without
drying avoids both problems and still beats the current cake 6x.

### Solids

Fed 429.0520 g, discharged 429.0520 g — the cloth passes nothing, against
the 1 % `F01R.SOLIDS_LOSS` asserts. Same question as on the H side: the
1 % is specified, the 0 % is computed, and the swap moves the product
rate.

## Three species as one population

D, E and J travel as one mixed solid, because a `NutscheFilter` carries
exactly one solid phase — `len(solids) != 1` is rejected. Number flows
add cell by cell and the composition is each species' share of the
crystal mass, so every species' mass stays exact. This is what F01R and
the carousel already do.

## The feed is NOT W01R's

W01R's design feed predates commit 7cc2975 ("Stop J dissolving in the B
wash"): it carries J as 3.78e-09 kg/s of crystals and 2.77e-05 kg/s
dissolved. Today J is **3.21e-05 kg/s of solid** — 8500x more — because
D02R now takes D01R's `CRYSTAL_SPECIES`. The flows here are read from the
16 h run `20261229-194623`; only the size-distribution *shapes* come from
`W01R/design_feed_csd.json`, and **J's shape there was recorded when J was
effectively absent**, so it is the weakest number in this study. Worth
re-exporting the CSD from a current run before the wiring is trusted.

## Outlet wiring

| `Outlet[...]` | goes to | today's row |
|---|---|---|
| `cake` | D03R | `W02R cake` |
| `filtrate` | plant out | `Filtrate 2` — not recycled yet |
| `wash_filtrate` | plant out | `W02R filtrate` — the A+B recycle |
| `vapour` | plant out | **no row exists** |

## Settings

`CarouselSizing/carousel_sizing.py`'s R-train result: chamber 0.22 m,
alpha 1.55e7 m/kg, S_inf 0.157, p_th 2.79e4 Pa, R_m 1e10, and its duty
times (filter 29.2 s, wash 0.85 s, deliquor 3.5 s, dry 19.9 s), which the
schedule here beats comfortably. `CarouselFilter` is not imported.
