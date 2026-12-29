# N01H — phase 0 of the Nutsche wiring

A Nutsche filter pair in place of `F01H` + `W02H`, on the real CR02H
outlet. Standalone: nothing in the flowsheet changes.

    python N01H.py            # four cycles, then the comparison

## The verdict: a pair works, at the carousel's chamber size

| stream | nutsche pair | F01H + W02H today | diff |
|---|---|---|---|
| cake solids | 0.3645 g/s | 0.3567 g/s | +2.2 % |
| cake liquid | 0.0644 g/s | 0.0629 g/s | +2.3 % |
| &nbsp;&nbsp;of which B | 0.0039 g/s | 0.0060 g/s | **−35.8 %** |
| &nbsp;&nbsp;of which H | 0.0598 g/s | 0.0560 g/s | +6.9 % |
| filtrate → CR01H | 0.8864 g/s | 0.9304 g/s | −4.7 % |
| wash filtrate | 0.5427 g/s | 0.5011 g/s | +8.3 % |
| cake LOD | 0.1502 | 0.1499 | +0.2 % |
| solids lost | 0.00 % | 1.00 % | — |

Mass closes to 8.5e-14 (liquid) and 5.1e-16 (solids), and the cycle is
steady from the second one: 109.2879, 109.2892, 109.2897 g of solids.

**The cake LOD lands on today's number almost exactly** — 0.1502 against
0.1499 — which is not luck. `carousel_sizing.py` reports that filtration
takes 18.4 s and the wash 27 s on this feed, while deliquoring to the LOD
floor would take 15,900 s. The duty is not asking for a dry cake, so one
deliquoring step of a couple of hundred seconds is what sets the
moisture, and that is what a ContinuousFilter at 15 % was standing in for.

**Why a pair is enough.** Only deliquoring is slow, and the fixed duties
(filter 18.4 s, wash 27 s, discharge 30 s) do not grow with the charge:
the chamber area is set by cake height, so the cake loading stays at
32.6 kg/m² whatever the fill time. So two chambers on a 600 s cycle, each
filling while the other works, leave 200 s for the deliquor — enough.

**The two differences are one difference.** A Nutsche displacement-washes
the cake where it lies; the flowsheet reslurries it in D02H. Displacement
is the better wash, so more mother liquor leaves in the wash filtrate
(+8.3 %) and less stays in the cake (B down 35.8 %). The filtrate falls
4.7 % to match. Totals close: in 1.4932 g/s, out 1.4935 g/s.

**Solids.** The cloth passes nothing in this model, so the pair loses
0.00 % against the 1.00 % `F01H.SOLIDS_LOSS` asserts. That 1 % is a
specified parameter, not a computed one — worth settling which is meant
before the swap changes the product rate.

## Outlet wiring

Three outlets, and they must not be pooled:

| `Outlet[...]` | goes to | today's row |
|---|---|---|
| `cake` | D01H | `W02H cake` |
| `filtrate` | plant out | `Filtrate 1` — recycled whole to CR01H |
| `wash_filtrate` | plant out | `W02H filtrate` — the H+rest recycle |

Pooling the filtrates would send H back to CR01H. `separate_wash_filtrate=True`
is what keeps them apart.

## Where the settings come from

`CarouselSizing/carousel_sizing.py`'s H-train result — chamber 0.0653 m,
alpha 6.58e5 m/kg, S_inf 0.156, p_th 2.46e4 Pa, R_m 1e10. That is cake
filtration algebra on this same feed; a carousel station and a Nutsche
step are the same operation, so it carries over unchanged. `CarouselFilter`
itself is not imported here.

Feed flows re-checked against the 16 h CasADi run of 2026-12-29
(0.9941 g/s liquid, 0.3643 g/s crystals): the H side has not drifted from
the 2026-12-09 base run the design feed was taken from.

## Not done

- **N01R.** The R side is a different shape. `carousel_sizing.py W01R`
  gives a 0.216 m chamber set by *liquid volume*, not cake height: 10.96 L
  of slurry per 300 s charge for a 2.51 mm cake (119 m³ slurry per m³
  cake), and it wants a drying step to clear the H wash solvent. Duties
  are all fast (filter 29.2 s, wash 0.85 s, deliquor 3.5 s, dry 19.9 s),
  so a pair should work there too, but the vessel is large for 0.1 kg of
  crystals and it has not been simulated.
- The flowsheet itself. `full/Coupled/Flowsheet_cfilter.py` and
  `Flowsheet_recycle_cfilter.py` are frozen copies of the ContinuousFilter
  version, taken at 33536ea, to check the new wiring against.
