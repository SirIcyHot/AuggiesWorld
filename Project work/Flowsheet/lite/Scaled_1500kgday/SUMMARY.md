# Lite recycle flowsheet scaled to 1500 kg/day of D + E (2026-12-12)

Temporary study. `scaled_recycle.py` runs `lite/Coupled/Flowsheet_recycle.py`
(CVode, 16 h, Filtrate 1 and wash recycles on) with every size-dependent
setting multiplied by k: feed and makeup flows, wash flows, charges and coolant
flows (list in the script docstring and each `results_*/run_meta.json`). No
other file was changed. `compare.py <tag>` writes the boundary tables.

| run | k | diameters | D+E out of D03R [kg/day] |
|---|---|---|---|
| `results_base` | 1 | as built | 26.681 |
| `results_linear` | 56.2196 | unchanged (jacket area grows with V) | 1500.00 |
| `results_geometric` | 56.2196 | x k^(1/3) (same shape) | 1509.91 (first pass) |
| `results_geometric_final` | 55.8506 | x k^(1/3) | 1500.01 |
| **`results_cooled`** (recommended) | 56.2196 | x k^(1/3), coolant inlet T lowered | 1500.01 |

All runs settled (largest change over the last 10 % of the run: 0.49 %, D01H).
Plant mass closure -0.14 % (base and linear) and -0.23 % (geometric). Most of
it is CR02R's own gap (-0.31 % at k = 1, -0.53 % geometric).

## Recommended case: same shape, coolant adjusted (`results_cooled`)

Vessels scaled to the same shape (geometric), coolant flows x k, and each jacketed
vessel's coolant inlet temperature lowered so the vessel holds its base
temperature (`scaled_recycle.py --coolant UNIT=K`). The first guess was the
base vessel-to-coolant gap times 3.82 (the loss in area per volume). It
landed within 0.03 K, and one correction step brought every vessel to within
0.005 K:

| vessel | base coolant in [K] | scaled coolant in [K] | vessel T [K] (base = scaled) | scaled coolant flow [kg/s] |
|---|---|---|---|---|
| CR01H | 283.15 | 284.48 (jacket heats) | 282.68 | 5.62 |
| CR02H | 278.15 | 273.41 (0.26 C: needs brine/glycol) | 279.83 | 5.62 |
| CR02R | 333.15 | 326.70 | 335.43 | 5.62 |
| D01R | 333.15 | 331.14 | 333.86 | 28.1 |

Result: every plant input and output, per stream and compound, is the
base x 56.22 to within 0.06 % (largest: J in the D03R product). D+E is
1500.01 kg/day, with the same 47/53 D/E split as the base. Settled the same
as the base (largest 0.49 %, D01H); plant closure -0.14 %, as in the base.
So **the linear table below is the realistic answer, provided the plant
gets this much cooling**: the vessel sizes are the geometric ones.
Per stream: `boundary_cooled.csv`.

## Plant boundary, kg/h at steady state (all streams summed per compound)

| side | compound | base (k = 1) | linear, k = 56.22 | geometric, k = 55.85 | geometric vs base x 55.85 |
|---|---|---|---|---|---|
| in | A | 3.122 | 175.51 | 174.36 | 0.00 % |
| in | B | 14.025 | 788.51 | 783.40 | +0.01 % |
| in | C | 0.700 | 39.34 | 39.08 | 0.00 % |
| in | G | 5.477 | 307.92 | 305.90 | 0.00 % |
| in | H | 5.608 | 315.27 | 313.20 | 0.00 % |
| in | I | 0.903 | 50.79 | 50.46 | 0.00 % |
| in | L | 5.501 | 309.25 | 307.22 | 0.00 % |
| out | A | 2.179 | 122.51 | 121.71 | 0.00 % |
| out | B | 13.275 | 746.30 | 741.28 | -0.02 % |
| out | C | 1.8e-5 | 0.0010 | 0.0010 | -0.1 % |
| out | D | 0.534 | 30.01 | 42.06 | +41.0 % |
| out | E | 0.606 | 34.09 | 22.05 | -34.9 % |
| out | F | 0.0035 | 0.196 | 0.195 | +0.3 % |
| out | G | 0.205 | 11.53 | 10.37 | -9.5 % |
| out | H | 12.461 | 700.55 | 702.02 | +0.9 % |
| out | I | 0.505 | 28.40 | 28.21 | 0.00 % |
| out | J | 0.116 | 6.50 | 3.12 | -51.7 % |
| out | L | 5.501 | 309.26 | 307.22 | 0.00 % |

Per stream: `boundary_linear.csv`, `boundary_geometric_final.csv`.

## Vessel sizes (`vessels.py`, `vessel_sizes.csv`)

Volume: the steady-state holdup (liquid + crystals). PharmaPy uses the
diameter only for the jacket area, 4 V / D. Height: the height a cylinder of
that volume and diameter would have, 4 V / (pi D^2). The dissolvers (D02H,
D01H, D02R, D03R) are isothermal with no jacket, so their diameter changes no
result. "Geometric" keeps each vessel's height/diameter ratio: both grow by
k^(1/3) = 3.82x. It does not keep the height. "Linear" keeps the diameter, so
the height grows by k. That gives an unbuildable plant (CR02R 79 m tall) and
is only a check on the scaling.

Cooled run (k = 56.22, same shape): CR01H/CR02H 56.3 L, 0.766 x 0.122 m;
D02H/D01H 53.6 L, 0.383 x 0.465 m; CR02R 818.8 L, 0.441 x 5.36 m; D01R
861.6 L, 0.441 x 5.64 m; D02R 56.4 L, 0.383 x 0.489 m; D03R 302.6 L,
0.331 x 3.52 m.

| vessel | base V [L] | base D x H [m] | linear V [L] | linear D x H [m] | geometric V [L] | geometric D x H [m] | jacket area/V [1/m] base -> geometric |
|---|---|---|---|---|---|---|---|
| CR01H | 1.00 | 0.200 x 0.032 | 56.3 | 0.200 x 1.79 | 55.9 | 0.764 x 0.122 | 20.0 -> 5.2 |
| CR02H | 1.00 | 0.200 x 0.032 | 56.2 | 0.200 x 1.79 | 55.9 | 0.764 x 0.122 | 20.0 -> 5.2 |
| D02H | 0.95 | 0.100 x 0.121 | 53.6 | 0.100 x 6.82 | 53.2 | 0.382 x 0.464 | no jacket |
| D01H | 0.95 | 0.100 x 0.121 | 53.6 | 0.100 x 6.82 | 53.2 | 0.382 x 0.464 | no jacket |
| CR02R | 14.56 | 0.115 x 1.40 | 818.8 | 0.115 x 78.6 | 813.5 | 0.440 x 5.34 | 34.7 -> 9.1 |
| D01R | 15.33 | 0.115 x 1.47 | 861.6 | 0.115 x 82.7 | 856.0 | 0.440 x 5.62 | 34.7 -> 9.1 |
| D02R | 1.00 | 0.100 x 0.128 | 56.4 | 0.100 x 7.18 | 56.0 | 0.382 x 0.488 | no jacket |
| D03R | 5.38 | 0.086 x 0.918 | 302.6 | 0.086 x 51.6 | 300.6 | 0.330 x 3.51 | no jacket |

The base shapes are themselves unusual: CR01H/CR02H are wide and flat
(H/D 0.16) and CR02R/D01R tall and thin (H/D 12). The geometric scale-up
keeps those ratios. Jacket temperatures: CR02R 335.4 -> 341.1 K, D01R
333.9 -> 335.9 K, CR01H 282.7 -> 283.2 K, CR02H 279.8 -> 281.6 K.

## Findings

- **Linear (diameters unchanged): an exact ratio.** Every stream and
  compound is the base value x 56.22 to 0.00 %. This confirms that every
  size-dependent setting was scaled.
- **Geometric (same shape): inputs are the same ratio, outputs are not.**
  Jacket area per volume (4/D) falls by k^(1/3) = 3.8x. CR02R runs at
  341.1 K instead of 335.4 K, and D01R at 335.9 K instead of 333.9 K. At the
  hotter CR02R:
  - more G reacts (G out -9.5 %, H out +0.9 %)
  - E and J stay dissolved, so the CR02R solid is D only
  - the D/E split in the product moves from 47/53 to 66/34. D+E is held at
    1500 kg/day.
  - J out halves.

  Feeds need k = 55.85 rather than 56.22 (0.66 % less) because more of the G
  reaches product.
- **Same shape with the coolant adjusted (`results_cooled`): the base
  ratio again.** Lowering the coolant inlet temperatures (CR02R by 6.5 K,
  D01R by 2.0 K, CR02H by 4.7 K, CR01H raised by 1.3 K) holds every vessel
  at its base temperature. The plant boundary is then base x 56.22 to
  0.06 %. Coils or extra jacket area would do the same job.
- The coolant flows are the base ones x k. D01R's 28 kg/s comes from its
  base 0.5 kg/s (already large for 15 L). It was not re-optimized.

## 1500 kg/day of D alone, CR02R at 80 C (`results_cr02r80`, 2026-12-14)

Same-shape vessels and coolant flows x k, as in `results_cooled`. The coolant
inlet temperatures are set so CR02R sits at 353.15 K and CR01H, CR02H and D01R
stay at their base temperatures. k was set for 1500 kg/day of D (liquid +
solid) out of D03R. It took four runs (k 56.22 -> 65.22 -> 63.27 -> 63.289).

| vessel | coolant in [K] | vessel T [K] (target) | coolant flow [kg/s] | V [L] | D x H [m] |
|---|---|---|---|---|---|
| CR01H | 284.55 | 282.67 (282.68) | 6.33 | 63.3 | 0.797 x 0.127 |
| CR02H | 273.15 (0.0 C) | 279.82 (279.83) | 6.33 | 63.3 | 0.797 x 0.127 |
| CR02R | 346.42 | 353.14 (353.15) | 6.33 | 921.9 | 0.459 x 5.57 |
| D01R | 328.81 | 333.84 (333.86) | 31.6 | 970.0 | 0.459 x 5.86 |
| D02H / D01H | no jacket | 281.12 | - | 60.3 | 0.399 x 0.484 |
| D02R | no jacket | 333.15 | - | 63.5 | 0.399 x 0.509 |
| D03R | no jacket | 333.15 | - | 340.7 | 0.344 x 3.66 |

D out of D03R: 1500.02 kg/day (62.50 kg/h); E 165.9 kg/day. Settled as
before (largest 0.49 %, D01H). CR02R's closure gap grows to -0.81 % (-0.31 %
at 335 K): at 80 C the model makes 8.1 kg/h with no source (plant gap
-0.36 %).

Plant boundary, kg/h (simulated vs base x 63.289, `boundary_cr02r80.csv`):

| side | compound | base x 63.289 | simulated | diff |
|---|---|---|---|---|
| in | A | 197.58 | 197.58 | 0.0 % |
| in | B | 887.66 | 887.58 | 0.0 % |
| in | C | 44.29 | 44.29 | 0.0 % |
| in | G | 346.64 | 346.64 | 0.0 % |
| in | H | 354.91 | 354.91 | 0.0 % |
| in | I | 57.18 | 57.18 | 0.0 % |
| in | L | 348.14 | 348.14 | 0.0 % |
| out | A | 137.92 | 137.92 | 0.0 % |
| out | B | 840.15 | 840.09 | 0.0 % |
| out | C | 0.0011 | 0.0011 | 0.0 % |
| out | D | 33.79 | 64.06 | +89.6 % |
| out | E | 38.37 | 7.13 | -81.4 % |
| out | F | 0.221 | 0.222 | +0.8 % |
| out | G | 12.98 | 13.09 | +0.8 % |
| out | H | 788.64 | 801.18 | +1.6 % |
| out | I | 31.97 | 31.97 | 0.0 % |
| out | J | 7.32 | 0.55 | -92.5 % |
| out | L | 348.14 | 348.14 | 0.0 % |

Of the 64.06 kg/h of D leaving, 62.50 is in the D03R product and 0.92 in
Filtrate 2.

### 80 C against the cooled run (CR02R 335.4 K), per unit k

Every input is the same per unit k in both runs, so the two can be compared
directly (kg/h divided by k).

- **CR02R converts exactly as much in both runs.** F is the limiting
  reactant: 1.2384 kg/h per k enters and 0.0035 leaves in both. A, G and I
  leave CR02R unchanged to 4 digits (G 4.9691). The moles reacted are
  identical (4.977e-3 kmol/h per k). Only the split between the three
  reactions moves. Relative to 335.4 K, at 353.1 K the rate constants change
  x3.84 (D, Ea +74.9 kJ/mol), x0.38 (E, -54.3) and x0.15 (J, -104.5). The
  share of moles to D goes from 48 % to 92 %.
- **H out +1.6 %.** The reactions as built make D + 5 H, E + 3 H and J + 5 H
  (whole numbers of H chosen to close the mass, R02R.py). Moving moles from
  E to D makes 2 more H per mole: CR02R's H out rises 6.856 -> 7.057 per k.
  D01R's own G + B -> 2 H makes slightly less (next point). Net +0.198 per k.
- **G out +0.8 %: from D01R, not CR02R.** CR02R's G out is identical. D01R
  converts G slightly less (G out 0.2051 -> 0.2068 per k). The extra H (and
  D solid) from CR02R raise D01R's volume flow by 0.4 % per k. That shortens
  its residence time and dilutes G and B by 0.4 % each (rate ~ [G][B]), so
  about 0.8 % less G reacts. D01R is at the same temperature (333.84 vs
  333.86 K). In the uncooled geometric run, G out was -9.5 % because D01R
  ran 2 K hotter, not because of CR02R.
- **CR02R closure gap -0.31 % -> -0.81 %.** It comes from that whole-number
  H: per mole the D reaction creates +29.1 g, E -16.9 g, J +27.0 g. Moles
  times these give 0.77 g/s (cooled) and 2.24 g/s (80 C), equal to the
  printed gaps. It is the stoichiometry, not the solver.
- **D+E+J out -10 % by mass, same moles.** D (222 g/mol) is lighter than E
  (296), so the same moles weigh less: 1.256 -> 1.134 kg/h per k.
- **D03R product carries 1.3 % less A, B, H and I per k.** There is less
  cake solid by mass (1.126 -> 1.111 kg/h per k, lighter D), and the cake
  holds liquid per kg of solid, so less mother liquor reaches D03R.
- **Solids.** At 80 C only D crystallizes in CR02R (0.269 kg/h per k, was
  D 0.096, E 0.121, J 0.023); E and J stay dissolved. J nearly vanishes
  (0.116 -> 0.009 per k). D lost to Filtrate 2 and the W02R filtrate stays
  about 2.4 % of the D made, as before.
- **Feed for the same D.** The cooled run makes 0.520 kg/h of D in the
  product per k, so 1500 kg/day of D at ~62 C would need k = 120. At 80 C
  it needs k = 63.3, 47 % less feed for the same D.
- **Coolant.** CR02R releases the same reaction heat per k (same moles, same
  -622 kJ/mol). Yet its vessel-to-coolant gap is smaller (6.7 K vs 8.7 K),
  because more of that heat goes into warming the cold feeds (makeup 303 K,
  D01H out 281 K) to 353 K. D01R's coolant is 2.3 K colder (328.81 vs
  331.14 K): CR02R's outflow now arrives 20 K hotter. CR01H/CR02H's coolants
  shift only because k is larger (area per volume falls as k^(1/3)).
- Caveat: CR02R's solubilities were invented around 333 K and two of its
  three reactions have negative activation energies. 353 K is an
  extrapolation, not a validated point.
