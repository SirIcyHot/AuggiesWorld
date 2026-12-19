"""Product and wash specs shared by the carousel trains, the sizing
calculator and (for reference) the flowsheet's filter units.

One place for the numbers decided so far (2026-12-10). Each entry says how
firm it is:

- ``SUGGESTED_LOD``  a typical discharge LOD for a cake that goes on to a
  dryer or the next step. Advisory only: no unit is sized to it yet
  (``SIZE_TO_LOD = False``); reports compare against it.
- ``RESIDUAL_SPECIES`` / ``RESIDUAL_FRACTION``  minimise B left in the cake:
  B in the discharged cake at most 1e-3 of the B held in the saturated cake's
  mother liquor. H side: the H wash removes it. R side, where the wash is
  B itself: drying removes it.
- ``OTHER_IMPURITY_REMAINING``  the wash spec for the other mother-liquor
  impurities (R side A, G, H, I); not decided, kept at 0.01.
- ``MAX_CAKE_TEMP``  80 C product limit, to check (melting, form change,
  degradation). The drying gas is set to it, so the cake can approach but
  not pass it.
"""

SUGGESTED_LOD = 0.10            # kg/kg wet basis, advisory
SIZE_TO_LOD = False             # True: add stations until the LOD is met

RESIDUAL_SPECIES = "B"
RESIDUAL_FRACTION = 1e-3        # B left / B in the saturated cake's liquor

OTHER_IMPURITY_REMAINING = 0.01  # other mother-liquor impurities, not decided

MAX_CAKE_TEMP = 353.15          # K (80 C), to check
DRYING_GAS_TEMP = MAX_CAKE_TEMP  # K, gas at the product limit
