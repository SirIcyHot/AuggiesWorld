"""The two couplings the R-side Nutsche swap needs.

D01R carries a D, an E and a J; a Nutsche chamber carries exactly one
solid phase; D03R carries three again. So the cake is merged on the way
in and split on the way out, and the pair has to be each other's
inverse or crystal mass goes missing in the middle.

    D01R (3 solids) --merge--> N01R (1 mixed) --split--> D03R (3 solids)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
FLOWSHEET = ROOT / "Project work" / "Flowsheet"
if str(FLOWSHEET) not in sys.path:
    sys.path.insert(0, str(FLOWSHEET))


@pytest.fixture(scope="module")
def nutsche():
    pytest.importorskip("PharmaPy")
    from flowsheet_tiers import load
    return load("full", "Coupled", "Flowsheet_nutsche")


def test_the_split_keeps_the_cake_whole(nutsche):
    """Each species takes its share of the crystal VOLUME, and the three
    shares sum to one -- so the cake's volume is unchanged and species i
    carries exactly w_i of its mass. D03R.split_cake's own property."""
    factors = nutsche.r_split_factors(nutsche.BASE)
    assert set(factors) == {"D", "E", "J"}
    assert sum(factors.values()) == pytest.approx(1.0, abs=1e-9)
    assert all(value > 0.0 for value in factors.values())


def test_merge_and_split_are_inverses(nutsche):
    """A cake merged then split comes back as it went in.

    The merge divides each population by the mixed density; the split
    multiplies it back by w_i rho_mix / rho_i. Composed, a feed whose
    composition is R_CRYSTAL_SHARES is recovered exactly.
    """
    base = nutsche.BASE
    species = tuple(base.D03R.CRYSTAL_SPECIES)
    densities = base.F01R.solid_densities(base.DB_PATH, species)
    shares = nutsche.R_CRYSTAL_SHARES
    mixed = sum(shares[s] for s in species) / sum(
        shares[s] / densities[s] for s in species)

    # one population per species, in the shares the chamber is built for
    grid = np.asarray(base.R_CRYSTAL_SIZE_GRID, dtype=float)
    shape = np.exp(-((grid - 400.0) / 200.0) ** 2)
    before = {s: shape * shares[s] * mixed / densities[s] for s in species}

    merged = sum(before[s] * densities[s] / mixed for s in species)
    after = {s: merged * shares[s] * mixed / densities[s] for s in species}

    for name in species:
        assert after[name] == pytest.approx(before[name], rel=1e-12)


def test_the_merge_keeps_the_total_crystal_mass(nutsche):
    """rho_mix (n_mix @ vol) == sum_i rho_i (n_i @ vol), whatever the
    incoming composition -- that is what the merge is chosen to keep when
    a fixed chamber density cannot keep mass and volume both."""
    base = nutsche.BASE
    species = tuple(base.D03R.CRYSTAL_SPECIES)
    densities = base.F01R.solid_densities(base.DB_PATH, species)
    shares = nutsche.R_CRYSTAL_SHARES
    mixed = sum(shares[s] for s in species) / sum(
        shares[s] / densities[s] for s in species)

    grid = np.asarray(base.R_CRYSTAL_SIZE_GRID, dtype=float)
    volume = grid ** 3          # kv and dx are common factors; they cancel
    # deliberately NOT the design shares, to show it holds off-design too
    populations = {"D": np.ones_like(grid) * 3.0,
                   "E": np.ones_like(grid) * 1.0,
                   "J": np.ones_like(grid) * 0.5}

    merged = sum(populations[s] * densities[s] / mixed for s in species)
    assert float(mixed * (merged @ volume)) == pytest.approx(
        float(sum(densities[s] * (populations[s] @ volume) for s in species)),
        rel=1e-12)


def test_both_pairs_are_wired_and_d03r_keeps_its_three_solids(nutsche):
    """The structure itself: ten members, no wash vessels, and D03R still
    one phase per species so J can stay inert."""
    cv = nutsche.build_flowsheet(nutsche.BASE)
    assert set(nutsche.NUTSCHE_SIDES) == {"H", "R"}
    assert list(cv.members) == [
        "CR01H", "CR02H", "N01HA", "N01HB", "D01H", "CR02R", "D01R",
        "N01RA", "N01RB", "D03R"]
    assert "D02H" not in cv.members and "D02R" not in cv.members
    # one liquid + three solids: each species keeps its own CrystKinetics,
    # which is how GROWTH["J"] = 0 keeps J solid through the dissolver.
    assert len(cv.members["D03R"].Phases) == 4
    assert len(cv.members["N01RA"].Phases) == 2

    labels = {link.label for link in cv.links}
    for name in ("N01HA", "N01HB", "N01RA", "N01RB"):
        assert f"{name} cake" in labels or f"D01R->{name}" in labels
    # the two chambers of a pair feed one sink on different inlet indices
    into_d01h = sorted(l.inlet_index for l in cv.links if l.sink == "D01H")
    into_d03r = sorted(l.inlet_index for l in cv.links if l.sink == "D03R")
    assert len(set(into_d01h)) == len(into_d01h)
    assert len(set(into_d03r)) == len(into_d03r)


def test_the_r_feed_links_do_not_claim_more_than_d01r_has(nutsche):
    """switch_feed passes 1/N so _check_links passes; the real metering is
    the feed valve. The hand-wired R links must do the same."""
    cv = nutsche.build_flowsheet(nutsche.BASE)
    sent = sum(l.fraction for l in cv.links if l.source == "D01R")
    assert sent == pytest.approx(1.0)


def test_the_reporting_constants_no_longer_name_the_filters(nutsche):
    """The variant's own stream table, balances and plant rows must not
    mention a unit the swap removed -- D02H, D02R or any of the four
    ContinuousFilters. The base's names are kept wherever a stream
    survives, so the two tables can be read side by side."""
    rows = set(nutsche.PLANT_IN) | set(nutsche.PLANT_OUT)
    for ins, outs in nutsche.UNIT_BALANCES.values():
        rows.update(ins)
        rows.update(outs)
    gone = ("D02H", "D02R", "F01H", "F02H", "F01R", "F02R", "W02H", "W02R")
    for row in rows:
        assert not any(name in row for name in gone), row
    # every member that is not a chamber still gets a balance
    assert set(nutsche.UNIT_BALANCES) == {
        "CR01H", "CR02H", "N01H", "D01H", "CR02R", "D01R", "N01R", "D03R"}


def test_every_balance_row_is_a_plant_row_or_a_unit_outlet(nutsche):
    """A balance can only be checked if each row it names is produced
    somewhere: a fresh feed, or the outlet of some unit."""
    produced = set(nutsche.PLANT_IN)
    for ins, outs in nutsche.UNIT_BALANCES.values():
        produced.update(outs)
    for unit, (ins, _) in nutsche.UNIT_BALANCES.items():
        for row in ins:
            assert row in produced, f"{unit} is fed by {row}, which nothing makes"


def test_the_report_step_resolves_a_cycle(nutsche):
    """120 s puts five points in a 600 s cycle and the discharge spike is
    60-90 s wide, so it is either hit or missed. 30 s gives twenty."""
    assert nutsche.REPORT_STEP == 30.0
    points_per_cycle = nutsche.CYCLE_TIME / nutsche.REPORT_STEP
    assert points_per_cycle >= 20
    # ui.runner._default_points reads this off the module
    assert nutsche.REPORT_POINTS == int(
        round(nutsche.RUNTIME / nutsche.REPORT_STEP)) + 1


def test_the_pulse_is_reported_beside_the_mean(nutsche):
    """A cycle mean is what compares with the base, but on its own it
    hides the pulse, so pulse_stats keeps the peak alongside."""
    assert callable(nutsche.pulse_stats)
    doc = nutsche.pulse_stats.__doc__
    # the measurement that says a bigger charge is NOT the fix, so it
    # cannot be quietly lost: 1.85 % volume against 185 % flow, and 165 %
    # still at ten times the charge.
    for fact in ("1.85", "185", "165", "surge"):
        assert fact in doc, fact
    assert "size for" in doc or "design for" in doc
