"""Tests for D01R, the antisolvent crystallizer for D and E.

Each fixture solves D01R once on its design feed.

Units: mass flow [kg/s], concentration [mol/L], time [s].
"""

import warnings

from PharmaPy import xp as np  # JAX sandbox: numpy outside a trace
import pytest

import D01R


def solve(antisolvent_flow=D01R.ANTISOLVENT_FLOW,
          rate_constants=D01R.RATE_CONSTANTS):
    originals = D01R.ANTISOLVENT_FLOW, D01R.RATE_CONSTANTS
    D01R.ANTISOLVENT_FLOW = antisolvent_flow
    D01R.RATE_CONSTANTS = rate_constants
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            feed, tank = D01R.run_unit()
            return (feed, tank, D01R.history(tank),
                    D01R.final_balance(tank))
    finally:
        D01R.ANTISOLVENT_FLOW, D01R.RATE_CONSTANTS = originals


@pytest.fixture(scope="module")
def default_run():
    return solve()


@pytest.fixture(scope="module")
def no_antisolvent_run():
    return solve(antisolvent_flow=1.0e-9)


@pytest.fixture(scope="module")
def no_reaction_run():
    """k = 0: G + B --> 2 H switched off."""
    return solve(rate_constants=np.zeros_like(D01R.RATE_CONSTANTS))


def test_residence_time_is_charge_over_feed(default_run):
    feed, _, profiles, _ = default_run
    flow = (sum(float(np.sum(s.mass_flow)) for s in feed.Streams)
            + D01R.ANTISOLVENT_FLOW)

    assert D01R.residence_time(feed) == pytest.approx(D01R.INITIAL_MASS / flow)
    assert profiles.time[-1] == pytest.approx(
        D01R.NUM_RESIDENCE_TIMES * D01R.residence_time(feed), rel=1e-6)


def test_tank_starts_as_pure_solvent_without_crystals(default_run):
    _, tank, profiles, _ = default_run
    mass_j = np.asarray(tank.result.mass_j_liquid0)[0]

    assert mass_j.sum() == pytest.approx(D01R.INITIAL_MASS)
    for species in D01R.CRYSTAL_SPECIES:
        assert profiles.crystal_mass[species][0] == pytest.approx(0.0,
                                                                  abs=1e-12)


def test_reaches_steady_state(default_run):
    *_, balance = default_run
    assert D01R.steady_state_gap(balance) < D01R.STEADY_STATE_TOL


def test_steady_mass_balance(default_run):
    *_, balance = default_run
    *_, (_, r02r, h, reacted, _, out, _) = D01R.balance_rows(balance)

    # The reaction conserves mass to the database molar masses: G + B =
    # 120.105 g/mol against 2 H = 120.104, so ~1e-5 of the G reacted.
    g = D01R.species_names().index("G")
    assert reacted == pytest.approx(0.0, abs=2e-5 * abs(balance.reacted[g]))

    assert out == pytest.approx(r02r + h, rel=1e-3)


def test_d_e_crystallize_mostly(default_run):
    """With 0.02 kg/s of B, over 97 % by mass of each species fed (dissolved
    and as crystals) leaves as crystals, and over 97 % of what the tank holds
    is crystals. The liquid leaving stays saturated, so short of 100 %, up
    to PharmaPy's dilution term on the crystal inlet, which can add ~0.1 %
    to the crystals of a species that crystallizes almost completely (E
    read 100.06 % in a 28 h tank). D and E reach ~99.9 % held; J is the most
    soluble of the three (S0 0.0886 against 0.0284 and 0.01505 mol/L), so it
    settles near 97.9 % held and 98.1 % of the mass fed."""
    *_, profiles, balance = default_run

    for species in D01R.CRYSTAL_SPECIES:
        fraction = D01R.fraction_out_as_crystals(balance, species)
        assert 0.97 < fraction < 1.002, species
        held = profiles.fraction_crystallized[species][-1]
        assert 0.97 < held < 1.0, species


def test_crystals_stay_on_the_size_grid(default_run):
    """Under 0.1 % of each species' crystal mass sits in the top tenth of
    the grid, so next to nothing grows past its end."""
    _, tank, *_ = default_run
    grid = np.asarray(D01R.CRYSTAL_SIZE_GRID)
    top = grid > grid[0] + 0.9 * (grid[-1] - grid[0])

    for k, species in enumerate(D01R.CRYSTAL_SPECIES):
        distrib = np.asarray(getattr(tank.result, f"distrib_solid{k}"))[-1]
        mass = distrib * D01R.crystal_weight(tank, k)
        assert mass[top].sum() < 1e-3 * mass.sum(), species


def test_only_d_e_j_change_phase(default_run):
    """Only D, E and J have a solid phase, and B drops the solubility of all
    three, so each goes liquid -> solid on balance."""
    *_, balance = default_run
    names = D01R.species_names()

    for j, name in enumerate(names):
        if name not in D01R.SOLID_SPECIES:
            assert balance.to_solid[j] == pytest.approx(0.0, abs=1e-12), name

    for species in D01R.CRYSTAL_SPECIES:
        j = names.index(species)
        assert balance.to_solid[j] > 0, species
        assert balance.crystal[species]["growth"] > 0, species


def test_crystals_gain_what_the_liquid_loses(default_run):
    *_, balance = default_run
    names = D01R.species_names()

    for species, terms in balance.crystal.items():
        lost = balance.to_solid[names.index(species)]
        assert terms["growth"] == pytest.approx(lost, rel=0.01), species


def feed_conc(feed, species):
    """Feed liquid concentration of ``species`` [mol/L]."""
    names = list(D01R.species_names())
    conc = np.asarray(feed.Streams[0].mole_conc, dtype=float).ravel()
    return conc[names.index(species)]


def test_without_antisolvent_only_supersaturated_species_crystallize(
        no_antisolvent_run, default_run):
    """Without B the solubility stays near S0. A species whose feed liquid
    is below S0 stays undersaturated, so its crystals (fed, or made against
    the B-rich charge at start-up) dissolve on net; one fed above S0
    crystallizes down to S0 on its own. Either way less of it leaves as
    crystals (by mass) than with B. The fed crystals dissolve at a finite
    rate, so the fraction leaving as crystals stays above zero even when the
    species is undersaturated; the test does not ask for zero."""
    feed, _, profiles, without_b = no_antisolvent_run
    *_, with_b = default_run

    for species in D01R.CRYSTAL_SPECIES:
        conc = profiles.conc[species][-1]
        solubility = profiles.solubility[species][-1]
        if feed_conc(feed, species) < D01R.SOLUBILITY_S0[species]:
            assert conc < solubility, species
            assert without_b.crystal[species]["growth"] < 0, species
        else:
            assert conc == pytest.approx(solubility, rel=0.02), species
        assert (D01R.fraction_out_as_crystals(without_b, species)
                < D01R.fraction_out_as_crystals(with_b, species)), species


def test_g_conversion_matches_an_msmpr(default_run):
    """G + B --> 2 H converts most of the G fed (~77 % at 34 min), and as an
    ideal MSMPR does: X = k' tau / (1 + k' tau), with k' = k(T) [B] at the
    tank's final temperature and [B]."""
    feed, tank, profiles, balance = default_run
    conversion = D01R.reaction_summary(tank, balance).conversion
    assert 0.6 < conversion < 0.9

    names = D01R.species_names()
    conc_b = np.asarray(tank.result.mole_conc_liquid0)[-1][names.index("B")]
    temp = D01R.reaction_summary(tank, balance).temp_end
    k = D01R.RATE_CONSTANTS[0] * np.exp(
        -D01R.ACTIVATION_ENERGIES[0] / 8.314
        * (1 / temp - 1 / D01R.KINETICS_TEMP_REF))
    # Liquid residence time: tank liquid volume / outlet volume flow.
    tau = (float(np.ravel(tank.result.vessel_vol)[-1])
           / float(np.ravel(tank.result.outlet_vol_flow)[-1]))
    kt = k * conc_b * tau
    assert conversion == pytest.approx(kt / (1 + kt), rel=0.03)


def test_reaction_makes_two_h_per_g(default_run):
    """Per mole of G used, one mole of B is used and two of H are made."""
    _, tank, _, balance = default_run
    names = D01R.species_names()
    mw = tank.Phases.Liquids[0].mw
    moles = {s: balance.reacted[names.index(s)] / mw[names.index(s)]
             for s in "GBH"}
    assert moles["G"] < 0
    assert moles["B"] == pytest.approx(moles["G"], rel=1e-6)
    assert moles["H"] == pytest.approx(-2 * moles["G"], rel=1e-6)
    for j, name in enumerate(names):
        if name not in "GBH":
            assert balance.reacted[j] == pytest.approx(0.0, abs=1e-15), name


def test_exotherm_is_mild(default_run):
    """The heat released is the moles of G reacted x 60 kJ/mol, and the
    jacket keeps the tank within 8 K of its 20 C coolant (it also cools
    the 60 C feed)."""
    _, tank, _, balance = default_run
    rxn = D01R.reaction_summary(tank, balance)
    names = D01R.species_names()
    g = names.index("G")
    used = -balance.reacted[g] / (tank.Phases.Liquids[0].mw[g] / 1e3)
    assert rxn.heat_released == pytest.approx(used * 6.0e4, rel=1e-9)
    assert rxn.heat_released > 1e3  # W
    assert D01R.COOLANT_TEMPERATURE < rxn.temp_end
    assert rxn.temp_max < D01R.COOLANT_TEMPERATURE + 8.0  # ~5.8 K at 80 kg
    assert rxn.jacket_duty > 0


def test_without_reaction_nothing_reacts_and_it_runs_cooler(
        no_reaction_run, default_run):
    _, tank0, _, balance0 = no_reaction_run
    _, tank, _, balance = default_run
    assert np.abs(balance0.reacted).max() < 1e-9  # round-off, kg/s
    assert D01R.reaction_summary(tank0, balance0).conversion == \
        pytest.approx(0.0, abs=1e-9)
    assert (D01R.reaction_summary(tank0, balance0).temp_end
            < D01R.reaction_summary(tank, balance).temp_end)


def test_figures_are_written(default_run, tmp_path):
    import matplotlib
    matplotlib.use("Agg")

    feed, tank, _, balance = default_run
    D01R.save_figures(feed, tank, out_dir=tmp_path, balance=balance)

    for name in ("D01R_profiles", "D01R_csd", "D01R_settings",
                 "D01R_mass_balance"):
        assert (tmp_path / f"{name}.png").stat().st_size > 0
