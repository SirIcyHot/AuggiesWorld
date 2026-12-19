"""Reactive continuous crystallizer on PharmaPy's refactored vessel API.

The unit::

    FEED_A --+
             +--> CR01
    FEED_C --+

``CR01`` is a ``PharmaPy.Reactive_Crystallizers.ContinuousReactiveCrystallizer``
(pharmapy-org >= 0.3.3): a liquid reaction set through its ``RxnKinetics``
and an F-only 1D-FVM solid population balance through ``CrystKinetics``.
Feed compositions are supplied by compound name; the database controls the
order PharmaPy uses internally.

Everything is specified and reported on a mass basis: feeds as mass flows
[kg/s] with solute mass fractions, the initial charge as a mass [kg] with
solute mass fractions, and compositions plotted as mass fractions. The
solvent makes up whatever mass fraction the solutes leave. The kinetics are
the exception: PharmaPy evaluates the rate law on molar concentrations, so
rate constants stay in L/mol/s.

The crystallizer is jacketed rather than isothermal. The liquid reaction is
``2 A + C -> F + B`` (R01H's ``2 A + C -> F`` with the B that closes its mass
balance; ``PRODUCE_B`` / ``set_produce_b`` turn that off) and the custom rate
law is ``k_rate * exp(-[A]) * [C]``. F crystallizes with a temperature- and
A-dependent solubility correlation.

Run it with::

    python CR01H.py                # solve, save figures, show them
    python CR01H.py --no-show      # solve and save figures only

Figures are written to ``results/`` next to this file:

    CR01_profiles.png   w_i vs time, T vs time, w_i vs T (reacting species)
    CR01_solubility.png  liquid F and F solubility vs time
    CR01_native.png     the same run through PharmaPy.Plotting.plot_function
    CR01_settings.png   the settings and initial conditions used for the run
    CR01_mass_balance.png  inlet vs outlet species balance at the final time
    CR01_heat_sources.png  energy-balance terms (heat sources) vs time

Both balance figures read PharmaPy's own balance terms rather than
re-deriving them: the solved trajectory is replayed through the vessel's
``material_balances`` and ``energy_balances`` (the same calls the integrator
makes), and each term is recorded as PharmaPy computed it.

The compound database defaults to ``compounddatabase/compound_databaseActual.json``
(at the repo root); set
``PHARMAPY_DATABASE`` to use another one.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from PharmaPy import xp as np  # JAX sandbox: numpy outside a trace

from PharmaPy.IntegratorBackends import ScipyBackend
from PharmaPy.Kinetics import CrystKinetics
from PharmaPy.DataClasses import PhaseRef
from PharmaPy.Mechanisms import (
    OneDFVMMechanism,
    PopulationBalanceMechanism,
)
from PharmaPy.Phases_Refactored import LiquidPhase, SolidPhase
from PharmaPy.Crystallizers_Refactored import ContinuousCrystallizer
from PharmaPy.Reactive_Crystallizers import ContinuousReactiveCrystallizer
from PharmaPy.Utilities import CoolingWater
# R01H (the reaction this crystallizer inherits) has its own folder.
HERE = Path(__file__).resolve().parent          # Project work/CR01H
sys.path.insert(0, str(HERE.parent / "R01H"))
RESULTS_DIR = HERE / "results"

from R01H import (  # noqa: E402
    ACTIVATION_ENERGIES,
    COOLANT_H_CONV,
    COOLANT_MASS_FLOW,
    COOLANT_TEMPERATURE,
    DEFAULT_DATABASE_PATH,
    FEED_A,
    FEED_B,
    FEED_TEMPERATURE,
    FLOW_A,
    FLOW_B,
    HEAT_OF_REACTION,
    INITIAL_REACTOR,
    INITIAL_TEMPERATURE,
    KINETICS_TEMP_REF,
    PARAMS_F_DUMMY,
    RATE_CONSTANTS,
    REACTOR_DIAMETER,
    REACTOR_H_CONV,
    REACTOR_VOLUME,
    REACTIONS as R01H_REACTIONS,
    SERIES_COLORS,
    NUM_RESIDENCE_TIMES,
    STEADY_STATE_TOL,
    TEXT_MUTED,
    TEXT_PRIMARY,
    database_solvent,
    database_species,
    make_feed,
    named_mass_fraction,
)
from PharmaPy.Kinetics import RxnKinetics  # noqa: E402


# ---------------------------------------------------------------- reaction
# Mass balance. With the database molecular weights, R01H's 2 A + C --> F
# takes 2 x 63.01 + 140.19 = 266.21 g/mol to 248.12 g/mol: 18.09 g/mol of
# mass vanishes with every mol of F, exactly one B (18.015, the solvent).
# That was 0.025 g/s out of CR01H's 1.235 g/s (2 %).
# PRODUCE_B = True writes the reaction as 2 A + C --> F + B, which closes the
# balance to 0.075 g/mol (0.03 %). The rate law is unchanged. Callers can
# turn it off with set_produce_b(False) before building.
PRODUCE_B = True
REACTIONS = list(R01H_REACTIONS)

# Initial charge, mass fractions of the 1 L (REACTOR_VOLUME) charge; the
# rest is the solvent B. {} = pure B (R01H's INITIAL_REACTOR). It flushes
# into Filtrate 1 at start-up with CR02H's (Flowsheet/charge_study.py).
# The lite optimum is {"A": 0.3} (with CR02H 0.1), but the full
# (population-balance) CR01H fails to integrate at 0.2 A and above (scipy BDF
# step-size collapse at 700-1450 s; 0 and 0.1 A solve). Held to that range;
# within it pure B wins (0.1 A purges 0.058 kg less but crystallizes 5x the
# early F).
CHARGE_COMPOSITION = dict(INITIAL_REACTOR)


def set_produce_b(on: bool = True) -> list[str]:
    """Write the reaction with (True) or without (False) B as a product.

    Sets PRODUCE_B and REACTIONS, which build_kinetics reads at build time.
    """
    global PRODUCE_B, REACTIONS
    PRODUCE_B = bool(on)
    REACTIONS = ([f"{r} + B" for r in R01H_REACTIONS] if PRODUCE_B
                 else list(R01H_REACTIONS))
    return REACTIONS


set_produce_b(PRODUCE_B)


def rate_model_by_name(partic_species):
    """R01H's custom rate law, ``exp(-[A]) [C]``, and its derivative, with A
    and C found by name among the reacting species.

    R01H's own functions read them as columns 0 and 1. PharmaPy orders the
    reacting species as the database does (A, B, C, F, ...), so once B takes
    part, column 1 is B rather than C.
    """
    a = list(partic_species).index("A")
    c = list(partic_species).index("C")

    def model(conc, params_f):
        conc = np.asarray(conc)
        rate = np.exp(-conc[..., a]) * conc[..., c]
        return rate[..., np.newaxis]

    def derivative(conc, params_f):
        conc = np.asarray(conc)
        factor = np.exp(-conc[..., a])
        out = np.zeros(conc.shape[:-1] + (1, conc.shape[-1]))
        out[..., 0, a] = -factor * conc[..., c]
        out[..., 0, c] = factor
        return out[0] if conc.ndim == 1 else out

    return model, derivative


def build_kinetics(database_path: Path) -> RxnKinetics:
    """R01H.build_kinetics, for this module's REACTIONS (B produced when
    PRODUCE_B), with the rate law looked up by name."""
    kinetics = RxnKinetics(
        path=str(database_path),
        rxn_list=REACTIONS,
        k_params=RATE_CONSTANTS,
        ea_params=ACTIVATION_ENERGIES,
        params_f=PARAMS_F_DUMMY,
        temp_ref=KINETICS_TEMP_REF,
        delta_hrxn=HEAT_OF_REACTION,
    )
    kinetics.kinetic_model, kinetics.df_dstates = rate_model_by_name(
        kinetics.partic_species)
    return kinetics


# Crystallization-only settings.
KB_PRIM, B_ORDER = 1.0e10, 3.0  # #/(s m**3 slurry)
KG_GROWTH, G_ORDER = 1.0e3, 2.0  # um/s
NUCL_PRIM = (KB_PRIM, 0.0, B_ORDER)
GROWTH = (KG_GROWTH, 0.0, G_ORDER)
NUCL_SEC = (0.0, 0.0, 0.0, 0.0)
CRYSTAL_KV = 1.0
# um. Crystals that grow past the last cell leave the population balance
# untracked, so the grid must reach well beyond G * residence time or the
# mass balance leaks. 1-10001 um at 20 um spacing loses nothing at
# KB_PRIM=1e10, KG_GROWTH=1e3; the old 1-200 um grid lost ~99% of crystals.
CRYSTAL_SIZE_GRID = np.arange(1.0, 10002.0, 20.0)

SOLUBILITY_M1 = -0.00461
SOLUBILITY_B1 = 0.014636164
SOLUBILITY_M2 = -0.23273
SOLUBILITY_B2 = 0.341571

def make_solubility_function(species_names: tuple[str, ...]):
    """Create F solubility correlation using liquid [A] and temperature."""
    index_a = species_names.index("A")

    def solubility(temp, conc):
        conc = np.asarray(conc)
        a_conc = conc[..., index_a]
        temp_c = np.asarray(temp) - 273.15
        return ((SOLUBILITY_M1 * a_conc + SOLUBILITY_B1) * temp_c
                + SOLUBILITY_M2 * a_conc + SOLUBILITY_B2)

    return solubility


def reactor_residence_time(reactor: ContinuousCrystallizer) -> float:
    """Return the initial residence time implied by the configured mass."""
    initial_mass = float(reactor.Phases.Liquids[0].mass)
    return initial_mass / (FLOW_A + FLOW_B)


def build_reactor(
    database_path: Path | str = DEFAULT_DATABASE_PATH,
) -> ContinuousCrystallizer:
    """Build R01 with both feeds attached as separate inlets."""
    database_path = Path(database_path)
    species_names = database_species(database_path)
    solvent_name = database_solvent(species_names)

    reactor = ContinuousReactiveCrystallizer(
        integrator=ScipyBackend(),
        h_conv=REACTOR_H_CONV,
        diam=REACTOR_DIAMETER,
    )
    liquid = LiquidPhase(
        str(database_path),
        temp=INITIAL_TEMPERATURE,
        mass_frac=named_mass_fraction(CHARGE_COMPOSITION, species_names,
                                      solvent_name),
        vol=REACTOR_VOLUME,
        name_solv=solvent_name,
    )
    solid_mass_frac = np.zeros(len(species_names))
    solid_mass_frac[species_names.index("F")] = 1.0
    solid = SolidPhase(
        str(database_path),
        temp=INITIAL_TEMPERATURE,
        mass=0.0,
        mass_frac=solid_mass_frac,
        name_solv=solvent_name,
    )
    solid.mechanisms = OneDFVMMechanism(
        solid,
        target_components="F",
        solvent_name=solvent_name,
        x_grid=CRYSTAL_SIZE_GRID,
        distrib_init=np.zeros(len(CRYSTAL_SIZE_GRID)),
        kv=CRYSTAL_KV,
    )
    reactor.Phases = [liquid, solid]
    reactor.CrystKinetics = CrystKinetics(
        solub_fn=make_solubility_function(species_names),
        nucl_prim=NUCL_PRIM,
        nucl_sec=NUCL_SEC,
        growth=GROWTH,
        solubility_basis="mole_per_volume_solution",
    )
    reactor.RxnKinetics = build_kinetics(database_path)
    reactor.Utility = CoolingWater(
        mass_flow=COOLANT_MASS_FLOW,
        temp_in=COOLANT_TEMPERATURE,
        h_conv=COOLANT_H_CONV,
    )
    reactor.Inlet = [
        make_feed(database_path, FEED_A, FLOW_A, species_names, solvent_name),
        make_feed(database_path, FEED_B, FLOW_B, species_names, solvent_name),
    ]
    return reactor


def run_reactor(
    database_path: Path | str = DEFAULT_DATABASE_PATH,
    runtime: float | None = None,
) -> ContinuousCrystallizer:
    """Solve R01 and return it with ``result`` populated."""
    reactor = build_reactor(database_path)
    if runtime is None:
        runtime = NUM_RESIDENCE_TIMES * reactor_residence_time(reactor)
    reactor.solve_unit(runtime=runtime, verbose=False)
    return reactor


# ---------------------------------------------------------------- balances
def replay_balances(reactor: ContinuousCrystallizer) -> SimpleNamespace:
    """Re-evaluate PharmaPy's balances at every saved time point.

    Mirrors ``MultiPhaseVessel.find_output_states_from_replay``: an
    independent copy of the vessel is set to each accepted solver state and
    asked for its balances through the same methods the integrator calls,
    including the positivity limiter. Nothing here re-derives a balance; the
    terms are read out of PharmaPy's contribution buffer.

    Returns
    -------
    SimpleNamespace
        ``time`` [s]; ``feeds`` (time, feed, species) inlet mass flows [kg/s];
        ``inlet``, ``generation``, ``to_solid``, ``outlet``, ``accumulation``
        (time, species) [kg/s] for the liquid, ``to_solid`` and outlet
        positive; ``crystal`` {term: array} [kg/s], the same buffer terms
        on the crystal distribution weighted to crystal mass: ``growth``
        (crystallization that stays on the size grid), ``dilution``
        (PharmaPy's volume-change term, booked under INLET), ``outlet``
        (positive) and ``accumulation``; ``heat`` {term: array} [W].
    """
    pseudo = reactor.create_pseudo()
    pseudo.phase_states.compile(pseudo.Phases)
    collection = reactor.solver_state_collection
    result = reactor.result
    history = {
        key: np.asarray(getattr(result, collection.format_key(key)))
        for key in collection.states
    }

    # The buffer rows hold every material state: the liquid's mass_j first,
    # then the crystal distribution. Split them so liquid sums stay liquid.
    slices = {key.name: value
              for key, value in collection.material_slices.items()}
    liquid, distrib = slices["mass_j"], slices["distrib"]
    pbm = reactor.Phases.get_phase_from_ref(PhaseRef("solid", 0)) \
        .get_mechanism(PopulationBalanceMechanism)
    # number density [#/m**3/um] -> crystal mass per m**3 slurry [kg/m**3]
    crystal_weight = (pbm.density * pbm.kv * np.asarray(pbm.x_grid)**3
                      * pbm.dx * 1e-18)
    vessel_vol = np.ravel(result.vessel_vol)

    def crystal_mass_rate(row, i):
        return float(np.dot(crystal_weight, row[distrib]) * vessel_vol[i])

    feeds, inlet, generation, to_solid, outlet, accumulation, heat = (
        [] for _ in range(7))
    crystal = {name: [] for name in ("growth", "dilution", "outlet",
                                     "accumulation")}
    for i, time in enumerate(np.asarray(result.time)):
        state = {key: values[i] for key, values in history.items()}
        completed = pseudo.complete_state(state, time)
        pseudo.update_phases_from_state(completed)

        rates, buffer = pseudo.material_balances(
            time, completed, limiter_dt=pseudo.positivity_horizon)

        contributions = {
            "inlet": 0.0,
            "intraphase": 0.0,
            "crossphase": 0.0,
            "outlet": 0.0,
            "utility": 0.0,
            "mixing": 0.0,
        }
        pseudo.add_inlet_energy_terms(
            contributions, buffer.aux[buffer.INLET], time, completed
        )
        pseudo.add_intraphase_energy_terms(
            contributions, buffer.aux[buffer.INTRAPHASE], time, completed
        )
        pseudo.add_crossphase_energy_terms(
            contributions, buffer.aux[buffer.CROSSPHASE], time, completed
        )
        pseudo.add_outlet_energy_terms(
            contributions, buffer.aux[buffer.OUTLET], time, completed
        )
        pseudo.add_utility_energy_terms(contributions, time, completed)
        pseudo.add_mixing_energy_terms(contributions, time, completed)

        feeds.append([np.array(transfer.species_flow, dtype=float)
                      for transfer in buffer.aux[buffer.INLET]])
        rows = {name: np.asarray(buffer.contributions[getattr(buffer, name)],
                                 dtype=float)
                for name in ("INLET", "INTRAPHASE", "CROSSPHASE", "OUTLET")}
        rates = np.asarray(rates, dtype=float)
        inlet.append(rows["INLET"][liquid].copy())
        generation.append(rows["INTRAPHASE"][liquid].copy())
        to_solid.append(-rows["CROSSPHASE"][liquid])
        outlet.append(-rows["OUTLET"][liquid])
        accumulation.append(rates[liquid].copy())
        crystal["growth"].append(crystal_mass_rate(rows["CROSSPHASE"], i))
        crystal["dilution"].append(crystal_mass_rate(rows["INLET"], i))
        crystal["outlet"].append(-crystal_mass_rate(rows["OUTLET"], i))
        crystal["accumulation"].append(crystal_mass_rate(rates, i))
        heat.append({name: float(value) for name, value in contributions.items()})

    return SimpleNamespace(
        time=np.asarray(result.time),
        feeds=np.array(feeds),
        inlet=np.array(inlet),
        generation=np.array(generation),
        to_solid=np.array(to_solid),
        outlet=np.array(outlet),
        accumulation=np.array(accumulation),
        crystal={name: np.array(values) for name, values in crystal.items()},
        heat={name: np.array([h[name] for h in heat]) for name in heat[0]},
    )


def crystal_history(reactor: ContinuousCrystallizer) -> SimpleNamespace:
    """Crystal (solid F) inventory from the solved distribution.

    Returns
    -------
    SimpleNamespace
        ``conc`` crystal mass per slurry volume [kg/m**3]; ``mass`` in the
        vessel [kg]; ``mole_conc`` crystal F per slurry volume [mol/L].
    """
    solid = reactor.Phases.get_phase_from_ref(PhaseRef("solid", 0))
    pbm = solid.get_mechanism(PopulationBalanceMechanism)
    result = reactor.result
    x = np.asarray(pbm.x_grid)
    distrib = np.asarray(result.distrib_solid0, dtype=float)

    mu3 = np.array([pbm.integrate_over_size(f * x**3) for f in distrib])
    conc = pbm.density * pbm.kv * mu3 * 1e-18  # um**3 -> m**3
    mw_f = reactor.Phases.Liquids[0].mw[reactor.name_species.index("F")]
    return SimpleNamespace(
        conc=conc,
        mass=conc * np.ravel(result.vessel_vol),
        mole_conc=conc / mw_f,
    )


def steady_state_gap(balances: SimpleNamespace) -> float:
    """Largest species accumulation at the final time, relative to the
    total inlet mass flow."""
    return float(np.abs(balances.accumulation[-1]).max()
                 / balances.inlet[-1].sum())


# ---------------------------------------------------------------- plotting
def mass_fractions(reactor: ContinuousCrystallizer) -> np.ndarray:
    """Liquid-phase mass-fraction history, (time, species)."""
    mass_j = np.asarray(reactor.result.mass_j_liquid0, dtype=float)
    return mass_j / mass_j.sum(axis=1, keepdims=True)


def reacting_species(reactor: ContinuousCrystallizer) -> list[str]:
    """Species named in REACTIONS, in order of appearance, minus the solvent."""
    solvent_name = database_solvent(tuple(reactor.name_species))
    names = []
    for reaction in REACTIONS:
        for side in reaction.split("-->"):
            for term in side.split("+"):
                name = term.strip().split()[-1]
                if name not in names and name != solvent_name:
                    names.append(name)
    return names


def plot_profiles(reactor: ContinuousCrystallizer):
    """w_i vs time, T vs time and the w_i-T phase portrait, side by side.

    i runs over the species in REACTIONS (the solvent left out).
    """
    import matplotlib.pyplot as plt

    result = reactor.result
    time_min = np.asarray(result.time) / 60.0
    fractions = mass_fractions(reactor)
    index = {name: j for j, name in enumerate(reactor.name_species)}
    species = reacting_species(reactor)
    colors = dict(zip(species, SERIES_COLORS * len(species)))
    temp = np.ravel(result.global_temp)
    crystals = crystal_history(reactor)
    liquid_mass = np.asarray(result.mass_j_liquid0, dtype=float).sum(axis=1)
    # kg crystal per kg slurry, so it reads on the same kg/kg axis
    crystal_frac = crystals.mass / (liquid_mass + crystals.mass)

    fig, (ax_ca, ax_t, ax_phase) = plt.subplots(1, 3, figsize=(15, 4.5))

    for name in species:
        ax_ca.plot(time_min, fractions[:, index[name]], color=colors[name],
                   lw=2, label=name)
    ax_ca.plot(time_min, crystal_frac, color=colors["F"], lw=2, ls="--",
               label="F (solid)")
    ax_ca.set_xlabel("Time [min]")
    ax_ca.set_ylabel("$w_i$ [kg/kg]")
    ax_ca.set_title("Mass fraction of each species")
    ax_ca.legend(title="i", frameon=False)

    ax_t.plot(time_min, temp, color=TEXT_PRIMARY, lw=2)
    ax_t.axhline(COOLANT_TEMPERATURE, color=TEXT_MUTED, lw=1, ls="--")
    ax_t.annotate("coolant inlet", (time_min[-1], COOLANT_TEMPERATURE),
                  xytext=(0, 4), textcoords="offset points", ha="right",
                  va="bottom", color=TEXT_MUTED, fontsize=9)
    ax_t.set_xlabel("Time [min]")
    ax_t.set_ylabel("$T$ [K]")
    ax_t.set_title("Reactor temperature")

    for name in species:
        frac = fractions[:, index[name]]
        ax_phase.plot(frac, temp, color=colors[name], lw=2, label=name)
        ax_phase.plot(frac[0], temp[0], "o", ms=7, color=colors[name],
                      mec="white", mew=1.5)
        ax_phase.plot(frac[-1], temp[-1], "s", ms=7, color=colors[name],
                      mec="white", mew=1.5)
    ax_phase.plot(crystal_frac, temp, color=colors["F"], lw=2, ls="--",
                  label="F (solid)")
    ax_phase.set_xlabel("$w_i$ [kg/kg]")
    ax_phase.set_ylabel("$T$ [K]")
    ax_phase.set_title(f"$w_i$ vs $T$  (\u25cf t = 0, \u25a0 t = "
                       f"{time_min[-1]:.0f} min)")
    ax_phase.legend(title="i", frameon=False)

    for axis in (ax_ca, ax_t, ax_phase):
        axis.grid(True, color="#e5e4e0", lw=0.8)
        axis.spines[["top", "right"]].set_visible(False)

    fig.suptitle("CR01 - reactive continuous crystallizer")
    fig.tight_layout()
    return fig


def plot_solubility(reactor: ContinuousCrystallizer):
    """Plot liquid F concentration and its temperature/A-dependent solubility."""
    import matplotlib.pyplot as plt

    result = reactor.result
    time_min = np.asarray(result.time) / 60.0
    species_index = {name: j for j, name in enumerate(reactor.name_species)}
    liquid_conc = np.asarray(result.mole_conc_liquid0, dtype=float)
    f_conc = liquid_conc[:, species_index["F"]]
    a_conc = liquid_conc[:, species_index["A"]]
    temperature = np.ravel(result.global_temp)
    solubility = np.asarray(result.solubility, dtype=float).reshape(
        len(time_min), -1
    )[:, 0]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(time_min, f_conc, color=SERIES_COLORS[0], lw=2,
            label="[F] liquid")
    ax.plot(time_min, solubility, color=SERIES_COLORS[1], lw=2,
            label="F solubility")
    ax.plot(time_min, crystal_history(reactor).mole_conc,
            color=SERIES_COLORS[0], lw=2, ls="--",
            label="F solid (per L slurry)")
    ax.set_xlabel("Time [min]")
    ax.set_ylabel("Concentration [mol/L]")
    ax.set_title("F concentration and temperature/A-dependent solubility")
    ax.plot([], [], color=SERIES_COLORS[2], ls="--", lw=1.5, label="[A]")
    ax.legend(frameon=False, loc="center right")
    ax.grid(True, color="#e5e4e0", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)

    ax2 = ax.twinx()
    ax2.plot(time_min, a_conc, color=SERIES_COLORS[2], ls="--", lw=1.5,
             label="[A]")
    ax2.set_ylabel("[A] [mol/L]")
    ax2.spines["top"].set_visible(False)
    fig.tight_layout()
    return fig


def plot_native(reactor: ContinuousCrystallizer):
    """The same run through PharmaPy's own ``Plotting.plot_function``.

    ``plot_function`` reads ``uo.states_di`` and ``uo.fstates_di`` alongside
    ``uo.result``. The refactored vessel only exposes the former, but its
    result carries both descriptions as ``di_states``/``di_fstates``, so a thin
    view built from the result is all the plotter needs.
    """
    from PharmaPy.Plotting import plot_function

    result = reactor.result
    view = SimpleNamespace(
        result=result,
        states_di=result.di_states,
        fstates_di=result.di_fstates,
    )
    solvent_name = database_solvent(tuple(reactor.name_species))
    solutes = [name for name in reactor.name_species if name != solvent_name]
    fig, axes = plot_function(
        view,
        (["mass_j_liquid0", solutes], "global_temp", "q_ht"),
        fig_map=(0, 1, 2),
        ncols=3,
        ylabels=("m_j", "T", "Q_ht"),
        figsize=(15, 4.5),
    )
    for axis in axes:
        axis.set_xlabel("time (s)")
    fig.suptitle("CR01 - PharmaPy.Plotting.plot_function")
    fig.tight_layout()
    return fig


def settings_rows(reactor: ContinuousCrystallizer) -> list[tuple[str, str, str]]:
    """(group, setting, value) rows describing this run."""
    def composition(named):
        solutes = {k: v for k, v in named.items() if v}
        if not solutes:
            return "solvent only"
        return (", ".join(f"{k} {v:g}" for k, v in solutes.items())
                + " (mass frac.)")

    initial_vol = float(np.ravel(reactor.result.vessel_vol)[0])
    initial_mass = float(reactor.Phases.Liquids[0].mass)
    tau = reactor_residence_time(reactor)
    area = 4 * initial_vol / REACTOR_DIAMETER
    u_ht = 1.0 / (1.0 / REACTOR_H_CONV + 1.0 / COOLANT_H_CONV)
    final = reactor.result
    final_frac = mass_fractions(reactor)[-1]
    solvent_name = database_solvent(tuple(reactor.name_species))
    # Clip solver roundoff (e.g. -1e-25) so it prints as 0, not -0.0000.
    # Species that never appear are left out so the row fits the table.
    final_solutes = {name: max(w, 0.0)
                     for name, w in zip(reactor.name_species, final_frac)
                     if name != solvent_name and w > 1e-9}

    return [
        ("Initial conditions", "Temperature", f"{INITIAL_TEMPERATURE:g} K"),
        ("Initial conditions", "Volume",
         f"{initial_vol:.4g} m³ ({initial_mass:g} kg derived)"),
        ("Initial conditions", "Charge", composition(CHARGE_COMPOSITION)),
        ("Feeds", "Feed A", f"{FLOW_A:g} kg/s, {composition(FEED_A)}"),
        ("Feeds", "Feed B", f"{FLOW_B:g} kg/s, {composition(FEED_B)}"),
        ("Feeds", "Feed temperature", f"{FEED_TEMPERATURE:g} K"),
        ("Feeds", "Residence time", f"{tau:g} s ({tau / 60:.1f} min)"),
        ("Kinetics", "Reactions", "; ".join(REACTIONS)),
        ("Kinetics", "k at T_ref",
         ", ".join(f"{k:g}" for k in RATE_CONSTANTS) + " L/mol/s"),
        ("Kinetics", "Ea",
         ", ".join(f"{e:g}" for e in ACTIVATION_ENERGIES) + " J/mol"),
        ("Kinetics", "T_ref", f"{KINETICS_TEMP_REF:g} K"),
        ("Kinetics", "ΔH_rxn", f"{HEAT_OF_REACTION:g} J/mol"),
        ("Jacket", "Coolant", f"{COOLANT_MASS_FLOW:g} kg/s at "
                              f"{COOLANT_TEMPERATURE:g} K"),
        ("Jacket", "U · A", f"{u_ht:g} W/m²/K × {area:g} m² "
                            f"= {u_ht * area:g} W/K"),
        ("Run", "Runtime",
         f"{NUM_RESIDENCE_TIMES * tau:g} s"),
        ("Run", "Integrator", type(reactor.integrator).__name__),
        ("Run", "Final T", f"{np.ravel(final.global_temp)[-1]:.3f} K"),
        ("Run", "Final [mass frac.]",
         ", ".join(f"{k} {v:.5f}" for k, v in final_solutes.items())),
    ]


def plot_settings(reactor: ContinuousCrystallizer):
    """Render the run's settings and initial conditions as a table figure."""
    import matplotlib.pyplot as plt

    rows = settings_rows(reactor)
    fig, ax = plt.subplots(figsize=(9, 0.3 * len(rows) + 0.6))
    ax.axis("off")

    cell_text = []
    previous_group = None
    for group, setting, value in rows:
        cell_text.append([group if group != previous_group else "",
                          setting, value])
        previous_group = group

    table = ax.table(
        cellText=cell_text,
        colLabels=["Group", "Setting", "Value"],
        colWidths=[0.22, 0.22, 0.56],
        cellLoc="left",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.4)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor("#e5e4e0")
        if row == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#f0efec")

    ax.set_title("CR01 settings and initial conditions", pad=12)
    fig.tight_layout()
    return fig


def plot_mass_balance(reactor: ContinuousCrystallizer,
                      balances: SimpleNamespace):
    """Inlet vs outlet species balance at the final time, as a table."""
    import matplotlib.pyplot as plt

    to_g = 1.0e3  # kg/s -> g/s
    feeds = balances.feeds[-1] * to_g
    generation = balances.generation[-1] * to_g
    to_solid = balances.to_solid[-1] * to_g
    outlet = balances.outlet[-1] * to_g
    accumulation = balances.accumulation[-1] * to_g
    feed_labels = ["Feed A", "Feed C"] + [
        f"Feed {i + 1}" for i in range(2, len(feeds))]

    def cell(value):
        return "0" if abs(value) < 5e-7 else f"{value:.4f}"

    columns = (["Species"]
               + [f"{name} in [g/s]" for name in feed_labels[:len(feeds)]]
               + ["Generated [g/s]", "To crystals [g/s]", "Out [g/s]",
                  "Accumulated [g/s]"])
    rows = []
    for j, name in enumerate(reactor.name_species):
        rows.append([name] + [cell(f[j]) for f in feeds]
                    + [cell(generation[j]), cell(to_solid[j]),
                       cell(outlet[j]), cell(accumulation[j])])
    rows.append(["Total"] + [cell(f.sum()) for f in feeds]
                + [cell(generation.sum()), cell(to_solid.sum()),
                   cell(outlet.sum()), cell(accumulation.sum())])

    total_in = feeds.sum()
    gap = steady_state_gap(balances)
    status = ("steady state" if gap < STEADY_STATE_TOL
              else "NOT yet at steady state")

    fig, ax = plt.subplots(figsize=(11.5, 0.3 * len(rows) + 1.2))
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=columns, cellLoc="right",
                     loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.5)
    for (row, col), cell_obj in table.get_celld().items():
        cell_obj.set_edgecolor("#e5e4e0")
        if col == 0:
            cell_obj.set_text_props(ha="left")
        if row == 0 or row == len(rows):
            cell_obj.set_text_props(weight="bold")
        if row == 0:
            cell_obj.set_facecolor("#f0efec")

    ax.set_title(
        f"CR01 mass balance at t = {balances.time[-1]:g} s  [g/s]\n"
        f"in {total_in:.4f} g/s, out {outlet.sum():.4f} g/s; "
        f"max accumulation {gap * 100:.2g}% of inlet flow ({status})",
        pad=12)
    fig.text(0.5, 0.02,
             "Terms read from PharmaPy's material contribution buffer "
             "(inlet, intraphase, crossphase, outlet) and its net species rates.",
             ha="center", color=TEXT_MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


HEAT_TERM_LABELS = {
    "intraphase": "Reaction (ΔH_rxn)",
    "utility": "Jacket",
    "inlet": "Feeds (sensible)",
    "outlet": "Outlet",
    "crossphase": "Phase transfer",
    "mixing": "Mixing",
}


def plot_heat_sources(balances: SimpleNamespace):
    """Each energy-balance term vs time; positive adds heat to the vessel."""
    import matplotlib.pyplot as plt

    time_min = balances.time / 60.0
    active = [name for name in HEAT_TERM_LABELS
              if np.any(np.abs(balances.heat.get(name, 0.0)) > 1e-9)]
    inactive = [HEAT_TERM_LABELS[name] for name in HEAT_TERM_LABELS
                if name in balances.heat and name not in active]
    net = sum(balances.heat[name] for name in balances.heat)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.axhline(0.0, color=TEXT_MUTED, lw=0.8)
    for color, name in zip(SERIES_COLORS, active):
        ax.plot(time_min, balances.heat[name], color=color, lw=2,
                label=HEAT_TERM_LABELS[name])
    ax.plot(time_min, net, color=TEXT_PRIMARY, lw=1.5, ls="--",
            label="Net (sum)")

    ax.set_xlabel("Time [min]")
    ax.set_ylabel("Heat rate into vessel [W]")
    ax.set_title("CR01 heat sources from PharmaPy's energy balance")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.88), frameon=False)
    ax.grid(True, color="#e5e4e0", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    if inactive:
        fig.text(0.5, 0.01, "Zero throughout: " + ", ".join(inactive),
                 ha="center", color=TEXT_MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def save_figures(reactor: ContinuousCrystallizer,
                 out_dir: Path = RESULTS_DIR,
                 balances: SimpleNamespace | None = None):
    """Draw all figures, save them as PNGs and return them by name."""
    if balances is None:
        balances = replay_balances(reactor)
    out_dir.mkdir(parents=True, exist_ok=True)
    figures = {
        "CR01_profiles": plot_profiles(reactor),
        "CR01_solubility": plot_solubility(reactor),
        "CR01_native": plot_native(reactor),
        "CR01_settings": plot_settings(reactor),
        "CR01_mass_balance": plot_mass_balance(reactor, balances),
        "CR01_heat_sources": plot_heat_sources(balances),
    }
    for name, fig in figures.items():
        fig.savefig(out_dir / f"{name}.png", dpi=150, bbox_inches="tight")
    return figures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-show", action="store_true",
                        help="save the figures without opening windows")
    args = parser.parse_args()

    if args.no_show:
        import matplotlib
        matplotlib.use("Agg")

    database = Path(os.environ.get("PHARMAPY_DATABASE", DEFAULT_DATABASE_PATH))
    r01 = run_reactor(database)

    print("Final crystallizer liquid mass fractions:")
    for name, fraction in zip(r01.name_species, mass_fractions(r01)[-1]):
        print(f"  {name}: {fraction:.6f}")
    print(f"Final temperature: {np.ravel(r01.result.global_temp)[-1]:.3f} K")

    balances = replay_balances(r01)
    print(f"\nMass balance at t = {balances.time[-1]:g} s (g/s):")
    print(f"  {'species':<8}{'in':>10}{'generated':>11}{'to solid':>10}"
          f"{'out':>10}{'accum.':>10}")
    for j, name in enumerate(r01.name_species):
        print(f"  {name:<8}{balances.inlet[-1][j] * 1e3:>10.4f}"
              f"{balances.generation[-1][j] * 1e3:>11.4f}"
              f"{balances.to_solid[-1][j] * 1e3:>10.4f}"
              f"{balances.outlet[-1][j] * 1e3:>10.4f}"
              f"{balances.accumulation[-1][j] * 1e3:>10.4f}")

    crystals = crystal_history(r01)
    solid = {name: values[-1] for name, values in balances.crystal.items()}
    from_liquid = balances.to_solid[-1].sum()
    # Leaves the liquid but never reaches the grid: crystals that grew past
    # the last size cell.
    past_grid = from_liquid - solid["growth"]
    print(f"\nCrystal (solid F) balance at t = {balances.time[-1]:g} s (g/s):")
    print(f"  from liquid           {from_liquid * 1e3:>10.4f}")
    print(f"  grown past grid      {-past_grid * 1e3:>11.4f}")
    print(f"  dilution term         {solid['dilution'] * 1e3:>10.4f}")
    print(f"  out with slurry      {-solid['outlet'] * 1e3:>11.4f}")
    print(f"  = accumulating        {solid['accumulation'] * 1e3:>10.4f}")
    print(f"  crystal inventory     {crystals.mass[-1] * 1e3:>10.4f} g "
          f"({crystals.conc[-1]:.3g} kg/m3 slurry)")
    if past_grid > 0.01 * max(from_liquid, 1e-30):
        print("  WARNING: over 1% of the crystal mass grows past the last "
              "size cell; extend CRYSTAL_SIZE_GRID.")
    if abs(solid["dilution"]) > 0.01 * max(from_liquid, 1e-30):
        print("  NOTE: PharmaPy's dilution term takes dV/dt as Q_in - Q_out, "
              "which is not zero at steady state when density changes, so "
              "it creates or removes crystal mass.")
    gap = steady_state_gap(balances)
    if gap >= STEADY_STATE_TOL:
        print(f"  WARNING: accumulation is {gap:.2%} of the inlet flow; "
              "increase NUM_RESIDENCE_TIMES to reach steady state.")

    print("\nHeat terms at the final time (W):")
    for name, values in balances.heat.items():
        print(f"  {HEAT_TERM_LABELS.get(name, name):<20}{values[-1]:>10.3f}")

    save_figures(r01, balances=balances)
    print(f"Figures saved to {RESULTS_DIR}")

    if not args.no_show:
        import matplotlib.pyplot as plt
        plt.show()
