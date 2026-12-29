"""Two nutsche filters sharing one crystallizer, as one flowsheet.

    CR01 --(switch)--> F01A   fills while F01B works its cake up
                  \\--> F01B   and the other way round

A ConcurrentVessel integrates all three units as one system. The crystallizer
never stops; the feed goes to whichever filter is filling. Each cake builds
up, is filtered, washed and deliquored, and then:

- F01A dries it and discharges a nearly dry cake;
- F01B floods it with solvent, redissolves the crystals and discharges a
  suspension.

Either way the chamber empties over the DISCHARGE_TIME-second discharge step,
as a slurry: the crystals with the liquid they still hold. The cloth is left
alone there, and is cleaned in its own CLEAN_TIME-second clean step after it.

Both cakes land in TK01, a native PharmaPy holdup: a SemiBatchCrystallizer
with every kinetic rate zero, so it keeps the population balance but grows,
nucleates and dissolves nothing. It is a member of the same ConcurrentVessel
rather than a downstream unit, because a ConcurrentVessel hands a flowsheet
the outlet of one exit member only.

Run:  python nutsche_switching.py [discharge time in s]
Writes nutsche_switching.png and nutsche_cakes.csv next to this file.
(Set MKL_THREADING_LAYER=SEQUENTIAL if numpy crashes on import.)

Species are the generic A, B, C, D of the test database. All equipment
settings are placeholders [CHECK], not a design.
"""

import csv
import sys
import time
import warnings
from pathlib import Path

from PharmaPy import xp as np  # numpy outside a trace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / 'CustomUnitOps'))

from PharmaPy.ConcurrentVessel import ConcurrentVessel  # noqa: E402
from PharmaPy.Crystallizers_Refactored import (  # noqa: E402
    ContinuousCrystallizer, SemiBatchCrystallizer)
from PharmaPy.DataClasses import PhaseRef  # noqa: E402
from PharmaPy.IntegratorBackends import (AssimuloBackend,  # noqa: E402
                                         ScipyBackend)
from PharmaPy.Kinetics import CrystKinetics  # noqa: E402
from PharmaPy.Mechanisms import OneDFVMMechanism  # noqa: E402
from PharmaPy.Phases_Refactored import LiquidPhase, SolidPhase  # noqa: E402
from PharmaPy.ProcessControl_Refactored import (  # noqa: E402
    ContinuousVesselController)
from PharmaPy.Streams_Refactored import LiquidStream  # noqa: E402
from PharmaPy.Utilities import CoolingWater  # noqa: E402

from NutscheFilter_Refactored import (Fouling, NutscheFilter,  # noqa: E402
                                      Step, concurrent_sparsity, switch_feed)

DATA = str(ROOT / 'tests' / 'Flowsheet' / 'data' / 'compound_database.json')

# ---- settings ---------------------------------------------------------
DISCHARGE_TIME = 30.0        # [s] the cake leaves over this, as a slurry
CLEAN_TIME = 10.0            # [s] the cloth, and only the cloth, over this
FILL_TIME = 300.0            # [s] also sets the cycle: two filters, 2 x fill
FILTER_TIME, WASH_TIME, DELIQUOR_TIME = 40.0, 60.0, 60.0
CYCLES = 3

# How each filter ends its cycle. 'dry': blow inert drying gas through, then
# discharge a nearly dry cake. 'resuspend': flood the cake with solvent and
# redissolve it, then discharge a suspension. Both end with a clean step,
# which touches the cloth and nothing else.
MODES = {'F01A': 'dry', 'F01B': 'resuspend'}
RESUSPEND_FLOW = 0.01        # [kg/s] solvent, while a resuspend step runs
DISSOLUTION_RATE = 1.5       # [um/s] every crystal shrinks this fast
SOLUBILITY = None            # [kg crystal species / kg solvent], or None

FILTER = dict(
    chamber_diam=0.15, resist_medium=1e10, porosity=0.4,
    # alpha, S_inf and p_th from the crystal size distribution (give them
    # here to fix them); lumped cake (axial_cells=10 for a 1D one).
    alpha=None, sat_inf=None, p_thresh=None, axial_cells=None,
    lod_critical=0.02, lod_equilibrium=0.0,
    fouling=Fouling(rate=1e9, rinse_recovery=0.5, clean_every=3))
WASH_FLOW = 0.004            # [kg/s] while a wash step runs

# Crystallizer (that of tests/Flowsheet/FlowsheetTester.py, stage 8).
TEMP, VOL, FEED = 278.15, 0.06, 1e-5
CONC = np.array([0.5, 0.0, 40.0, 0.0, 0.0])     # A: an impurity; C: product
X_GRID = np.geomspace(1, 1500, num=35)
TANK_VOL = 0.002             # [m3] liquid heel the holdup tank starts with
BACKEND = 'assimulo'         # 'assimulo' (CVode) or 'scipy'
WARM_UP = 4 * 3600.0         # [s] run alone first, to near steady state


def steps(mode='dry', discharge_time=DISCHARGE_TIME, clean_time=CLEAN_TIME):
    """One cycle of 2 x FILL_TIME.

    Everything after the fill has to fit inside the other filter's fill, so
    the dry (or resuspend) step takes whatever time is left over.
    """
    if mode not in ('dry', 'resuspend'):
        raise ValueError("mode is 'dry' or 'resuspend'.")
    spare = (FILL_TIME - FILTER_TIME - WASH_TIME - DELIQUOR_TIME
             - discharge_time - clean_time)
    if spare <= 0:
        raise ValueError('No time left over: shorten the discharge or the '
                         'clean step, or lengthen the fill.')
    middle = (Step('dry', spare, 8e4, drying=True, gas_temp=333.15)
              if mode == 'dry' else
              Step('resuspend', spare, resuspend=True,
                   dissolution_rate=DISSOLUTION_RATE, solubility=SOLUBILITY))
    return [Step('fill', FILL_TIME, 5e4, fill=True),
            Step('filter', FILTER_TIME, 5e4),
            Step('wash', WASH_TIME, 5e4, wash=True),
            Step('deliquor', DELIQUOR_TIME, 8e4),
            middle,
            # The cake leaves as a slurry: the crystals with the liquid they
            # still hold. The cloth is not touched here.
            Step('discharge', discharge_time, discharge=True),
            Step('clean', clean_time, clean=True)]


def phases(conc=CONC, vol=VOL, distrib=None):
    solid = SolidPhase(DATA, mass=0.0, mass_frac=[0, 0, 1, 0, 0])
    solid.mechanisms = OneDFVMMechanism(
        solid, target_components='C', solvent_name='solvent',
        x_grid=X_GRID, distrib_init=(np.zeros_like(X_GRID)
                                      if distrib is None else distrib))
    return [LiquidPhase(DATA, temp=TEMP, mass_conc=conc, vol=vol,
                        name_solv='solvent'), solid]


def crystallizer(**charge):
    unit = ContinuousCrystallizer(
        integrator=ScipyBackend(), h_conv=1e4, diam=0.4,
        controller=ContinuousVesselController(temp_func=lambda t: TEMP))
    unit.Phases = phases(**charge)
    unit.CrystKinetics = CrystKinetics(
        np.array([2.269e2, -1.88e0, 3.89e-3]),
        nucl_prim=(3e8 * 0.06, 0, 3), nucl_sec=(4.46e10 * 0.06, 0, 2, 1e-5),
        growth=(5, 0, 1.32), dissolution=(1, 0, 1))
    unit.Inlet = LiquidStream(DATA, temp=TEMP, mass_conc=CONC, vol_flow=FEED,
                              name_solv='solvent')
    unit.Utility = CoolingWater(mass_flow=1, temp_in=TEMP)
    return unit


def holdup_tank(vol=TANK_VOL):
    """A native PharmaPy slurry holdup, downstream of both filters.

    A `SemiBatchCrystallizer` with every kinetic rate set to zero: it keeps
    the population balance, so the crystals that arrive are held with their
    size distribution intact, but nothing grows, nucleates or dissolves in
    it. The zero-rate `CrystKinetics` is not decoration - without it the
    solid phase is never registered as a solver state, and the crystals
    arriving from the filters are dropped without a word (see
    FLOWSHEET_VERSIONS.md).
    """
    unit = SemiBatchCrystallizer(adiabatic=True)
    unit.Phases = phases(vol=vol)
    unit.CrystKinetics = CrystKinetics(np.array([1e3, 0.0, 0.0]),
                                       nucl_prim=(0, 0, 1), growth=(0, 0, 1),
                                       dissolution=(0, 0, 1))
    return unit


def solvent_stream(mass_flow):
    return LiquidStream(DATA, temp=TEMP, mass_flow=mass_flow,
                        mass_frac=[0, 0, 0, 0, 1], name_solv='solvent')


def nutsche(start_time, mode, discharge_time):
    unit = NutscheFilter(steps(mode, discharge_time), start_time=start_time,
                         **FILTER)
    unit.Phases = phases()
    unit.WashInlet = solvent_stream(WASH_FLOW)
    if mode == 'resuspend':
        unit.ResuspendInlet = solvent_stream(RESUSPEND_FLOW)
    return unit


def build(discharge_time=DISCHARGE_TIME, warm_up=WARM_UP,
          backend=BACKEND):
    cr = crystallizer()
    if warm_up:
        cr.solve_unit(runtime=warm_up, verbose=False)
        # A new unit charged with those contents, so its clock starts at 0.
        liquid, solid = cr.Phases.Phases
        cr = crystallizer(conc=np.array(liquid.mass_conc),
                          vol=float(liquid.vol),
                          distrib=np.array(cr.result.distrib_solid0[-1]))
    a = nutsche(0.0, MODES['F01A'], discharge_time)
    b = nutsche(FILL_TIME, MODES['F01B'], discharge_time)
    maxh = min(a.max_step, b.max_step)

    # CVode solves this vessel about ten times faster than scipy's BDF
    # (140 s against 1469 s for three cycles), with the feed accounting
    # identical and a smaller worst-case balance error. scipy's BDF has to
    # difference its own Jacobian over a state vector of four members at 35
    # size bins each, which is what the sparsity pattern below exists to
    # make bearable; CVode does not need it.
    if backend == 'assimulo':
        integrator = AssimuloBackend(options={
            'maxh': maxh, 'rtol': 1e-5, 'atol': 1e-8, 'verbosity': 50})
    elif backend == 'scipy':
        integrator = ScipyBackend(options={'maxh': maxh, 'rtol': 1e-5})
    else:
        raise ValueError("backend is 'assimulo' or 'scipy'.")

    cv = ConcurrentVessel(
        {'CR01': cr, 'F01A': a, 'F01B': b, 'TK01': holdup_tank()},
        integrator=integrator,
        sync_members=False)                 # no controller reads a neighbour
    switch_feed(cv, 'CR01', ['F01A', 'F01B'])

    # Both cakes go to one holdup. The tank has to be a member rather than a
    # downstream SimulationExec node: a ConcurrentVessel exposes the outlet
    # of ONE exit member to a flowsheet, so a tank outside it would receive
    # one filter's cake and never see the other's.
    for name in ('F01A', 'F01B'):
        cv.add_link((name, 'TK01'))

    if backend == 'scipy':
        # A scipy-only keyword. Assimulo sets its options straight onto the
        # CVode solver with setattr, so only CVode's own names go there.
        cv.integrator.options['jac_sparsity'] = concurrent_sparsity(cv)
    return cv


def run(discharge_time=DISCHARGE_TIME, cycles=CYCLES, warm_up=WARM_UP,
        dt=2.0, backend=BACKEND):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        cv = build(discharge_time, warm_up, backend)
        end = cycles * 2 * FILL_TIME + FILL_TIME    # F01B finishes too
        cv.solve_unit(time_grid=np.linspace(0, end, int(end / dt) + 1),
                      verbose=False)
    return cv


def feed_check(cv):
    """Solids [kg] the crystallizer sent out, and what each filter took."""
    out = cv.CR01.outputs
    flow = np.asarray(out['distrib']) * np.asarray(out['vol_flow'])[:, None]
    solids = cv.F01A.cake.solids_per_area(flow)
    t = np.asarray(cv.result.time)
    took = [cv.members[n].inventory()['solids_fed'] for n in ('F01A', 'F01B')]
    return float(np.trapezoid(solids, t)), took


def tank_report(cv):
    """What reached TK01, against what the filters say they discharged."""
    tank = cv.members['TK01']
    solid = tank.Phases.get_phase_from_ref(PhaseRef('solid', 0))
    held = float(np.sum(solid.mass))
    sent = sum(rec['discharged_solids']
               for name in ('F01A', 'F01B')
               for rec in cv.members[name].cycle_log)
    gap = abs(held - sent) / sent if sent else 0.0
    temp = float(np.asarray(tank.result.global_temp)[-1])
    vol = float(np.asarray(tank.result.vessel_vol)[-1])
    print(f'TK01 holds {held * 1e3:.4f} g of crystals; the filters '
          f'discharged {sent * 1e3:.4f} g; difference {gap:.1e}')
    print(f'TK01: {vol * 1e3:.4f} L of slurry at {temp:.2f} K '
          f'(started {TANK_VOL * 1e3:.4f} L at {TEMP:.2f} K)')


def report(cv):
    sent, took = feed_check(cv)
    print(f'Solids sent {sent * 1e3:.4f} g; F01A took {took[0] * 1e3:.4f} g,'
          f' F01B {took[1] * 1e3:.4f} g; difference '
          f'{abs(sum(took) - sent) / sent:.1e}')
    rows = []
    for name in ('F01A', 'F01B'):
        unit = cv.members[name]
        liq, sol = unit.balance_errors()
        print(f'{name} ({MODES[name]}): balance error liquid {liq:.1e}, '
              f'solids {sol:.1e}')
        for rec in unit.cycle_log:
            rows.append([name, MODES[name], rec['cycle'] + 1, rec['time'],
                         rec['discharged_solids'] * 1e3,
                         rec['discharged_liquid'].sum() * 1e3, rec['lod'],
                         rec['dissolved'] * 1e3, rec['discharged_temp'],
                         rec['cloth_at_discharge'],
                         rec['cloth_after_discharge'],
                         rec['cloth_after_clean']])
    head = ['filter', 'mode', 'cycle', 'discharge_end_s', 'solids_g',
            'liquid_g', 'lod', 'dissolved_g', 'cake_temp_K', 'cloth_1_per_m',
            'cloth_after_discharge', 'cloth_after_clean']
    with open(HERE / 'nutsche_cakes.csv', 'w', newline='') as handle:
        csv.writer(handle).writerows([head] + rows)
    tank_report(cv)
    print(' '.join(f'{h:>11.11}' for h in head))
    for row in rows:
        print(' '.join(f'{v:>11}' if isinstance(v, (str, int, type(None)))
                       else f'{v:>11.4g}' for v in row))


def plot(cv, path=HERE / 'nutsche_switching.png'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    ink, muted, grid = '#0b0b0b', '#52514e', '#e1e0d9'
    colours = {'F01A': '#2a78d6', 'F01B': '#eb6834'}
    t = np.asarray(cv.result.time) / 60
    units = {n: cv.members[n] for n in colours}
    A = units['F01A'].area
    sent = np.asarray(cv.CR01.outputs['vol_flow']) * 6e4

    def feed(u):
        return np.asarray(u.result.feed_valve) * sent

    panels = [
        ('Slurry feed to each filter', 'Feed (L/min)', feed),
        ('Cake in each filter', 'Cake solids (g)',
         lambda u: np.asarray(u.result.cake_solids) * A * 1e3),
        ('Liquid in each filter', 'Liquid held (g)',
         lambda u: np.asarray(u.result.liquid_per_area) * A * 1e3),
        ('Cloth resistance', r'$R_m$ ($10^{10}$ 1/m)',
         lambda u: np.asarray(u.result.cloth_resistance) / 1e10),
    ]
    fig, axes = plt.subplots(len(panels), 1, figsize=(10, 13))
    fig.patch.set_facecolor('#fcfcfb')
    for ax, (title, ylabel, get) in zip(axes, panels):
        for name, u in units.items():
            ax.plot(t, get(u), color=colours[name], lw=2,
                    label=f'{name} ({MODES[name]})',
                    ls='-' if name == 'F01A' else (0, (5, 1.5)))
            # Shaded: the cake leaving. Dotted line: the cloth being cleaned.
            for _, start, end in u.schedule.windows(t[-1] * 60, 'discharge'):
                ax.axvspan(start / 60, end / 60, color=colours[name],
                           alpha=0.13, lw=0)
            for _, start, end in u.schedule.windows(t[-1] * 60, 'clean'):
                ax.axvline((start + end) / 120, color=colours[name], lw=1.2,
                           ls=':', alpha=0.8)
        ax.set_title(title, loc='left', color=ink, fontsize=11)
        ax.set_xlabel('Time (min)', color=muted)
        ax.set_ylabel(ylabel, color=muted)
        ax.set_xlim(t[0], t[-1])
        ax.grid(axis='y', color=grid, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=muted)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        ax.legend(frameon=False, loc='upper left', bbox_to_anchor=(1.0, 1.0))
    axes[-1].ticklabel_format(axis='y', useOffset=False)
    out = next(s for s in units['F01A'].steps if s.discharge)
    clean = next(s for s in units['F01A'].steps if s.clean)
    fig.suptitle(
        'One crystallizer, two nutsche filters\n'
        f'Shaded: the {out.duration:.0f} s discharge, the cake leaving as a '
        f'slurry.   Dotted: the {clean.duration:.0f} s clean step, the cloth '
        'only.',
        x=0.02, ha='left', color=ink, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_each(cv, directory=HERE):
    """One native PharmaPy figure per filter, from its own `plot_profiles`.

    Each unit draws itself through `PharmaPy.Plotting.plot_function`, so the
    panels carry the same latexified labels, units and tab10 styling as the
    rest of the library. Written separately so either filter can be looked
    at on its own.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    paths = []
    for name in ('F01A', 'F01B'):
        unit = cv.members[name]
        fig, _ = unit.plot_profiles(figsize=(11, 6.5))
        fig.suptitle(f'{name} - nutsche filter, {MODES[name]} route', y=1.0,
                     fontsize=12)
        fig.tight_layout()
        path = directory / f'nutsche_{name}.png'
        fig.savefig(path, dpi=130, bbox_inches='tight')
        plt.close(fig)
        paths.append(path)
        print(f'Wrote {path.name}')

    path = plot_tank(cv, directory)
    if path is not None:
        paths.append(path)
    return paths


def plot_tank(cv, directory=HERE):
    """TK01 through plot_function, the same native machinery.

    The refactored crystallizers carry no `plot_profiles` of their own, so
    the states are named here instead of coming from a unit method.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PharmaPy.Plotting import plot_function

    tank = cv.members['TK01']

    # plot_function reads units and indexes off uo.states_di / uo.fstates_di.
    # The refactored crystallizers define neither, but the result describes
    # every field it carries, so borrow those - the same trick the carousel's
    # fstates_di property uses.
    # states_di is a read-only property; fstates_di simply is not defined.
    tank.fstates_di = dict(tank.result.di_fstates or {})
    # The result labels the vessel inventory kg/s, which it is not.
    if 'Total_m_in_vessel' in tank.fstates_di:
        tank.fstates_di['Total_m_in_vessel'] = {
            **tank.fstates_di['Total_m_in_vessel'], 'units': 'kg'}
    known = {**(tank.states_di or {}), **tank.fstates_di}

    wanted = [('vessel_vol', 'V'), ('Total_m_in_vessel', 'm'),
              ('global_temp', 'T'), (('mu_n', (0,)), r'\mu_0')]

    states, ylabels = [], []
    for state, label in wanted:
        name = state[0] if isinstance(state, tuple) else state
        if name in known:
            states.append(state)
            ylabels.append(label)
    if not states:
        print('TK01: no plottable states found, skipping its figure')
        return None

    fig, ax = plot_function(tank, states, fig_map=range(len(states)),
                            ncols=len(states), ylabels=ylabels,
                            figsize=(3.4 * len(states), 3.4))
    titles = ('Slurry volume', 'Mass held', 'Temperature', 'Crystal count')
    flat = np.atleast_1d(ax).flatten()
    for axis, title in zip(flat, titles):
        axis.set_title(title)
        axis.set_xlabel('time (s)')

    # mu_n carries one unit per moment, so the shared label is wrong for mu_0.
    if any(isinstance(s, tuple) and s[0] == 'mu_n' for s in states):
        moment = flat[len(states) - 1]
        moment.set_ylabel(r'$\mu_0$ ($\mathrm{\# \ m^{-3}}$)')
        if moment.get_legend() is not None:
            moment.get_legend().remove()

    fig.suptitle('TK01 - holdup tank, both cakes', y=1.0, fontsize=12)
    fig.tight_layout()
    path = directory / 'nutsche_TK01.png'
    fig.savefig(path, dpi=130, bbox_inches='tight')
    plt.close(fig)
    print(f'Wrote {path.name}')
    return path


if __name__ == '__main__':
    begin = time.time()
    flowsheet = run(float(sys.argv[1]) if len(sys.argv) > 1
                    else DISCHARGE_TIME)
    print(f'Solved in {time.time() - begin:.0f} s')
    report(flowsheet)
    plot(flowsheet)
    plot_each(flowsheet)
