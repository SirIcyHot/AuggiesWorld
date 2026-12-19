"""Stage-to-stage (run-to-run) wash control of a carousel on the endpoint
time.

Phase E of the wash conductivity plan (Project work/CONTROL.md).

Measurement
-----------
A conductivity probe on the last wash station's filtrate line (first-order
lag ``probe_tau``, optional relative noise). The **endpoint time** t_k is
when the reading falls through ``kappa_th`` (kappa_spec) during stage k.
If it has not by the end of the stage, t_k is extrapolated from the
exponential tail of (kappa - kappa_floor) over the stage's last third
(capped at ``T_CAP`` stages), so an under-washed stage still gives a
graded signal rather than a flat "not reached".

Controller
----------
Phase D: a chamber's wash depends only on the wash it gets in that stage,
so the plant is static with one stage of delay, and t ~ u^g with
g = d ln t / d ln u ~ -0.8 to -0.9. Velocity-form integral control in
logs::

    ln u_{k+1} = ln u_k - (lam / g) (ln t_k - ln t_sp)

clamped to [u_min, u_max] (the clamp is the anti-windup: there is no
integral state to wind up). The error contracts by (1 - lam g_true / g)
per stage, stable for 0 < lam g_true / g < 2; lam = 0.5 tolerates the gain
being off by up to 4x.

The set point puts the endpoint at ``t_sp`` < T, so the rest of the stage
washes further: the margin is in time rather than conductivity. That
matters where the probe cannot resolve a residual below the spec (W01H).

Running it
----------
``run_stages`` solves one stage per ``solve_unit`` call and changes the
wash stream's ``mass_flow`` between calls; the carousel resolves its inlets
at every evaluation, so the new flow takes effect exactly at the index.
``events`` maps a stage number to a callable(carousel) run before that
stage (a feed step, say).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from types import SimpleNamespace

from PharmaPy import xp as np  # JAX sandbox: numpy outside a trace

import wash_monitor as wm
from CarouselFilter_Refactored import CarouselFilter

T_CAP = 3.0          # extrapolated endpoint capped at this many stages


@dataclass
class EndpointProbe:
    """The endpoint time of one wash station from its filtrate line."""

    model: object                 # conductivity.ConductivityModel
    station: str
    wash_solvent: str
    kappa_th: float               # S/m, kappa_spec
    probe_tau: float = 10.0       # s
    noise: float = 0.0            # relative, 1 sigma
    seed: int = 0
    rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        self.floor = self.model.pure(self.wash_solvent)

    def reading(self, arr):
        """(time in stage [s], probe reading [S/m]) of the stage in ``arr``
        (``wash_monitor.carousel_arrays`` of a one-stage solve)."""
        tr = wm.traces_from_arrays(arr, self.model)
        s = tr.station_names.index(self.station)
        k = tr.station_kappa[:, s]
        ok = ~np.isnan(k)
        t, k = tr.time[ok], k[ok]
        if t.size < 3:
            return None, None
        y = wm.probe(t, k, self.probe_tau)
        if self.noise:
            y = y * (1 + self.noise * self.rng.standard_normal(y.size))
        return t - t[0], y

    def endpoint(self, arr, cycle_time):
        """(t_k [s], reached in the stage?)."""
        t, y = self.reading(arr)
        if t is None:
            return None, False
        hit = y <= self.kappa_th
        if hit.any():
            i = int(np.argmax(hit))
            if i == 0:
                return float(max(t[0], 1.0)), True
            t_end = t[i - 1] + (self.kappa_th - y[i - 1]) * (
                t[i] - t[i - 1]) / (y[i] - y[i - 1])
            return float(max(t_end, 1.0)), True
        # Not reached: extrapolate the exponential tail.
        tail = t >= t[-1] - cycle_time / 3
        ex = np.maximum(y[tail] - self.floor, 1e-30)
        slope = np.polyfit(t[tail], np.log(ex), 1)[0]
        target = max(self.kappa_th - self.floor, 1e-30)
        if slope >= 0:
            return T_CAP * cycle_time, False
        t_end = t[-1] + (np.log(target) - np.log(ex[-1])) / slope
        return float(min(t_end, T_CAP * cycle_time)), False


@dataclass
class RunToRunWash:
    """Integral control of ln(wash flow) on ln(endpoint time)."""

    t_sp: float                   # s
    gain: float                   # g = d ln t / d ln u  (< 0)
    lam: float = 0.5
    u_min: float = 0.0
    u_max: float = np.inf

    def update(self, u, t_meas):
        if t_meas is None:
            return u
        step = -(self.lam / self.gain) * (np.log(t_meas) - np.log(self.t_sp))
        return float(np.clip(u * np.exp(step), self.u_min, self.u_max))


def residual(comp, feed_frac, names, impurities):
    idx = [list(names).index(n) for n in impurities]
    return float(np.sum(np.asarray(comp)[idx]) / np.sum(feed_frac[idx]))


def run_stages(carousel, stages, probe, controller=None, start=None,
               events=None, points_per_stage=60, feed_frac=None,
               impurities=()):
    """Solve ``stages`` stages one at a time; returns (log, results).

    ``controller`` acts from stage ``start`` on (None: open loop). The log
    has one row per stage: the wash flow applied, the endpoint time
    measured, whether it was reached, the residual r and conductivity at
    the end of the wash, and the cake discharged at the index that ended
    the stage."""
    events = events or {}
    T = carousel.cycle_time
    names = list(carousel.Phases.name_species)
    s = list(carousel.station_names).index(probe.station)
    log, results = [], []
    t0 = float(carousel.elapsed_time)
    k0 = int(round(t0 / T))
    for k in range(k0, k0 + stages):
        if k in events:
            events[k](carousel)
        u = float(carousel.WashInlet.mass_flow)
        grid = np.linspace(k * T, (k + 1) * T, points_per_stage + 1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            carousel.solve_unit(time_grid=grid, verbose=False)
        results.append(carousel.result)
        arr = wm.carousel_arrays(carousel)
        t_end, reached = probe.endpoint(arr, T)

        liq = arr["station_liquid"][-1, s]
        comp = liq / max(liq.sum(), 1e-30)
        r = (residual(comp, feed_frac, names, impurities)
             if feed_frac is not None and liq.sum() > 0 else np.nan)
        rec = carousel.cycle_log[-1] if carousel.cycle_log else None
        cake = None
        # The index at the start of this stage discharged a cake.
        if rec is not None and int(rec["cycle"]) == k:
            solids = float(carousel.cake.solids_per_area(
                rec["discharged_crystals"]))
            liquid = np.asarray(rec["discharged_liquid"], dtype=float)
            if solids > 0:
                cake = SimpleNamespace(
                    solids=solids, lod=liquid.sum() / (liquid.sum() + solids),
                    r=residual(liquid / max(liquid.sum(), 1e-30), feed_frac,
                               names, impurities)
                    if feed_frac is not None else np.nan)
        u_next = u
        if controller is not None and (start is None or k >= start) \
                and liq.sum() > 0:
            u_next = controller.update(u, t_end)
            carousel.WashInlet.mass_flow = u_next
        log.append(SimpleNamespace(
            stage=k, wash_flow=u, t_end=t_end, reached=reached,
            r_end=r, kappa_end=float(probe.model.kappa25(comp))
            if liq.sum() > 0 else np.nan,
            cake=cake, next_wash_flow=u_next,
            controlled=controller is not None and (start is None
                                                   or k >= start)))
    return log, CarouselFilter._stitch(results)
