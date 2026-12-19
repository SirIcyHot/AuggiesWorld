"""Filtrate conductivity of the washes, and when a wash is done.

Adapters from a solved unit to conductivity traces (``conductivity.py``),
and two detectors on those traces.

Adapters
--------
- ``carousel_traces(carousel, model)``: a solved ``CarouselFilter``.
  * Per station: the liquid in a chamber is well mixed, so the filtrate a
    station drains has the chamber liquid's composition. Its conductivity
    is defined while that station drains (flux > 0) and NaN otherwise.
  * Per receiver (``filtrate``, ``wash_filtrate``; not ``vapour``): the
    mixed liquid flowing to that receiver.
  * A probe on each receiver line: a first-order lag (``probe_tau``) on the
    receiver trace that holds its last value while nothing flows.
- ``tank_traces(tank, model)``: a solved reslurry wash vessel (D02H, D02R).
  Its liquid is what F02H / F02R filter off, so the tank liquid's
  conductivity is the reslurry wash's filtrate conductivity.

Detectors
---------
"Steady" means two things here:

1. Wash endpoint, within one carousel cycle (``wash_endpoints``). A wash
   station's conductivity falls during the cycle towards the pure wash
   solvent's. The endpoint is the first time that

       kappa <= kappa_spec                                 (if a spec is given)
       (kappa - kappa_floor) / (kappa_start - kappa_floor) <= approach_tol

   where ``kappa_floor`` is the pure wash solvent's conductivity. The wash
   the station receives after its endpoint is reported as surplus.
2. Periodic steady state, across cycles (``periodic_steady_state``). The
   carousel starts empty; it is at periodic steady state once a cycle's
   mean conductivity (and the last wash station's end-of-cycle value)
   changes by less than ``rel_tol`` from the cycle before, for ``hold``
   cycles running. A reslurry tank is continuous, so it only has this kind
   (``tank_steady_state``): settled once it stays within ``band`` of its
   final value, and the run has settled if the last ``tail`` of it moves
   less than ``rel_tol``.

The cake link (``cake_by_cycle``) pairs each discharged cake's water (B)
and impurity content per kg of dry solids with the conductivity at the end
of the wash that cake received.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

from PharmaPy import xp as np  # JAX sandbox: numpy outside a trace

from conductivity import ConductivityModel, WATER

FLOW_EPS = 1e-12            # m3/(m2 s): below this a station is not draining
MASS_EPS = 1e-12            # kg/s: below this a receiver gets no liquid
KAPPA_RESOLUTION = 1e-3     # S/m (10 uS/cm): smallest change a probe resolves


# ---------------------------------------------------------------- traces
def probe(time, kappa, tau):
    """First-order probe response to ``kappa`` (NaN = no flow: hold)."""
    time = np.asarray(time, dtype=float)
    kappa = np.asarray(kappa, dtype=float)
    out = np.full_like(kappa, np.nan)
    y = np.nan
    for k, (t, u) in enumerate(zip(time, kappa)):
        if np.isnan(y):
            y = u
        elif not np.isnan(u):
            dt = t - time[k - 1]
            a = np.exp(-dt / tau) if tau > 0 else 0.0
            y = a * y + (1.0 - a) * u
        out[k] = y
    return out


def _vapour_names(carousel):
    idx = getattr(carousel, "vapour_index", None)
    names = list(carousel.receiver_names)
    return {names[idx]} if idx is not None else set()


def carousel_arrays(carousel) -> dict:
    """What the traces need from a solved carousel, as plain arrays (so a
    run can be cached to .npz and its conductivity recomputed later)."""
    res = carousel.result
    names = list(carousel.Phases.name_species)
    time = np.asarray(res.time, dtype=float)
    nst = carousel.num_stations
    vapour = _vapour_names(carousel)
    receivers = [r for r in carousel.receiver_names if r not in vapour]
    out = {
        "names": np.array(names), "time": time,
        "station_names": np.array(carousel.station_names),
        "cycle_time": float(carousel.cycle_time),
        "area": float(carousel.area),
        "station_liquid": np.asarray(res.station_liquid_liquid0,
                                     dtype=float).reshape(len(time), nst,
                                                          len(names)),
        "flux": np.asarray(res.filtrate_flux, dtype=float).reshape(
            len(time), nst),
        "temp": np.asarray(res.station_temp, dtype=float).reshape(
            len(time), nst),
        "receivers": np.array(receivers),
    }
    for r in receivers:
        out[f"recv_{r}_mass"] = np.ravel(getattr(res, f"{r}_mass_flow"))
        out[f"recv_{r}_frac"] = np.asarray(getattr(res, f"{r}_mass_frac"),
                                           dtype=float)
    return out


def traces_from_arrays(arr, model: ConductivityModel | None = None,
                       probe_tau=10.0) -> SimpleNamespace:
    """Conductivity traces from ``carousel_arrays`` (or its cached .npz).

    Returns time [s], station_names, station_kappa (time x stations, S/m,
    25 C), station_raw (at the chamber temperature), station_comp (time x
    stations x species, mass fractions), station_liquid [kg/m2], receivers
    {name: kappa}, probes {name: probe reading}, and the model."""
    names = tuple(str(n) for n in arr["names"])
    model = model or ConductivityModel(names)
    time = np.asarray(arr["time"], dtype=float)
    m = np.asarray(arr["station_liquid"], dtype=float)
    total = m.sum(axis=-1, keepdims=True)
    comp = np.where(total > 0, m / np.where(total > 0, total, 1.0), 0.0)
    flux, temp = np.asarray(arr["flux"]), np.asarray(arr["temp"])

    k25 = model.kappa25(comp)
    draining = (flux > FLOW_EPS) & (total[..., 0] > 0)
    station_kappa = np.where(draining, k25, np.nan)
    station_raw = np.where(draining, model.raw(k25, temp), np.nan)

    receivers, probes, ambiguous = {}, {}, {}
    for r in (str(x) for x in arr["receivers"]):
        mass = np.asarray(arr[f"recv_{r}_mass"])
        frac = np.asarray(arr[f"recv_{r}_frac"], dtype=float)
        kr = np.where(mass > MASS_EPS, model.kappa25(frac), np.nan)
        receivers[r] = kr
        probes[r] = probe(time, kr, probe_tau)
        ambiguous[r] = bool(np.any(model.ambiguous(frac)[mass > MASS_EPS]))

    return SimpleNamespace(time=time,
                           station_names=[str(n) for n in
                                          arr["station_names"]],
                           station_kappa=station_kappa,
                           station_raw=station_raw, station_comp=comp,
                           station_liquid=total[..., 0],
                           receivers=receivers, probes=probes,
                           ambiguous=ambiguous, probe_tau=probe_tau,
                           model=model, names=names,
                           cycle_time=float(arr["cycle_time"]))


def carousel_traces(carousel, model: ConductivityModel | None = None,
                    probe_tau=10.0) -> SimpleNamespace:
    """Conductivity traces of a solved carousel; see the module docstring
    and ``traces_from_arrays``."""
    return traces_from_arrays(carousel_arrays(carousel), model, probe_tau)


def tank_traces(tank, model: ConductivityModel | None = None,
                probe_tau=10.0) -> SimpleNamespace:
    """Conductivity of a reslurry wash tank's liquid over time."""
    res = tank.result
    names = tuple(tank.Phases.Liquids[0].name_species)
    model = model or ConductivityModel(names)
    time = np.asarray(res.time, dtype=float)
    mass = np.maximum(np.asarray(res.mass_j_liquid0, dtype=float), 0.0)
    comp = mass / np.maximum(mass.sum(axis=1, keepdims=True), 1e-30)
    temp = np.ravel(res.global_temp)
    if temp.size == 1:
        temp = np.full_like(time, float(temp[0]))
    k25 = model.kappa25(comp)
    return SimpleNamespace(time=time, kappa=k25, raw=model.raw(k25, temp),
                           probe=probe(time, k25, probe_tau), comp=comp,
                           ambiguous=bool(np.any(model.ambiguous(comp))),
                           model=model, names=names)


# ---------------------------------------------------------------- cycles
def cycle_bounds(time, cycle_time):
    """(k, start, end) for every complete cycle in the run."""
    n = int(np.floor(time[-1] / cycle_time + 1e-9))
    return [(k, k * cycle_time, (k + 1) * cycle_time) for k in range(n)]


def _window(time, a, b):
    """Points of cycle [a, b). The result keeps the state after an index at
    the index time, so the point at ``a`` is this cycle's first (a chamber
    as it arrives) and the point at ``b`` is the next cycle's."""
    tol = 1e-9 * max(b - a, 1.0)
    return (time >= a - tol) & (time < b - tol)


def _cycle_mean(time, y, a, b):
    sel = _window(time, a, b) & ~np.isnan(y)
    if sel.sum() < 2:
        return np.nan
    t, v = time[sel], y[sel]
    return float(np.trapezoid(v, t) / (t[-1] - t[0]))


@dataclass
class Endpoint:
    cycle: int
    station: str
    kappa_start: float
    kappa_end: float
    t_endpoint: float | None       # s into the cycle; None: not reached
    surplus_fraction: float        # share of the station's wash after it


def wash_endpoints(traces, wash_station, wash_solvent, kappa_spec=None,
                   approach_tol=0.01):
    """Endpoint of ``wash_station`` in every cycle it holds a cake."""
    s = traces.station_names.index(wash_station)
    floor = traces.model.pure(wash_solvent)
    out = []
    for k, a, b in cycle_bounds(traces.time, traces.cycle_time):
        sel = _window(traces.time, a, b)
        t = traces.time[sel] - a
        y = traces.station_kappa[sel, s]
        ok = ~np.isnan(y)
        if ok.sum() < 3:
            continue
        t, y = t[ok], y[ok]
        start, end = float(y[0]), float(y[-1])
        target = (kappa_spec if kappa_spec is not None
                  else floor + approach_tol * (start - floor))
        hit = y <= target
        if hit.any():
            i = int(np.argmax(hit))
            if i == 0:
                t_end = float(t[0])
            else:   # linear crossing between the two points around it
                t_end = float(t[i - 1] + (target - y[i - 1])
                              * (t[i] - t[i - 1]) / (y[i] - y[i - 1]))
            surplus = 1.0 - t_end / traces.cycle_time
        else:
            t_end, surplus = None, 0.0
        out.append(Endpoint(k, wash_station, start, end, t_end, surplus))
    return out


def periodic_steady_state(traces, wash_station=None, rel_tol=1e-3, hold=2,
                          abs_tol=KAPPA_RESOLUTION):
    """First cycle from which every tracked quantity changes by less than
    ``rel_tol`` of its value plus ``abs_tol`` (the probe's resolution: near
    the wash solvent's floor a relative test only sees solver noise) cycle
    to cycle, for ``hold`` cycles running.

    Tracked: each receiver's cycle-mean conductivity, and (if given) the
    wash station's conductivity at the end of the cycle. Returns
    (cycle or None, {quantity: [value per cycle]})."""
    series = {}
    bounds = cycle_bounds(traces.time, traces.cycle_time)
    for r, y in traces.receivers.items():
        series[f"{r} mean"] = [_cycle_mean(traces.time, y, a, b)
                               for _, a, b in bounds]
    if wash_station is not None:
        s = traces.station_names.index(wash_station)
        vals = []
        for _, a, b in bounds:
            y = traces.station_kappa[_window(traces.time, a, b), s]
            y = y[~np.isnan(y)]
            vals.append(float(y[-1]) if y.size else np.nan)
        series[f"{wash_station} end"] = vals

    n = len(bounds)
    settled = np.ones(n, dtype=bool)
    settled[0] = False
    for vals in series.values():
        v = np.asarray(vals, dtype=float)
        for k in range(1, n):
            if np.isnan(v[k]) or np.isnan(v[k - 1]):
                settled[k] = False
                continue
            scale = max(abs(v[k]), abs(v[k - 1]))
            if abs(v[k] - v[k - 1]) > rel_tol * scale + abs_tol:
                settled[k] = False
    for k in range(1, n - hold + 1):
        if settled[k:k + hold].all():
            return bounds[k][0], series
    return None, series


def tank_steady_state(traces, band=0.02, rel_tol=1e-2, tail=0.1):
    """Settling of a reslurry tank's conductivity.

    Returns t_settle [s] (last time outside ``band`` of the total change
    around the final value; None if it never settles), whether the run
    itself had settled (the last ``tail`` of it moves < ``rel_tol`` of the
    final value), and the final kappa."""
    t, y = traces.time, traces.kappa
    final, initial = float(y[-1]), float(y[0])
    change = abs(final - initial)
    outside = np.nonzero(np.abs(y - final) > band * max(change, 1e-30))[0]
    if outside.size == 0:
        t_settle = float(t[0])
    elif outside[-1] + 1 < len(t):
        t_settle = float(t[outside[-1] + 1])
    else:
        t_settle = None
    tail_sel = t >= t[-1] - tail * (t[-1] - t[0])
    moved = float(np.ptp(y[tail_sel]))
    return SimpleNamespace(t_settle=t_settle, final=final, initial=initial,
                           settled=moved <= rel_tol * max(abs(final), 1e-30),
                           tail_move=moved)


# ---------------------------------------------------------------- cake link
def cake_records(carousel) -> list:
    """Each discharged cake as (cycle, liquid kg per species, solids kg)."""
    out = []
    for rec in carousel.cycle_log:
        solids = float(carousel.cake.solids_per_area(
            rec["discharged_crystals"]))
        out.append((int(rec["cycle"]),
                    np.asarray(rec["discharged_liquid"], dtype=float),
                    solids))
    return out


def cake_rows(names, records, impurities, water=WATER):
    """Each discharged cake: kg of water (B) and of ``impurities`` per kg
    of dry solids, and its LOD, by the cycle it was discharged at."""
    names = list(names)
    jw = names.index(water) if water in names else None
    ji = [names.index(n) for n in impurities if n in names and n != water]
    rows = []
    for cycle, liquid, solids in records:
        if solids <= 0:
            continue
        rows.append(SimpleNamespace(
            cycle=int(cycle), solids=solids,
            water_per_solid=(liquid[jw] / solids) if jw is not None else 0.0,
            impurity_per_solid=float(liquid[ji].sum() / solids),
            lod=float(liquid.sum() / (liquid.sum() + solids))))
    return rows


def cake_by_cycle(carousel, impurities, water=WATER):
    """``cake_rows`` of a solved carousel."""
    return cake_rows(carousel.Phases.name_species, cake_records(carousel),
                     impurities, water)
