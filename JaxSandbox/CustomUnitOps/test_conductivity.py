"""Tests for conductivity.py and the detectors of wash_monitor.py (fast,
no PharmaPy solve)."""

from types import SimpleNamespace

from PharmaPy import xp as np  # JAX sandbox: numpy outside a trace
import pytest

import conductivity as cd
import wash_monitor as wm

NAMES = tuple("ABCDEFGHIJKL")


@pytest.fixture
def model():
    return cd.ConductivityModel(NAMES)


def frac(**w):
    out = np.zeros(len(NAMES))
    for name, value in w.items():
        out[NAMES.index(name)] = value
    return out / out.sum()


def test_non_ionic_liquid_reads_background(model):
    for solvent in ("B", "H", "G"):
        assert model.pure(solvent) == pytest.approx(model.background)


def test_ions_need_water(model):
    wet = model.kappa25(frac(A=0.1, B=0.9))
    dry = model.kappa25(frac(A=0.1, H=0.9))
    assert wet > 100 * dry


def test_kappa_rises_then_falls_with_concentration(model):
    w = np.linspace(0.005, 0.9, 200)
    k = np.array([model.kappa25(frac(A=x, B=1 - x)) for x in w])
    i = int(np.argmax(k))
    assert 0 < i < len(w) - 1          # a peak inside the range
    assert model.ambiguous(frac(A=w[-1], B=1 - w[-1]))
    assert not model.ambiguous(frac(A=0.01, B=0.99))


def test_dilute_limit_is_lambda0(model):
    c = 1e-6
    w_a = c * cd.database()["A"][0] / 997.0          # ~ mol/L in water
    k = model.kappa25(frac(A=w_a, B=1 - w_a)) - model.background
    lam = k / (0.1 * model.molarity(frac(A=w_a, B=1 - w_a))[0])
    alpha = model.dissociation(1 - w_a)[0]
    assert lam == pytest.approx(cd.DEFAULT_IONS["A"].lambda0 * alpha,
                                rel=1e-2)


def test_temperature_compensation_round_trip(model):
    k25, raw = model.kappa(frac(A=0.05, B=0.95), temp=308.15)
    assert raw == pytest.approx(k25 * (1 + model.temp_coeff * 10))


def test_mass_fractions_need_not_be_normalised(model):
    w = frac(A=0.1, B=0.9)
    assert model.kappa25(3 * w) == pytest.approx(model.kappa25(w))


def test_vectorised_over_time_and_stations(model):
    w = np.tile(frac(A=0.1, B=0.9), (5, 3, 1))
    assert model.kappa25(w).shape == (5, 3)


# ---------------------------------------------------------------- detectors
def synthetic_traces(model, cycles=6, T=100.0, tau=10.0, start=1.0):
    """One wash station whose kappa decays exponentially every cycle."""
    t = np.concatenate([k * T + np.linspace(0, T, 51)[:-1]
                        for k in range(cycles)] + [[cycles * T]])
    floor = model.pure("B")
    y = floor + (start - floor) * np.exp(-(t % T) / tau)
    return SimpleNamespace(time=t, station_names=["wash 1"],
                           station_kappa=y[:, None], receivers={"r": y},
                           model=model, cycle_time=T), floor


def test_endpoint_matches_exponential(model):
    traces, floor = synthetic_traces(model)
    eps = wm.wash_endpoints(traces, "wash 1", "B", approach_tol=0.01)
    assert len(eps) == 6
    expect = 10.0 * np.log(100)                       # tau ln(1/tol)
    for e in eps:
        assert e.t_endpoint == pytest.approx(expect, rel=0.03)
        assert e.surplus_fraction == pytest.approx(1 - expect / 100, rel=0.05)


def test_endpoint_with_spec_and_not_reached(model):
    traces, _ = synthetic_traces(model)
    e = wm.wash_endpoints(traces, "wash 1", "B", kappa_spec=0.5)[0]
    assert e.t_endpoint == pytest.approx(10 * np.log(2), rel=0.05)
    e = wm.wash_endpoints(traces, "wash 1", "B", kappa_spec=1e-9)[0]
    assert e.t_endpoint is None and e.surplus_fraction == 0.0


def test_periodic_steady_state(model):
    traces, _ = synthetic_traces(model)
    cycle, series = wm.periodic_steady_state(traces, "wash 1")
    assert cycle == 1                     # identical cycles: steady at once
    # A start-up ramp delays it.
    ramp = np.minimum(traces.time / 300.0, 1.0)
    traces.receivers = {"r": traces.receivers["r"] * ramp}
    cycle, _ = wm.periodic_steady_state(traces)
    assert cycle == 4


def test_tank_settling():
    t = np.linspace(0, 10000, 1001)
    y = 2.0 * (1 - np.exp(-t / 1000))
    s = wm.tank_steady_state(SimpleNamespace(time=t, kappa=y), band=0.02)
    # Within 2 % of the *final* value's change: exp(-t/1000) ~ 0.02 + e^-10
    assert s.t_settle == pytest.approx(1000 * np.log(1 / 0.02), rel=0.02)
    assert s.settled


def test_probe_lag_and_hold():
    t = np.linspace(0, 100, 1001)
    u = np.where(t < 50, 0.0, 1.0)
    y = wm.probe(t, u, tau=5.0)
    assert y[np.searchsorted(t, 55.0)] == pytest.approx(1 - np.exp(-1),
                                                        abs=0.02)
    u2 = u.copy()
    u2[600:] = np.nan                      # no flow: hold the last reading
    y2 = wm.probe(t, u2, tau=5.0)
    assert np.all(y2[600:] == y2[599])
