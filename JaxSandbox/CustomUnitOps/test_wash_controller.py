"""Tests for wash_controller.py on synthetic plants (no PharmaPy solve)."""

from PharmaPy import xp as np  # JAX sandbox: numpy outside a trace
import pytest

import conductivity as cd
import wash_controller as wc

NAMES = tuple("ABCDEFGHIJKL")


def plant(u, c=200.0, g=-0.85):
    """Endpoint time of a static plant t = c u^g (u in x base)."""
    return c * u ** g


@pytest.mark.parametrize("mismatch", [0.5, 1.0, 2.0, 3.5])
def test_converges_with_gain_mismatch(mismatch):
    ctrl = wc.RunToRunWash(t_sp=225.0, gain=-0.85 * mismatch, lam=0.5)
    u = 1.0
    for _ in range(60):
        u = ctrl.update(u, plant(u))
    assert plant(u) == pytest.approx(225.0, rel=1e-3)


def test_unstable_beyond_four_times_gain_error():
    # lam g_true / g = 2.5 > 2: the error grows until the limits catch it,
    # then it bangs between them and never settles.
    ctrl = wc.RunToRunWash(t_sp=225.0, gain=-0.85 / 5, lam=0.5,
                           u_min=0.01, u_max=100.0)
    u = 1.0
    errs = []
    for _ in range(40):
        u = ctrl.update(u, plant(u))
        errs.append(abs(np.log(plant(u) / 225.0)))
    assert min(errs[-10:]) > 1.0


def test_clamp_and_missing_measurement():
    ctrl = wc.RunToRunWash(t_sp=225.0, gain=-0.85, u_min=0.5, u_max=2.0)
    assert ctrl.update(1.0, 1e6) == 2.0          # far too slow: max wash
    assert ctrl.update(1.0, 1e-3) == 0.5         # far too fast: min wash
    assert ctrl.update(1.3, None) == 1.3


def stage_arrays(tau, kappa0, T=300.0, n=61):
    """One wash station decaying exponentially to pure B, as the arrays
    ``wash_monitor.traces_from_arrays`` reads, composition built so that
    kappa follows kappa0 * exp(-t/tau) closely."""
    model = cd.ConductivityModel(NAMES)
    t = np.linspace(0, T, n)
    # Bisect for the A share that gives each kappa (monotone at low A).
    def comp_for(k):
        lo, hi = 0.0, 0.2
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            w = np.zeros(len(NAMES))
            w[0], w[1] = mid, 1 - mid
            lo, hi = (mid, hi) if model.kappa25(w) < k else (lo, mid)
        return w
    kap = model.background + (kappa0 - model.background) * np.exp(-t / tau)
    liquid = np.array([comp_for(k) for k in kap])[:, None, :]
    arr = {"names": np.array(NAMES), "time": t,
           "station_names": np.array(["wash 1"]), "cycle_time": T,
           "area": 1.0, "station_liquid": liquid,
           "flux": np.ones((n, 1)), "temp": np.full((n, 1), 298.15),
           "receivers": np.array([], dtype=str)}
    return model, arr, kap


def test_endpoint_crossing_inside_the_stage():
    model, arr, kap = stage_arrays(tau=30.0, kappa0=1.0)
    th = 1e-2
    probe = wc.EndpointProbe(model, "wash 1", "B", th, probe_tau=1e-9)
    t, reached = probe.endpoint(arr, 300.0)
    assert reached
    assert t == pytest.approx(30.0 * np.log((1.0 - model.background)
                                            / (th - model.background)),
                              rel=0.03)


def test_endpoint_extrapolated_past_the_stage():
    model, arr, _ = stage_arrays(tau=200.0, kappa0=1.0)
    th = 1e-2
    probe = wc.EndpointProbe(model, "wash 1", "B", th, probe_tau=1e-9)
    t, reached = probe.endpoint(arr, 300.0)
    assert not reached
    expect = 200.0 * np.log((1.0 - model.background)
                            / (th - model.background))
    assert t == pytest.approx(expect, rel=0.05)
