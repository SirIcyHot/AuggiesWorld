"""Fast checks of wash_sweep's helpers (no solve)."""

from types import SimpleNamespace as NS

from PharmaPy import xp as np  # JAX sandbox: numpy outside a trace
import pytest

import wash_sweep as ws


def rows_exp(k=5.0):
    """r = exp(-k u) at wash multipliers u, as (u, run) rows."""
    return [(u, NS(wash_flow=u * 1e-3, r_end=float(np.exp(-k * u)),
                   t_spec=100.0 / u)) for u in ws.WASH_MULT]


def test_recommend_interpolates_in_log():
    rec = ws.recommend(rows_exp(), spec=0.01, base_flow=1e-3)
    u = np.log(ws.MARGIN / 0.01) / 5.0          # exp(-5u) = 0.005
    assert rec.wash_flow == pytest.approx(u * 1e-3, rel=1e-6)
    assert rec.saving == pytest.approx(1 - u, rel=1e-6)


def test_recommend_none_when_unreachable():
    assert ws.recommend(rows_exp(k=0.1), spec=1e-6, base_flow=1e-3) is None


def test_gains_at_base():
    rows = rows_exp()
    # d ln r / d ln u = -k u at u = 1, from the 0.8 / 1.4 neighbours.
    g = ws.log_gain(rows, "r_end", 1.0)
    assert g == pytest.approx(-5.0 * (1.4 - 0.8) / np.log(1.4 / 0.8),
                              rel=1e-9)
    assert ws.slope(rows, "t_spec", 1.0) == pytest.approx(
        (100 / 1.4 - 100 / 0.8) / 0.6)


def test_every_handle_includes_its_base():
    jobs = ws.all_jobs()
    for unit in ws.CAROUSELS:
        assert f"{unit}__base" in jobs
        for handle, (_, _, _, units) in ws.HANDLES.items():
            if unit in units:
                names = [ws.job_name(unit, handle, v)
                         for v in ws.HANDLES[handle][0]]
                assert f"{unit}__base" in names, handle
