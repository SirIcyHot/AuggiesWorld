"""recycles.py on the right-hand-side path.

The JAX sandbox made the base flowsheet traceable but never touched
recycles.py, because it never ran a recycle on a traced backend. These
functions run inside every right-hand-side evaluation of a recycle
flowsheet, so a Python branch or a boolean mask in one of them stops
the whole model from compiling.

The rewrites must not move a number: a recycle run takes hours, so a
regression here would not be caught by running one.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

FLOWSHEET = Path(__file__).resolve().parents[2] / "Project work" / "Flowsheet"
if str(FLOWSHEET) not in sys.path:
    sys.path.insert(0, str(FLOWSHEET))

recycles = pytest.importorskip("recycles")


def reference_share(filtrate_j, target_j, fraction):
    """What recycle_share did before it had to be traceable."""
    filtrate_j = np.maximum(np.asarray(filtrate_j, dtype=float), 0.0)
    target_j = np.asarray(target_j, dtype=float)
    over = (target_j > 0.0) & (fraction * filtrate_j > target_j)
    if not over.any():
        return float(fraction)
    return float(np.min(target_j[over] / filtrate_j[over]))


def reference_temp(parts):
    masses = [float(np.sum(m)) for _, m in parts]
    total = sum(masses)
    if total <= 0.0:
        return float(parts[0][0])
    return sum(float(t) * m for (t, _), m in zip(parts, masses)) / total


def test_recycle_share_matches_the_branching_version_exactly():
    rng = np.random.default_rng(20261229)
    for _ in range(3000):
        n = int(rng.integers(2, 9))
        scale = rng.choice([1e-6, 1.0, 1e3])
        filtrate = np.where(rng.random(n) < 0.3, 0.0, rng.random(n) * scale)
        target = np.where(rng.random(n) < 0.3, 0.0, rng.random(n) * scale)
        fraction = float(rng.choice([0.0, 0.25, 1.0, rng.random()]))
        mine = float(recycles.recycle_share(filtrate, target, fraction))
        theirs = reference_share(filtrate, target, fraction)
        assert mine == theirs, (filtrate, target, fraction, mine, theirs)


def test_mixed_temp_matches_the_branching_version_exactly():
    """as_float, not float: outside a trace it converts exactly as
    float() did, so the arithmetic is bit-for-bit what it was. Plain
    numpy scalars reassociate the sum and cost a ULP."""
    rng = np.random.default_rng(1)
    for _ in range(3000):
        n = int(rng.integers(2, 9))
        parts = [(float(rng.uniform(250.0, 400.0)),
                  np.zeros(n) if rng.random() < 0.35 else rng.random(n))
                 for _ in range(int(rng.integers(1, 4)))]
        assert float(recycles.mixed_temp(parts)) == reference_temp(parts)


def test_nothing_over_the_target_keeps_the_whole_fraction():
    share = recycles.recycle_share(np.array([1.0, 1.0]),
                                   np.array([5.0, 5.0]), 0.5)
    assert float(share) == 0.5


def test_a_species_over_the_target_lowers_the_share():
    # B's target is 0.5 but a full recycle would bring 2.0
    share = recycles.recycle_share(np.array([1.0, 2.0]),
                                   np.array([5.0, 0.5]), 1.0)
    assert float(share) == pytest.approx(0.25)


def test_an_empty_filtrate_does_not_divide_by_zero():
    share = recycles.recycle_share(np.zeros(3), np.ones(3), 1.0)
    assert np.isfinite(float(share)) and float(share) == 1.0


def test_no_boolean_mask_indexing_on_the_hot_path():
    """target_j[over] has a length that depends on the values, which no
    trace can record."""
    import inspect

    # Strip comments: the explanation names the thing it removed.
    body = "\n".join(line.split("#")[0] for line
                     in inspect.getsource(recycles.recycle_share).splitlines())
    assert "target_j[over]" not in body
    assert "over.any()" not in body
    assert "np.where(over" in body


def test_the_split_log_is_skipped_while_tracing():
    """A trace runs once on symbols that are not a time step; recording
    those would put tracers in the log and plot nonsense."""
    import inspect

    body = inspect.getsource(recycles.RecycleFeed.evaluate_inputs)
    assert "np.is_traced(" in body
    assert "self.share_log.append" in body
