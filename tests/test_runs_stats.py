import numpy as np
import pytest

from vla_ft_lab.runs.stats import bootstrap_ci


def test_bootstrap_ci_is_deterministic_and_brackets_mean():
    x = np.random.default_rng(1).normal(2.0, 0.5, size=30)
    lo, hi = bootstrap_ci(x, seed=0)
    assert (lo, hi) == bootstrap_ci(x, seed=0)
    assert lo < x.mean() < hi


def test_bootstrap_ci_constant_values_collapse():
    assert bootstrap_ci([0.3, 0.3, 0.3]) == pytest.approx((0.3, 0.3))


def test_bootstrap_ci_rejects_empty():
    with pytest.raises(ValueError):
        bootstrap_ci([])
