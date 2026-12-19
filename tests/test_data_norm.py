import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vla_ft_lab.data.fixture import fixture_actions, make_fixture  # noqa: E402
from vla_ft_lab.data.lerobot import fit_stats  # noqa: E402
from vla_ft_lab.data.norm import NormStats, safe_std  # noqa: E402


def test_safe_std_maps_zero_variance_to_one():
    assert safe_std(np.array([0.0, 2.0])).tolist() == [1.0, 2.0]


def test_normstats_dict_roundtrip():
    s = NormStats([1.0], [2.0], [0.5], [0.25])
    assert NormStats.from_dict(s.to_dict()) == s


def test_fit_stats_uses_only_train_episodes(tmp_path):
    root = make_fixture(tmp_path)  # lengths (12, 10, 14)
    s = fit_stats(root, train_eps=[0, 2])
    a = np.concatenate([fixture_actions(0, 12, 6), fixture_actions(2, 14, 6)])
    np.testing.assert_allclose(s.action_mean, a.mean(0), rtol=1e-5)
    np.testing.assert_allclose(s.action_std, a.std(0), rtol=1e-5)
    all_eps = np.concatenate([fixture_actions(e, L, 6) for e, L in enumerate((12, 10, 14))])
    assert not np.allclose(s.action_mean, all_eps.mean(0))  # episode 1 really excluded
