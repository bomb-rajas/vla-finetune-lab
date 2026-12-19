import math

import numpy as np
import torch

from vla_ft_lab.runs.trainer import batch_indices, masked_sq_err, step_seed


def test_masked_sq_err_ignores_padded_dims():
    pred = torch.zeros(1, 2, 14)
    gt = torch.zeros(1, 2, 14)
    gt[0, :, 0] = 1.0      # real dim, error 1 at both steps
    gt[0, :, 10] = 5.0     # padded dim, must not count
    mask = torch.zeros(1, 14, dtype=torch.bool)
    mask[0, :6] = True
    se, n = masked_sq_err(pred, gt, mask)
    assert se.item() == 2.0 and n.item() == 12.0  # n = H * real dims


def test_pooled_rmse_matches_formula():
    torch.manual_seed(0)
    pred, gt = torch.randn(3, 4, 14), torch.randn(3, 4, 14)
    mask = torch.ones(3, 14, dtype=torch.bool)
    se, n = masked_sq_err(pred, gt, mask)
    expected = math.sqrt(((pred - gt) ** 2).sum().item() / (3 * 4 * 14))
    assert math.isclose(math.sqrt(se.sum().item() / n.sum().item()), expected, rel_tol=1e-6)


def test_step_seed_is_pure():
    assert step_seed(3, 7) == 3 * 100003 + 7
    a = batch_indices(0, 5, 100, 8)
    b = batch_indices(0, 5, 100, 8)
    assert (a == b).all() and a.shape == (8,)
    assert (a != batch_indices(0, 6, 100, 8)).any()


def test_batch_indices_with_probs_only_picks_supported_windows():
    probs = np.zeros(10)
    probs[3] = 1.0
    assert (batch_indices(0, 1, 10, 6, probs) == 3).all()
