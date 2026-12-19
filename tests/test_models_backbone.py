import os
import subprocess
import sys

import torch

from vla_ft_lab.models.backbone import TinyVLM


def test_tinyvlm_feature_shape_and_n_params():
    m = TinyVLM(feat_dim=16)
    feat = m(torch.rand(2, 3, 32, 32), torch.randint(1, 100, (2, 7)))
    assert feat.shape == (2, 16)
    assert m.n_params == sum(p.numel() for p in m.parameters()) > 0


def test_tinyvlm_uses_tokens_and_is_deterministic():
    torch.manual_seed(0)
    m = TinyVLM(feat_dim=16).eval()
    img = torch.rand(1, 3, 32, 32)
    a = m(img, torch.tensor([[1, 2, 3]]))
    b = m(img, torch.tensor([[4, 5, 6]]))
    assert not torch.allclose(a, b)
    assert torch.equal(a, m(img, torch.tensor([[1, 2, 3]])))


def test_importing_backbone_does_not_import_transformers():
    # Run in a subprocess so other tests in this process cannot pollute sys.modules.
    code = "import sys; import vla_ft_lab.models.backbone; assert 'transformers' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True, env={**os.environ, "PYTHONPATH": "src"})
