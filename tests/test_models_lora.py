import pytest
import torch
from torch import nn

from vla_ft_lab.models.lora import LoRALinear, apply_lora, merge_lora, n_trainable


def _net():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(6, 10), nn.ReLU(), nn.Linear(10, 4))


def test_zero_init_matches_base_output():
    base = _net()
    x = torch.randn(5, 6)
    ref = base(x)
    apply_lora(base, r=2, alpha=4, target_names=("0", "2"))
    assert torch.allclose(base(x), ref, atol=1e-7)


def test_only_adapters_are_trainable():
    net = apply_lora(_net(), r=2, alpha=4, target_names=("0",))
    names = [n for n, p in net.named_parameters() if p.requires_grad]
    assert names and all("lora_" in n for n in names)


def test_trainable_count_is_rank_times_dims():
    net = apply_lora(_net(), r=3, alpha=6, target_names=("0", "2"))
    assert n_trainable(net) == 3 * (6 + 10) + 3 * (10 + 4)


def test_merge_equals_unmerged_output():
    net = apply_lora(_net(), r=2, alpha=4, target_names=("0", "2"))
    for m in net.modules():
        if isinstance(m, LoRALinear):
            nn.init.normal_(m.lora_B)  # make the adapter non-trivial
    x = torch.randn(5, 6)
    unmerged = net(x)
    merge_lora(net)
    assert torch.allclose(net(x), unmerged, atol=1e-5)
    assert all(m.merged for m in net.modules() if isinstance(m, LoRALinear))


def test_must_contain_restricts_wrapped_paths():
    net = nn.Module()
    net.text_model = nn.Module()
    net.vision_model = nn.Module()
    net.text_model.q_proj = nn.Linear(4, 4)
    net.vision_model.q_proj = nn.Linear(4, 4)
    apply_lora(net, r=1, alpha=1, target_names=("q_proj",), must_contain="text_model")
    assert [n for n, m in net.named_modules() if isinstance(m, LoRALinear)] == ["text_model.q_proj"]


def test_no_match_raises():
    with pytest.raises(ValueError, match="matched no Linear"):
        apply_lora(_net(), r=2, alpha=4, target_names=("nope",))
