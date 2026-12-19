import torch

from vla_ft_lab.models.backbone import TinyVLM
from vla_ft_lab.models.heads import D_MAX
from vla_ft_lab.models.lora import LoRALinear, apply_lora, n_trainable
from vla_ft_lab.models.policy import VLAPolicy, set_trainable

H, S, B = 4, 3, 2


def _batch():
    g = torch.Generator().manual_seed(0)
    mask = torch.zeros(B, D_MAX, dtype=torch.bool)
    mask[0, :6] = True  # 6-D embodiment
    mask[1, :14] = True  # 14-D embodiment
    return {
        "image": torch.rand(B, 3, 32, 32, generator=g),
        "state": torch.rand(B, S, generator=g),
        "action": torch.randn(B, H, D_MAX, generator=g) * mask[:, None, :],
        "action_mask": mask,
        "embodiment_id": torch.tensor([0, 1]),
        "tokens": torch.randint(1, 100, (B, 7), generator=g),
    }


def _policy(head):
    torch.manual_seed(0)
    return VLAPolicy(TinyVLM(feat_dim=16), n_embodiments=2, emb_dim=8, horizon=H,
                     state_dim=S, head=head, hidden=32)


def test_loss_is_finite_scalar_and_act_shape():
    for head in ("flow", "l2"):
        p = _policy(head)
        b = _batch()
        loss = p.loss(b)
        assert loss.dim() == 0 and torch.isfinite(loss)
        out = p.act(b)
        assert out.shape == (B, H, D_MAX)
        assert torch.all(out[0, :, 6:] == 0)


def test_same_seed_same_policy_loss():
    vals = []
    for _ in range(2):
        torch.manual_seed(5)
        vals.append(_policy("flow").loss(_batch()).item())
    assert vals[0] == vals[1]


def test_set_trainable_combinations():
    p = apply_lora(_policy("flow"), r=2, alpha=4, target_names=("proj",))
    set_trainable(p, vision=False, backbone=False, lora=True)
    names = [n for n, q in p.named_parameters() if q.requires_grad]
    assert names and all("lora_" in n or n.startswith(("head.", "embodiment.")) for n in names)
    set_trainable(p, vision=True, backbone=False, lora=False)
    trainable = {n for n, q in p.named_parameters() if q.requires_grad}
    assert trainable and all(n.startswith(("backbone.vision.", "head.", "embodiment.")) for n in trainable)
    set_trainable(p, vision=False, backbone=True, lora=False)
    assert any(n.startswith("backbone.proj.") for n, q in p.named_parameters() if q.requires_grad)
    assert not any(n.startswith("backbone.vision.") for n, q in p.named_parameters() if q.requires_grad)
    assert n_trainable(p) > 0


class _TwoLinearBackbone(torch.nn.Module):
    feat_dim = 4

    def __init__(self):
        super().__init__()
        self.vision = torch.nn.Linear(4, 4)
        self.text = torch.nn.Linear(4, 4)


def test_vision_lora_obeys_vision_flag():
    # regression: `lora_` used to be checked first, so vision adapters trained with vision_frozen
    p = VLAPolicy(_TwoLinearBackbone(), n_embodiments=2, emb_dim=4, horizon=2, state_dim=3)
    apply_lora(p.backbone, r=1, alpha=1, target_names=("vision", "text"))
    set_trainable(p, vision=False, backbone=False, lora=True)
    req = {n: q.requires_grad for n, q in p.named_parameters()}
    assert not req["backbone.vision.lora_A"] and not req["backbone.vision.lora_B"]
    assert req["backbone.text.lora_A"] and req["backbone.text.lora_B"]
    set_trainable(p, vision=True, backbone=False, lora=True)
    assert all(q.requires_grad for n, q in p.named_parameters() if n.startswith("backbone.vision.lora_"))


def test_act_k_equals_sequential_acts_and_runs_backbone_once():
    p, b = _policy("flow"), _batch()
    torch.manual_seed(7)
    seq = torch.stack([p.act(b, steps=4) for _ in range(3)])
    torch.manual_seed(7)
    calls = []
    p.backbone.register_forward_hook(lambda m, i, o: calls.append(1))
    out = p.act_k(b, 3, steps=4)
    assert out.shape == (3, B, H, D_MAX) and len(calls) == 1
    assert torch.equal(out, seq)
