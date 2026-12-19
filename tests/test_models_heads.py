import torch
from torch import nn

from vla_ft_lab.models.heads import D_MAX, FlowHead, L2Head

H, F, E, B = 5, 8, 4, 3


def _mask(b=B, n=6):
    m = torch.zeros(b, D_MAX, dtype=torch.bool)
    m[:, :n] = True
    return m


def _grads_on_masked_dims_are_zero(head, mask_row):
    dead = (~mask_row).nonzero().flatten()
    gx = head.net.x_enc.weight.grad.view(-1, H, D_MAX)  # input columns
    go = head.net.out[-1].weight.grad.view(H, D_MAX, -1)  # output rows
    gb = head.net.out[-1].bias.grad.view(H, D_MAX)
    assert torch.all(gx[:, :, dead] == 0)
    assert torch.all(go[:, dead, :] == 0)
    assert torch.all(gb[:, dead] == 0)


def test_flow_sample_shape():
    head = FlowHead(F, E, H)
    out = head.sample(torch.randn(B, F), torch.randn(B, E), _mask(), steps=16)
    assert out.shape == (B, H, D_MAX)
    assert torch.all(out[:, :, 6:] == 0)


def test_flow_masked_dims_get_zero_grad():
    torch.manual_seed(0)
    head = FlowHead(F, E, H)
    loss = head.loss(torch.randn(B, F), torch.randn(B, E), torch.randn(B, H, D_MAX),
                     _mask(), torch.zeros(B, dtype=torch.long))
    loss.backward()
    _grads_on_masked_dims_are_zero(head, _mask()[0])
    assert head.net.x_enc.weight.grad.view(-1, H, D_MAX)[:, :, :6].abs().sum() > 0  # live dims learn


# L2Head feeds zeros as x, so x_enc gets no gradient at all; only the output side is checked there.
def test_l2_masked_dims_get_zero_grad():
    torch.manual_seed(0)
    head = L2Head(F, E, H)
    loss = head.loss(torch.randn(B, F), torch.randn(B, E), torch.randn(B, H, D_MAX),
                     _mask(), torch.zeros(B, dtype=torch.long))
    loss.backward()
    _grads_on_masked_dims_are_zero(head, _mask()[0])


def test_l2_sample_shape_and_masked_zero():
    head = L2Head(F, E, H)
    out = head.sample(torch.randn(B, F), torch.randn(B, E), _mask())
    assert out.shape == (B, H, D_MAX)
    assert torch.all(out[:, :, 6:] == 0)


def test_same_seed_same_loss():
    feat, emb = torch.randn(B, F), torch.randn(B, E)
    act, ids = torch.randn(B, H, D_MAX), torch.zeros(B, dtype=torch.long)
    vals = []
    for _ in range(2):
        torch.manual_seed(123)
        head = FlowHead(F, E, H)
        vals.append(head.loss(feat, emb, act, _mask(), ids).item())
    assert vals[0] == vals[1]


def test_euler_sampler_exact_for_constant_velocity():
    class ConstVelocity(nn.Module):
        def __init__(self, v):
            super().__init__()
            self.v = v

        def forward(self, x, t, feat, emb, mask):
            return self.v.expand_as(x) * mask[:, None, :].to(x.dtype)

    torch.manual_seed(7)
    head = FlowHead(F, E, H)
    v = torch.randn(H, D_MAX)
    head.net = ConstVelocity(v)
    mask = _mask()
    m = mask[:, None, :].float()
    feat, emb = torch.randn(B, F), torch.randn(B, E)
    torch.manual_seed(7)
    x0 = torch.randn(B, H, D_MAX) * m  # same RNG draw the sampler makes first
    torch.manual_seed(7)
    out = head.sample(feat, emb, mask, steps=16)
    assert torch.allclose(out, x0 + v.expand(B, H, D_MAX) * m, atol=1e-6)
