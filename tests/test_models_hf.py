"""Offline HF path: a random-weight Idefics3 (SmolVLM architecture) built from config classes, no download."""
import pytest

pytest.importorskip("transformers")

import torch  # noqa: E402
from torch import nn  # noqa: E402

from stubs import make_tiny_idefics3_dir  # noqa: E402
from vla_ft_lab.models import HFBackbone, VLAPolicy, apply_lora, n_trainable, set_trainable  # noqa: E402
from vla_ft_lab.models.heads import D_MAX  # noqa: E402


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    return make_tiny_idefics3_dir(tmp_path_factory.mktemp("tiny_idefics3"))


@pytest.fixture
def backbone(model_dir):
    return HFBackbone(model_dir, None, image_size=64, max_len=16)


def _policy(backbone):
    torch.manual_seed(0)
    return VLAPolicy(backbone, n_embodiments=2, emb_dim=8, horizon=4, state_dim=3, head="flow", hidden=32)


def _cell(policy, lora, text_frozen, vision_frozen):
    if lora:
        apply_lora(policy.backbone, r=2, alpha=4, target_names=("q_proj", "v_proj"), must_contain="text_model")
    set_trainable(policy, vision=not vision_frozen, backbone=not lora and not text_frozen, lora=lora)
    return {n for n, p in policy.named_parameters() if p.requires_grad}


def test_feature_is_masked_mean_of_inner_model_without_lm_head(backbone):
    assert not hasattr(backbone.hf, "lm_head") and not any("lm_head" in n for n, _ in backbone.named_parameters())
    t = torch.stack([backbone.tokenize("pick the cube"), backbone.tokenize("place the red bin")])
    img = torch.rand(2, 3, 64, 64)
    feat = backbone(img, t)
    assert feat.shape == (2, backbone.feat_dim) == (2, 24)
    assert torch.isfinite(feat).all()
    with torch.no_grad():  # manual masked mean of last_hidden_state (pad id 0 is masked out)
        x = (torch.nn.functional.interpolate(img, size=(64, 64), mode="bilinear", align_corners=False)
             - backbone.mean) / backbone.std
        h = backbone.hf(input_ids=t, attention_mask=(t != backbone.pad_id).long(), pixel_values=x[:, None],
                        use_cache=False, return_dict=True).last_hidden_state
        m = (t != backbone.pad_id).float()[..., None]
        manual = (h * m).sum(1) / m.sum(1)
    assert torch.allclose(feat, manual, atol=1e-5)


def test_tokenize_expands_image_once_pads_and_caches(backbone):
    a = backbone.tokenize("pick the cube")
    assert backbone.tokenize("pick the cube") is a  # cached per task string
    assert a.shape == (16,) and a.dtype == torch.long
    assert int((a == backbone.hf.config.image_token_id).sum()) == backbone.n_img == 4
    n = int((a != backbone.pad_id).sum())
    assert torch.all(a[n:] == backbone.pad_id)


def test_image_size_must_match_image_tokens(model_dir):
    with pytest.raises(ValueError, match="image tokens"):
        HFBackbone(model_dir, None, image_size=128, max_len=16)


def test_head_only_cell_freezes_whole_backbone(backbone):
    trainable = _cell(_policy(backbone), lora=False, text_frozen=True, vision_frozen=True)
    assert trainable and all(n.startswith(("head.", "embodiment.")) for n in trainable)


def test_lora_cell_trains_only_text_qv_adapters(backbone):
    p = _policy(backbone)
    trainable = _cell(p, lora=True, text_frozen=False, vision_frozen=True)
    lora = {n for n in trainable if "lora_" in n}
    assert lora and all("text_model" in n and ("q_proj" in n or "v_proj" in n) for n in lora)
    assert all(n.startswith(("head.", "embodiment.")) or n in lora for n in trainable)
    # q and v per text layer, each 24->24 here: lora_A r*in + lora_B out*r = r*(in+out) = 2*48 = 96
    layers = backbone.hf.config.text_config.num_hidden_layers
    assert n_trainable(p.backbone) == layers * 2 * 2 * (24 + 24) == 384


def test_full_cell_trains_text_not_vision_or_connector(backbone):
    trainable = _cell(_policy(backbone), lora=False, text_frozen=False, vision_frozen=True)
    bb = {n for n in trainable if n.startswith("backbone.")}
    assert bb and all("text_model" in n for n in bb)


def test_vision_unfrozen_cell_trains_vision_and_connector_only(backbone):
    trainable = _cell(_policy(backbone), lora=False, text_frozen=True, vision_frozen=False)
    bb = {n for n in trainable if n.startswith("backbone.")}
    assert bb and all("vision" in n or "connector" in n for n in bb)


def test_vision_lora_stays_frozen_when_vision_frozen(backbone):
    # regression: without must_contain, q_proj/v_proj inside SigLIP get adapters; they must obey vision_frozen
    p = _policy(backbone)
    apply_lora(p.backbone, r=2, alpha=4, target_names=("q_proj", "v_proj"))
    set_trainable(p, vision=False, backbone=False, lora=True)
    vision_lora = [n for n, q in p.named_parameters() if "lora_" in n and "vision" in n]
    assert vision_lora and not any(dict(p.named_parameters())[n].requires_grad for n in vision_lora)
    assert any(q.requires_grad for n, q in p.named_parameters() if "lora_" in n and "text_model" in n)


def test_loss_and_act_run_through_hf_path(backbone):
    p = _policy(backbone)
    _cell(p, lora=True, text_frozen=False, vision_frozen=True)
    t = torch.stack([backbone.tokenize("pick the cube")] * 2)
    mask = torch.zeros(2, D_MAX, dtype=torch.bool)
    mask[:, :6] = True
    batch = {"image": torch.rand(2, 3, 64, 64), "state": torch.rand(2, 3), "tokens": t,
             "action": torch.randn(2, 4, D_MAX) * mask[:, None, :], "action_mask": mask,
             "embodiment_id": torch.tensor([0, 1])}
    loss = p.loss(batch)
    loss.backward()
    assert torch.isfinite(loss)
    assert p.act(batch, steps=2).shape == (2, 4, D_MAX)


def test_feature_cache_matches_uncached_and_fills_once(model_dir):
    img = torch.rand(3, 3, 64, 64)
    plain = HFBackbone(model_dir, "main", image_size=64)
    t = torch.stack([plain.tokenize("pick the cube")] * 3)
    cached = HFBackbone(model_dir, "main", image_size=64, feature_cache=True)
    cached.load_state_dict(plain.state_dict())
    keys = ["a|0|1", "a|0|2", "b|3|0"]
    with torch.no_grad():
        ref = plain(img, t)
        got = cached(img, t, keys)
        assert torch.allclose(got, ref, atol=1e-5)
        assert len(cached._feats) == 3
        again = cached(img, t, keys)  # all hits: no vision call
    assert torch.allclose(again, ref, atol=1e-5)


def test_optimizer_puts_connector_in_vision_group(model_dir):
    from vla_ft_lab.runs.config import RunConfig
    from vla_ft_lab.runs.trainer import build_optimizer
    p = VLAPolicy(HFBackbone(model_dir, "main", image_size=64), n_embodiments=2, emb_dim=4, horizon=2, state_dim=3)
    set_trainable(p, vision=True, backbone=False, lora=False)
    cfg = RunConfig(name="x", datasets=["d"], backbone="hf", lr=1e-3, lr_vision=1e-4)
    opt = build_optimizer(p, cfg)
    lrs = {id(q): g["lr"] for g in opt.param_groups for q in g["params"]}
    conn = [q for n, q in p.named_parameters() if "connector" in n and q.requires_grad]
    assert conn and all(lrs[id(q)] == 1e-4 for q in conn)
