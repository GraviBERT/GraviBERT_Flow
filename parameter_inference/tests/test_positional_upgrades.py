"""Tests for end-aligned PE and the RoPE encoder stack.

Plain-python test file (same convention as test_bucket_sampler.py):

    cd parameter_inference && python3 tests/test_positional_upgrades.py

Covers: (a) end-aligned slicing across window lengths, (b) RoPE shift
invariance + unrotated CLS, (c) state-dict key parity with
nn.TransformerEncoder, (d) freeze mixin on the swapped modules, (e) pe-less
save path, (f) forward smoke at all length classes, (g) numerical equivalence
with nn.TransformerEncoder when the rotation is neutralized.

Set RUN_FULL_SMOKE=1 to also run (f) at the real v4 lengths (16384/32768/65536).
"""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.config import Config  # noqa: E402
from encoder_layer.encoder import RoPETransformerEncoder  # noqa: E402
from models.encoder_transformer import (  # noqa: E402
    GraviBERT,
    GraviBERTFlow,
    GWPretrainer,
    strip_stale_pe,
)
from positional_encodings.encodings import (  # noqa: E402
    EndAlignedPositionalEncoding,
    NullPositionalEncoding,
    PositionalEncoding,
)
from trainer.pretrainer import collect_shared_weights  # noqa: E402

D_MODEL = 32
N_HEADS = 2
NUM_LAYERS = 2
DIM_FF = 64
LENGTH_CLASSES = [512, 1024, 2048]


def _tiny_config(encoding):
    cfg = Config()
    cfg.dataset.t_samples = LENGTH_CLASSES[-1]
    cfg.dataset.t_samples_max = LENGTH_CLASSES[-1]
    cfg.dataset.length_classes = list(LENGTH_CLASSES)
    cfg.dataset.pretrained = False
    cfg.wandb.hyperparameters.update(
        {
            "encoding": encoding,
            "d_model": D_MODEL,
            "n_heads": N_HEADS,
            "num_layers": NUM_LAYERS,
            "dim_feedforward": DIM_FF,
            "dropout": 0.0,
            "out_dim": 4,
            "num_transforms": 2,
            "num_bins": 4,
            "context_dim": 16,
            "flow_hidden_dims": [16, 16],
            "conditioning_hidden_dims": [16, 16],
        }
    )
    return cfg


def _rope_encoder(max_content=256, dropout=0.0):
    return RoPETransformerEncoder(
        NUM_LAYERS, D_MODEL, N_HEADS, DIM_FF, dropout, max_content
    ).eval()


def _nn_encoder(dropout=0.0):
    layer = nn.TransformerEncoderLayer(
        d_model=D_MODEL,
        nhead=N_HEADS,
        dim_feedforward=DIM_FF,
        dropout=dropout,
        activation="gelu",
        batch_first=True,
    )
    return nn.TransformerEncoder(encoder_layer=layer, num_layers=NUM_LAYERS).eval()


def test_end_aligned_slicing():
    max_content = 256
    pe = EndAlignedPositionalEncoding(D_MODEL, 1 + max_content).eval()

    outs = {}
    for L in (64, 128, 256):
        outs[L] = pe(torch.zeros(1, L + 1, D_MODEL), has_cls=True)

    # shared tail: the last k content rows agree across lengths
    k = 64
    for L in (128, 256):
        assert torch.equal(outs[64][:, 1:][:, -k:], outs[L][:, 1:][:, -k:]), (
            f"tail rows differ between L=64 and L={L}"
        )
    # CLS row is length-independent and equal to table row 0
    for L in (128, 256):
        assert torch.equal(outs[64][:, 0], outs[L][:, 0])
    assert torch.equal(outs[64][0, 0], pe.pe[0, 0])

    # no-CLS forward assigns the same content rows as the CLS forward
    L = 128
    no_cls = pe(torch.zeros(1, L, D_MODEL), has_cls=False)
    with_cls = pe(torch.zeros(1, L + 1, D_MODEL), has_cls=True)
    assert torch.equal(no_cls, with_cls[:, 1:]), "pretrain/finetune row mismatch"

    # oversized content fails loudly
    try:
        pe(torch.zeros(1, max_content + 2, D_MODEL), has_cls=True)
        raise AssertionError("expected ValueError for oversized content")
    except ValueError:
        pass
    print("  PASS end-aligned slicing")


def test_rope_shift_invariance():
    torch.manual_seed(0)
    enc = _rope_encoder(max_content=256)
    x = torch.randn(1, 100, D_MODEL)

    # content-only attention is exactly shift-invariant (relative positions)
    base = enc(x, num_prefix_tokens=0, pos_offset=0)
    shifted = enc(x, num_prefix_tokens=0, pos_offset=7)
    assert torch.allclose(base, shifted, atol=1e-5), "content not shift-invariant"

    # default offset end-aligns content to the cache tail: the unrotated CLS
    # (a position-0 query) then sees the merger tail at class-independent
    # positions. Default must equal the explicit end-aligned offset and
    # differ from start-aligned offset 0.
    x_cls = torch.cat((torch.randn(1, 1, D_MODEL), x), dim=1)
    default = enc(x_cls, num_prefix_tokens=1)
    end_aligned = enc(x_cls, num_prefix_tokens=1, pos_offset=256 - 100)
    start_aligned = enc(x_cls, num_prefix_tokens=1, pos_offset=0)
    assert torch.allclose(default, end_aligned, atol=1e-6), "default not end-aligned"
    assert not torch.allclose(default[:, 0], start_aligned[:, 0], atol=1e-6), (
        "CLS readout insensitive to content positions - rotation not applied?"
    )

    # attn_mask is rejected (it would leave the fused SDPA path)
    try:
        enc(x, mask=torch.zeros(100, 100, dtype=torch.bool))
        raise AssertionError("expected ValueError for attn_mask")
    except ValueError:
        pass
    print("  PASS RoPE shift invariance + end-aligned default")


def test_state_dict_parity():
    rope, ref = _rope_encoder(), _nn_encoder()
    rope_sd, ref_sd = rope.state_dict(), ref.state_dict()
    assert set(rope_sd) == set(ref_sd), (
        f"key mismatch: only-rope={set(rope_sd) - set(ref_sd)}, "
        f"only-nn={set(ref_sd) - set(rope_sd)}"
    )
    for key in ref_sd:
        assert rope_sd[key].shape == ref_sd[key].shape, f"shape mismatch at {key}"
    rope.load_state_dict(ref_sd, strict=True)
    ref.load_state_dict(rope.state_dict(), strict=True)
    print("  PASS state-dict parity with nn.TransformerEncoder")


def test_freeze_mixin():
    model = GraviBERT(_tiny_config("rope"), "cpu")
    model.freeze_encoder()
    for attr in ("feature_extractor", "projection", "transformer_encoder", "pos_encoder"):
        for p in getattr(model, attr).parameters():
            assert not p.requires_grad, f"{attr} param still trainable"
    assert not model.cls_token.requires_grad
    model.train()
    for attr in ("feature_extractor", "projection", "transformer_encoder"):
        assert not getattr(model, attr).training, f"{attr} left eval() by train()"
    print("  PASS freeze mixin on RoPE model")


def test_shared_weights_save():
    rope_model = GraviBERT(_tiny_config("rope"), "cpu")
    shared = collect_shared_weights(rope_model, is_contrastive=False)
    assert "pos_encoder.pe" not in shared
    assert shared["encoding"] == "rope"
    assert shared["rope_base"] == 160000.0
    assert set(shared) == {
        "feature_extractor", "projection", "transformer_encoder",
        "encoding", "rope_base",
    }

    sin_model = GraviBERT(_tiny_config("sinusoidal"), "cpu")
    shared = collect_shared_weights(sin_model, is_contrastive=True)
    assert "pos_encoder.pe" in shared and "cls_token" in shared
    assert shared["encoding"] == "sinusoidal"
    assert "rope_base" not in shared

    for enc in ("sinusoidal_end", "none"):
        assert collect_shared_weights(
            GraviBERT(_tiny_config(enc), "cpu"), is_contrastive=False
        )["encoding"] == enc
    print("  PASS collect_shared_weights: pe handling + encoding tag")


def test_forward_smoke():
    lengths = list(LENGTH_CLASSES)
    if os.environ.get("RUN_FULL_SMOKE") == "1":
        lengths = [16384, 32768, 65536]

    for encoding in ("sinusoidal_end", "rope", "none"):
        cfg = _tiny_config(encoding)
        cfg.dataset.t_samples = lengths[-1]
        cfg.dataset.t_samples_max = lengths[-1]
        cfg.dataset.length_classes = list(lengths)

        flow = GraviBERTFlow(cfg, "cpu").eval()
        for L in lengths:
            x = torch.randn(2, L)
            with torch.no_grad():
                pooled = flow.forward_features(x)
                assert pooled.shape == (2, D_MODEL)
                mask = torch.ones(2, L, dtype=torch.bool)
                pooled_m = flow.forward_features(x, src_key_padding_mask=mask)
                assert torch.allclose(pooled, pooled_m, atol=1e-5), (
                    f"all-real mask changed output ({encoding}, L={L})"
                )

        pretrainer = GWPretrainer(GraviBERT(cfg, "cpu"), torch.device("cpu")).eval()
        for L in lengths:
            x = torch.randn(2, L)
            masked = x.clone()
            pad = torch.ones(2, L, dtype=torch.bool)
            loss_mask = torch.zeros(2, L, dtype=torch.bool)
            loss_mask[:, L // 4 : L // 2] = True
            with torch.no_grad():
                loss = pretrainer(x, masked, pad, loss_mask)
            assert torch.isfinite(loss).all(), f"pretrain loss not finite ({encoding})"
        print(f"  PASS forward smoke ({encoding}, lengths {lengths})")


def test_numerical_equivalence():
    torch.manual_seed(1)
    rope, ref = _rope_encoder(), _nn_encoder()
    rope.load_state_dict(ref.state_dict(), strict=True)
    # Neutralize the rotation: cos=1, sin=0 makes rotate-half the identity
    # (base->inf does NOT: the i=0 frequency is base**0 == 1).
    rope.rope_cos.fill_(1.0)
    rope.rope_sin.zero_()

    x = torch.randn(2, 50, D_MODEL, requires_grad=True)  # defeat the nn fast path
    out_rope = rope(x, num_prefix_tokens=0)
    out_ref = ref(x)
    assert torch.allclose(out_rope, out_ref, atol=1e-5), (
        f"max diff {(out_rope - out_ref).abs().max().item():.2e}"
    )

    pad = torch.zeros(2, 50, dtype=torch.bool)
    pad[:, -5:] = True
    out_rope = rope(x, src_key_padding_mask=pad, num_prefix_tokens=0)
    out_ref = ref(x, src_key_padding_mask=pad)
    assert torch.allclose(out_rope[:, :-5], out_ref[:, :-5], atol=1e-4), (
        "masked outputs diverge on real tokens"
    )
    print("  PASS numerical equivalence vs nn.TransformerEncoder")


def test_checkpoint_round_trip():
    cfg_sin = _tiny_config("sinusoidal")
    cfg_rope = _tiny_config("rope")
    m_sin = GraviBERTFlow(cfg_sin, "cpu")
    m_rope = GraviBERTFlow(cfg_rope, "cpu")
    m_rope.load_state_dict(strip_stale_pe(m_sin.state_dict()), strict=True)
    m_sin.load_state_dict(strip_stale_pe(m_rope.state_dict()), strict=True)
    print("  PASS checkpoint round-trip sinusoidal <-> rope")


def main():
    print("test_positional_upgrades:")
    test_end_aligned_slicing()
    test_rope_shift_invariance()
    test_state_dict_parity()
    test_freeze_mixin()
    test_shared_weights_save()
    test_forward_smoke()
    test_numerical_equivalence()
    test_checkpoint_round_trip()
    print("all cases passed")


if __name__ == "__main__":
    main()
