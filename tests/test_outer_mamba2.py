import json
import pytest
import torch

from outer_mamba2 import HAS_TRITON_EMA, Separable2DSSDMixer, SwinOuterMamba2


def test_features_only_non_square_and_runtime_flag():
    x = torch.randn(1, 3, 256, 384)
    expected = [(1, 96, 64, 96), (1, 192, 32, 48), (1, 384, 16, 24), (1, 768, 8, 12)]

    m_fo = SwinOuterMamba2(num_classes=0, features_only=True, ssd_backend="dual").eval()
    with torch.no_grad():
        feats = m_fo(x)
    assert [tuple(f.shape) for f in feats] == expected

    m_cls = SwinOuterMamba2(num_classes=100, features_only=False, ssd_backend="dual").eval()
    with torch.no_grad():
        assert tuple(m_cls(x).shape) == (1, 100)
        assert [tuple(f.shape) for f in m_cls(x, features_only=True)] == expected


def test_odd_spatial_dims():
    m = SwinOuterMamba2(num_classes=100, ssd_backend="dual").eval()
    with torch.no_grad():
        out = m(torch.randn(1, 3, 223, 227))
    assert tuple(out.shape) == (1, 100)
    assert torch.isfinite(out).all()


def test_drop_path_ramp():
    m = SwinOuterMamba2(num_classes=100, drop_path_rate=0.0, ssd_backend="dual")
    m.set_drop_path_rate(0.1)
    probs = [blk.drop_path.drop_prob for st in m.stages for blk in st.blocks]
    assert len(probs) == 12
    assert probs[0] == pytest.approx(0.0)
    assert probs[-1] == pytest.approx(0.1)
    assert all(probs[i] <= probs[i + 1] for i in range(len(probs) - 1))


def test_hub_mixin_roundtrip(tmp_path):
    m = SwinOuterMamba2(num_classes=100, d_state=32, ssd_backend="auto").eval()
    save_dir = tmp_path / "ckpt"
    m.save_pretrained(save_dir)
    assert (save_dir / "config.json").exists()
    assert (save_dir / "model.safetensors").exists()
    cfg = json.loads((save_dir / "config.json").read_text(encoding="utf-8"))
    assert cfg["num_classes"] == 100
    assert cfg["d_state"] == 32

    m2 = SwinOuterMamba2.from_pretrained(save_dir).eval()
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        assert torch.allclose(m(x), m2(x), atol=1e-6)
        feats = m2(x, features_only=True)
    assert len(feats) == 4


@pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON_EMA), reason="CUDA + Triton required")
def test_dual_vs_triton_fp32_fwd_bwd():
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(0)
        mx = Separable2DSSDMixer(dim=96, head_dim=32, d_state=32, use_dw_conv=True).cuda().train()
        x0 = torch.randn(1, 3, 11, 13, 32, device="cuda")
        b0 = torch.randn(1, 3, 11, 13, 32, device="cuda")
        c0 = torch.randn(1, 3, 11, 13, 32, device="cuda")
        go = torch.randn_like(x0)

        def run(be, order="rc"):
            mx.zero_grad(set_to_none=True)
            x = x0.clone().requires_grad_(True)
            b = b0.clone().requires_grad_(True)
            c = c0.clone().requires_grad_(True)
            y = mx.ssd_core(x, b, c, order=order, backend=be)
            (y * go).sum().backward()
            return y.detach(), x.grad.detach(), mx.raw_rate_h.grad.detach(), mx.raw_rate_w.grad.detach()

        yd, gxd, ghd, gwd = run("dual")
        for ord_name in ("rc", "cr"):
            yt, gxt, ght, gwt = run("triton", order=ord_name)
            assert (yd - yt).abs().max().item() < 1e-4
            assert (gxd - gxt).abs().max().item() < 1e-4
            assert (ghd - ght).abs().max().item() < 1e-4
            assert (gwd - gwt).abs().max().item() < 1e-4
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
