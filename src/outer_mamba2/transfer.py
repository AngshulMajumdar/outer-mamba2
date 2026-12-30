from typing import Any, Dict

import torch
import torch.nn as nn

from .model import SwinOuterMamba2


@torch.no_grad()
def init_from_swin_tiny(model: SwinOuterMamba2, swin: nn.Module, copy_head: bool = False) -> Dict[str, Any]:
    """Copy Swin-T weights 1-to-1 into SwinOuterMamba2 (supports shifted timm>=0.9/1.x PatchMerging)."""
    assert model.dims == (96, 192, 384, 768) and model.depths == (2, 2, 6, 2)
    assert model.d_state == 32, "1-to-1 qkv copy expects d_state=32 (matching head_dim=32)."
    assert len(swin.layers) == 4

    copied_names = set()
    copied_elems = 0

    def _copy_tensor(dst_name: str, dst: torch.Tensor, src: torch.Tensor):
        nonlocal copied_elems
        assert dst.shape == src.shape, f"Shape mismatch for {dst_name}: {dst.shape} vs {src.shape}"
        dst.copy_(src.to(dtype=dst.dtype, device=dst.device))
        copied_names.add(dst_name)
        copied_elems += dst.numel()

    _copy_tensor("patch_embed.proj.weight", model.patch_embed.proj.weight, swin.patch_embed.proj.weight)
    _copy_tensor("patch_embed.proj.bias", model.patch_embed.proj.bias, swin.patch_embed.proj.bias)
    _copy_tensor("patch_embed.norm.weight", model.patch_embed.norm.weight, swin.patch_embed.norm.weight)
    _copy_tensor("patch_embed.norm.bias", model.patch_embed.norm.bias, swin.patch_embed.norm.bias)
    _copy_tensor("norm.weight", model.norm.weight, swin.norm.weight)
    _copy_tensor("norm.bias", model.norm.bias, swin.norm.bias)

    ds_shifted = (swin.layers[0].downsample is None) or isinstance(swin.layers[0].downsample, nn.Identity)

    for si in range(4):
        s_stage = model.stages[si]
        t_stage = swin.layers[si]
        assert len(s_stage.blocks) == len(t_stage.blocks)

        if s_stage.downsample is not None:
            t_ds = swin.layers[si + 1].downsample if ds_shifted else t_stage.downsample
            assert t_ds is not None and not isinstance(t_ds, nn.Identity), (
                f"Missing PatchMerging for stage {si} (ds_shifted={ds_shifted})"
            )
            _copy_tensor(f"stages.{si}.downsample.norm.weight", s_stage.downsample.norm.weight, t_ds.norm.weight)
            _copy_tensor(f"stages.{si}.downsample.norm.bias", s_stage.downsample.norm.bias, t_ds.norm.bias)
            _copy_tensor(f"stages.{si}.downsample.reduction.weight", s_stage.downsample.reduction.weight, t_ds.reduction.weight)

        for bi in range(len(s_stage.blocks)):
            sb = s_stage.blocks[bi]
            tb = t_stage.blocks[bi]
            bp = f"stages.{si}.blocks.{bi}"
            D = model.dims[si]

            _copy_tensor(f"{bp}.norm1.weight", sb.norm1.weight, tb.norm1.weight)
            _copy_tensor(f"{bp}.norm1.bias", sb.norm1.bias, tb.norm1.bias)
            _copy_tensor(f"{bp}.norm2.weight", sb.norm2.weight, tb.norm2.weight)
            _copy_tensor(f"{bp}.norm2.bias", sb.norm2.bias, tb.norm2.bias)
            _copy_tensor(f"{bp}.mlp.fc1.weight", sb.mlp.fc1.weight, tb.mlp.fc1.weight)
            _copy_tensor(f"{bp}.mlp.fc1.bias", sb.mlp.fc1.bias, tb.mlp.fc1.bias)
            _copy_tensor(f"{bp}.mlp.fc2.weight", sb.mlp.fc2.weight, tb.mlp.fc2.weight)
            _copy_tensor(f"{bp}.mlp.fc2.bias", sb.mlp.fc2.bias, tb.mlp.fc2.bias)

            qw, kw, vw = tb.attn.qkv.weight.detach().chunk(3, dim=0)
            sb.mixer.in_proj.weight[0:D].copy_(vw.to(sb.mixer.in_proj.weight))
            sb.mixer.in_proj.weight[D : 2 * D].zero_()
            sb.mixer.in_proj.weight[2 * D : 3 * D].copy_(kw.to(sb.mixer.in_proj.weight))
            sb.mixer.in_proj.weight[3 * D : 4 * D].copy_(qw.to(sb.mixer.in_proj.weight))
            copied_elems += 3 * D * D

            if tb.attn.qkv.bias is not None:
                qb, kb, vb = tb.attn.qkv.bias.detach().chunk(3, dim=0)
                sb.mixer.in_proj.bias[0:D].copy_(vb.to(sb.mixer.in_proj.bias))
                sb.mixer.in_proj.bias[D : 2 * D].fill_(1.2784645)
                sb.mixer.in_proj.bias[2 * D : 3 * D].copy_(kb.to(sb.mixer.in_proj.bias))
                sb.mixer.in_proj.bias[3 * D : 4 * D].copy_(qb.to(sb.mixer.in_proj.bias))
                copied_elems += 3 * D

            _copy_tensor(f"{bp}.mixer.out_proj.weight", sb.mixer.out_proj.weight, tb.attn.proj.weight)
            if tb.attn.proj.bias is not None:
                _copy_tensor(f"{bp}.mixer.out_proj.bias", sb.mixer.out_proj.bias, tb.attn.proj.bias)

    if copy_head and isinstance(model.head, nn.Linear):
        _copy_tensor("head.weight", model.head.weight, swin.head.fc.weight)
        _copy_tensor("head.bias", model.head.bias, swin.head.fc.bias)

    backbone_elems = sum(p.numel() for n, p in model.named_parameters() if not n.startswith("head."))
    total_elems = sum(p.numel() for p in model.parameters())
    return {
        "copied_params": copied_elems,
        "backbone_params": backbone_elems,
        "total_params": total_elems,
        "copied_pct_of_backbone": 100.0 * copied_elems / backbone_elems,
        "ds_shifted": ds_shifted,
        "copied_non_mixer_names": sorted(n for n in copied_names if ".mixer." not in n and not n.startswith("head.")),
    }
