import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import PyTorchModelHubMixin

try:
    from .triton_ema import bidir_ema_2d as _bidir_ema_2d
    HAS_TRITON_EMA = True
except Exception:
    _bidir_ema_2d = None
    HAS_TRITON_EMA = False


def _active_amp_dtype(device_type: str):
    if device_type != "cuda":
        return None
    try:
        enabled = torch.is_autocast_enabled("cuda")
        return torch.get_autocast_dtype("cuda") if enabled else None
    except TypeError:
        enabled = torch.is_autocast_enabled()
        return torch.get_autocast_gpu_dtype() if enabled else None


class _RMSNormCompat(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


def _make_rmsnorm(dim: int, eps: float = 1e-6) -> nn.Module:
    if hasattr(nn, "RMSNorm"):
        return nn.RMSNorm(dim, eps=eps)
    return _RMSNormCompat(dim, eps=eps)


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        rnd = x.new_empty(shape).bernoulli_(keep_prob)
        return x.div(keep_prob) * rnd


class PatchEmbedNHWC(nn.Module):
    def __init__(self, patch_size: int = 4, in_chans: int = 3, embed_dim: int = 96):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x).permute(0, 2, 3, 1).contiguous()
        return self.norm(x)


class PatchMergingNHWC(nn.Module):
    """Exact Swin-T PatchMerging ([x0, x1, x2, x3]) with odd-dim padding."""
    def __init__(self, dim: int, out_dim: int):
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim
        self.norm = nn.LayerNorm(4 * dim)
        self.reduction = nn.Linear(4 * dim, out_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, H, W, _ = x.shape
        if (H % 2) or (W % 2):
            x = F.pad(x, (0, 0, 0, W % 2, 0, H % 2))
        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], dim=-1)
        return self.reduction(self.norm(x))


class SwinMLP(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float = 4.0, drop: float = 0.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden, dim)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop2(self.fc2(self.drop1(self.act(self.fc1(x)))))


class Separable2DSSDMixer(nn.Module):
    """Separable 2D outer-product SSD mixer with auto dual/Triton dispatch and AMP cast fix."""
    def __init__(
        self,
        dim: int,
        head_dim: int = 32,
        d_state: int = 32,
        use_dw_conv: bool = True,
        ssd_backend: str = "auto",
        dual_max_tokens: int = 3600,
        drop: float = 0.0,
    ):
        super().__init__()
        assert dim % head_dim == 0
        self.dim = dim
        self.head_dim = head_dim
        self.n_heads = dim // head_dim
        self.d_state = d_state
        self.use_dw_conv = use_dw_conv
        self.ssd_backend = ssd_backend
        self.dual_max_tokens = int(dual_max_tokens)

        bc_dim = self.n_heads * d_state
        self.in_proj = nn.Linear(dim, dim + dim + 2 * bc_dim, bias=True)
        nn.init.zeros_(self.in_proj.bias)
        with torch.no_grad():
            self.in_proj.bias[dim : 2 * dim].fill_(1.2784645)

        if use_dw_conv:
            self.dw_conv = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=True)
            with torch.no_grad():
                self.dw_conv.weight.zero_()
                self.dw_conv.weight[:, 0, 1, 1] = 1.0
                self.dw_conv.bias.zero_()
        else:
            self.dw_conv = None

        self.b_norm = _make_rmsnorm(d_state)
        self.c_norm = _make_rmsnorm(d_state)

        init_rates = torch.logspace(math.log10(0.04), math.log10(0.5), self.n_heads)
        init_raw = torch.log(torch.expm1((init_rates - 1e-4).clamp(min=1e-4)))
        self.raw_rate_h = nn.Parameter(init_raw.clone())
        self.raw_rate_w = nn.Parameter(init_raw.clone())

        self.out_proj = nn.Linear(dim, dim, bias=True)
        self.proj_drop = nn.Dropout(drop)

    @staticmethod
    def _build_decay(rate_f32: torch.Tensor, L: int, out_dtype: torch.dtype) -> torch.Tensor:
        idx = torch.arange(L, device=rate_f32.device, dtype=torch.float32)
        dist = (idx[:, None] - idx[None, :]).abs()
        M = torch.exp(-rate_f32[:, None, None] * dist[None, :, :])
        M = M / M.sum(dim=-1, keepdim=True)
        return M.to(out_dtype)

    def _dual_core(self, x_h, B_h, C_h, rate_h, rate_w):
        B, n_H, H, W, P = x_h.shape
        N = B_h.shape[-1]
        L = H * W
        M_H = self._build_decay(rate_h, H, x_h.dtype)
        M_W = self._build_decay(rate_w, W, x_h.dtype)
        M_2d = (M_H[:, :, None, :, None] * M_W[:, None, :, None, :]).reshape(n_H, L, L)
        Q = C_h.reshape(B, n_H, L, N)
        K = B_h.reshape(B, n_H, L, N)
        V = x_h.reshape(B, n_H, L, P)
        G = torch.matmul(Q, K.transpose(-1, -2))
        Y = torch.matmul(G * M_2d.unsqueeze(0), V)
        return Y.reshape(B, n_H, H, W, P)

    def _triton_core(self, x_h, B_h, C_h, rate_h, rate_w, order: str = "rc"):
        B, n_H, H, W, P = x_h.shape
        N = B_h.shape[-1]
        S = (B_h.unsqueeze(-1) * x_h.unsqueeze(-2)).reshape(B, n_H, H, W, N * P)
        if order == "cr":
            S = _bidir_ema_2d(S, rate_h, "H")
            S = _bidir_ema_2d(S, rate_w, "W")
        else:
            S = _bidir_ema_2d(S, rate_w, "W")
            S = _bidir_ema_2d(S, rate_h, "H")
        return torch.matmul(C_h.unsqueeze(-2), S.view(B, n_H, H, W, N, P)).squeeze(-2)

    def ssd_core(self, x_h, B_h, C_h, order: str = "rc", backend: Optional[str] = None):
        dt = _active_amp_dtype(x_h.device.type)
        if dt is not None and (x_h.dtype != dt or B_h.dtype != dt or C_h.dtype != dt):
            x_h = x_h.to(dt)
            B_h = B_h.to(dt)
            C_h = C_h.to(dt)

        rate_h = F.softplus(self.raw_rate_h.float()) + 1e-4
        rate_w = F.softplus(self.raw_rate_w.float()) + 1e-4

        be = self.ssd_backend if backend is None else backend
        if be == "auto":
            H, W = x_h.shape[2], x_h.shape[3]
            if x_h.device.type == "cuda" and HAS_TRITON_EMA and (H * W > self.dual_max_tokens):
                be = "triton"
            else:
                be = "dual"

        if be == "triton":
            assert HAS_TRITON_EMA and x_h.device.type == "cuda", "Triton backend requires CUDA + triton_ema.py"
            return self._triton_core(x_h, B_h, C_h, rate_h, rate_w, order=order)
        if be == "dual":
            return self._dual_core(x_h, B_h, C_h, rate_h, rate_w)
        raise ValueError(f"Unknown backend: {be}")

    def forward(self, x: torch.Tensor, order: str = "rc") -> torch.Tensor:
        B, H, W, D = x.shape
        n_H, N, P = self.n_heads, self.d_state, self.head_dim
        bc_dim = n_H * N

        proj = self.in_proj(x)
        x_val, z, b_raw, c_raw = torch.split(proj, [D, D, bc_dim, bc_dim], dim=-1)

        if self.dw_conv is not None:
            x_val = self.dw_conv(x_val.permute(0, 3, 1, 2).contiguous()).permute(0, 2, 3, 1).contiguous()
        x_val = F.silu(x_val)

        x_h = x_val.view(B, H, W, n_H, P).permute(0, 3, 1, 2, 4).contiguous()
        B_h = self.b_norm(b_raw.view(B, H, W, n_H, N)).permute(0, 3, 1, 2, 4).contiguous()
        C_h = self.c_norm(c_raw.view(B, H, W, n_H, N)).permute(0, 3, 1, 2, 4).contiguous()

        y_h = self.ssd_core(x_h, B_h, C_h, order=order)
        y = y_h.permute(0, 2, 3, 1, 4).reshape(B, H, W, D)
        y = y * F.silu(z)
        return self.proj_drop(self.out_proj(y))


class SwinOuterMamba2Block(nn.Module):
    def __init__(
        self,
        dim: int,
        head_dim: int = 32,
        d_state: int = 32,
        mlp_ratio: float = 4.0,
        use_dw_conv: bool = True,
        ssd_backend: str = "auto",
        dual_max_tokens: int = 3600,
        drop: float = 0.0,
        drop_path: float = 0.0,
        order: str = "rc",
    ):
        super().__init__()
        self.order = order
        self.norm1 = nn.LayerNorm(dim)
        self.mixer = Separable2DSSDMixer(
            dim=dim,
            head_dim=head_dim,
            d_state=d_state,
            use_dw_conv=use_dw_conv,
            ssd_backend=ssd_backend,
            dual_max_tokens=dual_max_tokens,
            drop=drop,
        )
        self.drop_path = DropPath(drop_path)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = SwinMLP(dim=dim, mlp_ratio=mlp_ratio, drop=drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path(self.mixer(self.norm1(x), order=self.order))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class SwinOuterStage(nn.Module):
    def __init__(
        self,
        dim: int,
        out_dim: Optional[int],
        depth: int,
        head_dim: int,
        d_state: int,
        mlp_ratio: float,
        use_dw_conv: bool,
        ssd_backend: str,
        dual_max_tokens: int,
        drop: float,
        drop_paths: List[float],
    ):
        super().__init__()
        self.blocks = nn.ModuleList([
            SwinOuterMamba2Block(
                dim=dim,
                head_dim=head_dim,
                d_state=d_state,
                mlp_ratio=mlp_ratio,
                use_dw_conv=use_dw_conv,
                ssd_backend=ssd_backend,
                dual_max_tokens=dual_max_tokens,
                drop=drop,
                drop_path=drop_paths[i],
                order=("rc" if i % 2 == 0 else "cr"),
            )
            for i in range(depth)
        ])
        self.downsample = PatchMergingNHWC(dim, out_dim) if out_dim is not None else None


class SwinOuterMamba2(
    nn.Module,
    PyTorchModelHubMixin,
    library_name="outer-mamba2",
    pipeline_tag="image-classification",
    tags=["vision", "mamba", "ssd", "state-space-model", "swin-aligned"],
):
    """Swin-T-aligned vision backbone using separable 2D outer-product Mamba-2 (SSD) mixers."""
    def __init__(
        self,
        num_classes: int = 100,
        dims: Tuple[int, ...] = (96, 192, 384, 768),
        depths: Tuple[int, ...] = (2, 2, 6, 2),
        head_dim: int = 32,
        d_state: int = 32,
        mlp_ratio: float = 4.0,
        patch_size: int = 4,
        in_chans: int = 3,
        use_dw_conv: bool = True,
        ssd_backend: str = "auto",
        dual_max_tokens: int = 3600,
        drop_rate: float = 0.0,
        drop_path_rate: float = 0.1,
        features_only: bool = False,
        out_indices: Tuple[int, ...] = (0, 1, 2, 3),
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.dims = tuple(int(x) for x in dims)
        self.depths = tuple(int(x) for x in depths)
        self.head_dim = int(head_dim)
        self.d_state = int(d_state)
        self.mlp_ratio = float(mlp_ratio)
        self.patch_size = int(patch_size)
        self.in_chans = int(in_chans)
        self.use_dw_conv = bool(use_dw_conv)
        self.ssd_backend = str(ssd_backend)
        self.dual_max_tokens = int(dual_max_tokens)
        self.drop_rate = float(drop_rate)
        self.drop_path_rate = float(drop_path_rate)
        self.features_only = bool(features_only)
        self.out_indices = tuple(int(x) for x in out_indices)

        self.patch_embed = PatchEmbedNHWC(patch_size=self.patch_size, in_chans=self.in_chans, embed_dim=self.dims[0])
        dpr = torch.linspace(0.0, self.drop_path_rate, sum(self.depths)).tolist()
        cur = 0
        self.stages = nn.ModuleList()
        for i, (dim, depth) in enumerate(zip(self.dims, self.depths)):
            out_dim = self.dims[i + 1] if i < len(self.dims) - 1 else None
            self.stages.append(SwinOuterStage(
                dim=dim,
                out_dim=out_dim,
                depth=depth,
                head_dim=self.head_dim,
                d_state=self.d_state,
                mlp_ratio=self.mlp_ratio,
                use_dw_conv=self.use_dw_conv,
                ssd_backend=self.ssd_backend,
                dual_max_tokens=self.dual_max_tokens,
                drop=self.drop_rate,
                drop_paths=dpr[cur : cur + depth],
            ))
            cur += depth

        self.norm = nn.LayerNorm(self.dims[-1])
        if self.num_classes > 0 and not self.features_only:
            self.head = nn.Linear(self.dims[-1], self.num_classes)
            nn.init.trunc_normal_(self.head.weight, std=0.02)
            nn.init.zeros_(self.head.bias)
        else:
            self.head = nn.Identity()

    def set_drop_path_rate(self, drop_path_rate: float):
        dpr = torch.linspace(0.0, float(drop_path_rate), sum(self.depths)).tolist()
        cur = 0
        for st in self.stages:
            for blk in st.blocks:
                blk.drop_path.drop_prob = dpr[cur]
                cur += 1

    def forward_intermediates(self, x: torch.Tensor) -> Tuple[List[torch.Tensor], List[torch.Tensor], torch.Tensor]:
        x = self.patch_embed(x)
        block_outs: List[torch.Tensor] = []
        stage_outs: List[torch.Tensor] = []
        for st in self.stages:
            for blk in st.blocks:
                x = blk(x)
                block_outs.append(x)
            stage_outs.append(x)
            if st.downsample is not None:
                x = st.downsample(x)
        final_feat = self.norm(x)
        return block_outs, stage_outs, final_feat

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)
        for st in self.stages:
            for blk in st.blocks:
                x = blk(x)
            if st.downsample is not None:
                x = st.downsample(x)
        return self.norm(x)

    def forward(
        self,
        x: torch.Tensor,
        features_only: Optional[bool] = None,
        return_intermediates: bool = False,
    ):
        use_fo = self.features_only if features_only is None else bool(features_only)
        if use_fo:
            _, stage_outs, final_feat = self.forward_intermediates(x)
            last_idx = len(self.stages) - 1
            return [
                (final_feat if idx == last_idx else stage_outs[idx]).permute(0, 3, 1, 2).contiguous()
                for idx in self.out_indices
            ]
        if return_intermediates:
            block_outs, stage_outs, final_feat = self.forward_intermediates(x)
            logits = self.head(final_feat.mean(dim=(1, 2)))
            return logits, block_outs, stage_outs, final_feat
        return self.head(self.forward_features(x).mean(dim=(1, 2)))
