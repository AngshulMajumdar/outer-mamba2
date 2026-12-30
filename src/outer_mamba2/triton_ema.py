
import torch
import triton
import triton.language as tl


@triton.jit
def _ema_bidir_fwd_kernel(
    u_ptr,
    out_ptr,
    rate_ptr,
    z_ptr,
    n_H,
    L,
    R_inner,
    C,
    stride_outer,
    stride_inner,
    stride_t,
    BLOCK_C: tl.constexpr,
):
    pid_outer = tl.program_id(0).to(tl.int64)
    pid_inner = tl.program_id(1).to(tl.int64)
    pid_c = tl.program_id(2).to(tl.int64)

    head_idx = pid_outer % n_H
    r = tl.load(rate_ptr + head_idx).to(tl.float32)
    alpha = tl.exp(-r)

    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    base = pid_outer * stride_outer + pid_inner * stride_inner + offs_c
    z_base = head_idx * L

    # Pass 1: forward causal scan; store normalized f/Z to prevent FP16 overflow
    f = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for t in range(L):
        t64 = t.to(tl.int64)
        u_t = tl.load(u_ptr + base + t64 * stride_t, mask=mask_c, other=0.0).to(tl.float32)
        z_t = tl.load(z_ptr + z_base + t64).to(tl.float32)
        f = alpha * f + u_t
        tl.store(out_ptr + base + t64 * stride_t, (f / z_t).to(out_ptr.dtype.element_ty), mask=mask_c)

    # Pass 2: backward anti-causal scan; combine f/Z + (b - u)/Z
    b = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for i in range(L):
        t = L - 1 - i
        t64 = t.to(tl.int64)
        idx = base + t64 * stride_t
        u_t = tl.load(u_ptr + idx, mask=mask_c, other=0.0).to(tl.float32)
        f_norm = tl.load(out_ptr + idx, mask=mask_c, other=0.0).to(tl.float32)
        z_t = tl.load(z_ptr + z_base + t64).to(tl.float32)
        b = alpha * b + u_t
        y_t = f_norm + (b - u_t) / z_t
        tl.store(idx + out_ptr, y_t.to(out_ptr.dtype.element_ty), mask=mask_c)


@triton.jit
def _ema_bidir_bwd_kernel(
    u_ptr,
    y_ptr,
    gy_ptr,
    gu_ptr,
    partials_ptr,
    rate_ptr,
    z_ptr,
    dz_ptr,
    n_H,
    L,
    R_inner,
    C,
    n_c_blocks,
    stride_outer,
    stride_inner,
    stride_t,
    BLOCK_C: tl.constexpr,
):
    pid_outer = tl.program_id(0).to(tl.int64)
    pid_inner = tl.program_id(1).to(tl.int64)
    pid_c = tl.program_id(2).to(tl.int64)

    head_idx = pid_outer % n_H
    r = tl.load(rate_ptr + head_idx).to(tl.float32)
    alpha = tl.exp(-r)

    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < C
    base = pid_outer * stride_outer + pid_inner * stride_inner + offs_c
    z_base = head_idx * L

    f_u = tl.zeros((BLOCK_C,), dtype=tl.float32)
    d_up = tl.zeros((BLOCK_C,), dtype=tl.float32)
    f_g = tl.zeros((BLOCK_C,), dtype=tl.float32)
    acc_dr = tl.zeros((BLOCK_C,), dtype=tl.float32)

    for t in range(L):
        t64 = t.to(tl.int64)
        idx = base + t64 * stride_t
        u_t = tl.load(u_ptr + idx, mask=mask_c, other=0.0).to(tl.float32)
        y_t = tl.load(y_ptr + idx, mask=mask_c, other=0.0).to(tl.float32)
        gy_t = tl.load(gy_ptr + idx, mask=mask_c, other=0.0).to(tl.float32)
        z_t = tl.load(z_ptr + z_base + t64).to(tl.float32)
        dz_t = tl.load(dz_ptr + z_base + t64).to(tl.float32)
        gt_t = gy_t / z_t

        d_up = alpha * (d_up + f_u)
        f_u = alpha * f_u + u_t
        f_g = alpha * f_g + gt_t

        acc_dr += gt_t * (-d_up - y_t * dz_t)
        # Store (f_g - gt_t) / z_t to stay bounded in FP16
        tl.store(gu_ptr + idx, ((f_g - gt_t) / z_t).to(gu_ptr.dtype.element_ty), mask=mask_c)

    b_u = tl.zeros((BLOCK_C,), dtype=tl.float32)
    d_um = tl.zeros((BLOCK_C,), dtype=tl.float32)
    b_g = tl.zeros((BLOCK_C,), dtype=tl.float32)

    for i in range(L):
        t = L - 1 - i
        t64 = t.to(tl.int64)
        idx = base + t64 * stride_t
        u_t = tl.load(u_ptr + idx, mask=mask_c, other=0.0).to(tl.float32)
        gy_t = tl.load(gy_ptr + idx, mask=mask_c, other=0.0).to(tl.float32)
        fg_prev_norm = tl.load(gu_ptr + idx, mask=mask_c, other=0.0).to(tl.float32)
        z_t = tl.load(z_ptr + z_base + t64).to(tl.float32)
        gt_t = gy_t / z_t

        d_um = alpha * (d_um + b_u)
        b_u = alpha * b_u + u_t
        b_g = alpha * b_g + gt_t

        acc_dr += gt_t * (-d_um)
        gu_t = fg_prev_norm * z_t + b_g
        tl.store(gu_ptr + idx, gu_t.to(gu_ptr.dtype.element_ty), mask=mask_c)

    acc_dr = tl.where(mask_c, acc_dr, 0.0)
    dr_sum = tl.sum(acc_dr, axis=0)
    p_idx = (pid_outer * R_inner + pid_inner) * n_c_blocks + pid_c
    tl.store(partials_ptr + p_idx, dr_sum)


def _ema_z_and_dz(rate_f32: torch.Tensor, L: int):
    m = torch.arange(L, device=rate_f32.device, dtype=torch.float32)
    p = torch.exp(-rate_f32[:, None] * m[None, :])
    cp = torch.cumsum(p, dim=-1)
    Z = cp + cp.flip(-1) - 1.0
    cdp = torch.cumsum(m[None, :] * p, dim=-1)
    dZ_dr = -(cdp + cdp.flip(-1))
    return Z.contiguous(), dZ_dr.contiguous()


class _BidirEMA2DFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u: torch.Tensor, rate: torch.Tensor, axis: str):
        u_c = u.contiguous()
        rate_f = rate.detach().float().contiguous()
        B, n_H, H, W, C = u_c.shape
        if axis == "W":
            L, R_inner = W, H
            stride_outer, stride_inner, stride_t = H * W * C, W * C, C
        elif axis == "H":
            L, R_inner = H, W
            stride_outer, stride_inner, stride_t = H * W * C, C, W * C
        else:
            raise ValueError(f"Unknown axis: {axis}")

        Z, dZ_dr = _ema_z_and_dz(rate_f, L)
        out = torch.empty_like(u_c)
        BLOCK_C = 128 if C >= 128 else triton.next_power_of_2(C)
        n_c_blocks = triton.cdiv(C, BLOCK_C)
        grid = (B * n_H, R_inner, n_c_blocks)

        _ema_bidir_fwd_kernel[grid](
            u_c, out, rate_f, Z,
            n_H, L, R_inner, C,
            stride_outer, stride_inner, stride_t,
            BLOCK_C=BLOCK_C, num_warps=4,
        )
        ctx.save_for_backward(u_c, out, rate_f, Z, dZ_dr)
        ctx.meta = (B, n_H, L, R_inner, C, stride_outer, stride_inner, stride_t, BLOCK_C, n_c_blocks, rate.dtype)
        return out

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        u_c, out, rate_f, Z, dZ_dr = ctx.saved_tensors
        B, n_H, L, R_inner, C, stride_outer, stride_inner, stride_t, BLOCK_C, n_c_blocks, rate_dtype = ctx.meta
        gy_c = grad_y.contiguous()
        gu = torch.empty_like(u_c)
        partials = torch.empty((B * n_H, R_inner, n_c_blocks), device=u_c.device, dtype=torch.float32)
        grid = (B * n_H, R_inner, n_c_blocks)

        _ema_bidir_bwd_kernel[grid](
            u_c, out, gy_c, gu, partials, rate_f, Z, dZ_dr,
            n_H, L, R_inner, C, n_c_blocks,
            stride_outer, stride_inner, stride_t,
            BLOCK_C=BLOCK_C, num_warps=4,
        )
        grad_rate = partials.view(B, n_H, R_inner, n_c_blocks).sum(dim=(0, 2, 3)).to(rate_dtype)
        return gu, grad_rate, None


def bidir_ema_2d(u: torch.Tensor, rate: torch.Tensor, axis: str) -> torch.Tensor:
    return _BidirEMA2DFn.apply(u, rate, axis)
