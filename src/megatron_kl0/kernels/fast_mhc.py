"""Bit-exact Triton-accelerated mHC (mhc_pre / mhc_post) for GLM-5.3-Flash KL0.

Fuses the 20-iteration Sinkhorn loop in ``mhc_pre`` (~80 small eager PyTorch kernels per call)
and the 4-stream mixing in ``mhc_post`` into single Triton kernel launches while preserving
exact row-independence and KL0 bit-exactness across train and eval.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from megatron_kl0.config import parse_bool_env
from megatron_kl0.integrations import glm5


@triton.jit
def _mhc_proj_rms_n4_kernel(
    x_ptr,          # [M, D] bf16
    w_ptr,          # [24, D] bf16 or fp32
    mixes_raw_ptr,  # [M, 24] fp32
    inv_rms_ptr,    # [M] fp32
    M,
    D: tl.constexpr,
    norm_eps: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    m = tl.program_id(0)
    c = tl.program_id(1)
    if m >= M:
        return

    x_base = m * D
    acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
    if c < 24:
        w_base = c * D
        for k0 in range(0, D, BLOCK_K):
            offs = k0 + tl.arange(0, BLOCK_K)
            mask = offs < D
            xv = tl.load(x_ptr + x_base + offs, mask=mask, other=0.0).to(tl.float32)
            wv = tl.load(w_ptr + w_base + offs, mask=mask, other=0.0).to(tl.float32)
            acc += xv * wv
        tl.store(mixes_raw_ptr + m * 24 + c, tl.sum(acc, axis=0))
    else:
        for k0 in range(0, D, BLOCK_K):
            offs = k0 + tl.arange(0, BLOCK_K)
            mask = offs < D
            xv = tl.load(x_ptr + x_base + offs, mask=mask, other=0.0).to(tl.float32)
            acc += xv * xv
        mean_sq = tl.div_rn(tl.sum(acc, axis=0), float(D))
        tl.store(inv_rms_ptr + m, tl.math.rsqrt(mean_sq + norm_eps))


@triton.jit
def _mhc_sinkhorn_n4_kernel(
    mixes_raw_ptr,  # [M, 24] fp32
    inv_rms_ptr,    # [M] fp32
    scale_ptr,      # [3] fp32
    bias_ptr,       # [24] fp32
    pre_ptr,        # [M, 4] fp32
    post_ptr,       # [M, 4] fp32
    res_ptr,        # [M, 4, 4] fp32
    M,
    eps: tl.constexpr,
    ITERS: tl.constexpr,
):
    m = tl.program_id(0)
    if m >= M:
        return

    inv_rms = tl.load(inv_rms_ptr + m)
    s0 = tl.load(scale_ptr + 0)
    s1 = tl.load(scale_ptr + 1)
    s2 = tl.load(scale_ptr + 2)

    base = m * 24

    offs4 = tl.arange(0, 4)
    m_pre = tl.load(mixes_raw_ptr + base + offs4) * inv_rms
    b_pre = tl.load(bias_ptr + offs4)
    z_pre = m_pre * s0 + b_pre
    pre = tl.div_rn(1.0, 1.0 + tl.math.exp(-z_pre)) + eps
    tl.store(pre_ptr + m * 4 + offs4, pre)

    m_post = tl.load(mixes_raw_ptr + base + 4 + offs4) * inv_rms
    b_post = tl.load(bias_ptr + 4 + offs4)
    z_post = m_post * s1 + b_post
    post = 2.0 * tl.div_rn(1.0, 1.0 + tl.math.exp(-z_post))
    tl.store(post_ptr + m * 4 + offs4, post)

    r_offs = tl.arange(0, 4)[:, None] * 4 + tl.arange(0, 4)[None, :]
    m_res = tl.load(mixes_raw_ptr + base + 8 + r_offs) * inv_rms
    b_res = tl.load(bias_ptr + 8 + r_offs)
    r = m_res * s2 + b_res

    rmax = tl.max(r, axis=1)[:, None]
    rexp = tl.math.exp(r - rmax)
    rsum = tl.sum(rexp, axis=1)[:, None]
    r = tl.div_rn(rexp, rsum) + eps

    csum = tl.sum(r, axis=0)[None, :]
    r = tl.div_rn(r, csum + eps)

    for _ in tl.static_range(ITERS - 1):
        rsum = tl.sum(r, axis=1)[:, None]
        r = tl.div_rn(r, rsum + eps)
        csum = tl.sum(r, axis=0)[None, :]
        r = tl.div_rn(r, csum + eps)

    tl.store(res_ptr + m * 16 + r_offs, r)


@triton.jit
def _mhc_pre_combine_n4_kernel(
    x_ptr,      # [M, 4, H] bf16
    pre_ptr,    # [M, 4] fp32
    out_ptr,    # [M, H] bf16
    M,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    m = tl.program_id(0)
    bh = tl.program_id(1)
    offs = bh * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < H

    p0 = tl.load(pre_ptr + m * 4 + 0)
    p1 = tl.load(pre_ptr + m * 4 + 1)
    p2 = tl.load(pre_ptr + m * 4 + 2)
    p3 = tl.load(pre_ptr + m * 4 + 3)

    xbase = m * (4 * H)
    s0 = tl.load(x_ptr + xbase + 0 * H + offs, mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(x_ptr + xbase + 1 * H + offs, mask=mask, other=0.0).to(tl.float32)
    s2 = tl.load(x_ptr + xbase + 2 * H + offs, mask=mask, other=0.0).to(tl.float32)
    s3 = tl.load(x_ptr + xbase + 3 * H + offs, mask=mask, other=0.0).to(tl.float32)

    acc = (s0 * p0 + s1 * p1) + (s2 * p2 + s3 * p3)
    tl.store(out_ptr + m * H + offs, acc.to(tl.bfloat16), mask=mask)


@triton.jit
def _mhc_post_n4_kernel(
    y_ptr,      # [M, H] bf16
    x_ptr,      # [M, 4, H] bf16
    post_ptr,   # [M, 4] fp32
    res_ptr,    # [M, 4, 4] fp32 (row-major: res[i, j])
    out_ptr,    # [M, 4, H] bf16
    M,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    m = tl.program_id(0)
    bh = tl.program_id(1)
    offs = bh * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < H

    y = tl.load(y_ptr + m * H + offs, mask=mask, other=0.0).to(tl.float32)
    xbase = m * (4 * H)
    s0 = tl.load(x_ptr + xbase + 0 * H + offs, mask=mask, other=0.0).to(tl.float32)
    s1 = tl.load(x_ptr + xbase + 1 * H + offs, mask=mask, other=0.0).to(tl.float32)
    s2 = tl.load(x_ptr + xbase + 2 * H + offs, mask=mask, other=0.0).to(tl.float32)
    s3 = tl.load(x_ptr + xbase + 3 * H + offs, mask=mask, other=0.0).to(tl.float32)

    p0 = tl.load(post_ptr + m * 4 + 0)
    p1 = tl.load(post_ptr + m * 4 + 1)
    p2 = tl.load(post_ptr + m * 4 + 2)
    p3 = tl.load(post_ptr + m * 4 + 3)

    rb = m * 16
    r00 = tl.load(res_ptr + rb + 0);  r10 = tl.load(res_ptr + rb + 4)
    r20 = tl.load(res_ptr + rb + 8);  r30 = tl.load(res_ptr + rb + 12)
    o0 = ((r00 * s0 + r10 * s1) + (r20 * s2 + r30 * s3)) + p0 * y
    tl.store(out_ptr + xbase + 0 * H + offs, o0.to(tl.bfloat16), mask=mask)

    r01 = tl.load(res_ptr + rb + 1);  r11 = tl.load(res_ptr + rb + 5)
    r21 = tl.load(res_ptr + rb + 9);  r31 = tl.load(res_ptr + rb + 13)
    o1 = ((r01 * s0 + r11 * s1) + (r21 * s2 + r31 * s3)) + p1 * y
    tl.store(out_ptr + xbase + 1 * H + offs, o1.to(tl.bfloat16), mask=mask)

    r02 = tl.load(res_ptr + rb + 2);  r12 = tl.load(res_ptr + rb + 6)
    r22 = tl.load(res_ptr + rb + 10); r32 = tl.load(res_ptr + rb + 14)
    o2 = ((r02 * s0 + r12 * s1) + (r22 * s2 + r32 * s3)) + p2 * y
    tl.store(out_ptr + xbase + 2 * H + offs, o2.to(tl.bfloat16), mask=mask)

    r03 = tl.load(res_ptr + rb + 3);  r13 = tl.load(res_ptr + rb + 7)
    r23 = tl.load(res_ptr + rb + 11); r33 = tl.load(res_ptr + rb + 15)
    o3 = ((r03 * s0 + r13 * s1) + (r23 * s2 + r33 * s3)) + p3 * y
    tl.store(out_ptr + xbase + 3 * H + offs, o3.to(tl.bfloat16), mask=mask)


def _fixed_proj(xf: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    if xf.shape[0] == 128:
        return F.linear(xf, w)
    assert xf.shape[0] % 128 == 0 and xf.ndim == 3 and xf.shape[1] == 1
    return torch.cat([F.linear(t, w) for t in xf.split(128)], dim=0)


def _can_use_fast_mhc_proj(x: torch.Tensor, weight: torch.Tensor) -> bool:
    return (
        parse_bool_env("MEGATRON_KL0_FAST_MHC_PROJ", True)
        and x.is_cuda
        and weight.is_cuda
        and x.ndim == 3
        and x.shape[1] == 1
        and x.dtype == torch.bfloat16
        and weight.ndim == 2
        and weight.shape[0] == 24
        and weight.shape[1] == x.shape[2]
        and weight.dtype in (torch.bfloat16, torch.float32)
    )


def _compute_mhc_proj_and_rms(
    x_c: torch.Tensor,
    weight: torch.Tensor,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``(mixes_raw [M, 24], inv_rms [M])`` in FP32 with strict row-independence."""
    M = x_c.shape[0]
    D = x_c.shape[2]
    if _can_use_fast_mhc_proj(x_c, weight):
        mixes_raw = torch.empty((M, 24), dtype=torch.float32, device=x_c.device)
        inv_rms = torch.empty((M,), dtype=torch.float32, device=x_c.device)
        _mhc_proj_rms_n4_kernel[(M, 25)](
            x_c,
            weight.contiguous(),
            mixes_raw,
            inv_rms,
            M,
            D=D,
            norm_eps=float(norm_eps),
            BLOCK_K=1024,
            num_warps=8,
        )
        return mixes_raw, inv_rms
    xf = x_c.float()
    mixes_raw = _fixed_proj(xf, weight.float()).contiguous()
    inv_rms = torch.rsqrt(xf.square().mean(-1) + norm_eps).contiguous()
    return mixes_raw, inv_rms


def fast_mhc_pre_eval_into(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor,
    n: int,
    norm_eps: float,
    eps: float,
    iterations: int,
    out_layer_input: torch.Tensor,
    out_post: torch.Tensor,
    out_residual: torch.Tensor,
    *,
    active_rows: int | None = None,
) -> None:
    """In-place bit-exact ``mhc_pre`` writing ``[0:M_eff]`` directly into caller buffers.

    When ``active_rows`` is given (requiring ``MEGATRON_KL0_FAST_MHC_PROJ`` when
    ``active_rows % 128 != 0``), only the first ``active_rows`` rows are computed and
    written; rows ``[active_rows:]`` in ``out_layer_input`` remain untouched (caller
    pre-zeros them once).
    """
    assert n == 4 and x.ndim == 3 and x.shape[1] == 1 and x.dtype == torch.bfloat16
    M_eff = x.shape[0] if active_rows is None else int(active_rows)
    assert 0 < M_eff <= x.shape[0]
    H = x.shape[2] // 4
    x_c = x[:M_eff].contiguous()
    mixes_raw, inv_rms = _compute_mhc_proj_and_rms(x_c, weight, norm_eps)

    pre = torch.empty((M_eff, 1, 4), dtype=torch.float32, device=x.device)
    _mhc_sinkhorn_n4_kernel[(M_eff,)](
        mixes_raw,
        inv_rms,
        scale,
        bias,
        pre,
        out_post,
        out_residual,
        M_eff,
        eps=eps,
        ITERS=iterations,
    )

    BLOCK_H = 256
    _mhc_pre_combine_n4_kernel[(M_eff, triton.cdiv(H, BLOCK_H))](
        x_c, pre, out_layer_input, M_eff, H=H, BLOCK_H=BLOCK_H
    )


def fast_mhc_post_eval_into(
    y: torch.Tensor,
    x: torch.Tensor,
    post: torch.Tensor,
    residual: torch.Tensor,
    out: torch.Tensor,
    *,
    active_rows: int | None = None,
) -> None:
    """In-place bit-exact ``mhc_post`` writing ``[0:M_eff]`` directly into ``out``."""
    assert post.shape[-1] == 4 and x.ndim == 3 and x.shape[1] == 1 and x.dtype == torch.bfloat16
    M_eff = x.shape[0] if active_rows is None else int(active_rows)
    assert 0 < M_eff <= x.shape[0] and M_eff <= y.shape[0]
    H = y.shape[-1]
    BLOCK_H = 256
    _mhc_post_n4_kernel[(M_eff, triton.cdiv(H, BLOCK_H))](
        y[:M_eff].contiguous(),
        x[:M_eff].contiguous(),
        post[:M_eff].contiguous(),
        residual[:M_eff].contiguous(),
        out,
        M_eff,
        H=H,
        BLOCK_H=BLOCK_H,
    )


def fast_mhc_pre_eval(x, weight, scale, bias, n, norm_eps, eps, iterations):
    assert n == 4 and x.ndim == 3 and x.shape[1] == 1 and x.dtype == torch.bfloat16
    M = x.shape[0]
    H = x.shape[2] // 4
    post = torch.empty((M, 1, 4), dtype=torch.float32, device=x.device)
    residual = torch.empty((M, 1, 4, 4), dtype=torch.float32, device=x.device)
    layer_input = torch.empty((M, 1, H), dtype=x.dtype, device=x.device)
    fast_mhc_pre_eval_into(
        x,
        weight,
        scale,
        bias,
        n,
        norm_eps,
        eps,
        iterations,
        layer_input,
        post,
        residual,
    )
    return layer_input, post, residual


def fast_mhc_post_eval(y, x, post, residual):
    assert post.shape[-1] == 4 and x.ndim == 3 and x.shape[1] == 1 and x.dtype == torch.bfloat16
    out = torch.empty_like(x)
    fast_mhc_post_eval_into(y, x, post, residual, out)
    return out


class _FastMhcPreFn(torch.autograd.Function):
    """Uses exact Triton forward in both eval and train; delegates backward to eager autograd."""

    @staticmethod
    def forward(ctx, x, weight, scale, bias, n, norm_eps, eps, iterations):
        layer_input, post, residual = fast_mhc_pre_eval(
            x, weight, scale, bias, n, norm_eps, eps, iterations
        )
        ctx.save_for_backward(x, weight, scale, bias)
        ctx.meta = (n, norm_eps, eps, iterations)
        return layer_input, post, residual

    @staticmethod
    def backward(ctx, g_in, g_post, g_res):
        x, weight, scale, bias = ctx.saved_tensors
        n, norm_eps, eps, iterations = ctx.meta
        with torch.enable_grad():
            x_ = x.detach().requires_grad_(x.requires_grad)
            w_ = weight.detach().requires_grad_(weight.requires_grad)
            s_ = scale.detach().requires_grad_(scale.requires_grad)
            b_ = bias.detach().requires_grad_(bias.requires_grad)
            xf = x_.float()
            mixes = _fixed_proj(xf, w_.float()) * torch.rsqrt(xf.square().mean(-1, keepdim=True) + norm_eps)
            pre = torch.sigmoid(mixes[..., :n] * s_[0] + b_[:n]) + eps
            post = 2 * torch.sigmoid(mixes[..., n : 2 * n] * s_[1] + b_[n : 2 * n])
            residual = (mixes[..., 2 * n :] * s_[2] + b_[2 * n :]).unflatten(-1, (n, n))
            residual = residual.softmax(-1) + eps
            residual = residual / (residual.sum(-2, keepdim=True) + eps)
            for _ in range(iterations - 1):
                residual = residual / (residual.sum(-1, keepdim=True) + eps)
                residual = residual / (residual.sum(-2, keepdim=True) + eps)
            streams = xf.unflatten(-1, (n, -1))
            layer_input = (streams * pre.unsqueeze(-1)).sum(-2).to(x_.dtype)
            grads = torch.autograd.grad(
                (layer_input, post, residual),
                (x_, w_, s_, b_),
                (g_in, g_post, g_res),
                allow_unused=True,
            )
        return (*grads, None, None, None, None)


class _FastMhcPostFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, x, post, residual):
        out = fast_mhc_post_eval(y, x, post, residual)
        ctx.save_for_backward(y, x, post, residual)
        return out

    @staticmethod
    def backward(ctx, g_out):
        y, x, post, residual = ctx.saved_tensors
        with torch.enable_grad():
            y_ = y.detach().requires_grad_(y.requires_grad)
            x_ = x.detach().requires_grad_(x.requires_grad)
            p_ = post.detach().requires_grad_(post.requires_grad)
            r_ = residual.detach().requires_grad_(residual.requires_grad)
            n = p_.shape[-1]
            streams = x_.float().unflatten(-1, (n, -1))
            output = r_.transpose(-1, -2) @ streams + p_.unsqueeze(-1) * y_.float().unsqueeze(-2)
            out = output.flatten(-2).to(x_.dtype)
            grads = torch.autograd.grad(out, (y_, x_, p_, r_), g_out, allow_unused=True)
        return grads


def mhc_pre_dispatch(x, weight, scale, bias, n, norm_eps, eps, iterations):
    if not torch.is_grad_enabled() and n == 4 and x.dtype == torch.bfloat16 and x.ndim == 3 and x.shape[1] == 1:
        return fast_mhc_pre_eval(x, weight, scale, bias, n, norm_eps, eps, iterations)
    if n == 4 and x.dtype == torch.bfloat16 and x.ndim == 3 and x.shape[1] == 1:
        return _FastMhcPreFn.apply(x, weight, scale, bias, n, norm_eps, eps, iterations)
    xf = x.float()
    mixes = _fixed_proj(xf, weight.float()) * torch.rsqrt(xf.square().mean(-1, keepdim=True) + norm_eps)
    pre = torch.sigmoid(mixes[..., :n] * scale[0] + bias[:n]) + eps
    post = 2 * torch.sigmoid(mixes[..., n : 2 * n] * scale[1] + bias[n : 2 * n])
    residual = (mixes[..., 2 * n :] * scale[2] + bias[2 * n :]).unflatten(-1, (n, n))
    residual = residual.softmax(-1) + eps
    residual = residual / (residual.sum(-2, keepdim=True) + eps)
    for _ in range(iterations - 1):
        residual = residual / (residual.sum(-1, keepdim=True) + eps)
        residual = residual / (residual.sum(-2, keepdim=True) + eps)
    streams = xf.unflatten(-1, (n, -1))
    layer_input = (streams * pre.unsqueeze(-1)).sum(-2).to(x.dtype)
    return layer_input, post, residual


def mhc_post_dispatch(y, x, post, residual):
    if not torch.is_grad_enabled() and post.shape[-1] == 4 and x.dtype == torch.bfloat16 and x.ndim == 3 and x.shape[1] == 1:
        return fast_mhc_post_eval(y, x, post, residual)
    if post.shape[-1] == 4 and x.dtype == torch.bfloat16 and x.ndim == 3 and x.shape[1] == 1:
        return _FastMhcPostFn.apply(y, x, post, residual)
    n = post.shape[-1]
    streams = x.float().unflatten(-1, (n, -1))
    output = residual.transpose(-1, -2) @ streams
    output = output + post.unsqueeze(-1) * y.float().unsqueeze(-2)
    return output.flatten(-2).to(x.dtype)


def install():
    layer = glm5.get_glm5_layer_module()
    orig_pre, orig_post = layer.mhc_pre, layer.mhc_post
    layer.mhc_pre = mhc_pre_dispatch
    layer.mhc_post = mhc_post_dispatch
    return orig_pre, orig_post
