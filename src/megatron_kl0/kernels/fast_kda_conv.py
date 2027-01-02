"""Bit-exact fused 4-tap causal KDA decode conv1d + history shift kernel.

Replaces the 5-op per-projection decode path (hist_in copy, raw_b copy, hist_prev shift,
FLA ShortConvolution over 4*B rows, target slice copy) with a single Triton launch that
reproduces FLA's ``causal_conv1d_fwd_kernel`` arithmetic instruction-for-instruction
(sequential FP32 tap accumulation, optional bias, ``x * tl.sigmoid(x)`` SiLU, and
``fp_downcast_rounding='rtne'``).
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only environments without Triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]


if triton is not None:

    @triton.jit
    def _fused_kda_conv_step_w4_kernel(
        raw_ptr,        # [B, D]
        hist_ptr,       # [B, 3, D] (updated in-place: [x1, x2, x3])
        weight_ptr,     # [D, 4]
        bias_ptr,       # [D] (unused when HAS_BIAS=False)
        out_ptr,        # [B, D]
        stride_raw_b,
        D: tl.constexpr,
        BD: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        APPLY_SILU: tl.constexpr,
    ):
        i_d = tl.program_id(0)
        i_b = tl.program_id(1)

        o_d = i_d * BD + tl.arange(0, BD)
        m_d = o_d < D

        h_base = i_b * (3 * D)
        x0_raw = tl.load(hist_ptr + h_base + 0 * D + o_d, mask=m_d, other=0.0)
        x1_raw = tl.load(hist_ptr + h_base + 1 * D + o_d, mask=m_d, other=0.0)
        x2_raw = tl.load(hist_ptr + h_base + 2 * D + o_d, mask=m_d, other=0.0)
        x3_raw = tl.load(raw_ptr + i_b * stride_raw_b + o_d, mask=m_d, other=0.0)

        # Shift 3-token history in-place (disjoint per (i_b, o_d)).
        tl.store(hist_ptr + h_base + 0 * D + o_d, x1_raw, mask=m_d)
        tl.store(hist_ptr + h_base + 1 * D + o_d, x2_raw, mask=m_d)
        tl.store(hist_ptr + h_base + 2 * D + o_d, x3_raw, mask=m_d)

        w0 = tl.load(weight_ptr + o_d * 4 + 0, mask=m_d, other=0.0).to(tl.float32)
        w1 = tl.load(weight_ptr + o_d * 4 + 1, mask=m_d, other=0.0).to(tl.float32)
        w2 = tl.load(weight_ptr + o_d * 4 + 2, mask=m_d, other=0.0).to(tl.float32)
        w3 = tl.load(weight_ptr + o_d * 4 + 3, mask=m_d, other=0.0).to(tl.float32)

        b_y = tl.zeros((BD,), dtype=tl.float32)
        b_y += x0_raw.to(tl.float32) * w0
        b_y += x1_raw.to(tl.float32) * w1
        b_y += x2_raw.to(tl.float32) * w2
        b_y += x3_raw.to(tl.float32) * w3

        if HAS_BIAS:
            b_y += tl.load(bias_ptr + o_d, mask=m_d, other=0.0).to(tl.float32)

        if APPLY_SILU:
            b_y = b_y * tl.sigmoid(b_y)

        tl.store(
            out_ptr + i_b * D + o_d,
            tl.cast(b_y, dtype=out_ptr.dtype.element_ty, fp_downcast_rounding="rtne"),
            mask=m_d,
        )

else:  # pragma: no cover
    _fused_kda_conv_step_w4_kernel = None


def can_use_fused_kda_conv_w4(conv, raw_b: torch.Tensor, hist_prev: torch.Tensor) -> bool:
    """Return True when ``conv`` matches the exact 4-tap depthwise causal conv1d contract."""
    if triton is None:
        return False
    if not (raw_b.is_cuda and hist_prev.is_cuda):
        return False
    if raw_b.ndim != 2 or hist_prev.ndim != 3:
        return False
    B, D = raw_b.shape
    if hist_prev.shape != (B, 3, D):
        return False
    if not hist_prev.is_contiguous() or raw_b.stride(1) != 1:
        return False
    ksize = getattr(conv, "kernel_size", None)
    if ksize != (4,) and ksize != 4:
        return False
    act = getattr(conv, "activation", None)
    if act not in (None, "silu", "swish"):
        return False
    weight = getattr(conv, "weight", None)
    if weight is None or not weight.is_cuda:
        return False
    if weight.numel() != D * 4:
        return False
    if getattr(conv, "residual", False):
        return False
    return True


def fused_kda_conv_step_w4(
    raw_b: torch.Tensor,
    hist_prev: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    out: torch.Tensor,
    *,
    apply_silu: bool,
) -> None:
    """Execute one 4-tap causal conv1d decode step and shift ``hist_prev`` in-place.

    Args:
        raw_b: ``[B, D]`` contiguous-inner new projection row.
        hist_prev: ``[B, 3, D]`` contiguous history buffer, shifted in-place.
        weight: ``[D, 1, 4]`` or ``[D, 4]`` depthwise conv weight.
        bias: Optional ``[D]`` bias tensor.
        out: Contiguous destination buffer with ``B * D`` elements (e.g. ``[B, H, Dh]``).
        apply_silu: Whether to apply SiLU (``x * sigmoid(x)``) in FP32 before RTNE cast.
    """
    B, D = raw_b.shape
    w_2d = weight.reshape(D, 4).contiguous()
    out_2d = out.reshape(B, D)
    assert out_2d.is_contiguous(), "out must be contiguous"
    has_bias = bias is not None
    bias_arg = bias.contiguous() if has_bias else raw_b
    BD = 256
    grid = (triton.cdiv(D, BD), B)
    _fused_kda_conv_step_w4_kernel[grid](
        raw_b,
        hist_prev,
        w_2d,
        bias_arg,
        out_2d,
        raw_b.stride(0),
        D=D,
        BD=BD,
        HAS_BIAS=has_bias,
        APPLY_SILU=bool(apply_silu),
        num_warps=4,
    )
