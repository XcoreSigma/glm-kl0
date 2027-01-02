"""Piecewise CUDA-Graphed Decode Engine for Shared Megatron KL0 (GLM-5.3-Flash).

Captures all static-shape segments of the 128-row decode forward into CUDA graphs:
  - Body graphs: embedding, mHC pre/post, RMSNorms, KDA projections + conv1d + finish,
    Dense MLPs, DSA projections + output projection, final_layernorm, and output_layer.
  - Per-offset KDA core graphs (keyed by ``(layer_idx, old=L%64, has_state)``): direct
    ``l2norm_fwd`` + ``chunk_kda_fwd`` with permanently cached ``cu_seqlens``/``cu_seqlens_cpu``/``chunk_indices``.
  - Keeps only dynamic DSA index selection + batched TileLang SparseMLA and
    EP MoE All-to-All eager between graph replays across arbitrary N-layer
    GLM-5.3-Flash topologies (including KDA+Dense, DSA+MoE, and KDA+MoE layers).

During capture, FLA's bounded (size=4) ``@tensor_cache`` is temporarily disabled and
permanent ``chunk_indices`` are passed explicitly to ``ShortConvolution`` and ``chunk_kda_fwd``
so no graph can ever dereference an evicted cache tensor.
"""
from __future__ import annotations

from functools import lru_cache
import os

import torch
from torch.nn import functional as F

from megatron_kl0.config import parse_bool_env
from megatron_kl0.determinism.tiled import get_raw_forward
from megatron_kl0.integrations import glm5
from megatron_kl0.kernels import fast_dsa, fast_kda_conv
from megatron_kl0.rollout.cache import dsa_cache
from megatron_kl0.rollout.cache.batched_cache_v2 import BatchedDualRolloutV2, _uniform_cu, _uniform_cu_cpu
from megatron_kl0.rollout.cache.kda_cache import BLOCK, finish as kda_finish


@lru_cache(maxsize=None)
def _cached_chunk_indices(device, batch_size: int, seg_len: int) -> torch.Tensor:
    from fla.ops.utils import prepare_chunk_indices

    cu_cpu = _uniform_cu_cpu(batch_size, seg_len)
    cu_gpu = _uniform_cu(device, batch_size, seg_len)
    return prepare_chunk_indices(cu_gpu, BLOCK, cu_seqlens_cpu=cu_cpu)


def _capture_graph(fn, pool, stream):
    """Warmup on ``stream`` and capture ``fn`` into a CUDA graph on the same stream.

    Disables FLA's bounded (size=4) ``@tensor_cache`` during warmup/capture so no
    captured graph can bake a dangling pointer to an evictable FLA cache tensor
    (e.g., ``prepare_chunk_offsets`` or ``prepare_chunk_indices``).
    """
    import fla.utils as fla_utils

    prev_disable = getattr(fla_utils, "FLA_DISABLE_TENSOR_CACHE", False)
    fla_utils.FLA_DISABLE_TENSOR_CACHE = True
    try:
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            fn()
            fn()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=pool, stream=stream):
            fn()
        torch.cuda.synchronize()
        return g
    finally:
        fla_utils.FLA_DISABLE_TENSOR_CACHE = prev_disable


def _can_split_moe_graph(mlp) -> bool:
    """Return True when ``mlp`` exposes static pre/post MoE sub-steps safe for body-graph capture."""
    required = (
        "select_token_dispatcher",
        "shared_experts_compute",
        "route",
        "preprocess",
        "dispatch",
        "routed_experts_compute",
        "combine",
    )
    if not all(callable(getattr(mlp, name, None)) for name in required):
        return False
    td = getattr(mlp, "token_dispatcher", None)
    if td is None or not callable(getattr(td, "combine_postprocess", None)):
        return False
    if getattr(mlp, "shared_expert_overlap", False):
        return False
    cfg = getattr(mlp, "config", None)
    if cfg is not None:
        if getattr(cfg, "moe_latent_size", None):
            return False
        if getattr(cfg, "moe_megakernel_backend", None) is not None:
            return False
    fwd_map = getattr(mlp, "fwd_execution_map", None)
    if fwd_map is not None and not all(k in fwd_map for k in ("route", "expert_compute", "postprocess")):
        return False
    return True


def _can_direct_deepep_stream(mlp) -> bool:
    """Return True when ``mlp`` can execute DeepEP dispatch/combine directly on the active stream.

    Preconditions match MCore ``MoEFlexTokenDispatcher`` + ``_DeepepManager`` when
    ``tp_size == 1`` and ``capacity_factor is None`` so routing metadata ``(token_probs,
    token_indices)`` can be computed inside the body CUDA graph and DeepEP's normal
    (non-low-latency) kernel can run directly on the compute stream without ``FusedDispatch``
    / ``FusedCombine`` autograd wrappers or cross-stream ``EventOverlap`` hops.
    """
    td = getattr(mlp, "token_dispatcher", None)
    if td is None:
        return False
    if getattr(td, "tp_size", 1) != 1:
        return False
    if getattr(td, "shared_experts", None) is not None:
        return False
    cm = getattr(td, "_comm_manager", None)
    if cm is None or type(cm).__name__ != "_DeepepManager":
        return False
    if getattr(cm, "capacity_factor", None) is not None:
        return False
    if getattr(cm, "group", None) is None:
        return False
    if not isinstance(getattr(cm, "num_experts", None), int):
        return False
    if not isinstance(getattr(cm, "router_topk", None), int):
        return False
    cm_cfg = getattr(cm, "config", None)
    if cm_cfg is not None and getattr(cm_cfg, "moe_router_padding_for_quantization", False):
        return False
    try:
        from megatron.core.transformer.moe import fused_a2a
    except Exception:
        return False
    return callable(getattr(fused_a2a, "get_buffer", None)) and callable(
        getattr(fused_a2a, "get_hidden_bytes", None)
    )


def _cuda_multi_stream_overlap_safe() -> bool:
    """Return False when CUDA_DEVICE_MAX_CONNECTIONS=1 forces a single GPU hardware queue.

    With one hardware work queue, concurrent side-stream graph replay cannot overlap with
    main-stream DeepEP and can introduce false cross-stream dependencies that deadlock
    intranode NVLink DeepEP dispatch kernels.
    """
    return os.environ.get("CUDA_DEVICE_MAX_CONNECTIONS", "").strip() != "1"


def _can_fast_decode_router(mlp) -> bool:
    """Return True when ``mlp.router`` supports direct active-row top-k routing without dense scatter."""
    router = getattr(mlp, "router", None)
    if router is None or type(router).__name__ != "TopKRouter":
        return False
    if not callable(getattr(router, "gating", None)):
        return False
    td = getattr(mlp, "token_dispatcher", None)
    cm = getattr(td, "_comm_manager", None) if td is not None else None
    if cm is None:
        return False
    if getattr(router, "topk", None) != getattr(cm, "router_topk", None):
        return False
    if getattr(router, "num_experts", None) != getattr(cm, "num_experts", None):
        return False
    if getattr(router, "capacity_factor", None) is not None:
        return False
    if getattr(router, "enable_expert_tensor_parallelism", False):
        return False
    if getattr(router, "input_jitter", None) is not None:
        return False
    cfg = getattr(router, "config", None)
    if cfg is None:
        return False
    if getattr(cfg, "moe_expert_capacity_factor", None) is not None:
        return False
    if getattr(cfg, "moe_router_padding_for_quantization", False):
        return False
    if getattr(cfg, "moe_router_fusion", False):
        return False
    if getattr(cfg, "moe_router_force_load_balancing", False):
        return False
    if getattr(cfg, "moe_router_score_function", "softmax") not in ("softmax", "sigmoid"):
        return False
    try:
        from megatron.core.transformer.moe.moe_utils import topk_routing_with_score_function
    except Exception:
        return False
    return callable(topk_routing_with_score_function)


class _PinnedRing:
    """Bounded pinned-CPU staging ring with per-slot CUDA events for race-free async H2D copies."""

    def __init__(self, shape: tuple[int, ...], dtype: torch.dtype, depth: int = 16):
        self.bufs = [torch.zeros(shape, dtype=dtype, pin_memory=True) for _ in range(depth)]
        self.events = [torch.cuda.Event() for _ in range(depth)]
        self.used = [False] * depth
        self.cursor = 0

    def acquire(self) -> tuple[int, torch.Tensor]:
        idx = self.cursor
        self.cursor = (idx + 1) % len(self.bufs)
        if self.used[idx]:
            self.events[idx].synchronize()
        return idx, self.bufs[idx]

    def mark_copied(self, idx: int):
        self.events[idx].record()
        self.used[idx] = True


class PiecewiseGraphDecoder:
    """Persistent piecewise CUDA-graph runner bound to fixed-address rollout cache buffers."""

    def __init__(
        self,
        model,
        batch_size: int,
        tile: int = 128,
        max_seq_len: int = 4096,
        *,
        mask_dummy: bool | None = None,
        graph_moe_static: bool | None = None,
        graph_dsa_mla: bool | None = None,
        direct_deepep_stream: bool | None = None,
        fast_decode_router: bool | None = None,
        overlap_shared_experts: bool | None = None,
        mhc_active_rows: bool | None = None,
        fused_kda_conv: bool | None = None,
        empty_rank_fastpath: bool | None = None,
        gpu_alive_mask: bool | None = None,
    ):
        g5n_attn = glm5.get_glm5_attention_module()

        self.model = model
        self.gpt = glm5.unwrap_gpt_model(model)
        self.layers = list(self.gpt.decoder.layers)
        self.layout = glm5.graph_layout(self.layers, g5n_attn)
        self.is_kda = tuple(entry.is_kda for entry in self.layout)
        self.has_router = tuple(entry.has_router for entry in self.layout)
        self.segments = glm5.plan_piecewise_segments(self.layout)
        self.batch_size = batch_size
        self.tile = tile
        self.max_seq_len = max_seq_len
        self._graph_moe_static = (
            parse_bool_env("MEGATRON_KL0_GRAPH_MOE_STATIC", True)
            if graph_moe_static is None
            else bool(graph_moe_static)
        )
        self._graph_dsa_mla = (
            parse_bool_env("MEGATRON_KL0_GRAPH_DSA_MLA", True)
            if graph_dsa_mla is None
            else bool(graph_dsa_mla)
        )
        self._direct_deepep_stream = (
            parse_bool_env("MEGATRON_KL0_DIRECT_DEEPEP_STREAM", True)
            if direct_deepep_stream is None
            else bool(direct_deepep_stream)
        )
        self._fast_decode_router = (
            parse_bool_env("MEGATRON_KL0_FAST_DECODE_ROUTER", True)
            if fast_decode_router is None
            else bool(fast_decode_router)
        )
        self._overlap_shared_experts = (
            (
                parse_bool_env("MEGATRON_KL0_OVERLAP_SHARED_EXPERTS", True)
                if overlap_shared_experts is None
                else bool(overlap_shared_experts)
            )
            and _cuda_multi_stream_overlap_safe()
        )
        self._mhc_active_rows_flag = (
            parse_bool_env("MEGATRON_KL0_MHC_ACTIVE_ROWS", True)
            if mhc_active_rows is None
            else bool(mhc_active_rows)
        )
        self._fused_kda_conv = (
            parse_bool_env("MEGATRON_KL0_FUSED_KDA_CONV", True)
            if fused_kda_conv is None
            else bool(fused_kda_conv)
        )
        self._empty_rank_fastpath = (
            parse_bool_env("MEGATRON_KL0_EMPTY_RANK_FASTPATH", True)
            if empty_rank_fastpath is None
            else bool(empty_rank_fastpath)
        )
        self._gpu_alive_mask_enabled = (
            parse_bool_env("MEGATRON_KL0_GPU_ALIVE_MASK", True)
            if gpu_alive_mask is None
            else bool(gpu_alive_mask)
        )
        self._moe_split_graph = tuple(
            bool(self._graph_moe_static and self.has_router[i] and _can_split_moe_graph(self.layers[i].mlp))
            for i in range(len(self.layers))
        )
        self._moe_direct_deepep = [
            bool(
                self._direct_deepep_stream
                and self._moe_split_graph[i]
                and _can_direct_deepep_stream(self.layers[i].mlp)
            )
            for i in range(len(self.layers))
        ]
        self._moe_fast_router = [
            bool(
                self._fast_decode_router
                and self._moe_direct_deepep[i]
                and _can_fast_decode_router(self.layers[i].mlp)
            )
            for i in range(len(self.layers))
        ]
        self._moe_se_overlap = [False] * len(self.layers)
        self._moe_layer_indices = tuple(i for i, has_r in enumerate(self.has_router) if has_r)
        self._all_moe_direct_deepep = False
        self.dev = next(self.gpt.parameters()).device
        self.dtype = next(self.gpt.parameters()).dtype
        self.body_pool = torch.cuda.graph_pool_handle()
        self.kda_pool = torch.cuda.graph_pool_handle()
        self.se_pool = torch.cuda.graph_pool_handle()
        self._cap_stream = torch.cuda.Stream(device=self.dev)
        self._se_stream = torch.cuda.Stream(device=self.dev)
        self._ev_moe_in_ready = torch.cuda.Event()
        self._ev_se_done = torch.cuda.Event()
        self._se_graphs: dict[int, torch.cuda.CUDAGraph] = {}

        self.cache = BatchedDualRolloutV2(
            model, batch_size=batch_size, tile=tile, max_seq_len=max_seq_len, mask_dummy=mask_dummy
        )
        kda_map = {c.layer: c for c in self.cache.kda_layers}
        dsa_map = {c.layer: c for c in self.cache.dsa_layers}
        self.layer_caches = [kda_map.get(L.self_attention) or dsa_map.get(L.self_attention) for L in self.layers]
        if any(c is None for c in self.layer_caches):
            raise RuntimeError("Missing rollout layer cache for one or more decoder layers")
        self._first_kda_cache = self.cache.kda_layers[0] if self.cache.kda_layers else None

        H_model = self.gpt.config.hidden_size
        hc_mult = self.layers[0].hf_config.hc_mult
        V = self.gpt.output_layer.weight.shape[0]
        self.dec_tokens = torch.zeros((1, tile), dtype=torch.long, device=self.dev)
        self.logits_buf = torch.zeros((1, tile, V), dtype=self.dtype, device=self.dev)
        self.h_streams = torch.zeros((tile, 1, hc_mult * H_model), dtype=self.dtype, device=self.dev)
        self._h_streams_tmp = torch.zeros((tile, 1, hc_mult * H_model), dtype=self.dtype, device=self.dev)
        self._mhc_layer_in = torch.zeros((tile, 1, H_model), dtype=self.dtype, device=self.dev)
        self._final_h_pad = torch.zeros((tile, 1, H_model), dtype=self.dtype, device=self.dev)
        self._use_mhc_active_rows = False
        self.post_a = [torch.zeros((tile, 1, hc_mult), dtype=torch.float32, device=self.dev) for _ in self.layers]
        self.res_a = [torch.zeros((tile, 1, hc_mult, hc_mult), dtype=torch.float32, device=self.dev) for _ in self.layers]
        self.post_f = [torch.zeros((tile, 1, hc_mult), dtype=torch.float32, device=self.dev) for _ in self.layers]
        self.res_f = [torch.zeros((tile, 1, hc_mult, hc_mult), dtype=torch.float32, device=self.dev) for _ in self.layers]
        self.moe_in = torch.zeros((tile, 1, H_model), dtype=self.dtype, device=self.dev)
        self.moe_out = torch.zeros((tile, 1, H_model), dtype=self.dtype, device=self.dev)
        self.moe_in_2d = self.moe_in.view(tile, H_model)
        self.moe_in_b = self.moe_in_2d[:batch_size]
        self.moe_out_2d = self.moe_out.view(tile, H_model)
        self.moe_out_b = self.moe_out_2d[:batch_size]
        self._moe_meta_rows = batch_size if self.cache._mask_dummy else tile
        self.moe_shared_out: dict[int, torch.Tensor | None] = {}
        self.moe_probs: dict[int, torch.Tensor] = {}
        self.moe_routing_map: dict[int, torch.Tensor] = {}
        self.moe_tok_probs: dict[int, torch.Tensor] = {}
        self.moe_tok_indices: dict[int, torch.Tensor] = {}
        self._deepep_buf_cache: dict[int, tuple[object, object]] = {}
        self._empty_moe_x = torch.empty((0, H_model), dtype=self.dtype, device=self.dev)
        self._empty_moe_idx: dict[int, torch.Tensor] = {}
        self._empty_moe_probs: dict[int, torch.Tensor] = {}
        self._slot_alive_mask = torch.ones((batch_size, 1), dtype=torch.bool, device=self.dev)
        self._neg1_i64 = torch.tensor(-1, dtype=torch.int64, device=self.dev)
        self._zero_f32 = torch.tensor(0.0, dtype=torch.float32, device=self.dev)

        self.kda_x = {}
        self.kda_new = {}
        self.kda_core_out = {}
        self.kda_z_pad = {}
        for i, L in enumerate(self.layers):
            if self.is_kda[i]:
                sa = L.self_attention
                H, Dh = sa.heads, sa.head_dim
                self.kda_x[i] = torch.zeros((1, tile, H_model), dtype=self.dtype, device=self.dev)
                self.kda_new[i] = (
                    torch.zeros((batch_size, H, Dh), dtype=self.dtype, device=self.dev),
                    torch.zeros((batch_size, H, Dh), dtype=self.dtype, device=self.dev),
                    torch.zeros((batch_size, H, Dh), dtype=self.dtype, device=self.dev),
                    torch.zeros((batch_size, H, Dh), dtype=self.dtype, device=self.dev),
                    torch.zeros((batch_size, H), dtype=self.dtype, device=self.dev),
                )
                self.kda_core_out[i] = torch.zeros((1, batch_size, H, Dh), dtype=self.dtype, device=self.dev)
                self.kda_z_pad[i] = torch.zeros((1, tile, H * Dh), dtype=self.dtype, device=self.dev)

        self.dsa_bufs = {}
        self._dsa_zero_attn = {}
        aligned_max_len = (max_seq_len + tile - 1) // tile * tile
        for i, L in enumerate(self.layers):
            if not self.is_kda[i]:
                sa = L.self_attention
                idx = sa.indexer
                width = (idx.topk + idx.pool_size - 1 + 63) // 64 * 64
                max_pools = max(1, aligned_max_len // idx.pool_size)
                ix_buf = torch.full((batch_size, 1, 1, width), -1, dtype=torch.int32, device=self.dev)
                ix_buf[:, 0, 0, 0] = 0
                self.dsa_bufs[i] = dict(
                    q_new=torch.zeros((batch_size, 1, sa.heads, sa.kv_rank + 64), dtype=self.dtype, device=self.dev),
                    kv_new=torch.zeros((batch_size, sa.kv_rank + 64), dtype=self.dtype, device=self.dev),
                    iq_new=torch.zeros((batch_size, 1, idx.heads, idx.dim), dtype=self.dtype, device=self.dev),
                    ik_new=torch.zeros((batch_size, idx.dim), dtype=self.dtype, device=self.dev),
                    w_new=torch.zeros((batch_size, 1, idx.heads), dtype=torch.float32, device=self.dev),
                    g_new=torch.zeros((batch_size, idx.index_kpool_compress_gate.shape[0]), dtype=self.dtype, device=self.dev),
                    wv=torch.zeros((sa.heads, sa.v_dim, sa.kv_rank), dtype=self.dtype, device=self.dev),
                    ix_buf=ix_buf,
                    scores_buf=torch.empty((batch_size, 1, max_pools), dtype=torch.float32, device=self.dev),
                )
                self._dsa_zero_attn[i] = torch.zeros(
                    (batch_size, sa.heads, sa.kv_rank), dtype=self.dtype, device=self.dev
                )

        self._body_captured = False
        self._body_graphs: dict[str, torch.cuda.CUDAGraph] = {}
        self._kda_graphs: dict[tuple[int, int, bool], torch.cuda.CUDAGraph] = {}
        self._kda_hetero_graphs: dict[tuple[int, int, bool], torch.cuda.CUDAGraph] = {}
        self._kda_zero_out = {
            i: torch.zeros((batch_size, L.self_attention.heads, L.self_attention.head_dim), dtype=self.dtype, device=self.dev)
            for i, L in enumerate(self.layers)
            if self.is_kda[i]
        }
        self._slot_arange = torch.arange(batch_size, dtype=torch.long, device=self.dev)
        self._hetero_old_idx = torch.zeros((batch_size,), dtype=torch.long, device=self.dev)
        self._hetero_active_mask = torch.zeros((batch_size, 1, 1), dtype=torch.bool, device=self.dev)
        self._hetero_commit_mask = torch.zeros((batch_size, 1, 1, 1), dtype=torch.bool, device=self.dev)
        self._hetero_old_ring = _PinnedRing((batch_size,), torch.long)
        self._hetero_act_ring = _PinnedRing((batch_size,), torch.bool)
        self._hetero_com_ring = _PinnedRing((batch_size,), torch.bool)
        self._dsa_active_mask = torch.ones((batch_size, 1, 1), dtype=torch.bool, device=self.dev)
        self._dsa_all_active = True
        self._dsa_mask_key: tuple[int, ...] | None = None
        self._dsa_mask_ring = _PinnedRing((batch_size,), torch.bool)
        self._dsa_idx_gpu = torch.zeros((batch_size,), dtype=torch.long, device=self.dev)
        self._dsa_L_gpu = torch.zeros((batch_size,), dtype=torch.long, device=self.dev)
        self._dsa_idx_ring = _PinnedRing((batch_size,), torch.long)
        self._dsa_L_ring = _PinnedRing((batch_size,), torch.long)
        self._dsa_pos_ring = _PinnedRing((batch_size,), torch.long)

    def prepare_rollout(self):
        """Reset logical counters while keeping fixed-address GPU cache buffers intact."""
        for c in self.cache.kda_layers:
            if c._alloc_done and c.batch_size == self.batch_size:
                c.lengths = [0] * self.batch_size
                c.uniform_len = None
                c.active_slots = None
                c.has_state = [False] * self.batch_size
                c.mode = "off"
                c.slot_idx = 0
                c.stats = dict(prefill=0, decode_steps=0, decode_tokens=0)
            else:
                c.reset(self.batch_size)
        for c in self.cache.dsa_layers:
            if c._alloc_done and c.batch_size == self.batch_size and c.max_seq_len >= self.max_seq_len:
                c.lengths = [0] * self.batch_size
                c.uniform_len = None
                c.active_slots = None
                c.mode = "off"
                c.slot_idx = 0
                c._attn_out.zero_()
                c.stats = dict(prefill=0, decode_steps=0, decode_tokens=0)
            else:
                c.reset(self.batch_size, self.max_seq_len)

        for db in self.dsa_bufs.values():
            db["ix_buf"].fill_(-1)
            db["ix_buf"][:, 0, 0, 0] = 0
        self.moe_out.zero_()
        self._slot_alive_mask.fill_(True)
        self._dsa_active_mask.fill_(True)
        self._dsa_all_active = True
        self._dsa_mask_key = None

    def reset_slot_alive_mask(self) -> None:
        """Reset all batch slots to alive (used after chunked decode steps)."""
        self._slot_alive_mask.fill_(True)

    def slot_alive_mask_view(self) -> torch.Tensor:
        """Return 1D ``[batch_size]`` boolean view of the GPU-resident alive mask."""
        return self._slot_alive_mask.view(self.batch_size)

    def _check_mhc_active_rows_eligible(self) -> bool:
        if not (self._mhc_active_rows_flag and self.cache._mask_dummy and self.batch_size < self.tile):
            return False
        if not parse_bool_env("MEGATRON_KL0_FAST_MHC_PROJ", True):
            return False
        if self.dev.type != "cuda" or self.dtype != torch.bfloat16:
            return False
        if self.layers[0].hf_config.hc_mult != 4:
            return False
        try:
            g5n = glm5.get_glm5_layer_module()
            from megatron_kl0.kernels import fast_mhc

            return (
                getattr(g5n, "mhc_pre", None) is fast_mhc.mhc_pre_dispatch
                and getattr(g5n, "mhc_post", None) is fast_mhc.mhc_post_dispatch
            )
        except Exception:
            return False

    def _run_mhc_pre(self, L, kind: str, h_in: torch.Tensor, post_buf: torch.Tensor, res_buf: torch.Tensor):
        cfg = L.hf_config
        if self._use_mhc_active_rows:
            from megatron_kl0.kernels import fast_mhc

            fast_mhc.fast_mhc_pre_eval_into(
                h_in,
                getattr(L, f"hc_{kind}_fn"),
                getattr(L, f"hc_{kind}_scale"),
                getattr(L, f"hc_{kind}_base"),
                cfg.hc_mult,
                cfg.rms_norm_eps,
                cfg.hc_eps,
                cfg.hc_sinkhorn_iters,
                self._mhc_layer_in,
                post_buf,
                res_buf,
                active_rows=self.batch_size,
            )
            return self._mhc_layer_in
        g5n = glm5.get_glm5_layer_module()
        x, post, res = g5n.mhc_pre(
            h_in,
            getattr(L, f"hc_{kind}_fn"),
            getattr(L, f"hc_{kind}_scale"),
            getattr(L, f"hc_{kind}_base"),
            cfg.hc_mult,
            cfg.rms_norm_eps,
            cfg.hc_eps,
            cfg.hc_sinkhorn_iters,
        )
        post_buf.copy_(post)
        res_buf.copy_(res)
        return x

    def _run_mhc_post(
        self,
        y_out: torch.Tensor,
        h_in: torch.Tensor,
        post_buf: torch.Tensor,
        res_buf: torch.Tensor,
    ) -> torch.Tensor:
        if self._use_mhc_active_rows:
            from megatron_kl0.kernels import fast_mhc

            h_dst = self._h_streams_tmp if (h_in is self.h_streams) else self.h_streams
            fast_mhc.fast_mhc_post_eval_into(
                y_out,
                h_in,
                post_buf,
                res_buf,
                h_dst,
                active_rows=self.batch_size,
            )
            return h_dst
        g5n = glm5.get_glm5_layer_module()
        return g5n.mhc_post(y_out, h_in, post_buf, res_buf)

    def _kda_pre_ops(self, i: int, x: torch.Tensor):
        c = self.layer_caches[i]
        layer = c.layer
        B = self.batch_size
        shape = (layer.heads, layer.head_dim)
        x_1th = x.transpose(0, 1)
        self.kda_x[i].copy_(x_1th)
        cu_conv = None
        cu_conv_cpu = None
        ci_conv = None
        q_new, k_new, v_new, g_new, b_new = self.kda_new[i]
        targets = (q_new, k_new, v_new)
        for idx_n, name in enumerate(("q", "k", "v")):
            raw_b = getattr(layer, name + "_proj")(x_1th)[0, :B]
            conv = getattr(layer, name + "_conv1d")
            hp = c.hist_prev[name]
            if self._fused_kda_conv and fast_kda_conv.can_use_fused_kda_conv_w4(conv, raw_b, hp):
                fast_kda_conv.fused_kda_conv_step_w4(
                    raw_b,
                    hp,
                    conv.weight,
                    getattr(conv, "bias", None),
                    targets[idx_n],
                    apply_silu=getattr(conv, "activation", None) in ("silu", "swish"),
                )
            else:
                if cu_conv is None:
                    cu_conv = _uniform_cu(self.dev, B, 4)
                    cu_conv_cpu = _uniform_cu_cpu(B, 4)
                    ci_conv = _cached_chunk_indices(self.dev, B, 4)
                hi = c.hist_in[name]
                hi[:, :3].copy_(hp)
                hi[:, 3].copy_(raw_b)
                hp.copy_(hi[:, 1:])
                y_flat, _ = conv(
                    hi.view(1, B * 4, -1),
                    cu_seqlens=cu_conv,
                    cu_seqlens_cpu=cu_conv_cpu,
                    chunk_indices=ci_conv,
                )
                targets[idx_n].copy_(y_flat.view(B, 4, -1)[:, 3].unflatten(-1, shape))
        g_new.copy_(layer.f_b_proj(layer.f_a_proj(x_1th))[0, :B].unflatten(-1, shape))
        b_new.copy_(layer.b_proj(x_1th).sigmoid()[0, :B])

    def _op_embed_expand(self):
        L0 = self.layers[0]
        h0 = self.gpt.embedding(input_ids=self.dec_tokens, position_ids=None)
        hc = L0.hf_config.hc_mult
        if self._use_mhc_active_rows:
            B = self.batch_size
            h_exp_b = h0[:B].unsqueeze(-2).expand(B, 1, hc, h0.shape[-1]).flatten(-2).contiguous()
            self.h_streams[:B].copy_(h_exp_b)
            return
        h_exp = h0.unsqueeze(-2).expand(*h0.shape[:-1], hc, h0.shape[-1]).flatten(-2).contiguous()
        self.h_streams.copy_(h_exp)

    def _op_attn_pre(self, i: int):
        Li = self.layers[i]
        x = self._run_mhc_pre(Li, "attn", self.h_streams, self.post_a[i], self.res_a[i])
        x = Li.input_layernorm(x)
        if self.is_kda[i]:
            self._kda_pre_ops(i, x)
        else:
            self._dsa_pre_ops(i, x)

    def _op_kda_post(self, i: int) -> torch.Tensor:
        c = self.layer_caches[i]
        layer = c.layer
        B = self.batch_size
        if B < self.tile and i in self.kda_z_pad:
            gate_b = layer.g_b_proj(layer.g_a_proj(self.kda_x[i]))[:, :B].reshape(
                B * layer.heads, layer.head_dim
            )
            z_b = layer.o_norm(self.kda_core_out[i].reshape(B * layer.heads, layer.head_dim), gate_b)
            self.kda_z_pad[i][0, :B].copy_(z_b.view(B, layer.heads * layer.head_dim))
            out_b = layer.o_proj(self.kda_z_pad[i])[:, :B].transpose(0, 1).contiguous()
        else:
            out_b = kda_finish(layer, self.kda_x[i], self.kda_core_out[i])
        if self._use_mhc_active_rows:
            return self._run_mhc_post(out_b, self.h_streams, self.post_a[i], self.res_a[i])
        out = out_b if B == self.tile else F.pad(out_b, (0, 0, 0, 0, 0, self.tile - B))
        return self._run_mhc_post(out, self.h_streams, self.post_a[i], self.res_a[i])

    def _op_dsa_post(self, i: int) -> torch.Tensor:
        ci = self.layer_caches[i]
        db = self.dsa_bufs[i]
        B = self.batch_size
        if getattr(self, "_graph_dsa_mla", False):
            ob, _ = ci._mla_kernel(db["q_new"], ci.kv_buf, db["ix_buf"])
            ci._attn_out[:B].copy_(
                torch.where(self._dsa_active_mask, ob[:, 0], self._dsa_zero_attn[i])
            )
        value = torch.bmm(ci._attn_out.transpose(0, 1), db["wv"].transpose(1, 2)).transpose(0, 1)
        out_b = ci.layer.o_proj(value.flatten(1))[:B]
        if self._use_mhc_active_rows:
            return self._run_mhc_post(out_b.unsqueeze(1), self.h_streams, self.post_a[i], self.res_a[i])
        out = out_b if B == self.tile else F.pad(out_b, (0, 0, 0, self.tile - B))
        return self._run_mhc_post(out.unsqueeze(1), self.h_streams, self.post_a[i], self.res_a[i])

    def _op_dense_mlp(self, i: int, h: torch.Tensor) -> torch.Tensor:
        Li = self.layers[i]
        x_f = self._run_mhc_pre(Li, "ffn", h, self.post_f[i], self.res_f[i])
        x_f = Li.pre_mlp_layernorm(x_f)
        out_f, bias_f = Li.mlp(x_f)
        if bias_f is not None:
            out_f = out_f + bias_f
        y_in = out_f[: self.batch_size] if self._use_mhc_active_rows else out_f
        return self._run_mhc_post(y_in, h, self.post_f[i], self.res_f[i])

    def _is_moe_split(self, i: int) -> bool:
        flags = getattr(self, "_moe_split_graph", None)
        return bool(flags and i < len(flags) and flags[i])

    def _is_moe_direct_deepep(self, i: int) -> bool:
        flags = getattr(self, "_moe_direct_deepep", None)
        return bool(flags and i < len(flags) and flags[i])

    def _is_moe_fast_router(self, i: int) -> bool:
        flags = getattr(self, "_moe_fast_router", None)
        return bool(flags and i < len(flags) and flags[i])

    def _is_moe_se_overlap(self, i: int) -> bool:
        flags = getattr(self, "_moe_se_overlap", None)
        return bool(flags and i < len(flags) and flags[i])

    @staticmethod
    def _fast_decode_route(mlp, moe_in: torch.Tensor, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Direct active-row TopK routing keeping 128-row tiled gating while skipping dense scatter."""
        from megatron.core.transformer.moe.moe_utils import topk_routing_with_score_function

        router = mlp.router
        cfg = router.config
        logits = router.gating(moe_in)
        logits_b = logits.view(-1, router.num_experts)[:rows]
        expert_bias = (
            getattr(router, "expert_bias", None)
            if getattr(router, "enable_expert_bias", False)
            else None
        )
        tok_probs, tok_indices = topk_routing_with_score_function(
            logits_b,
            router.topk,
            use_pre_softmax=getattr(cfg, "moe_router_pre_softmax", False),
            num_groups=getattr(cfg, "moe_router_num_groups", None),
            group_topk=getattr(cfg, "moe_router_group_topk", None),
            scaling_factor=getattr(cfg, "moe_router_topk_scaling_factor", None),
            score_function=getattr(cfg, "moe_router_score_function", "softmax"),
            expert_bias=expert_bias,
            fused=False,
            dense_output=True,
        )
        if tok_probs.dtype != torch.float32:
            tok_probs = tok_probs.float()
        if tok_indices.dtype != torch.int64:
            tok_indices = tok_indices.to(torch.int64)
        return tok_probs, tok_indices

    @staticmethod
    def _extract_deepep_routing_metadata(
        probs: torch.Tensor,
        routing_map: torch.Tensor,
        rows: int,
        router_topk: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Graph-capturable equivalent of ``_DeepepManager.setup_metadata`` (``tp_size == 1``, no capacity drop)."""
        probs_2d = probs[:rows].reshape(rows, -1)
        if routing_map.dtype == torch.bool:
            tok_probs, tok_indices = torch.topk(probs_2d, router_topk, dim=-1)
        else:
            tok_indices = routing_map[:rows].reshape(rows, -1).contiguous()
            if tok_indices.dtype != torch.int64:
                tok_indices = tok_indices.to(torch.int64)
            invalid_routes = tok_indices < 0
            tok_probs = probs_2d.gather(1, tok_indices.masked_fill(invalid_routes, 0))
            tok_probs = tok_probs.masked_fill(invalid_routes, 0)
        if tok_probs.dtype != torch.float32:
            tok_probs = tok_probs.float()
        return tok_probs, tok_indices

    def _op_moe_pre(self, i: int):
        Li = self.layers[i]
        x_f = self._run_mhc_pre(Li, "ffn", self.h_streams, self.post_f[i], self.res_f[i])
        self.moe_in.copy_(Li.pre_mlp_layernorm(x_f))
        if self._is_moe_split(i):
            mlp = Li.mlp
            if not self._is_moe_se_overlap(i):
                shared_out = mlp.shared_experts_compute(self.moe_in)
                if shared_out is not None:
                    if self._use_mhc_active_rows:
                        self.moe_shared_out[i][: self.batch_size].copy_(shared_out[: self.batch_size])
                    else:
                        self.moe_shared_out[i].copy_(shared_out)
            if self._is_moe_direct_deepep(i):
                if self._is_moe_fast_router(i):
                    tok_probs, tok_indices = self._fast_decode_route(mlp, self.moe_in, self._moe_meta_rows)
                else:
                    probs, routing_map = mlp.route(self.moe_in)
                    cm = mlp.token_dispatcher._comm_manager
                    tok_probs, tok_indices = self._extract_deepep_routing_metadata(
                        probs, routing_map, self._moe_meta_rows, cm.router_topk
                    )
                if self._gpu_alive_mask_enabled and self.cache._mask_dummy:
                    tok_indices = torch.where(self._slot_alive_mask, tok_indices, self._neg1_i64)
                    tok_probs = torch.where(self._slot_alive_mask, tok_probs, self._zero_f32)
                self.moe_tok_probs[i].copy_(tok_probs)
                self.moe_tok_indices[i].copy_(tok_indices)
            else:
                probs, routing_map = mlp.route(self.moe_in)
                self.moe_probs[i].copy_(probs)
                self.moe_routing_map[i].copy_(routing_map)

    def _op_moe_post(self, i: int) -> torch.Tensor:
        if self._use_mhc_active_rows:
            B = self.batch_size
            out = self.moe_out[:B]
            if self._is_moe_split(i):
                shared_buf = self.moe_shared_out.get(i)
                if shared_buf is not None:
                    out = out + shared_buf[:B]
            return self._run_mhc_post(out, self.h_streams, self.post_f[i], self.res_f[i])
        out = self.moe_out
        if self._is_moe_split(i):
            shared_buf = self.moe_shared_out.get(i)
            if shared_buf is not None:
                out = out + shared_buf
        return self._run_mhc_post(out, self.h_streams, self.post_f[i], self.res_f[i])

    def _op_final_head(self, last_i: int, h: torch.Tensor):
        L_last = self.layers[last_i]
        B = self.batch_size
        if self._use_mhc_active_rows:
            self._final_h_pad[:B].copy_(
                h[:B].unflatten(-1, (L_last.hf_config.hc_mult, -1)).float().mean(-2).to(h.dtype)
            )
            h_norm = self.gpt.decoder.final_layernorm(self._final_h_pad)
        else:
            h_mean = h.unflatten(-1, (L_last.hf_config.hc_mult, -1)).float().mean(-2).to(h.dtype)
            h_norm = self.gpt.decoder.final_layernorm(h_mean)
        out_fn = get_raw_forward(self.gpt.output_layer)
        logits, _ = out_fn(h_norm)
        self.logits_buf[0, :B].copy_(logits[:B, 0])

    def _exec_segment(self, seg: glm5.BodySegment):
        h = self.h_streams
        h_dirty = False
        B = self.batch_size

        use_active_mhc = bool(getattr(self, "_use_mhc_active_rows", False))

        def _commit_h():
            nonlocal h, h_dirty
            if h_dirty:
                if h is not self.h_streams:
                    if use_active_mhc:
                        self.h_streams[:B].copy_(h[:B])
                    else:
                        self.h_streams.copy_(h)
                h = self.h_streams
                h_dirty = False

        for op, idx in seg.ops:
            if op == "embed_expand":
                self._op_embed_expand()
                h = self.h_streams
                h_dirty = False
            elif op == "attn_pre":
                _commit_h()
                self._op_attn_pre(idx)
            elif op == "kda_post":
                h = self._op_kda_post(idx)
                h_dirty = h is not self.h_streams
            elif op == "dsa_post":
                h = self._op_dsa_post(idx)
                h_dirty = h is not self.h_streams
            elif op == "dense_mlp":
                h = self._op_dense_mlp(idx, h)
                h_dirty = h is not self.h_streams
            elif op == "moe_pre":
                _commit_h()
                self._op_moe_pre(idx)
            elif op == "moe_post":
                h = self._op_moe_post(idx)
                h_dirty = h is not self.h_streams
            elif op == "final_head":
                self._op_final_head(idx, h)
                h_dirty = False
            else:
                raise ValueError(f"Unknown body graph op: {op!r}")
        _commit_h()

    def _dsa_pre_ops(self, i: int, x: torch.Tensor):
        c = self.layer_caches[i]
        B = self.batch_size
        p_all, wv = dsa_cache.project(c.layer, x.squeeze(1), score_rows=None)
        db = self.dsa_bufs[i]
        db["q_new"].copy_(F.pad(p_all["q"][:B], (0, 64)).unsqueeze(1))
        db["kv_new"].copy_(F.pad(p_all["kv"][:B, None], (0, 64))[:, 0])
        db["iq_new"].copy_(p_all["iq"][:B, None])
        db["ik_new"].copy_(p_all["ik"][:B])
        db["w_new"].copy_(p_all["weights"][:B, None])
        db["g_new"].copy_(p_all["gates"][:B])
        db["wv"].copy_(wv)

    def _ensure_moe_split_buffers(self):
        flags = getattr(self, "_moe_split_graph", None)
        if not flags:
            self._all_moe_direct_deepep = all(self._is_moe_direct_deepep(i) for i in self._moe_layer_indices)
            return
        tok_probs_map = getattr(self, "moe_tok_probs", None)
        for i, split in enumerate(flags):
            if not split:
                continue
            if i in self.moe_probs or (tok_probs_map is not None and i in tok_probs_map):
                continue
            mlp = self.layers[i].mlp
            mlp.select_token_dispatcher()
            shared_out = mlp.shared_experts_compute(self.moe_in)
            probs, routing_map = mlp.route(self.moe_in)
            self.moe_shared_out[i] = torch.zeros_like(shared_out) if shared_out is not None else None
            if self._is_moe_direct_deepep(i):
                if probs.shape[0] == self.tile and routing_map.shape[0] == self.tile:
                    cm = mlp.token_dispatcher._comm_manager
                    tok_probs, tok_indices = self._extract_deepep_routing_metadata(
                        probs, routing_map, self._moe_meta_rows, cm.router_topk
                    )
                    self.moe_tok_probs[i] = torch.zeros_like(tok_probs)
                    self.moe_tok_indices[i] = torch.zeros_like(tok_indices)
                    self._empty_moe_idx[i] = torch.empty((0, cm.router_topk), dtype=torch.int64, device=self.dev)
                    self._empty_moe_probs[i] = torch.empty((0, cm.router_topk), dtype=torch.float32, device=self.dev)
                    if self._overlap_shared_experts and self.moe_shared_out[i] is not None:
                        self._moe_se_overlap[i] = True
                    continue
                self._moe_direct_deepep[i] = False
                self._moe_fast_router[i] = False
            self.moe_probs[i] = torch.zeros_like(probs)
            self.moe_routing_map[i] = torch.zeros_like(routing_map)
        self._all_moe_direct_deepep = all(self._is_moe_direct_deepep(i) for i in self._moe_layer_indices)

    def _capture_body_graphs(self):
        if self._body_captured:
            return
        self._use_mhc_active_rows = self._check_mhc_active_rows_eligible()
        self._ensure_moe_split_buffers()
        hist_bak = {
            i: {n: self.layer_caches[i].hist_prev[n].clone() for n in ("q", "k", "v")}
            for i in range(len(self.layers))
            if self.is_kda[i]
        }

        for seg in self.segments:
            self._body_graphs[seg.name] = _capture_graph(
                lambda _seg=seg: self._exec_segment(_seg),
                self.body_pool,
                self._cap_stream,
            )

        for i in range(len(self.layers)):
            if self._is_moe_se_overlap(i):
                def _run_se(_i=i):
                    out_se = self.layers[_i].mlp.shared_experts_compute(self.moe_in)
                    if self._use_mhc_active_rows:
                        self.moe_shared_out[_i][: self.batch_size].copy_(out_se[: self.batch_size])
                    else:
                        self.moe_shared_out[_i].copy_(out_se)

                self._se_graphs[i] = _capture_graph(_run_se, self.se_pool, self._se_stream)

        for i, d in hist_bak.items():
            for n, t in d.items():
                self.layer_caches[i].hist_prev[n].copy_(t)

        self._body_captured = True

    def _run_kda_core_graphed(self, i: int, active_slots: list[int] | None = None):
        from fla.modules.l2norm import l2norm_fwd
        from fla.ops.kda.chunk import chunk_kda_fwd

        c = self.layer_caches[i]
        layer = c.layer
        B = self.batch_size
        H, Dh = layer.heads, layer.head_dim
        all_active = active_slots is None or len(active_slots) == B
        b0 = 0 if all_active else active_slots[0]
        old = (
            c.uniform_len if (all_active and c.uniform_len is not None) else c.lengths[b0]
        ) % BLOCK
        seg_len = old + 1
        commit = seg_len == BLOCK
        has_state = c.has_state[b0]
        key = (i, old, has_state)

        g = self._kda_graphs.get(key)
        if g is None:
            q_new, k_new, v_new, g_new, b_new = self.kda_new[i]
            cu_gpu = _uniform_cu(self.dev, B, seg_len)
            cu_cpu = _uniform_cu_cpu(B, seg_len)
            ci = _cached_chunk_indices(self.dev, B, seg_len)
            scale = Dh ** -0.5

            def kda_step():
                c.pend_q[:, old].copy_(q_new)
                c.pend_k[:, old].copy_(k_new)
                c.pend_v[:, old].copy_(v_new)
                c.pend_g[:, old].copy_(g_new)
                c.pend_b[:, old].copy_(b_new)
                if commit:
                    q_cat = c.pend_q.view(1, B * BLOCK, H, Dh)
                    k_cat = c.pend_k.view(1, B * BLOCK, H, Dh)
                    v_cat = c.pend_v.view(1, B * BLOCK, H, Dh)
                    g_cat = c.pend_g.view(1, B * BLOCK, H, Dh)
                    b_cat = c.pend_b.view(1, B * BLOCK, H)
                else:
                    q_cat = c.pend_q[:, :seg_len].contiguous().view(1, B * seg_len, H, Dh)
                    k_cat = c.pend_k[:, :seg_len].contiguous().view(1, B * seg_len, H, Dh)
                    v_cat = c.pend_v[:, :seg_len].contiguous().view(1, B * seg_len, H, Dh)
                    g_cat = c.pend_g[:, :seg_len].contiguous().view(1, B * seg_len, H, Dh)
                    b_cat = c.pend_b[:, :seg_len].contiguous().view(1, B * seg_len, H)
                qn, _ = l2norm_fwd(q_cat)
                kn, _ = l2norm_fwd(k_cat)
                y_cat, final_st, *_ = chunk_kda_fwd(
                    q=qn, k=kn, v=v_cat, g=g_cat, beta=b_cat,
                    scale=scale,
                    initial_state=c.state if has_state else None,
                    output_final_state=commit,
                    cu_seqlens=cu_gpu,
                    cu_seqlens_cpu=cu_cpu,
                    chunk_indices=ci,
                    chunk_size=BLOCK,
                    safe_gate=False,
                    lower_bound=layer.lower_bound,
                    use_gate_in_kernel=True,
                    A_log=layer.A_log,
                    dt_bias=layer.dt_bias,
                )
                self.kda_core_out[i][0].copy_(y_cat.view(B, seg_len, H, Dh)[:, -1])
                if commit:
                    c.state.copy_(final_st)

            st_bak = c.state.clone() if commit else None
            g = _capture_graph(kda_step, self.kda_pool, self._cap_stream)
            if st_bak is not None:
                c.state.copy_(st_bak)
            self._kda_graphs[key] = g

        g.replay()
        if all_active:
            if commit:
                for b in range(B):
                    c.has_state[b] = True
            if c.uniform_len is not None:
                c.uniform_len += 1
                c.lengths = [c.uniform_len] * B
            else:
                for b in range(B):
                    c.lengths[b] += 1
            c.stats["decode_tokens"] += B
        else:
            c.uniform_len = None
            for b in active_slots:
                if commit:
                    c.has_state[b] = True
                c.lengths[b] += 1
            c.stats["decode_tokens"] += len(active_slots)
        c.stats["decode_steps"] += 1

    def _run_kda_core_hetero_graphed(
        self,
        i: int,
        active_slots: list[int],
        seg_bucket: int,
        any_commit: bool,
    ):
        """Bucketed causal graphed KDA core for heterogeneous lengths (all active slots have state).

        Keyed by ``(layer_idx, seg_bucket in {16,32,48,64}, any_commit)`` so non-commit steps
        skip ``output_final_state`` and ``c.state`` masked copies, and shorter pending chunks
        avoid unnecessary full-64 token work while preserving bit-exact causal output.
        """
        from fla.modules.l2norm import l2norm_fwd
        from fla.ops.kda.chunk import chunk_kda_fwd

        c = self.layer_caches[i]
        layer = c.layer
        B = self.batch_size
        H, Dh = layer.heads, layer.head_dim

        key = (i, seg_bucket, any_commit)
        g = self._kda_hetero_graphs.get(key)
        if g is None:
            q_new, k_new, v_new, g_new, b_new = self.kda_new[i]
            cu_gpu = _uniform_cu(self.dev, B, seg_bucket)
            cu_cpu = _uniform_cu_cpu(B, seg_bucket)
            ci = _cached_chunk_indices(self.dev, B, seg_bucket)
            scale = Dh ** -0.5
            zero_out = self._kda_zero_out[i]

            def hetero_kda_step():
                c.pend_q[self._slot_arange, self._hetero_old_idx] = q_new
                c.pend_k[self._slot_arange, self._hetero_old_idx] = k_new
                c.pend_v[self._slot_arange, self._hetero_old_idx] = v_new
                c.pend_g[self._slot_arange, self._hetero_old_idx] = g_new
                c.pend_b[self._slot_arange, self._hetero_old_idx] = b_new
                if seg_bucket == BLOCK:
                    q_cat = c.pend_q.view(1, B * BLOCK, H, Dh)
                    k_cat = c.pend_k.view(1, B * BLOCK, H, Dh)
                    v_cat = c.pend_v.view(1, B * BLOCK, H, Dh)
                    g_cat = c.pend_g.view(1, B * BLOCK, H, Dh)
                    b_cat = c.pend_b.view(1, B * BLOCK, H)
                else:
                    q_cat = c.pend_q[:, :seg_bucket].contiguous().view(1, B * seg_bucket, H, Dh)
                    k_cat = c.pend_k[:, :seg_bucket].contiguous().view(1, B * seg_bucket, H, Dh)
                    v_cat = c.pend_v[:, :seg_bucket].contiguous().view(1, B * seg_bucket, H, Dh)
                    g_cat = c.pend_g[:, :seg_bucket].contiguous().view(1, B * seg_bucket, H, Dh)
                    b_cat = c.pend_b[:, :seg_bucket].contiguous().view(1, B * seg_bucket, H)
                qn, _ = l2norm_fwd(q_cat)
                kn, _ = l2norm_fwd(k_cat)
                y_cat, final_st, *_ = chunk_kda_fwd(
                    q=qn,
                    k=kn,
                    v=v_cat,
                    g=g_cat,
                    beta=b_cat,
                    scale=scale,
                    initial_state=c.state,
                    output_final_state=any_commit,
                    cu_seqlens=cu_gpu,
                    cu_seqlens_cpu=cu_cpu,
                    chunk_indices=ci,
                    chunk_size=BLOCK,
                    safe_gate=False,
                    lower_bound=layer.lower_bound,
                    use_gate_in_kernel=True,
                    A_log=layer.A_log,
                    dt_bias=layer.dt_bias,
                )
                out_raw = y_cat.view(B, seg_bucket, H, Dh)[self._slot_arange, self._hetero_old_idx]
                self.kda_core_out[i][0].copy_(
                    torch.where(self._hetero_active_mask, out_raw, zero_out)
                )
                if any_commit:
                    c.state.copy_(torch.where(self._hetero_commit_mask, final_st, c.state))

            st_bak = c.state.clone() if any_commit else None
            pq_bak = c.pend_q.clone()
            pk_bak = c.pend_k.clone()
            pv_bak = c.pend_v.clone()
            pg_bak = c.pend_g.clone()
            pb_bak = c.pend_b.clone()
            g = _capture_graph(hetero_kda_step, self.kda_pool, self._cap_stream)
            if st_bak is not None:
                c.state.copy_(st_bak)
            c.pend_q.copy_(pq_bak)
            c.pend_k.copy_(pk_bak)
            c.pend_v.copy_(pv_bak)
            c.pend_g.copy_(pg_bak)
            c.pend_b.copy_(pb_bak)
            self._kda_hetero_graphs[key] = g

        g.replay()
        for b in active_slots:
            if (c.lengths[b] % BLOCK) + 1 == BLOCK:
                c.has_state[b] = True
            c.lengths[b] += 1
        c.stats["decode_steps"] += 1
        c.stats["decode_tokens"] += len(active_slots)

    def _run_kda_core_hetero_eager(self, i: int, active_slots: list[int]):
        from fla.modules.l2norm import l2norm_fwd
        from fla.ops.kda.chunk import chunk_kda_fwd
        from fla.ops.utils import prepare_chunk_indices

        c = self.layer_caches[i]
        layer = c.layer
        H, Dh = layer.heads, layer.head_dim
        if len(active_slots) < self.batch_size:
            self.kda_core_out[i].zero_()
        if not active_slots:
            c.stats["decode_steps"] += 1
            return

        q_new, k_new, v_new, g_new, b_new = self.kda_new[i]
        act_idx = torch.tensor(active_slots, dtype=torch.long, device=self.dev)
        act_old = torch.tensor([c.lengths[b] % BLOCK for b in active_slots], dtype=torch.long, device=self.dev)
        c.pend_q[act_idx, act_old] = q_new[act_idx]
        c.pend_k[act_idx, act_old] = k_new[act_idx]
        c.pend_v[act_idx, act_old] = v_new[act_idx]
        c.pend_g[act_idx, act_old] = g_new[act_idx]
        c.pend_b[act_idx, act_old] = b_new[act_idx]

        groups: dict[tuple[bool, bool], list[int]] = {}
        for b in active_slots:
            old = c.lengths[b] % BLOCK
            key = (old + 1 == BLOCK, bool(c.has_state[b]))
            groups.setdefault(key, []).append(b)

        scale = Dh ** -0.5
        for (commit, grp_has_state), ids in groups.items():
            lens = [(c.lengths[b] % BLOCK) + 1 for b in ids]
            q_cat = torch.cat([c.pend_q[b, :l] for b, l in zip(ids, lens)], dim=0).unsqueeze(0).contiguous()
            k_cat = torch.cat([c.pend_k[b, :l] for b, l in zip(ids, lens)], dim=0).unsqueeze(0).contiguous()
            v_cat = torch.cat([c.pend_v[b, :l] for b, l in zip(ids, lens)], dim=0).unsqueeze(0).contiguous()
            g_cat = torch.cat([c.pend_g[b, :l] for b, l in zip(ids, lens)], dim=0).unsqueeze(0).contiguous()
            b_cat = torch.cat([c.pend_b[b, :l] for b, l in zip(ids, lens)], dim=0).unsqueeze(0).contiguous()
            cu_list = [0]
            for l in lens:
                cu_list.append(cu_list[-1] + l)
            cu_cpu = torch.tensor(cu_list, dtype=torch.int32, device="cpu")
            cu_gpu = cu_cpu.to(self.dev)
            ci = prepare_chunk_indices(cu_gpu, BLOCK, cu_seqlens_cpu=cu_cpu)
            init_st = c.state[ids].contiguous() if grp_has_state else None
            qn, _ = l2norm_fwd(q_cat)
            kn, _ = l2norm_fwd(k_cat)
            y_cat, final_st, *_ = chunk_kda_fwd(
                q=qn,
                k=kn,
                v=v_cat,
                g=g_cat,
                beta=b_cat,
                scale=scale,
                initial_state=init_st,
                output_final_state=commit,
                cu_seqlens=cu_gpu,
                cu_seqlens_cpu=cu_cpu,
                chunk_indices=ci,
                chunk_size=BLOCK,
                safe_gate=False,
                lower_bound=layer.lower_bound,
                use_gate_in_kernel=True,
                A_log=layer.A_log,
                dt_bias=layer.dt_bias,
            )
            last_idx = torch.tensor([cu_list[k + 1] - 1 for k in range(len(ids))], dtype=torch.long, device=self.dev)
            id_t = torch.tensor(ids, dtype=torch.long, device=self.dev)
            self.kda_core_out[i][0, id_t] = y_cat[0, last_idx]
            if commit:
                c.state[id_t] = final_st
                for b in ids:
                    c.has_state[b] = True
            for b in ids:
                c.lengths[b] += 1

        c.stats["decode_steps"] += 1
        c.stats["decode_tokens"] += len(active_slots)

    def _prepare_hetero_kda_meta(self, active_slots: list[int]) -> tuple[int, bool]:
        """Populate shared GPU index/mask buffers via race-free pinned non-blocking H2D copies."""
        c0 = self._first_kda_cache
        assert c0 is not None, "_prepare_hetero_kda_meta called without any KDA layer"
        B = self.batch_size
        active_set = set(active_slots)
        old_i, old_cpu = self._hetero_old_ring.acquire()
        act_i, act_cpu = self._hetero_act_ring.acquire()
        com_i, com_cpu = self._hetero_com_ring.acquire()
        max_old = 0
        any_commit = False
        for b in range(B):
            if b in active_set:
                old_b = c0.lengths[b] % BLOCK
                old_cpu[b] = old_b
                act_cpu[b] = True
                is_com = (old_b + 1) == BLOCK
                com_cpu[b] = is_com
                if old_b > max_old:
                    max_old = old_b
                if is_com:
                    any_commit = True
            else:
                old_cpu[b] = 0
                act_cpu[b] = False
                com_cpu[b] = False
        seg_bucket = BLOCK if any_commit else min(BLOCK, ((max_old // 16) + 1) * 16)
        self._hetero_old_idx.copy_(old_cpu, non_blocking=True)
        self._hetero_old_ring.mark_copied(old_i)
        self._hetero_active_mask.view(B).copy_(act_cpu, non_blocking=True)
        self._hetero_act_ring.mark_copied(act_i)
        if any_commit:
            self._hetero_commit_mask.view(B).copy_(com_cpu, non_blocking=True)
            self._hetero_com_ring.mark_copied(com_i)
        return seg_bucket, any_commit

    def _run_kda_core(
        self,
        i: int,
        active_slots: list[int] | None,
        *,
        kda_mode: str = "eager",
        seg_bucket: int = BLOCK,
        any_commit: bool = False,
    ):
        c = self.layer_caches[i]
        if kda_mode == "uniform_mod":
            self._run_kda_core_graphed(i, active_slots)
            return
        slots = list(range(self.batch_size)) if active_slots is None else active_slots
        if not slots:
            self.kda_core_out[i].zero_()
            c.stats["decode_steps"] += 1
            return
        if kda_mode == "hetero_graphed":
            self._run_kda_core_hetero_graphed(i, slots, seg_bucket, any_commit)
        else:
            self._run_kda_core_hetero_eager(i, slots)

    def _set_dsa_active_mask(self, active_slots: list[int] | None) -> None:
        B = self.batch_size
        if active_slots is None or len(active_slots) == B:
            if not self._dsa_all_active or self._dsa_mask_key is not None:
                self._dsa_active_mask.fill_(True)
                self._dsa_all_active = True
                self._dsa_mask_key = None
            return
        key = tuple(active_slots)
        if self._dsa_mask_key == key and not self._dsa_all_active:
            return
        self._dsa_mask_key = key
        self._dsa_all_active = False
        if not active_slots:
            self._dsa_active_mask.fill_(False)
            return
        m_i, m_cpu = self._dsa_mask_ring.acquire()
        m_cpu.fill_(False)
        for b in active_slots:
            m_cpu[b] = True
        self._dsa_active_mask.view(B).copy_(m_cpu, non_blocking=True)
        self._dsa_mask_ring.mark_copied(m_i)

    def _run_dsa_attend_eager(self, i: int, active_slots: list[int] | None = None):
        c = self.layer_caches[i]
        db = self.dsa_bufs[i]
        idx = c.layer.indexer
        pool_size = idx.pool_size
        topk = idx.topk
        B = self.batch_size
        graph_mla = bool(getattr(self, "_graph_dsa_mla", False))
        slots = list(range(B)) if active_slots is None else active_slots
        if not slots:
            if graph_mla:
                db["ix_buf"].fill_(-1)
                db["ix_buf"][:, 0, 0, 0] = 0
                self._set_dsa_active_mask(slots)
            else:
                c._attn_out.zero_()
            c.stats["decode_steps"] += 1
            return

        all_active = len(slots) == B
        L0 = c.uniform_len if (all_active and c.uniform_len is not None) else c.lengths[slots[0]]
        is_active_uniform = (all_active and c.uniform_len is not None) or all(
            c.lengths[b] == L0 for b in slots
        )
        if is_active_uniform:
            L = L0
            end = L + 1
            assert end <= c.max_seq_len, f"end={end} > max_seq_len={c.max_seq_len}"

            fast_dsa.dsa_append_uniform(
                c.kv_buf, c.ik_buf, c.gates_buf, db["kv_new"], db["ik_new"], db["g_new"], L
            )

            count = end // pool_size
            if end % pool_size == 0:
                g_idx = count - 1
                span = slice(g_idx * pool_size, end)
                keys = c.ik_buf[:, span]
                gates = c.gates_buf[:, span].float()
                w_p = (gates + idx.index_kpool_compress_ape.float()).softmax(1)
                c.pool_buf[:, g_idx].copy_((keys.float() * w_p).sum(1).to(keys.dtype))

            if count:
                scores = fast_dsa.triton_indexer_scores(
                    db["iq_new"], c.pool_buf, db["w_new"], count, out=db["scores_buf"][:, :1, :count]
                )[:, 0]
            else:
                scores = db["scores_buf"][:, 0, :0]
            fast_dsa.select_indices_from_scores_into(
                scores, None, pool_size, topk, db["ix_buf"], uniform_end=end
            )
            if graph_mla:
                self._set_dsa_active_mask(None if all_active else slots)
            else:
                ob, _ = c._mla_kernel(db["q_new"], c.kv_buf, db["ix_buf"])
                if all_active:
                    c._attn_out[:B].copy_(ob[:, 0])
                else:
                    c._attn_out.zero_()
                    act_idx = self.cache._get_active_idx_gpu(self.dev)
                    c._attn_out[act_idx] = ob[act_idx, 0]
            if all_active:
                c.uniform_len = end
                c.lengths = [end] * B
            else:
                c.uniform_len = None
                for b in slots:
                    c.lengths[b] = end
            c.stats["decode_steps"] += 1
            c.stats["decode_tokens"] += len(slots)
            return

        n_act = len(slots)
        max_end = max(c.lengths[b] for b in slots) + 1
        assert max_end <= c.max_seq_len, f"max_end={max_end} > max_seq_len={c.max_seq_len}"
        idx_i, idx_cpu = self._dsa_idx_ring.acquire()
        len_i, len_cpu = self._dsa_L_ring.acquire()
        for k, b in enumerate(slots):
            idx_cpu[k] = b
            len_cpu[k] = c.lengths[b]
        if n_act < B:
            self._dsa_idx_gpu[:n_act].copy_(idx_cpu[:n_act], non_blocking=True)
            self._dsa_idx_ring.mark_copied(idx_i)
            act_idx = self._dsa_idx_gpu[:n_act]
        else:
            act_idx = self._slot_arange
        self._dsa_L_gpu[:n_act].copy_(len_cpu[:n_act], non_blocking=True)
        self._dsa_L_ring.mark_copied(len_i)
        act_L = self._dsa_L_gpu[:n_act]
        fast_dsa.dsa_append_hetero(
            c.kv_buf, c.ik_buf, c.gates_buf, db["kv_new"], db["ik_new"], db["g_new"], act_idx, act_L
        )

        ape_f = idx.index_kpool_compress_ape.float()
        pool_updates = []
        for b in slots:
            end = c.lengths[b] + 1
            c.lengths[b] = end
            if end % pool_size == 0:
                pool_updates.append((b, end))
        for b, end in pool_updates:
            g_idx = end // pool_size - 1
            span = slice(g_idx * pool_size, end)
            keys = c.ik_buf[b, span]
            gates = c.gates_buf[b, span].float()
            w_p = (gates + ape_f).softmax(0)
            c.pool_buf[b, g_idx].copy_((keys.float() * w_p).sum(0).to(keys.dtype))

        active_set = set(slots)
        pos_i, pos_cpu = self._dsa_pos_ring.acquire()
        for b in range(B):
            pos_cpu[b] = c.lengths[b] if b in active_set else 1
        c.pos_buf.copy_(pos_cpu, non_blocking=True)
        self._dsa_pos_ring.mark_copied(pos_i)
        max_count = max_end // pool_size
        if max_count:
            scores = fast_dsa.triton_indexer_scores(
                db["iq_new"], c.pool_buf, db["w_new"], max_count, out=db["scores_buf"][:, :1, :max_count]
            )[:, 0]
        else:
            scores = db["scores_buf"][:, 0, :0]
        fast_dsa.select_indices_from_scores_into(scores, c.pos_buf, pool_size, topk, db["ix_buf"])
        if graph_mla:
            self._set_dsa_active_mask(slots)
        else:
            ob, _ = c._mla_kernel(db["q_new"], c.kv_buf, db["ix_buf"])
            if len(slots) < B:
                c._attn_out.zero_()
                c._attn_out[act_idx] = ob[act_idx, 0]
            else:
                c._attn_out[:B].copy_(ob[:, 0])
        c.stats["decode_steps"] += 1
        c.stats["decode_tokens"] += len(slots)

    def _ensure_cache_buffers_for_capture(self):
        for c in self.cache.kda_layers:
            if not c._alloc_done:
                c._ensure_buffers(self.dev, self.dtype)
        for c in self.cache.dsa_layers:
            if not c._alloc_done:
                sa = c.layer
                idx = sa.indexer
                c._ensure_buffers(
                    self.dev,
                    self.dtype,
                    sa.kv_rank + 64,
                    idx.dim,
                    idx.index_kpool_compress_gate.shape[0],
                    self.max_seq_len,
                )

    def _get_cached_deepep_buffer(self, i: int, group, x_act: torch.Tensor):
        from megatron.core.transformer.moe import fused_a2a

        cached = self._deepep_buf_cache.get(i)
        if cached is not None and cached[0] is group and cached[1] is getattr(fused_a2a, "_buffer", None):
            return cached[1]
        buf = fused_a2a.get_buffer(group, fused_a2a.get_hidden_bytes(x_act))
        self._deepep_buf_cache[i] = (group, buf)
        return buf

    def _run_moe_direct_deepep_step(self, i: int, active_slots: list[int] | None) -> None:
        """Run DeepEP normal dispatch -> experts -> combine directly on the current CUDA stream."""
        mlp = self.layers[i].mlp
        td = mlp.token_dispatcher
        cm = td._comm_manager
        B = self.batch_size
        mask_dummy = self.cache._mask_dummy

        if not mask_dummy:
            x_act = self.moe_in_2d
            idx_act = self.moe_tok_indices[i]
            probs_act = self.moe_tok_probs[i]
            full_rows = True
            empty_active = False
            act_idx = None
        elif active_slots is None or len(active_slots) == B:
            x_act = self.moe_in_b
            idx_act = self.moe_tok_indices[i]
            probs_act = self.moe_tok_probs[i]
            full_rows = True
            empty_active = False
            act_idx = None
        else:
            act_idx = self.cache._get_active_idx_gpu(self.dev)
            x_act = self.moe_in_b.index_select(0, act_idx)
            idx_act = self.moe_tok_indices[i].index_select(0, act_idx)
            probs_act = self.moe_tok_probs[i].index_select(0, act_idx)
            full_rows = False
            empty_active = len(active_slots) == 0

        buf = self._get_cached_deepep_buffer(i, cm.group, x_act)
        (
            num_tokens_per_rank,
            num_tokens_per_rdma_rank,
            num_tokens_per_expert,
            is_token_in_rank,
            _,
        ) = buf.get_dispatch_layout(
            idx_act,
            cm.num_experts,
            previous_event=None,
            async_finish=False,
            allocate_on_comm_stream=False,
        )
        (
            recv_x,
            recv_idx,
            recv_probs,
            num_recv_list,
            handle,
            _,
        ) = buf.dispatch(
            x_act,
            topk_idx=idx_act,
            topk_weights=probs_act,
            num_tokens_per_rank=num_tokens_per_rank,
            num_tokens_per_rdma_rank=num_tokens_per_rdma_rank,
            is_token_in_rank=is_token_in_rank,
            num_tokens_per_expert=num_tokens_per_expert,
            previous_event=None,
            async_finish=False,
            allocate_on_comm_stream=False,
        )
        obs_counts = getattr(td, "_megatron_kl0_obs_counts", None)
        if obs_counts is not None:
            obs_counts["eval.token_dispatch"] += 1

        out_m = None
        experts = getattr(mlp, "experts", None)
        dg_ctrl = getattr(experts, "_megatron_kl0_deepgemm_ctrl", None) if experts is not None else None
        if dg_ctrl is not None:
            direct_fn = getattr(dg_ctrl, "try_run_direct_deepep_masked_eval_direct", None)
            if callable(direct_fn):
                out_m = direct_fn(
                    mlp,
                    recv_x,
                    recv_idx,
                    recv_probs,
                    num_recv_list,
                    allow_alias_output=True,
                )
            else:
                cm.dispatched_indices = recv_idx
                cm.dispatched_probs = recv_probs
                cm.tokens_per_expert = num_recv_list
                try:
                    out_m = dg_ctrl.try_run_direct_deepep_masked_eval(mlp, recv_x)
                finally:
                    cm.dispatched_indices = None
                    cm.dispatched_probs = None
                    cm.tokens_per_expert = None

        if out_m is None:
            cm.token_probs = probs_act
            cm.dispatched_indices = recv_idx
            cm.dispatched_probs = recv_probs
            cm.tokens_per_expert = torch.tensor(num_recv_list)
            try:
                out_m, bias_m = mlp.routed_experts_compute(recv_x, probs_act)
                if bias_m is not None:
                    raise RuntimeError(
                        f"Unexpected non-None mlp_bias in split MoE path: {type(bias_m).__name__}"
                    )
            finally:
                cm.dispatched_indices = None
                cm.dispatched_probs = None
                cm.tokens_per_expert = None
                cm.token_probs = None

        comb_x, _, _ = buf.combine(
            out_m,
            handle=handle,
            async_finish=False,
            previous_event=None,
            allocate_on_comm_stream=False,
        )
        if obs_counts is not None:
            obs_counts["eval.token_combine"] += 1

        if not mask_dummy:
            self.moe_out_2d.copy_(comb_x)
        elif full_rows:
            self.moe_out_b.copy_(comb_x)
        else:
            self.moe_out_b.zero_()
            if not empty_active:
                self.moe_out_b.index_copy_(0, act_idx, comb_x)

    def _run_moe_direct_deepep_empty_step(self, i: int) -> None:
        """Execute 0-row DeepEP dispatch -> local experts -> combine for an empty EP rank."""
        mlp = self.layers[i].mlp
        td = mlp.token_dispatcher
        cm = td._comm_manager
        x_act = self._empty_moe_x
        idx_act = self._empty_moe_idx[i]
        probs_act = self._empty_moe_probs[i]

        buf = self._get_cached_deepep_buffer(i, cm.group, x_act)
        (
            num_tokens_per_rank,
            num_tokens_per_rdma_rank,
            num_tokens_per_expert,
            is_token_in_rank,
            _,
        ) = buf.get_dispatch_layout(
            idx_act,
            cm.num_experts,
            previous_event=None,
            async_finish=False,
            allocate_on_comm_stream=False,
        )
        (
            recv_x,
            recv_idx,
            recv_probs,
            num_recv_list,
            handle,
            _,
        ) = buf.dispatch(
            x_act,
            topk_idx=idx_act,
            topk_weights=probs_act,
            num_tokens_per_rank=num_tokens_per_rank,
            num_tokens_per_rdma_rank=num_tokens_per_rdma_rank,
            is_token_in_rank=is_token_in_rank,
            num_tokens_per_expert=num_tokens_per_expert,
            previous_event=None,
            async_finish=False,
            allocate_on_comm_stream=False,
        )
        obs_counts = getattr(td, "_megatron_kl0_obs_counts", None)
        if obs_counts is not None:
            obs_counts["eval.token_dispatch"] += 1

        out_m = None
        experts = getattr(mlp, "experts", None)
        dg_ctrl = getattr(experts, "_megatron_kl0_deepgemm_ctrl", None) if experts is not None else None
        if dg_ctrl is not None:
            direct_fn = getattr(dg_ctrl, "try_run_direct_deepep_masked_eval_direct", None)
            if callable(direct_fn):
                out_m = direct_fn(
                    mlp,
                    recv_x,
                    recv_idx,
                    recv_probs,
                    num_recv_list,
                    allow_alias_output=True,
                )
            else:
                cm.dispatched_indices = recv_idx
                cm.dispatched_probs = recv_probs
                cm.tokens_per_expert = num_recv_list
                try:
                    out_m = dg_ctrl.try_run_direct_deepep_masked_eval(mlp, recv_x)
                finally:
                    cm.dispatched_indices = None
                    cm.dispatched_probs = None
                    cm.tokens_per_expert = None

        if out_m is None:
            cm.token_probs = probs_act
            cm.dispatched_indices = recv_idx
            cm.dispatched_probs = recv_probs
            cm.tokens_per_expert = torch.tensor(num_recv_list)
            try:
                out_m, bias_m = mlp.routed_experts_compute(recv_x, probs_act)
                if bias_m is not None:
                    raise RuntimeError(
                        f"Unexpected non-None mlp_bias in split MoE path: {type(bias_m).__name__}"
                    )
            finally:
                cm.dispatched_indices = None
                cm.dispatched_probs = None
                cm.tokens_per_expert = None
                cm.token_probs = None

        buf.combine(
            out_m,
            handle=handle,
            async_finish=False,
            previous_event=None,
            allocate_on_comm_stream=False,
        )
        if obs_counts is not None:
            obs_counts["eval.token_combine"] += 1

    def step(self, cur_toks: torch.Tensor, active_slots: list[int] | None = None) -> torch.Tensor:
        """Execute one full N-layer graphed decode step for ``cur_toks: [B]`` -> ``logits [1, tile, V]``.

        Supports both uniform-length batches (using per-offset KDA CUDA graphs) and
        heterogeneous / partially-active continuous-batching slots (reusing all
        planned static body CUDA graphs with varlen active-slot KDA and DSA).
        """
        if not self._body_captured:
            self._ensure_cache_buffers_for_capture()
            self._capture_body_graphs()

        if (
            getattr(self, "_empty_rank_fastpath", False)
            and active_slots is not None
            and len(active_slots) == 0
            and getattr(getattr(self, "cache", None), "_mask_dummy", False)
            and getattr(self, "_all_moe_direct_deepep", False)
        ):
            for i in self._moe_layer_indices:
                self._run_moe_direct_deepep_empty_step(i)
            for c in self.layer_caches:
                c.stats["decode_steps"] += 1
            return self.logits_buf

        c0 = self._first_kda_cache
        B = self.batch_size
        slots = list(range(B)) if active_slots is None else active_slots
        kda_mode = "eager"
        seg_bucket = BLOCK
        any_commit = False
        if c0 is not None and slots:
            b0 = slots[0]
            old0 = c0.lengths[b0] % BLOCK
            hs0 = c0.has_state[b0]
            if all((c0.lengths[b] % BLOCK) == old0 and c0.has_state[b] == hs0 for b in slots):
                kda_mode = "uniform_mod"
            elif all(c0.has_state[b] for b in slots):
                seg_bucket, any_commit = self._prepare_hetero_kda_meta(slots)
                kda_mode = "hetero_graphed"

        self.dec_tokens[0, : self.batch_size].copy_(cur_toks)
        for seg in self.segments:
            self._body_graphs[seg.name].replay()
            if seg.followed_by is not None:
                kind, idx = seg.followed_by
                if kind == "kda_core":
                    self._run_kda_core(
                        idx,
                        active_slots,
                        kda_mode=kda_mode,
                        seg_bucket=seg_bucket,
                        any_commit=any_commit,
                    )
                elif kind == "dsa_attend":
                    self._run_dsa_attend_eager(idx, active_slots)
                elif kind == "moe_mlp":
                    if self._is_moe_direct_deepep(idx):
                        if self._is_moe_se_overlap(idx):
                            main_stream = torch.cuda.current_stream(self.dev)
                            self._ev_moe_in_ready.record(main_stream)
                            self._se_stream.wait_event(self._ev_moe_in_ready)
                            with torch.cuda.stream(self._se_stream):
                                self._se_graphs[idx].replay()
                            self._ev_se_done.record(self._se_stream)
                            self._run_moe_direct_deepep_step(idx, active_slots)
                            main_stream.wait_event(self._ev_se_done)
                        else:
                            self._run_moe_direct_deepep_step(idx, active_slots)
                    elif self._is_moe_split(idx):
                        mlp = self.layers[idx].mlp
                        hs, probs = mlp.preprocess(
                            self.moe_in, self.moe_probs[idx], self.moe_routing_map[idx]
                        )
                        disp_in, probs = mlp.dispatch(hs, probs)
                        out_m = None
                        experts = getattr(mlp, "experts", None)
                        dg_ctrl = (
                            getattr(experts, "_megatron_kl0_deepgemm_ctrl", None)
                            if experts is not None
                            else None
                        )
                        if dg_ctrl is not None:
                            out_m = dg_ctrl.try_run_direct_deepep_masked_eval(mlp, disp_in)
                        if out_m is None:
                            out_m, bias_m = mlp.routed_experts_compute(disp_in, probs)
                            if bias_m is not None:
                                raise RuntimeError(
                                    f"Unexpected non-None mlp_bias in split MoE path: {type(bias_m).__name__}"
                                )
                        out_m = mlp.combine(out_m)
                        out_m = mlp.token_dispatcher.combine_postprocess(out_m)
                        self.moe_out.copy_(out_m)
                    else:
                        mlp = self.layers[idx].mlp
                        out_m, bias_m = mlp(self.moe_in)
                        if bias_m is not None:
                            out_m = out_m + bias_m
                        self.moe_out.copy_(out_m)
                else:
                    raise ValueError(f"Unknown dynamic boundary: {kind!r}")
        return self.logits_buf

    def rollout_context(self):
        return _GraphRolloutContext(self)


class _GraphRolloutContext:
    """Context manager that attaches prefill/MoE hooks while preserving fixed-address graph buffers."""

    def __init__(self, decoder: PiecewiseGraphDecoder):
        self.decoder = decoder
        self.cache = decoder.cache

    def __enter__(self):
        assert not self.decoder.model.training
        self.cache._active_slots = None
        self.cache._active_slots_gpu = None
        self.decoder.prepare_rollout()
        for c in self.cache.kda_layers:
            c.layer.forward = c.forward
        for c in self.cache.dsa_layers:
            c.layer.forward = c.forward
        self.cache._install_moe_mask_hooks()
        return self.cache

    def __exit__(self, *exc):
        self.cache._in_decode = False
        self.cache._active_slots = None
        self.cache._active_slots_gpu = None
        for c in self.cache.kda_layers:
            c.layer.forward = c.original
            c.mode = "off"
        for c in self.cache.dsa_layers:
            c.layer.forward = c.original
            c.mode = "off"
        for td, orig_dp, orig_cp in self.cache._orig_routes:
            td.dispatch_preprocess = orig_dp
            td.combine_postprocess = orig_cp
        self.cache._orig_routes.clear()


_GRAPH_DECODER_CACHE: dict[tuple, PiecewiseGraphDecoder] = {}


def clear_graph_decoder_cache(model=None) -> int:
    """Evict cached ``PiecewiseGraphDecoder`` instances for ``model`` (or all models when ``None``)."""
    if model is None:
        count = len(_GRAPH_DECODER_CACHE)
        _GRAPH_DECODER_CACHE.clear()
        return count
    target_id = id(model)
    stale_keys = [k for k, dec in _GRAPH_DECODER_CACHE.items() if k[0] == target_id or dec.model is model]
    for k in stale_keys:
        del _GRAPH_DECODER_CACHE[k]
    return len(stale_keys)


def get_graph_decoder(
    model,
    batch_size: int,
    tile: int = 128,
    max_seq_len: int = 4096,
    *,
    mask_dummy: bool | None = None,
    graph_moe_static: bool | None = None,
    graph_dsa_mla: bool | None = None,
    direct_deepep_stream: bool | None = None,
    fast_decode_router: bool | None = None,
    overlap_shared_experts: bool | None = None,
    mhc_active_rows: bool | None = None,
    fused_kda_conv: bool | None = None,
    empty_rank_fastpath: bool | None = None,
    gpu_alive_mask: bool | None = None,
) -> PiecewiseGraphDecoder:
    cap = max(4096, (max_seq_len + 1023) // 1024 * 1024)
    split_flag = (
        parse_bool_env("MEGATRON_KL0_GRAPH_MOE_STATIC", True)
        if graph_moe_static is None
        else bool(graph_moe_static)
    )
    dsa_mla_flag = (
        parse_bool_env("MEGATRON_KL0_GRAPH_DSA_MLA", True)
        if graph_dsa_mla is None
        else bool(graph_dsa_mla)
    )
    direct_deepep_flag = (
        parse_bool_env("MEGATRON_KL0_DIRECT_DEEPEP_STREAM", True)
        if direct_deepep_stream is None
        else bool(direct_deepep_stream)
    )
    fast_router_flag = (
        parse_bool_env("MEGATRON_KL0_FAST_DECODE_ROUTER", True)
        if fast_decode_router is None
        else bool(fast_decode_router)
    )
    overlap_se_flag = (
        parse_bool_env("MEGATRON_KL0_OVERLAP_SHARED_EXPERTS", True)
        if overlap_shared_experts is None
        else bool(overlap_shared_experts)
    )
    mhc_active_flag = (
        parse_bool_env("MEGATRON_KL0_MHC_ACTIVE_ROWS", True)
        if mhc_active_rows is None
        else bool(mhc_active_rows)
    )
    fast_mhc_proj_flag = parse_bool_env("MEGATRON_KL0_FAST_MHC_PROJ", True)
    fused_conv_flag = (
        parse_bool_env("MEGATRON_KL0_FUSED_KDA_CONV", True)
        if fused_kda_conv is None
        else bool(fused_kda_conv)
    )
    empty_rank_flag = (
        parse_bool_env("MEGATRON_KL0_EMPTY_RANK_FASTPATH", True)
        if empty_rank_fastpath is None
        else bool(empty_rank_fastpath)
    )
    gpu_alive_flag = (
        parse_bool_env("MEGATRON_KL0_GPU_ALIVE_MASK", True)
        if gpu_alive_mask is None
        else bool(gpu_alive_mask)
    )
    key = (
        id(model),
        batch_size,
        tile,
        cap,
        mask_dummy,
        split_flag,
        dsa_mla_flag,
        direct_deepep_flag,
        fast_router_flag,
        overlap_se_flag,
        mhc_active_flag,
        fast_mhc_proj_flag,
        fused_conv_flag,
        empty_rank_flag,
        gpu_alive_flag,
    )
    dec = _GRAPH_DECODER_CACHE.get(key)
    if dec is None:
        dec = PiecewiseGraphDecoder(
            model,
            batch_size=batch_size,
            tile=tile,
            max_seq_len=cap,
            mask_dummy=mask_dummy,
            graph_moe_static=split_flag,
            graph_dsa_mla=dsa_mla_flag,
            direct_deepep_stream=direct_deepep_flag,
            fast_decode_router=fast_router_flag,
            overlap_shared_experts=overlap_se_flag,
            mhc_active_rows=mhc_active_flag,
            fused_kda_conv=fused_conv_flag,
            empty_rank_fastpath=empty_rank_flag,
            gpu_alive_mask=gpu_alive_flag,
        )
        _GRAPH_DECODER_CACHE[key] = dec
    return dec
