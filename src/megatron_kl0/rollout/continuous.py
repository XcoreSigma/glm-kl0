"""Slot-based continuous batching engine for strict-KL0 Megatron rollout.

Design overview:
- Maintains a fixed pool of ``slot_capacity`` (``1 <= slot_capacity <= cache_tile``)
  pre-allocated GPU cache slots per rank, reusing the exact static piecewise CUDA-graph
  body segments from ``PiecewiseGraphDecoder`` (or ``BatchedDualRolloutV2``
  in eager mode).
- Dynamically admits queued requests into freed slots as soon as any active sequence hits
  an EOS token or its ``max_new_tokens`` budget, eliminating static padding bubbles across
  heterogeneous prompt lengths and heavy-tailed response lengths.
- Coordinates multi-rank expert-parallel (EP) collectives without deadlocks using a single
  2-int ``MAX`` all-reduce ``[local_need_prefill, local_active_slots]`` per iteration:
  - Whenever ``global_need_prefill > 0``, all ranks execute ``global_need_prefill`` lockstep
    prefill rounds (ranks without pending work run a minimal idle dummy forward with
    ``cache.set_idle()`` so live slot caches stay untouched while MoE All-to-All stays in sync).
  - Whenever ``global_active > 0``, all ranks execute a lockstep decode step over their
    local ``active_slots`` (ranks with ``active_slots == []`` participate via a dummy row).
- Preserves strict bit-exact KL0 against Megatron training by keeping every active slot's
  exact KDA chunk-64 recurrence, DSA pooled top-k attention, 128-row tiled linear/mHC/norm
  operators, and deterministic row-independent Triton logprob reduction.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import os
import time
from typing import Any, Callable, Sequence

from megatron_kl0.config import KL0Config, parse_bool_env
from megatron_kl0.integrations.megatron import RuntimeContext, get_tp_group
from megatron_kl0.integrations.slime import forward_packed_batch, prepare_packed_batch


@dataclass(frozen=True)
class RolloutRequest:
    """Single rollout generation request submitted to the continuous batch scheduler."""

    request_id: int
    prompt: tuple[int, ...]
    max_new_tokens: int
    seed: int
    eos_token_ids: frozenset[int] = field(default_factory=frozenset)

    def __post_init__(self):
        if len(self.prompt) < 1:
            raise ValueError(f"RolloutRequest({self.request_id}) prompt must be non-empty")
        if self.max_new_tokens < 1:
            raise ValueError(f"RolloutRequest({self.request_id}) max_new_tokens must be >= 1")


@dataclass
class CompletedSequence:
    """Finished sequence emitted by continuous batching with exact sampler logprobs."""

    request_id: int
    tokens: Any
    sampler_logprobs: Any
    prompt_len: int
    response_len: int
    stop_reason: str


@dataclass(frozen=True)
class ContinuousRolloutMetrics:
    """Scheduling and slot-utilization telemetry for a continuous-batching rollout."""

    total_requests: int
    slot_capacity: int
    prefill_calls: int
    idle_prefill_calls: int
    decode_steps: int
    active_slot_steps: int
    total_generated_tokens: int
    slot_utilization: float
    eos_stops: int
    max_token_stops: int
    min_response_len: int
    max_response_len: int
    mean_response_len: float
    prefill_cache_clones: int = 0


@dataclass
class ContinuousRolloutResult:
    """Ordered outputs, timings, and scheduling metrics from ``rollout_continuous``."""

    completed: list[CompletedSequence]
    seqs: list[Any]
    sampler_logprobs: list[Any]
    response_lengths: list[int]
    rollout_ms: float
    prefill_ms: float
    decode_ms: float
    metrics: ContinuousRolloutMetrics


@dataclass
class _ActiveSlot:
    order_idx: int
    req: RolloutRequest
    prompt_tokens: Any
    gen_tokens: list[Any]
    gen_logprobs: list[Any]
    generator: Any = None


class ContinuousBatchScheduler:
    """Pure-Python slot allocator, EOS/max-token stopper, and metrics tracker.

    Kept free of GPU/torch dependencies so scheduling invariants and multi-rank
    lockstep protocols can be verified exhaustively on CPU.
    """

    def __init__(
        self,
        requests: Sequence[RolloutRequest],
        slot_capacity: int,
        *,
        concat_tokens_fn: Callable[[Any, list[Any]], Any] | None = None,
        stack_logprobs_fn: Callable[[list[Any]], Any] | None = None,
    ):
        if slot_capacity < 1:
            raise ValueError(f"slot_capacity must be >= 1, got {slot_capacity}")
        self.slot_capacity = int(slot_capacity)
        self._concat_tokens = concat_tokens_fn or self._default_concat_tokens
        self._stack_logprobs = stack_logprobs_fn or self._default_stack_logprobs

        self.queue: deque[tuple[int, RolloutRequest]] = deque(enumerate(requests))
        self.total_requests = len(requests)
        self.slots: list[_ActiveSlot | None] = [None] * self.slot_capacity
        self._completed_pairs: list[tuple[int, CompletedSequence]] = []

        self.prefill_calls = 0
        self.prefill_cache_clones = 0
        self.idle_prefill_calls = 0
        self.decode_steps = 0
        self.active_slot_steps = 0
        self.total_generated_tokens = 0
        self.eos_stops = 0
        self.max_token_stops = 0

    @staticmethod
    def _default_concat_tokens(prompt_tokens: Any, gen_tokens: list[Any]) -> Any:
        return list(prompt_tokens) + list(gen_tokens)

    @staticmethod
    def _default_stack_logprobs(gen_logprobs: list[Any]) -> Any:
        return list(gen_logprobs)

    def free_slots(self) -> list[int]:
        return [i for i, s in enumerate(self.slots) if s is None]

    def active_slots(self) -> list[int]:
        return [i for i, s in enumerate(self.slots) if s is not None]

    def need_prefill_count(self) -> int:
        if not self.queue:
            return 0
        return min(len(self.free_slots()), len(self.queue))

    def peek_admission_wave(self) -> list[tuple[int, int, RolloutRequest]]:
        """Preview ``(slot_idx, order_idx, req)`` tuples for the next admission wave without mutating state."""
        if not self.queue:
            return []
        free = self.free_slots()
        if not free:
            return []
        count = min(len(free), len(self.queue))
        wave: list[tuple[int, int, RolloutRequest]] = []
        for idx, (order_idx, req) in enumerate(self.queue):
            if idx >= count:
                break
            wave.append((free[idx], order_idx, req))
        return wave

    def need_unique_prefill_count(self) -> int:
        """Return count of distinct prompts in the next admission wave."""
        wave = self.peek_admission_wave()
        if not wave:
            return 0
        return len({req.prompt for _, _, req in wave})

    def pop_admission_wave(self) -> list[tuple[int, int, RolloutRequest]]:
        """Pop requests admissible into currently free slots in ascending slot order."""
        if not self.queue:
            return []
        free = self.free_slots()
        if not free:
            return []
        count = min(len(free), len(self.queue))
        wave: list[tuple[int, int, RolloutRequest]] = []
        for idx in range(count):
            order_idx, req = self.queue.popleft()
            wave.append((free[idx], order_idx, req))
        return wave

    def min_remaining_budget(self) -> int:
        """Minimum remaining ``max_new_tokens - len(gen_tokens)`` across active slots (0 if none)."""
        rem = [s.req.max_new_tokens - len(s.gen_tokens) for s in self.slots if s is not None]
        return min(rem) if rem else 0

    def has_eos_check_active(self) -> bool:
        return any(s is not None and bool(s.req.eos_token_ids) for s in self.slots)

    def is_done(self) -> bool:
        return not self.queue and not any(s is not None for s in self.slots)

    def pop_next_admission(self) -> tuple[int, int, RolloutRequest] | None:
        """Return ``(slot_idx, order_idx, req)`` for the next waiting request, or ``None``."""
        if not self.queue:
            return None
        for slot_idx, slot in enumerate(self.slots):
            if slot is None:
                order_idx, req = self.queue.popleft()
                return slot_idx, order_idx, req
        return None

    def _finish_slot(self, slot: _ActiveSlot, stop_reason: str) -> CompletedSequence:
        if stop_reason == "eos":
            self.eos_stops += 1
        else:
            self.max_token_stops += 1
        comp = CompletedSequence(
            request_id=slot.req.request_id,
            tokens=self._concat_tokens(slot.prompt_tokens, slot.gen_tokens),
            sampler_logprobs=self._stack_logprobs(slot.gen_logprobs),
            prompt_len=len(slot.req.prompt),
            response_len=len(slot.gen_tokens),
            stop_reason=stop_reason,
        )
        self._completed_pairs.append((slot.order_idx, comp))
        return comp

    def record_prefill(
        self,
        slot_idx: int,
        order_idx: int,
        req: RolloutRequest,
        prompt_tokens: Any,
        first_token: Any,
        first_logprob: Any,
        *,
        first_token_id: int | None = None,
        generator: Any = None,
        from_cache_clone: bool = False,
    ) -> CompletedSequence | None:
        """Register prefill + first sampled token for ``slot_idx``.

        Returns the ``CompletedSequence`` immediately if ``max_new_tokens == 1`` or
        ``first_token_id`` is in ``req.eos_token_ids`` (leaving ``slot_idx`` free for
        immediate reuse); otherwise activates ``slot_idx`` and returns ``None``.
        """
        assert self.slots[slot_idx] is None, f"Slot {slot_idx} is already occupied"
        if from_cache_clone:
            self.prefill_cache_clones += 1
        else:
            self.prefill_calls += 1
        self.total_generated_tokens += 1

        slot = _ActiveSlot(
            order_idx=order_idx,
            req=req,
            prompt_tokens=prompt_tokens,
            gen_tokens=[first_token],
            gen_logprobs=[first_logprob],
            generator=generator,
        )
        is_eos = first_token_id is not None and first_token_id in req.eos_token_ids
        if is_eos or req.max_new_tokens <= 1:
            return self._finish_slot(slot, "eos" if is_eos else "max_tokens")
        self.slots[slot_idx] = slot
        return None

    def record_idle_prefill(self):
        self.idle_prefill_calls += 1

    def record_decode_step(
        self,
        active_slots: Sequence[int],
        sampled_tokens: Sequence[Any],
        sampled_logprobs: Sequence[Any],
        *,
        sampled_token_ids: Sequence[int] | None = None,
    ) -> list[tuple[int, CompletedSequence]]:
        """Commit one decode step across ``active_slots`` and return freed ``(slot_idx, completed)``."""
        assert len(active_slots) == len(sampled_tokens) == len(sampled_logprobs)
        if sampled_token_ids is not None:
            assert len(sampled_token_ids) == len(active_slots)

        self.decode_steps += 1
        self.active_slot_steps += len(active_slots)
        self.total_generated_tokens += len(active_slots)

        finished: list[tuple[int, CompletedSequence]] = []
        for pos, slot_idx in enumerate(active_slots):
            slot = self.slots[slot_idx]
            assert slot is not None, f"Decode step referenced empty slot {slot_idx}"
            slot.gen_tokens.append(sampled_tokens[pos])
            slot.gen_logprobs.append(sampled_logprobs[pos])

            is_eos = (
                sampled_token_ids is not None
                and bool(slot.req.eos_token_ids)
                and sampled_token_ids[pos] in slot.req.eos_token_ids
            )
            is_max = len(slot.gen_tokens) >= slot.req.max_new_tokens
            if is_eos or is_max:
                comp = self._finish_slot(slot, "eos" if is_eos else "max_tokens")
                self.slots[slot_idx] = None
                finished.append((slot_idx, comp))
        return finished

    def record_decode_chunk(
        self,
        active_slots: Sequence[int],
        chunk_tokens: Sequence[Sequence[Any]],
        chunk_logprobs: Sequence[Sequence[Any]],
        *,
        chunk_token_ids: Sequence[Sequence[int]] | None = None,
    ) -> list[tuple[int, CompletedSequence]]:
        """Commit ``chunk_steps`` pipelined decode steps across ``active_slots``.

        For each active slot, stops at the FIRST step that hits EOS or ``max_new_tokens``
        and discards any subsequent speculative tokens in the chunk, preserving exact
        bit-identity with step-by-step EOS checking whenever slots have independent RNGs
        and no queued requests are waiting for admission.
        """
        chunk_steps = len(chunk_tokens)
        assert len(chunk_logprobs) == chunk_steps
        if chunk_token_ids is not None:
            assert len(chunk_token_ids) == chunk_steps

        self.decode_steps += chunk_steps
        if not active_slots:
            return []

        n_act = len(active_slots)
        for t in range(chunk_steps):
            assert len(chunk_tokens[t]) == n_act and len(chunk_logprobs[t]) == n_act
            if chunk_token_ids is not None:
                assert len(chunk_token_ids[t]) == n_act

        finished: list[tuple[int, CompletedSequence]] = []
        for pos, slot_idx in enumerate(active_slots):
            slot = self.slots[slot_idx]
            assert slot is not None, f"Decode chunk referenced empty slot {slot_idx}"
            check_eos = chunk_token_ids is not None and bool(slot.req.eos_token_ids)
            stop_reason: str | None = None
            added = 0
            for t in range(chunk_steps):
                slot.gen_tokens.append(chunk_tokens[t][pos])
                slot.gen_logprobs.append(chunk_logprobs[t][pos])
                added += 1
                is_eos = check_eos and (chunk_token_ids[t][pos] in slot.req.eos_token_ids)
                is_max = len(slot.gen_tokens) >= slot.req.max_new_tokens
                if is_eos or is_max:
                    stop_reason = "eos" if is_eos else "max_tokens"
                    break
            self.active_slot_steps += added
            self.total_generated_tokens += added
            if stop_reason is not None:
                comp = self._finish_slot(slot, stop_reason)
                self.slots[slot_idx] = None
                finished.append((slot_idx, comp))
        return finished

    def finalize(self) -> tuple[list[CompletedSequence], ContinuousRolloutMetrics]:
        """Return completed sequences in original request order plus scheduling metrics."""
        assert self.is_done(), (
            f"Cannot finalize scheduler with {len(self.queue)} queued and "
            f"{len(self.active_slots())} active requests"
        )
        ordered = [comp for _, comp in sorted(self._completed_pairs, key=lambda pair: pair[0])]
        resp_lens = [c.response_len for c in ordered]
        denom = self.decode_steps * self.slot_capacity
        util = (self.active_slot_steps / denom) if denom > 0 else 1.0
        metrics = ContinuousRolloutMetrics(
            total_requests=self.total_requests,
            slot_capacity=self.slot_capacity,
            prefill_calls=self.prefill_calls,
            idle_prefill_calls=self.idle_prefill_calls,
            decode_steps=self.decode_steps,
            active_slot_steps=self.active_slot_steps,
            total_generated_tokens=self.total_generated_tokens,
            slot_utilization=util,
            eos_stops=self.eos_stops,
            max_token_stops=self.max_token_stops,
            min_response_len=min(resp_lens) if resp_lens else 0,
            max_response_len=max(resp_lens) if resp_lens else 0,
            mean_response_len=(sum(resp_lens) / len(resp_lens)) if resp_lens else 0.0,
            prefill_cache_clones=self.prefill_cache_clones,
        )
        return ordered, metrics


def make_request_seed(
    base_seed: int,
    step_idx: int,
    request_id: int,
    *,
    step_stride: int = 1_048_576,
) -> int:
    """Derive a stable, collision-free per-request seed from ``(base_seed, step_idx, request_id)``.

    Depends only on the logical ``request_id`` and ``step_idx`` (never on rank or slot
    index), guaranteeing identical sampling draws if a request is placed on a different
    rank or slot.
    """
    if step_idx < 0:
        raise ValueError(f"step_idx must be >= 0, got {step_idx}")
    if request_id < 0 or request_id >= step_stride:
        raise ValueError(f"request_id must be in [0, {step_stride}), got {request_id}")
    return int(base_seed) + int(step_idx) * int(step_stride) + int(request_id)


def build_rollout_requests(
    prompts_local: Sequence[Sequence[int]],
    max_new_tokens: int | Sequence[int],
    seed_base: int,
    *,
    eos_token_ids: Sequence[int] | frozenset[int] | None = None,
    request_id_offset: int = 0,
    request_ids: Sequence[int] | None = None,
    step_idx: int = 0,
) -> list[RolloutRequest]:
    """Convenience constructor turning prompt lists and budgets into ``RolloutRequest`` objects."""
    eos_set = frozenset(int(t) for t in eos_token_ids) if eos_token_ids else frozenset()
    if isinstance(max_new_tokens, int):
        budgets = [max_new_tokens] * len(prompts_local)
    else:
        budgets = [int(x) for x in max_new_tokens]
        if len(budgets) != len(prompts_local):
            raise ValueError(
                f"max_new_tokens length ({len(budgets)}) != prompts_local length ({len(prompts_local)})"
            )
    if request_ids is None:
        req_ids = [request_id_offset + i for i in range(len(prompts_local))]
    else:
        req_ids = [int(x) for x in request_ids]
        if len(req_ids) != len(prompts_local):
            raise ValueError(
                f"request_ids length ({len(req_ids)}) != prompts_local length ({len(prompts_local)})"
            )
    return [
        RolloutRequest(
            request_id=req_ids[i],
            prompt=tuple(int(t) for t in p),
            max_new_tokens=budgets[i],
            seed=make_request_seed(seed_base, step_idx, req_ids[i]),
            eos_token_ids=eos_set,
        )
        for i, p in enumerate(prompts_local)
    ]


_CPU_SYNC_GROUP_STATE: dict[str, Any] = {
    "world_group": None,
    "world_size": None,
    "group": None,
    "initialized": False,
}


def reset_cpu_sync_group(*, destroy: bool = False) -> None:
    """Clear the cached CPU Gloo sync group (optionally destroying it if distinct from WORLD)."""
    prev_group = _CPU_SYNC_GROUP_STATE["group"]
    prev_world = _CPU_SYNC_GROUP_STATE["world_group"]
    _CPU_SYNC_GROUP_STATE["world_group"] = None
    _CPU_SYNC_GROUP_STATE["world_size"] = None
    _CPU_SYNC_GROUP_STATE["group"] = None
    _CPU_SYNC_GROUP_STATE["initialized"] = False
    if destroy and prev_group is not None and prev_group is not prev_world:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group(prev_group)


def _get_cpu_sync_group(world_size: int):
    """Return a cached CPU Gloo process group bound to the current ``WORLD`` group.

    Running the 2-int ``[need_prefill, active_slots]`` MAX reduction over Gloo avoids
    inserting an NCCL collective + ``.item()`` GPU stall into the CUDA stream on every
    decode step, preserving full CPU-GPU pipelining identical to static batched decode.

    Lifecycle and collective safety:
    - Cache is bound to the current ``dist.group.WORLD`` object identity and ``world_size``;
      destroying and recreating ``WORLD`` with the same ``world_size`` invalidates stale state.
    - All ranks collectively agree via ``WORLD`` (``ReduceOp.MIN``) on whether Gloo is
      enabled and available before calling ``dist.new_group(backend="gloo")``.
    - Exceptions from ``dist.new_group`` are never swallowed into a single-rank fallback,
      preventing asymmetric Gloo/NCCL collective divergence across ranks.
    """
    import torch
    import torch.distributed as dist

    if world_size <= 1 or not (dist.is_available() and dist.is_initialized()):
        reset_cpu_sync_group()
        return None

    world_group = getattr(getattr(dist, "group", None), "WORLD", None)
    if (
        _CPU_SYNC_GROUP_STATE["initialized"]
        and _CPU_SYNC_GROUP_STATE["world_group"] is world_group
        and _CPU_SYNC_GROUP_STATE["world_size"] == world_size
    ):
        return _CPU_SYNC_GROUP_STATE["group"]

    reset_cpu_sync_group()

    backend = str(dist.get_backend(world_group)).lower() if hasattr(dist, "get_backend") else ""
    want_cpu_sync = parse_bool_env("MEGATRON_KL0_CPU_SYNC", True)
    if backend == "gloo":
        grp = world_group if want_cpu_sync else None
        _CPU_SYNC_GROUP_STATE.update(
            world_group=world_group, world_size=world_size, group=grp, initialized=True
        )
        return grp

    gloo_ok = bool(want_cpu_sync and hasattr(dist, "is_gloo_available") and dist.is_gloo_available())
    agree_dev = torch.device("cuda") if backend == "nccl" else torch.device("cpu")
    agree = torch.tensor([1 if gloo_ok else 0], dtype=torch.int64, device=agree_dev)
    dist.all_reduce(agree, op=dist.ReduceOp.MIN)
    if int(agree.item()) == 0:
        _CPU_SYNC_GROUP_STATE.update(
            world_group=world_group, world_size=world_size, group=None, initialized=True
        )
        return None

    grp = dist.new_group(ranks=list(range(world_size)), backend="gloo")
    non_member = getattr(getattr(dist, "GroupMember", None), "NON_GROUP_MEMBER", None)
    if grp is None or (non_member is not None and grp is non_member):
        raise RuntimeError(
            "dist.new_group(backend='gloo') returned no valid process group after "
            "collective agreement across WORLD"
        )
    _CPU_SYNC_GROUP_STATE.update(
        world_group=world_group, world_size=world_size, group=grp, initialized=True
    )
    return grp


def rollout_continuous(
    ctx: RuntimeContext,
    cfg: KL0Config,
    backend: str,
    requests: Sequence[RolloutRequest],
    *,
    slot_capacity: int | None = None,
    seed_base: int = 4242,
    per_request_rng: bool = False,
    sample_calc_lp: Callable[..., Any] | None = None,
    make_batch_fn: Callable[[Any, int], dict[str, Any]] | None = None,
) -> ContinuousRolloutResult:
    """Execute slot-based continuous-batching rollout with strict KL0 preservation.

    Supports both ``piecewise_graph`` (reusing all planned static body CUDA graphs across
    heterogeneous lengths and dynamic slot refills) and ``batched_eager``
    (``BatchedDualRolloutV2``). Coordinates multi-rank EP collectives without deadlocks.
    """
    import torch
    import torch.distributed as dist

    from megatron_kl0.rollout.backends import _make_eval_batch, get_sample_logprob_fn

    if backend not in ("piecewise_graph", "batched_eager"):
        raise ValueError(
            f"rollout_continuous supports 'piecewise_graph' or 'batched_eager', got {backend!r}"
        )
    use_graph = backend == "piecewise_graph"
    if use_graph and not (cfg.fast_mhc and cfg.fast_dsa):
        raise ValueError("rollout_continuous(backend='piecewise_graph') requires fast_mhc=True and fast_dsa=True")
    if not cfg.fast_dsa:
        raise ValueError("rollout_continuous requires fast_dsa=True (BatchedDualRolloutV2)")

    distributed = dist.is_available() and dist.is_initialized() and ctx.world_size > 1
    dev = next(ctx.model.parameters()).device

    local_n = len(requests)
    local_max_seq = max((len(r.prompt) + r.max_new_tokens for r in requests), default=cfg.cache_tile)

    # Synchronize slot capacity and max_seq_len across ranks so buffer shapes match.
    if slot_capacity is None:
        cap_local = min(max(local_n, 1), cfg.cache_tile)
    else:
        if not (1 <= slot_capacity <= cfg.cache_tile):
            raise ValueError(f"slot_capacity must be in [1, {cfg.cache_tile}], got {slot_capacity}")
        cap_local = slot_capacity

    if distributed:
        meta = torch.tensor([cap_local, local_max_seq], dtype=torch.int64, device=dev)
        dist.all_reduce(meta, op=dist.ReduceOp.MAX)
        cap_slots = int(meta[0].item())
        global_max_seq = int(meta[1].item())
    else:
        cap_slots = cap_local
        global_max_seq = local_max_seq

    max_len = global_max_seq + cfg.cache_tile
    calc_lp = sample_calc_lp if sample_calc_lp is not None else get_sample_logprob_fn(cfg)
    batch_fn = make_batch_fn if make_batch_fn is not None else _make_eval_batch
    m = ctx.model
    a = ctx.args
    tp_group = get_tp_group()

    def _concat_tokens(prompt_t: torch.Tensor, gen_list: list[torch.Tensor]) -> torch.Tensor:
        return torch.cat([prompt_t, torch.stack(gen_list)])

    def _stack_lps(lp_list: list[torch.Tensor]) -> torch.Tensor:
        return torch.stack(lp_list)

    scheduler = ContinuousBatchScheduler(
        requests,
        slot_capacity=cap_slots,
        concat_tokens_fn=_concat_tokens,
        stack_logprobs_fn=_stack_lps,
    )

    graph_dec = None
    if use_graph:
        from megatron_kl0.rollout.graph_decode import get_graph_decoder

        graph_dec = get_graph_decoder(
            m,
            batch_size=cap_slots,
            tile=cfg.cache_tile,
            max_seq_len=max_len,
            mask_dummy=cfg.moe_mask_dummy,
        )
        rollout_ctx = graph_dec.rollout_context()
    else:
        from megatron_kl0.rollout.cache.batched_cache_v2 import BatchedDualRolloutV2

        rollout_ctx = BatchedDualRolloutV2(
            m,
            batch_size=cap_slots,
            tile=cfg.cache_tile,
            max_seq_len=max_len,
            mask_dummy=cfg.moe_mask_dummy,
        )

    t_roll0 = time.perf_counter()
    prefill_events: list[tuple[Any, Any]] = []

    cpu_group = _get_cpu_sync_group(ctx.world_size) if distributed else None
    use_cpu_sync = distributed and (cpu_group is not None)
    shared_prefix_env = parse_bool_env("MEGATRON_KL0_SHARED_PREFIX_PREFILL", True)
    raw_eos_interval = os.getenv("MEGATRON_KL0_EOS_SYNC_INTERVAL", "16").strip()
    try:
        eos_sync_interval = int(raw_eos_interval)
    except ValueError as exc:
        raise ValueError(
            f"MEGATRON_KL0_EOS_SYNC_INTERVAL must be a positive integer, got {raw_eos_interval!r}"
        ) from exc
    if eos_sync_interval < 1:
        raise ValueError(
            f"MEGATRON_KL0_EOS_SYNC_INTERVAL must be >= 1, got {eos_sync_interval}"
        )

    with torch.no_grad():
        m.eval()
        step_gen = torch.Generator(device=dev).manual_seed(seed_base)
        cur_toks = torch.zeros((cap_slots,), dtype=torch.long, device=dev)
        state_buf_cpu = torch.empty((4,), dtype=torch.int64, device="cpu")
        state_buf_gpu = torch.empty((4,), dtype=torch.int64, device=dev)
        tok_chunk = (
            torch.empty((eos_sync_interval, cap_slots), dtype=torch.long, device=dev)
            if eos_sync_interval > 1
            else None
        )
        act_idx_gpu = torch.zeros((cap_slots,), dtype=torch.long, device=dev)
        act_idx_ring_bufs = [torch.zeros((cap_slots,), dtype=torch.long, pin_memory=True) for _ in range(16)]
        act_idx_ring_evts = [torch.cuda.Event() for _ in range(16)]
        act_idx_ring_used = [False] * 16
        act_idx_cursor = 0
        eos_gpu_cache: dict[tuple[int, ...], torch.Tensor] = {}

        # Pre-build tiny dummy batch for multi-rank EP lockstep idle prefill rounds.
        idle_packed = prepare_packed_batch(
            ctx.sm,
            ctx.data_iterator_cls,
            a,
            batch_fn(torch.zeros((16,), dtype=torch.long, device=dev), 1),
        )

        static_dec = None
        if not use_graph:
            static_dec = prepare_packed_batch(ctx.sm, ctx.data_iterator_cls, a, batch_fn(cur_toks, 0))
            dec_tokens = static_dec["tokens"]
            dec_psp = static_dec["packed_seq_params"]
            dec_mask = static_dec["full_loss_masks"]

        with rollout_ctx as cache:
            use_shared_prefix = shared_prefix_env and callable(getattr(cache, "clone_slot", None))
            decode_dirty = True
            while True:
                # Phase 1: Admit queued requests into free slots in lockstep across ranks.
                while True:
                    local_need = (
                        scheduler.need_unique_prefill_count()
                        if use_shared_prefix
                        else scheduler.need_prefill_count()
                    )
                    local_active = len(scheduler.active_slots())
                    local_queued = len(scheduler.queue)
                    if eos_sync_interval > 1 and per_request_rng and local_active > 0:
                        local_min_rem = scheduler.min_remaining_budget()
                        local_chunk_inv = eos_sync_interval - min(eos_sync_interval, local_min_rem)
                    else:
                        local_chunk_inv = 0

                    if use_cpu_sync:
                        state_buf_cpu[0] = local_need
                        state_buf_cpu[1] = local_active
                        state_buf_cpu[2] = local_queued
                        state_buf_cpu[3] = local_chunk_inv
                        dist.all_reduce(state_buf_cpu, op=dist.ReduceOp.MAX, group=cpu_group)
                        global_need = int(state_buf_cpu[0].item())
                        global_active = int(state_buf_cpu[1].item())
                        global_queued = int(state_buf_cpu[2].item())
                        global_chunk_inv = int(state_buf_cpu[3].item())
                    elif distributed:
                        state_buf_gpu[0] = local_need
                        state_buf_gpu[1] = local_active
                        state_buf_gpu[2] = local_queued
                        state_buf_gpu[3] = local_chunk_inv
                        dist.all_reduce(state_buf_gpu, op=dist.ReduceOp.MAX)
                        global_need = int(state_buf_gpu[0].item())
                        global_active = int(state_buf_gpu[1].item())
                        global_queued = int(state_buf_gpu[2].item())
                        global_chunk_inv = int(state_buf_gpu[3].item())
                    else:
                        global_need = local_need
                        global_active = local_active
                        global_queued = local_queued
                        global_chunk_inv = local_chunk_inv

                    if global_need == 0:
                        break

                    ev_pre0 = torch.cuda.Event(enable_timing=True)
                    ev_pre1 = torch.cuda.Event(enable_timing=True)
                    ev_pre0.record()
                    if use_shared_prefix:
                        wave = scheduler.pop_admission_wave()
                        prompt_to_src: dict[tuple[int, ...], int] = {}
                        unique_entries: list[tuple[int, RolloutRequest]] = []
                        for slot_idx, _, req in wave:
                            if req.prompt not in prompt_to_src:
                                prompt_to_src[req.prompt] = slot_idx
                                unique_entries.append((slot_idx, req))
                        unique_rows: dict[int, torch.Tensor] = {}
                        unique_prompt_tensors: dict[int, torch.Tensor] = {}
                        for u_idx in range(global_need):
                            if u_idx < len(unique_entries):
                                src_slot, src_req = unique_entries[u_idx]
                                prompt_t = torch.tensor(src_req.prompt, dtype=torch.long, device=dev)
                                cache.set_prefill(src_slot)
                                raw = batch_fn(prompt_t, 1)
                                data = prepare_packed_batch(ctx.sm, ctx.data_iterator_cls, a, raw)
                                logits = forward_packed_batch(m, data)
                                unique_rows[src_slot] = logits[0, len(src_req.prompt) - 1].float().clone()
                                unique_prompt_tensors[src_slot] = prompt_t
                            else:
                                scheduler.record_idle_prefill()
                                cache.set_idle()
                                forward_packed_batch(m, idle_packed)
                        # Clone ALL duplicate slots BEFORE sampling/clearing any slot (a first slot
                        # may hit token-0 EOS or max_new_tokens==1 and be cleared immediately).
                        for slot_idx, _, req in wave:
                            src_slot = prompt_to_src[req.prompt]
                            if slot_idx != src_slot:
                                cache.clone_slot(src_slot, slot_idx)
                        for slot_idx, order_idx, req in wave:
                            src_slot = prompt_to_src[req.prompt]
                            row = unique_rows[src_slot]
                            prompt_t = (
                                unique_prompt_tensors[src_slot]
                                if slot_idx == src_slot
                                else unique_prompt_tensors[src_slot].clone()
                            )
                            req_gen = (
                                torch.Generator(device=dev).manual_seed(req.seed)
                                if per_request_rng
                                else step_gen
                            )
                            nxt = torch.multinomial(row.softmax(0), 1, generator=req_gen)
                            lp, _ = calc_lp(row[None], nxt, tp_group, chunk_size=a.log_probs_chunk_size)
                            tok_id = int(nxt.item()) if req.eos_token_ids else None
                            done = scheduler.record_prefill(
                                slot_idx,
                                order_idx,
                                req,
                                prompt_t,
                                nxt[0],
                                lp.reshape(()),
                                first_token_id=tok_id,
                                generator=req_gen if per_request_rng else None,
                                from_cache_clone=(slot_idx != src_slot),
                            )
                            if done is not None:
                                cache.clear_slot(slot_idx)
                                cur_toks[slot_idx] = 0
                            else:
                                cur_toks[slot_idx] = nxt[0]
                    else:
                        for _ in range(global_need):
                            admission = scheduler.pop_next_admission()
                            if admission is not None:
                                slot_idx, order_idx, req = admission
                                prompt_t = torch.tensor(req.prompt, dtype=torch.long, device=dev)
                                cache.set_prefill(slot_idx)
                                raw = batch_fn(prompt_t, 1)
                                data = prepare_packed_batch(ctx.sm, ctx.data_iterator_cls, a, raw)
                                logits = forward_packed_batch(m, data)
                                row = logits[0, len(req.prompt) - 1].float().clone()

                                req_gen = (
                                    torch.Generator(device=dev).manual_seed(req.seed)
                                    if per_request_rng
                                    else step_gen
                                )
                                nxt = torch.multinomial(row.softmax(0), 1, generator=req_gen)
                                lp, _ = calc_lp(row[None], nxt, tp_group, chunk_size=a.log_probs_chunk_size)
                                tok_id = int(nxt.item()) if req.eos_token_ids else None
                                done = scheduler.record_prefill(
                                    slot_idx,
                                    order_idx,
                                    req,
                                    prompt_t,
                                    nxt[0],
                                    lp.reshape(()),
                                    first_token_id=tok_id,
                                    generator=req_gen if per_request_rng else None,
                                )
                                if done is not None:
                                    cache.clear_slot(slot_idx)
                                    cur_toks[slot_idx] = 0
                                else:
                                    cur_toks[slot_idx] = nxt[0]
                            else:
                                scheduler.record_idle_prefill()
                                cache.set_idle()
                                forward_packed_batch(m, idle_packed)
                    ev_pre1.record()
                    prefill_events.append((ev_pre0, ev_pre1))
                    decode_dirty = True

                if global_active == 0:
                    break

                # Phase 2: Lockstep decode chunk (1..K steps) over currently active slots.
                if eos_sync_interval > 1 and per_request_rng and global_queued == 0:
                    chunk_steps = max(1, eos_sync_interval - global_chunk_inv)
                else:
                    chunk_steps = 1

                active_slots = scheduler.active_slots()
                if decode_dirty:
                    cache.set_decode(active_slots=active_slots)
                    decode_dirty = False

                n_act = len(active_slots)
                act_idx = None
                if 0 < n_act < cap_slots:
                    r_i = act_idx_cursor
                    act_idx_cursor = (r_i + 1) % len(act_idx_ring_bufs)
                    if act_idx_ring_used[r_i]:
                        act_idx_ring_evts[r_i].synchronize()
                    r_buf = act_idx_ring_bufs[r_i]
                    for k, s in enumerate(active_slots):
                        r_buf[k] = s
                    act_idx_gpu[:n_act].copy_(r_buf[:n_act], non_blocking=True)
                    act_idx_ring_evts[r_i].record()
                    act_idx_ring_used[r_i] = True
                    act_idx = act_idx_gpu[:n_act]

                if chunk_steps == 1:
                    if use_graph:
                        logits = graph_dec.step(cur_toks, active_slots=active_slots)
                    else:
                        dec_tokens[0, :cap_slots].copy_(cur_toks)
                        logits = m(
                            input_ids=dec_tokens,
                            position_ids=None,
                            attention_mask=None,
                            labels=None,
                            packed_seq_params=dec_psp,
                            loss_mask=dec_mask,
                        )

                    if n_act > 0:
                        if n_act == cap_slots:
                            rows = logits[0, :cap_slots].float().clone()
                        else:
                            rows = logits[0, act_idx].float().clone()

                        probs = rows.softmax(-1)
                        if per_request_rng:
                            draws = [
                                torch.multinomial(
                                    probs[k : k + 1], 1, generator=scheduler.slots[s].generator
                                ).reshape(())
                                for k, s in enumerate(active_slots)
                            ]
                            nxt_act = torch.stack(draws)
                        else:
                            nxt_act = torch.multinomial(probs, 1, generator=step_gen).reshape(n_act)

                        lp, _ = calc_lp(rows, nxt_act, tp_group, chunk_size=a.log_probs_chunk_size)
                        lp_flat = lp.reshape(n_act)
                        sampled_ids = nxt_act.tolist() if scheduler.has_eos_check_active() else None
                        sampled_toks = [nxt_act[k] for k in range(n_act)]
                        sampled_lps = [lp_flat[k] for k in range(n_act)]

                        finished = scheduler.record_decode_step(
                            active_slots,
                            sampled_toks,
                            sampled_lps,
                            sampled_token_ids=sampled_ids,
                        )
                        if n_act == cap_slots:
                            cur_toks.copy_(nxt_act)
                        else:
                            cur_toks[act_idx] = nxt_act

                        if finished:
                            for freed_slot, _ in finished:
                                cache.clear_slot(freed_slot)
                                cur_toks[freed_slot] = 0
                            decode_dirty = True
                    else:
                        scheduler.record_decode_step([], [], [])
                else:
                    assert tok_chunk is not None
                    chunk_tok_tensors: list[torch.Tensor] = []
                    chunk_lp_tensors: list[torch.Tensor] = []
                    slot_gens = [scheduler.slots[s].generator for s in active_slots] if n_act > 0 else []

                    # Opt D2: GPU-resident EOS alive-slot mask inside K-step chunks (zero D2H sync).
                    use_gpu_alive = False
                    eos_gpu = None
                    alive_view = None
                    if (
                        use_graph
                        and graph_dec is not None
                        and n_act > 0
                        and getattr(graph_dec, "_gpu_alive_mask_enabled", False)
                        and scheduler.has_eos_check_active()
                    ):
                        first_eos = scheduler.slots[active_slots[0]].req.eos_token_ids
                        if first_eos and all(
                            scheduler.slots[s].req.eos_token_ids == first_eos for s in active_slots
                        ):
                            eos_key = tuple(sorted(first_eos))
                            eos_gpu = eos_gpu_cache.get(eos_key)
                            if eos_gpu is None:
                                eos_gpu = torch.tensor(eos_key, dtype=torch.long, device=dev)
                                eos_gpu_cache[eos_key] = eos_gpu
                            alive_view = graph_dec.slot_alive_mask_view()
                            if n_act == cap_slots:
                                alive_view.fill_(True)
                            else:
                                alive_view.fill_(False)
                                alive_view[act_idx] = True
                            use_gpu_alive = True

                    try:
                        for t in range(chunk_steps):
                            if use_graph:
                                logits = graph_dec.step(cur_toks, active_slots=active_slots)
                            else:
                                dec_tokens[0, :cap_slots].copy_(cur_toks)
                                logits = m(
                                    input_ids=dec_tokens,
                                    position_ids=None,
                                    attention_mask=None,
                                    labels=None,
                                    packed_seq_params=dec_psp,
                                    loss_mask=dec_mask,
                                )

                            if n_act > 0:
                                if n_act == cap_slots:
                                    rows = logits[0, :cap_slots].float().clone()
                                else:
                                    rows = logits[0, act_idx].float().clone()

                                probs = rows.softmax(-1)
                                draws = [
                                    torch.multinomial(probs[k : k + 1], 1, generator=slot_gens[k]).reshape(())
                                    for k in range(n_act)
                                ]
                                nxt_act = torch.stack(draws)
                                lp, _ = calc_lp(rows, nxt_act, tp_group, chunk_size=a.log_probs_chunk_size)
                                lp_flat = lp.reshape(n_act)
                                tok_chunk[t, :n_act].copy_(nxt_act)
                                chunk_tok_tensors.append(nxt_act)
                                chunk_lp_tensors.append(lp_flat)
                                if n_act == cap_slots:
                                    cur_toks.copy_(nxt_act)
                                else:
                                    cur_toks[act_idx] = nxt_act
                                if use_gpu_alive and t + 1 < chunk_steps:
                                    hit_eos = (nxt_act.unsqueeze(1) == eos_gpu.unsqueeze(0)).any(dim=1)
                                    if n_act == cap_slots:
                                        alive_view.logical_and_(~hit_eos)
                                    else:
                                        alive_view[act_idx] = alive_view[act_idx] & (~hit_eos)
                    finally:
                        if use_gpu_alive and graph_dec is not None:
                            graph_dec.reset_slot_alive_mask()

                    if n_act > 0:
                        chunk_ids = (
                            tok_chunk[:chunk_steps, :n_act].tolist()
                            if scheduler.has_eos_check_active()
                            else None
                        )
                        chunk_toks = [
                            [chunk_tok_tensors[t][k] for k in range(n_act)]
                            for t in range(chunk_steps)
                        ]
                        chunk_lps = [
                            [chunk_lp_tensors[t][k] for k in range(n_act)]
                            for t in range(chunk_steps)
                        ]
                        finished = scheduler.record_decode_chunk(
                            active_slots,
                            chunk_toks,
                            chunk_lps,
                            chunk_token_ids=chunk_ids,
                        )
                        if finished:
                            for freed_slot, _ in finished:
                                cache.clear_slot(freed_slot)
                                cur_toks[freed_slot] = 0
                            decode_dirty = True
                    else:
                        empty_steps = [[] for _ in range(chunk_steps)]
                        scheduler.record_decode_chunk([], empty_steps, empty_steps)

        torch.cuda.synchronize()
    rollout_ms = (time.perf_counter() - t_roll0) * 1000.0
    prefill_ms = sum(e0.elapsed_time(e1) for e0, e1 in prefill_events)
    decode_ms = max(0.0, rollout_ms - prefill_ms)

    completed, metrics = scheduler.finalize()
    return ContinuousRolloutResult(
        completed=completed,
        seqs=[c.tokens for c in completed],
        sampler_logprobs=[c.sampler_logprobs for c in completed],
        response_lengths=[c.response_len for c in completed],
        rollout_ms=rollout_ms,
        prefill_ms=prefill_ms,
        decode_ms=decode_ms,
        metrics=metrics,
    )


__all__ = [
    "CompletedSequence",
    "ContinuousBatchScheduler",
    "ContinuousRolloutMetrics",
    "ContinuousRolloutResult",
    "RolloutRequest",
    "build_rollout_requests",
    "make_request_seed",
    "reset_cpu_sync_group",
    "rollout_continuous",
]
