"""Central configuration for unified Megatron training and inference."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Mapping


def parse_bool_env(name: str, default: bool = False) -> bool:
    """Parse a boolean environment variable consistently across all entrypoints.

    Treats "", "0", "false", "no", "off" (case-insensitive, whitespace-trimmed) as False,
    any other non-empty value as True, and unset variables as `default`.
    """
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("", "0", "false", "no", "off")


# These describe the shared Megatron implementation, independent of decode strategy.
ARCHITECTURE = "homogeneous"
ENGINE_MODE = "single"


VALID_ROLLOUT_BACKENDS = ("seq", "batched_eager", "piecewise_graph", "native_train")
VALID_MOE_DISPATCHERS = ("alltoall", "deepep")
VALID_MOE_EXPERT_GEMMS = ("te", "deepgemm")
VALID_DEEPGEMM_CACHE_MODES = ("reuse", "isolated")
VALID_CACHE_MODES = ("reuse", "isolated")

DEFAULT_MOE_DISPATCHER = "deepep"
DEFAULT_MOE_EXPERT_GEMM = "deepgemm"
COMPAT_MOE_DISPATCHER = "alltoall"
COMPAT_MOE_EXPERT_GEMM = "te"

DEEPGEMM_CACHE_DIR_ENV = "DG_JIT_CACHE_DIR"
DEEPGEMM_CACHE_MODE_ENV = "MEGATRON_KL0_DEEPGEMM_CACHE_MODE"
KL0_CACHE_MODE_ENV = "MEGATRON_KL0_CACHE_MODE"
KL0_CACHE_ROOT_ENV = "MEGATRON_KL0_CACHE_ROOT"
KL0_KDA_CACHE_DIR_ENV = "MEGATRON_KL0_KDA_CACHE_DIR"
KL0_LEADER_PRECOMPILE_ENV = "MEGATRON_KL0_LEADER_PRECOMPILE"

_MANAGED_CACHE_SUBSYSTEMS = (
    ("triton", "TRITON_CACHE_DIR"),
    ("tilelang", "TILELANG_CACHE_DIR"),
    ("deepgemm", DEEPGEMM_CACHE_DIR_ENV),
    ("cuda", "CUDA_CACHE_PATH"),
    ("torch_ext", "TORCH_EXTENSIONS_DIR"),
    ("inductor", "TORCHINDUCTOR_CACHE_DIR"),
    ("flashinfer", "FLASHINFER_WORKSPACE_BASE"),
    ("kda", KL0_KDA_CACHE_DIR_ENV),
)


def _is_transitive_sglang_cache_path(raw: str) -> bool:
    """Detect SGLang's transitive import-time cache defaults (~/.cache/sglang/*)."""
    if not raw:
        return False
    parts = Path(raw).expanduser().parts
    for i in range(len(parts) - 1):
        if parts[i] == ".cache" and parts[i + 1] == "sglang":
            return True
    return False

_FINGERPRINT_KERNEL_FILES = (
    "kernels/deepgemm_moe.py",
    "kernels/fast_dsa.py",
    "kernels/fast_kda_conv.py",
    "kernels/fast_mhc.py",
    "kernels/det_logprob.py",
    "kernels/persistent_bwd.py",
    "kernels/persistent_dsa.py",
    "kernels/causal_kda.py",
)


def normalize_rollout_backend(raw: str) -> str:
    """Normalize a rollout backend name."""
    return raw.strip().lower()


def normalize_moe_dispatcher(raw: str) -> str:
    """Normalize a Megatron MoE token dispatcher backend name."""
    return raw.strip().lower()


def normalize_moe_expert_gemm(raw: str) -> str:
    """Normalize a Megatron MoE expert forward GEMM backend name."""
    return raw.strip().lower()


def megatron_dispatcher_args(moe_dispatcher: str) -> tuple[str, ...]:
    """Return pre-model-construction Megatron CLI flags for ``moe_dispatcher``."""
    name = normalize_moe_dispatcher(moe_dispatcher)
    if name == "alltoall":
        return ("--moe-token-dispatcher-type", "alltoall")
    if name == "deepep":
        return (
            "--moe-token-dispatcher-type",
            "flex",
            "--moe-enable-deepep",
            "--moe-flex-dispatcher-backend",
            "deepep",
        )
    raise ValueError(f"Unsupported moe_dispatcher: {moe_dispatcher!r} (expected one of {VALID_MOE_DISPATCHERS})")


def _ensure_writable_dir(path: Path, *, label: str) -> Path:
    resolved = path.expanduser()
    if resolved.exists() and not resolved.is_dir():
        raise RuntimeError(
            f"{label} points to a non-directory path: {resolved}. "
            "Set DG_JIT_CACHE_DIR to a writable directory, set MEGATRON_KL0_DEEPGEMM_CACHE_MODE=isolated, "
            "or switch to MOE_EXPERT_GEMM=te."
        )
    try:
        resolved.mkdir(parents=True, exist_ok=True)
        fd, probe = tempfile.mkstemp(prefix=".megatron_kl0_probe_", dir=str(resolved))
        os.close(fd)
        os.unlink(probe)
    except OSError as exc:
        raise RuntimeError(
            f"{label} directory {resolved} is not writable ({exc}). "
            "Set DG_JIT_CACHE_DIR to a writable directory, set MEGATRON_KL0_DEEPGEMM_CACHE_MODE=isolated, "
            "or switch to MOE_EXPERT_GEMM=te."
        ) from exc
    return resolved


def configure_deepgemm_jit_cache(
    *,
    cache_dir: str | Path | None = None,
    cache_mode: str | None = None,
    isolated_root: str | Path | None = None,
    set_env: bool = True,
) -> dict[str, Any]:
    """Configure and validate a safe DeepGEMM JIT cache directory.

    Precedence and isolation rules:
    - ``MEGATRON_KL0_DEEPGEMM_CACHE_MODE`` (or ``cache_mode``) selects ``"reuse"`` (default)
      or ``"isolated"`` (cold-start isolation).
    - Explicit ``DG_JIT_CACHE_DIR`` (or ``cache_dir``) is always respected. In ``"isolated"``
      mode, an explicit directory must not already contain compiled artifacts so cold-start
      runs cannot silently reuse stale kernels.
    - When ``DG_JIT_CACHE_DIR`` is unset:
      - ``"reuse"`` uses a persistent user-scoped directory under
        ``${XDG_CACHE_HOME:-~/.cache}/megatron-kl0/deepgemm_jit`` so separate processes on
        compatible hardware reuse compiled cubins.
      - ``"isolated"`` allocates a fresh private directory (under ``isolated_root`` or system
        tempdir) with ``0700`` permissions.
    """
    raw_mode = cache_mode if cache_mode is not None else os.getenv(DEEPGEMM_CACHE_MODE_ENV, "reuse")
    mode = raw_mode.strip().lower() or "reuse"
    if mode not in VALID_DEEPGEMM_CACHE_MODES:
        raise ValueError(
            f"Unsupported {DEEPGEMM_CACHE_MODE_ENV}: {raw_mode!r} "
            f"(expected one of {VALID_DEEPGEMM_CACHE_MODES})"
        )

    explicit_raw = (
        str(cache_dir).strip()
        if cache_dir is not None
        else os.getenv(DEEPGEMM_CACHE_DIR_ENV, "").strip()
    )

    if explicit_raw:
        target = _ensure_writable_dir(Path(explicit_raw), label=DEEPGEMM_CACHE_DIR_ENV)
        if mode == "isolated":
            existing_entries = [p for p in target.iterdir() if not p.name.startswith(".megatron_kl0_probe_")]
            if existing_entries:
                raise RuntimeError(
                    f"{DEEPGEMM_CACHE_MODE_ENV}=isolated requires an empty {DEEPGEMM_CACHE_DIR_ENV} "
                    f"for cold-start isolation, but {target} already contains {len(existing_entries)} entry(ies). "
                    "Pass a fresh DG_JIT_CACHE_DIR, unset DG_JIT_CACHE_DIR, or use "
                    f"{DEEPGEMM_CACHE_MODE_ENV}=reuse."
                )
        resolved_mode = "explicit_isolated" if mode == "isolated" else "explicit"
        reusable = mode != "isolated"
    elif mode == "isolated":
        parent = None
        if isolated_root is not None:
            parent_path = _ensure_writable_dir(Path(isolated_root), label="DeepGEMM isolated cache root")
            parent = str(parent_path)
        target = Path(tempfile.mkdtemp(prefix="megatron-kl0-dg-jit-", dir=parent))
        os.chmod(target, 0o700)
        resolved_mode = "isolated"
        reusable = False
    else:
        xdg = os.getenv("XDG_CACHE_HOME", "").strip()
        base_cache = Path(xdg) if xdg else (Path.home() / ".cache")
        target = _ensure_writable_dir(
            base_cache / "megatron-kl0" / "deepgemm_jit",
            label="Default DeepGEMM JIT cache",
        )
        resolved_mode = "default_reusable"
        reusable = True

    if set_env:
        os.environ[DEEPGEMM_CACHE_DIR_ENV] = str(target)
        # Keep SGLang's deep_gemm_wrapper aligned when transitively imported (e.g. via slime/Ray),
        # since sglang sets DG_JIT_CACHE_DIR = SGLANG_DG_CACHE_DIR on import.
        os.environ["SGLANG_DG_CACHE_DIR"] = str(target)

    return {
        "path": str(target),
        "mode": resolved_mode,
        "reusable": reusable,
    }


def _safe_pkg_version(pkg_name: str, *, module_name: str | None = None) -> str:
    mod_name = module_name or pkg_name
    mod = sys.modules.get(mod_name)
    if mod is not None:
        ver = getattr(mod, "__version__", None)
        if ver:
            return str(ver)
    try:
        return str(importlib.metadata.version(pkg_name))
    except Exception:
        return "missing"


def _detect_sm_arch() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability()
            return f"sm_{major}{minor}"
    except Exception:
        pass
    return "cpu"


def _hash_kernel_sources(pkg_root: Path | None = None) -> dict[str, str]:
    root = pkg_root if pkg_root is not None else Path(__file__).resolve().parent
    hashes: dict[str, str] = {}
    for rel in _FINGERPRINT_KERNEL_FILES:
        fpath = root / rel
        if fpath.is_file():
            hashes[rel] = hashlib.sha256(fpath.read_bytes()).hexdigest()[:16]
        else:
            hashes[rel] = "missing"
    return hashes


def extract_model_cache_signature(
    model: Any = None,
    args: Any = None,
    config: "KL0Config | None" = None,
) -> dict[str, Any]:
    """Extract a deterministic, JSON-serializable model/runtime signature for cache isolation.

    Different model shapes, precision tiers, EP/TP layouts, or activation clamp values
    produce distinct signatures so caches never collide across models or configs.
    """
    sig: dict[str, Any] = {}
    m_cfg = getattr(model, "config", None) if model is not None else None
    keys = (
        "num_layers",
        "hidden_size",
        "ffn_hidden_size",
        "moe_ffn_hidden_size",
        "num_attention_heads",
        "num_query_groups",
        "kv_channels",
        "num_moe_experts",
        "num_experts",
        "moe_router_topk",
        "expert_model_parallel_size",
        "tensor_model_parallel_size",
        "pipeline_model_parallel_size",
        "bf16",
        "fp16",
        "fp8",
        "dsa_topk",
        "index_n_heads",
        "index_head_dim",
        "qk_head_dim",
        "qk_pos_emb_head_dim",
        "v_head_dim",
    )
    for key in keys:
        val = getattr(m_cfg, key, None) if m_cfg is not None else None
        if val is None and args is not None:
            val = getattr(args, key, None)
        if isinstance(val, (bool, int, float, str)):
            sig[key] = val
    # Canonicalize num_moe_experts / num_experts so args and model.config yield identical signatures.
    n_exp = sig.pop("num_moe_experts", None)
    if n_exp is not None and "num_experts" not in sig:
        sig["num_experts"] = n_exp
    if config is not None:
        sig["kl0_dsa_backward"] = config.dsa_backward
        sig["kl0_persistent_threads"] = config.persistent_threads
        sig["kl0_moe_expert_gemm"] = config.moe_expert_gemm
        sig["kl0_moe_dispatcher"] = config.moe_dispatcher
        sig["kl0_pin_fla_autotune"] = config.pin_fla_autotune
    return sig


def compute_cache_fingerprint(
    *,
    model: Any = None,
    args: Any = None,
    config: "KL0Config | None" = None,
    extra: Mapping[str, Any] | None = None,
    pkg_root: Path | None = None,
    versions_override: Mapping[str, str] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Compute a deterministic 16-hex-char cache fingerprint covering stack, kernels, and model."""
    torch_ver = "missing"
    cuda_ver = "none"
    try:
        import torch

        torch_ver = str(getattr(torch, "__version__", "unknown"))
        cuda_ver = str(getattr(getattr(torch, "version", None), "cuda", None) or "none")
    except Exception:
        pass

    versions: dict[str, str] = {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "torch": torch_ver,
        "torch_cuda": cuda_ver,
        "sm_arch": _detect_sm_arch(),
        "triton": _safe_pkg_version("triton"),
        "tilelang": _safe_pkg_version("tilelang"),
        "deep_gemm": _safe_pkg_version("deep_gemm"),
        "fla": _safe_pkg_version("flash-linear-attention", module_name="fla"),
        "megatron_kl0": _safe_pkg_version("megatron-kl0", module_name="megatron_kl0"),
    }
    if versions_override:
        for k, v in versions_override.items():
            versions[str(k)] = str(v)

    details: dict[str, Any] = {
        "schema": 1,
        "versions": versions,
        "kernel_hashes": _hash_kernel_sources(pkg_root=pkg_root),
        "model_signature": extract_model_cache_signature(model=model, args=args, config=config),
    }
    if extra:
        details["extra"] = dict(extra)
    canonical = json.dumps(details, sort_keys=True, separators=(",", ":"), default=str)
    fp = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return fp, details


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, sort_keys=True, indent=2, default=str) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _broadcast_path_if_distributed(path_str: str | None) -> str | None:
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            box = [path_str]
            dist.broadcast_object_list(box, src=0)
            return box[0]
    except Exception:
        pass
    return path_str


def configure_kl0_caches(
    *,
    model: Any = None,
    args: Any = None,
    config: "KL0Config | None" = None,
    cache_mode: str | None = None,
    cache_root: str | Path | None = None,
    isolated_root: str | Path | None = None,
    respect_explicit_env: bool = True,
    set_env: bool = True,
    extra_fingerprint: Mapping[str, Any] | None = None,
    versions_override: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Configure fingerprinted multi-subsystem JIT caches (Triton, TileLang, DeepGEMM, CUDA, Torch, KDA).

    - ``MEGATRON_KL0_CACHE_MODE=reuse`` (default): stores caches under
      ``<cache_root>/<fingerprint>/{triton,tilelang,deepgemm,cuda,torch_ext,kda}``.
      When ``respect_explicit_env=True``, explicitly pre-set per-subsystem env vars
      (e.g. ``DG_JIT_CACHE_DIR``, ``TRITON_CACHE_DIR``) are preserved; unset ones are
      bound to the fingerprinted directory.
    - ``MEGATRON_KL0_CACHE_MODE=isolated``: allocates a fresh private ``0700`` directory
      (broadcast across ranks when ``torch.distributed`` is initialized so local ranks
      share the run's isolated cache without leaking across runs) or validates that an
      explicit ``cache_root`` is empty (failing closed if non-empty), and binds all 6
      cache env vars into it.
    - Always sets ``TILELANG_KERNEL_CACHE_USE_LIB_STAMP=1`` and keeps
      ``SGLANG_DG_CACHE_DIR == DG_JIT_CACHE_DIR``.
    """
    raw_mode = cache_mode if cache_mode is not None else os.getenv(KL0_CACHE_MODE_ENV, "reuse")
    mode = raw_mode.strip().lower() or "reuse"
    if mode not in VALID_CACHE_MODES:
        raise ValueError(
            f"Unsupported {KL0_CACHE_MODE_ENV}: {raw_mode!r} (expected one of {VALID_CACHE_MODES})"
        )

    fingerprint, fp_details = compute_cache_fingerprint(
        model=model,
        args=args,
        config=config,
        extra=extra_fingerprint,
        versions_override=versions_override,
    )

    explicit_root_raw = (
        str(cache_root).strip()
        if cache_root is not None
        else os.getenv(KL0_CACHE_ROOT_ENV, "").strip()
    )

    is_rank0 = True
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            is_rank0 = dist.get_rank() == 0
    except Exception:
        pass

    if mode == "isolated":
        if explicit_root_raw:
            base = _ensure_writable_dir(Path(explicit_root_raw), label=KL0_CACHE_ROOT_ENV)
            validated: str | None = None
            if is_rank0:
                existing = [
                    p
                    for p in base.iterdir()
                    if not p.name.startswith(".megatron_kl0_probe_") and p.name != "cache_manifest.json"
                ]
                if existing:
                    raise RuntimeError(
                        f"{KL0_CACHE_MODE_ENV}=isolated requires an empty {KL0_CACHE_ROOT_ENV}, "
                        f"but {base} already contains {len(existing)} entry(ies). "
                        "Use a fresh directory, unset MEGATRON_KL0_CACHE_ROOT, or use reuse mode."
                    )
                validated = str(base / fingerprint)
            shared_iso = _broadcast_path_if_distributed(validated)
            assert shared_iso is not None
            fp_root = Path(shared_iso)
            resolved_mode = "explicit_isolated"
        else:
            created: str | None = None
            if is_rank0:
                parent = None
                if isolated_root is not None:
                    parent = str(_ensure_writable_dir(Path(isolated_root), label="KL0 isolated cache root"))
                tmp_dir = Path(tempfile.mkdtemp(prefix=f"megatron-kl0-cache-{fingerprint[:8]}-", dir=parent))
                os.chmod(tmp_dir, 0o700)
                created = str(tmp_dir)
            shared_tmp = _broadcast_path_if_distributed(created)
            assert shared_tmp is not None
            fp_root = Path(shared_tmp)
            resolved_mode = "isolated"
        reusable = False
    else:
        if explicit_root_raw:
            base = _ensure_writable_dir(Path(explicit_root_raw), label=KL0_CACHE_ROOT_ENV)
            resolved_mode = "explicit_reuse"
        else:
            xdg = os.getenv("XDG_CACHE_HOME", "").strip()
            base_cache = Path(xdg) if xdg else (Path.home() / ".cache")
            base = _ensure_writable_dir(
                base_cache / "megatron-kl0" / "caches",
                label="Default KL0 fingerprinted cache root",
            )
            resolved_mode = "default_reuse"
        fp_root = _ensure_writable_dir(base / fingerprint, label="KL0 fingerprinted cache dir")
        reusable = True

    fp_root.mkdir(parents=True, exist_ok=True)
    legacy_dg_isolated = (
        mode == "reuse"
        and os.getenv(DEEPGEMM_CACHE_MODE_ENV, "").strip().lower() == "isolated"
    )
    paths: dict[str, str] = {}
    sources: dict[str, str] = {}
    for sub_name, env_key in _MANAGED_CACHE_SUBSYSTEMS:
        if sub_name == "deepgemm" and legacy_dg_isolated:
            existing_val = os.getenv(env_key, "").strip()
            paths[sub_name] = existing_val
            sources[sub_name] = "deferred_deepgemm_isolated"
            continue
        existing_val = os.getenv(env_key, "").strip()
        if (
            mode == "reuse"
            and respect_explicit_env
            and existing_val
            and not _is_transitive_sglang_cache_path(existing_val)
        ):
            sub_dir = _ensure_writable_dir(Path(existing_val), label=env_key)
            src_kind = "explicit_env"
        else:
            sub_dir = _ensure_writable_dir(fp_root / sub_name, label=f"KL0 {sub_name} cache")
            src_kind = resolved_mode
        paths[sub_name] = str(sub_dir)
        sources[sub_name] = src_kind
        if set_env:
            os.environ[env_key] = str(sub_dir)

    if set_env:
        if not legacy_dg_isolated and paths.get("deepgemm"):
            os.environ["SGLANG_DG_CACHE_DIR"] = paths["deepgemm"]
        os.environ["TILELANG_KERNEL_CACHE_USE_LIB_STAMP"] = "1"
        if mode == "isolated":
            os.environ[DEEPGEMM_CACHE_MODE_ENV] = "reuse"

    manifest_path = fp_root / "cache_manifest.json"
    if is_rank0 or not manifest_path.exists():
        try:
            _atomic_write_json(
                manifest_path,
                {
                    "fingerprint": fingerprint,
                    "mode": resolved_mode,
                    "reusable": reusable,
                    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "paths": paths,
                    "details": fp_details,
                },
            )
        except OSError:
            pass

    return {
        "fingerprint": fingerprint,
        "mode": resolved_mode,
        "reusable": reusable,
        "root": str(fp_root),
        "paths": paths,
        "sources": sources,
        "manifest": str(manifest_path),
        "details": fp_details,
    }


@dataclass(frozen=True)
class KL0Config:
    """Runtime toggles for strict train-inference KL0 and deterministic training."""

    # Deterministic DSA backward backend: "persistent" (recommended), "blocked", or "atomic".
    dsa_backward: str = "persistent"
    persistent_ctas: int = 132
    persistent_threads: int = 512
    persistent_workspace_mib: int = 1200
    check_dsa_indices: bool = True

    # KDA operator fix: disable FLA safe_gate prefix dependence with head_dim=128 specialization.
    causal_kda: bool = True

    # Stable DSA indexer scoring (128x128 FP32 tiles + stable argsort).
    stable_dsa_index: bool = True

    # Fixed 128-row projection tiling for length invariance.
    tiled_linear: bool = True
    tiled_mhc: bool = True
    tiled_router: bool = True
    tiled_indexer: bool = True
    disable_bf16_reduced_precision: bool = True

    # MoE deterministic row bucketing.
    # Recommended: train_pad="floor" (non-empty >=256, 128-multiple), rollout_pad="active" (non-empty >=128).
    train_moe_pad: str = "floor"
    rollout_moe_pad: str = "active"
    moe_capacity_rows: int = 2048

    # Training-side KL0 accelerators (response-only logprob, sparse output layer, Triton det_logprob).
    response_only_logprob: bool = True
    sparse_output_layer: bool = True
    triton_det_logprob: bool = True

    # Rollout decode accelerators (Triton mHC / Triton DSA / Fast MoE Eval / Piecewise CUDA Graph).
    fast_mhc: bool = True
    fast_dsa: bool = True
    fast_moe_pad: bool = True
    piecewise_graph_decode: bool = True
    moe_mask_dummy: bool = True

    # Dual-cache Megatron incremental rollout.
    cache_tile: int = 128
    compact_decode: bool = True
    reuse_kda_bounds: bool = True
    rollout_backend: str = "piecewise_graph"

    # Optional runtime GPU memory cap fraction (None -> runtime default).
    mem_fraction: float | None = None

    # Optional cross-node Triton autotune pinning.
    triton_pin_mode: str = ""

    # Pin FLA Triton autotune configs to reduction-invariant choices across NB buckets & caches.
    # Appended after legacy fields to preserve positional-argument compatibility.
    pin_fla_autotune: bool = True

    # Independently toggleable MoE token dispatcher ("deepep" default, or "alltoall") and
    # expert forward GEMM backend ("deepgemm" default, or "te"; backward always stays on TE).
    # Appended after pin_fla_autotune to preserve positional-argument compatibility.
    moe_dispatcher: str | None = None
    moe_expert_gemm: str | None = None

    def __post_init__(self) -> None:
        # Resolve omitted fields independently. Explicit choices still pass through validate().
        native = self.rollout_backend == "native_train"
        if self.moe_dispatcher is None:
            object.__setattr__(self, "moe_dispatcher", COMPAT_MOE_DISPATCHER if native else DEFAULT_MOE_DISPATCHER)
        if self.moe_expert_gemm is None:
            object.__setattr__(self, "moe_expert_gemm", COMPAT_MOE_EXPERT_GEMM if native else DEFAULT_MOE_EXPERT_GEMM)

    def validate(self) -> "KL0Config":
        if self.dsa_backward not in ("persistent", "blocked", "atomic"):
            raise ValueError(f"Unsupported dsa_backward: {self.dsa_backward}")
        if self.train_moe_pad not in ("fixed", "floor", "active", "bucket", "cap512", "native"):
            raise ValueError(f"Unsupported train_moe_pad: {self.train_moe_pad}")
        if self.rollout_moe_pad not in ("fixed", "floor", "active", "bucket", "cap512", "native"):
            raise ValueError(f"Unsupported rollout_moe_pad: {self.rollout_moe_pad}")
        if self.rollout_backend not in VALID_ROLLOUT_BACKENDS:
            raise ValueError(f"Unsupported rollout_backend: {self.rollout_backend}")
        if self.moe_dispatcher not in VALID_MOE_DISPATCHERS:
            raise ValueError(
                f"Unsupported moe_dispatcher: {self.moe_dispatcher!r} (expected one of {VALID_MOE_DISPATCHERS})"
            )
        if self.moe_expert_gemm not in VALID_MOE_EXPERT_GEMMS:
            raise ValueError(
                f"Unsupported moe_expert_gemm: {self.moe_expert_gemm!r} (expected one of {VALID_MOE_EXPERT_GEMMS})"
            )
        if self.cache_tile <= 0:
            raise ValueError(f"cache_tile must be positive, got {self.cache_tile}")
        if self.moe_capacity_rows <= 0:
            raise ValueError(f"moe_capacity_rows must be positive, got {self.moe_capacity_rows}")
        if self.rollout_backend == "native_train" and self.moe_expert_gemm != "te":
            raise ValueError(
                "rollout_backend='native_train' bypasses KL0 expert patches and requires "
                "moe_expert_gemm='te' (set MOE_EXPERT_GEMM=te)"
            )
        if self.moe_expert_gemm == "deepgemm":
            if self.train_moe_pad == "native" or self.rollout_moe_pad == "native":
                raise ValueError(
                    "moe_expert_gemm='deepgemm' requires 128-row-aligned MoE padding "
                    f"(train_moe_pad={self.train_moe_pad!r}, rollout_moe_pad={self.rollout_moe_pad!r} "
                    "cannot be 'native'; switch to MOE_EXPERT_GEMM=te or KL0_PRESET=compat if unpadded)"
                )
            if (self.train_moe_pad in ("fixed", "cap512") or self.rollout_moe_pad in ("fixed", "cap512")) and (
                self.moe_capacity_rows % 128 != 0
            ):
                raise ValueError(
                    "moe_expert_gemm='deepgemm' with fixed/cap512 padding requires moe_capacity_rows "
                    f"divisible by 128, got {self.moe_capacity_rows} "
                    "(or switch to MOE_EXPERT_GEMM=te / KL0_PRESET=compat)"
                )
        if self.mem_fraction is not None and not (0.0 < self.mem_fraction <= 1.0):
            raise ValueError(f"mem_fraction must be in (0, 1], got {self.mem_fraction}")
        return self

    @classmethod
    def preset(cls, name: str) -> "KL0Config":
        """Build a named configuration preset.

        - ``"default"``: High-performance strict KL0 configuration (regular DeepEP flex
          dispatcher, DeepGEMM BF16 contiguous expert forward with TE backward, Triton
          mHC/DSA/logprob, fast MoE eval padding, piecewise CUDA-graph batched decode).
        - ``"compat"``: Compatibility preset using Megatron All-to-All dispatch and TE
          grouped GEMM alongside PyTorch mHC tiles, ``sparse_order``, ``fixed_moe``,
          chunked logprob, and sequential dual-cache rollout.
        """
        key = name.strip().lower()
        if key == "default":
            return cls().validate()
        if key == "compat":
            return cls(
                triton_det_logprob=False,
                fast_mhc=False,
                fast_dsa=False,
                fast_moe_pad=False,
                piecewise_graph_decode=False,
                moe_mask_dummy=False,
                rollout_backend="seq",
                moe_dispatcher=COMPAT_MOE_DISPATCHER,
                moe_expert_gemm=COMPAT_MOE_EXPERT_GEMM,
            ).validate()
        raise ValueError(f"Unsupported KL0 preset: {name!r} (expected 'default' or 'compat')")

    @classmethod
    def from_env(cls) -> "KL0Config":
        base = cls.preset(os.getenv("KL0_PRESET", "default"))
        fast_mhc = parse_bool_env("FAST_MHC", base.fast_mhc)
        fast_dsa = parse_bool_env("FAST_DSA", base.fast_dsa)
        piecewise_graph = parse_bool_env("PIECEWISE_GRAPH", base.piecewise_graph_decode)
        raw_backend = os.getenv("ROLLOUT_BACKEND", "").strip()
        default_backend = base.rollout_backend
        if not raw_backend and not piecewise_graph and default_backend == "piecewise_graph":
            default_backend = "batched_eager"
        rollout_backend = normalize_rollout_backend(raw_backend) if raw_backend else default_backend
        raw_mem = os.getenv("MEM_FRACTION", "").strip()
        mem_fraction = float(raw_mem) if raw_mem else base.mem_fraction

        default_dispatcher = None if rollout_backend == "native_train" else base.moe_dispatcher
        default_expert_gemm = None if rollout_backend == "native_train" else base.moe_expert_gemm
        raw_dispatcher = os.getenv("MOE_DISPATCHER", "").strip()
        moe_dispatcher = normalize_moe_dispatcher(raw_dispatcher) if raw_dispatcher else default_dispatcher
        raw_expert_gemm = os.getenv("MOE_EXPERT_GEMM", "").strip()
        moe_expert_gemm = normalize_moe_expert_gemm(raw_expert_gemm) if raw_expert_gemm else default_expert_gemm
        return cls(
            dsa_backward=os.getenv("DSA_BACKEND", base.dsa_backward),
            persistent_ctas=int(os.getenv("PERSISTENT_CTAS", str(base.persistent_ctas))),
            persistent_threads=int(os.getenv("PERSISTENT_THREADS", str(base.persistent_threads))),
            persistent_workspace_mib=int(os.getenv("PERSISTENT_WORKSPACE_MIB", str(base.persistent_workspace_mib))),
            check_dsa_indices=parse_bool_env("CHECK_DSA_INDICES", base.check_dsa_indices),
            causal_kda=parse_bool_env("CAUSAL_DIAG", base.causal_kda),
            pin_fla_autotune=parse_bool_env("PIN_FLA_AUTOTUNE", base.pin_fla_autotune),
            moe_dispatcher=moe_dispatcher,
            moe_expert_gemm=moe_expert_gemm,
            stable_dsa_index=parse_bool_env("STABLE_IX", base.stable_dsa_index),
            tiled_linear=parse_bool_env("TILED", base.tiled_linear),
            tiled_mhc=parse_bool_env("MHC_TILES", base.tiled_mhc),
            tiled_router=parse_bool_env("ROUTER_TILES", base.tiled_router),
            tiled_indexer=parse_bool_env("INDEXER_TILES", base.tiled_indexer),
            disable_bf16_reduced_precision=parse_bool_env("NO_BF16_RED", base.disable_bf16_reduced_precision),
            train_moe_pad=os.getenv("TRAIN_PAD", base.train_moe_pad),
            rollout_moe_pad=os.getenv("MOE_PAD", base.rollout_moe_pad),
            moe_capacity_rows=int(os.getenv("EXPERT_ROWS", str(base.moe_capacity_rows))),
            response_only_logprob=parse_bool_env("RESP_ONLY_LP", base.response_only_logprob),
            sparse_output_layer=parse_bool_env("SPARSE_OUTPUT", base.sparse_output_layer),
            triton_det_logprob=parse_bool_env("DET_TRITON_LP", base.triton_det_logprob),
            fast_mhc=fast_mhc,
            fast_dsa=fast_dsa,
            fast_moe_pad=parse_bool_env("FAST_MOE_PAD", base.fast_moe_pad),
            piecewise_graph_decode=piecewise_graph,
            moe_mask_dummy=parse_bool_env("MOE_MASK_DUMMY", base.moe_mask_dummy),
            cache_tile=int(os.getenv("TILE", str(base.cache_tile))),
            compact_decode=parse_bool_env("FAST", base.compact_decode),
            reuse_kda_bounds=parse_bool_env("REUSE_BOUNDS", base.reuse_kda_bounds),
            rollout_backend=rollout_backend,
            mem_fraction=mem_fraction,
            triton_pin_mode=os.getenv("PIN", base.triton_pin_mode),
        ).validate()
