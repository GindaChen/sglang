"""Built-in live-reload plugin RPCs for SGLang SRT (opt-in via --enable-live-runtime)."""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
import os
import sys
import time
import types
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import torch
import torch.distributed as dist

from sglang.srt.platforms import current_platform
from sglang.srt.plugins.live_runtime import get_rpc, register_rpc
from sglang.srt.runtime_context import get_exec, get_parallel
from sglang.srt.utils import set_random_seed

logger = logging.getLogger(__name__)
_UNSET = object()
_LOAD_SEQ = itertools.count(1)


def parameter_layout(
    model: Optional[Any],
) -> Dict[str, Tuple[int, Tuple[int, ...], Tuple[int, ...], str]]:
    """Fingerprint parameter and buffer ``(data_ptr, shape, stride, dtype)``."""
    if model is None:
        return {}
    return {
        f"{kind}:{name}": (
            t.data_ptr(),
            tuple(t.shape),
            tuple(t.stride()),
            str(t.dtype),
        )
        for kind, items in (
            ("p", model.named_parameters()),
            ("b", model.named_buffers()),
        )
        for name, t in items
    }


def _env_digest() -> Tuple[str, Dict[str, str]]:
    """Hash environment variables without retaining or logging secret values."""
    per_key: Dict[str, str] = {}
    agg = hashlib.sha256()
    for key in sorted(os.environ):
        val_hash = hashlib.sha256(
            os.environ[key].encode("utf-8", "replace")
        ).hexdigest()[:16]
        per_key[key] = val_hash
        agg.update(f"{key}={val_hash}\n".encode("utf-8", "replace"))
    return agg.hexdigest(), per_key


def _capture_flags() -> Dict[str, Any]:
    return {
        "grad_enabled": bool(torch.is_grad_enabled()),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "deterministic_algorithms_warn_only": bool(
            torch.is_deterministic_algorithms_warn_only_enabled()
        ),
        "cuda_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_enabled": bool(torch.backends.cudnn.enabled),
    }


class ProcessStateDriftError(RuntimeError):
    """Raised when ProcessStateGuard detects fatal state or weight-layout drift."""


@dataclass(frozen=True)
class ProcessStateDrift:
    fatal: Tuple[str, ...] = ()
    env_changed: Tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.fatal


class ProcessStateGuard:
    """Fingerprints and verifies torch/CUDA flags, sys.path, env digest, and model layout."""

    def __init__(self, model: Optional[Any] = None) -> None:
        self._model = model
        self.flags = _capture_flags()
        self.sys_path = tuple(sys.path)
        self.env_digest, self._env_key_digests = _env_digest()
        self.weight_layout = parameter_layout(model)

    @classmethod
    def capture(cls, model: Optional[Any] = None) -> ProcessStateGuard:
        return cls(model=model)

    def check(self, model: Optional[Any] = _UNSET) -> ProcessStateDrift:
        cur = _capture_flags()
        fatal = [
            f"flag:{k}:{exp!r}!={cur.get(k)!r}"
            for k, exp in self.flags.items()
            if cur.get(k) != exp
        ]
        if tuple(sys.path) != self.sys_path:
            fatal.append(f"sys.path:{len(self.sys_path)}!={len(sys.path)}")
        target = self._model if model is _UNSET else model
        if target is not None or self.weight_layout:
            cur_layout = parameter_layout(target)
            if cur_layout != self.weight_layout:
                fatal.append(
                    f"weight_layout:missing={sorted(self.weight_layout.keys() - cur_layout.keys())[:5]},"
                    f"extra={sorted(cur_layout.keys() - self.weight_layout.keys())[:5]},"
                    f"changed={sorted(k for k in self.weight_layout.keys() & cur_layout.keys() if self.weight_layout[k] != cur_layout[k])[:5]}"
                )
        env_changed: Tuple[str, ...] = ()
        cur_dig, cur_keys = _env_digest()
        if cur_dig != self.env_digest:
            changed = sorted(
                k
                for k in self._env_key_digests.keys() | cur_keys.keys()
                if self._env_key_digests.get(k) != cur_keys.get(k)
            )
            env_changed = tuple(changed)
            logger.warning(
                "Advisory process state drift: env_digest:keys_changed=%s(%s->%s)",
                changed,
                self.env_digest[:12],
                cur_dig[:12],
            )
        return ProcessStateDrift(fatal=tuple(fatal), env_changed=env_changed)

    def verify(self, model: Optional[Any] = _UNSET) -> ProcessStateDrift:
        drift = self.check(model=model)
        if drift.fatal:
            raise ProcessStateDriftError("; ".join(drift.fatal))
        return drift


@dataclass
class _ForwardSlot:
    original: Callable[..., Any]
    boot_guard: ProcessStateGuard
    active: str = "original"
    broken: bool = False
    module_name: Optional[str] = None


_FORWARD_SLOTS: weakref.WeakKeyDictionary[Any, _ForwardSlot] = (
    weakref.WeakKeyDictionary()
)


def _get_slot(runner: Any) -> _ForwardSlot:
    slot = _FORWARD_SLOTS.get(runner)
    if slot is None:
        slot = _ForwardSlot(
            original=runner.model.forward,
            boot_guard=ProcessStateGuard.capture(runner.model),
        )
        _FORWARD_SLOTS[runner] = slot
    return slot


def _all_ranks_agree(scheduler: Any, fn: Callable[[], Any]) -> Any:
    """Run ``fn()`` on every rank and gather only error strings (never ``val``)."""
    val, err = None, None
    try:
        val = fn()
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
    cpu_group = scheduler.tp_group.cpu_group if scheduler.tp_size > 1 else None
    if cpu_group is None:
        if err is not None:
            raise RuntimeError(err)
        return val
    gathered: list[Optional[str]] = [None] * scheduler.tp_size
    dist.all_gather_object(gathered, err, group=cpu_group)
    errors = list(dict.fromkeys(e for e in gathered if e is not None))
    if errors:
        raise RuntimeError("; ".join(errors))
    return val


def _drain_overlap_results(scheduler: Any) -> None:
    if scheduler.enable_overlap:
        scheduler.wait_for_launched_forward()
        while scheduler.result_queue:
            tmp_batch, tmp_result = scheduler.result_queue.popleft()
            scheduler.process_batch_result(tmp_batch, tmp_result)
        scheduler.running_batch.filter_batch()
        if scheduler.last_batch is not None and not scheduler.prefill_launched_reqs:
            scheduler.last_batch.filter_batch()
            if scheduler.last_batch.is_empty():
                scheduler.last_batch = None
    elif scheduler.enable_overlap_mlx:
        scheduler._drain_mlx_pending_jobs()
    scheduler.wait_for_launched_forward()
    current_platform.synchronize()


def _preflight_and_flush(scheduler: Any, runner: Any, slot: _ForwardSlot) -> None:
    if not get_exec().features.enable_live_runtime:
        raise RuntimeError("Live reload requires --enable-live-runtime")
    par = get_parallel()
    if par.pp_size != 1 or par.dp_size != 1 or par.attn_dp_size != 1:
        raise RuntimeError(
            f"Live reload requires pp_size==1, dp_size==1, and attn_dp_size==1 "
            f"(got pp_size={par.pp_size}, dp_size={par.dp_size}, attn_dp_size={par.attn_dp_size})"
        )
    if runner.prefill_cuda_graph_runner not in (None, runner.eager_runner):
        raise RuntimeError("Live reload is not supported with prefill CUDA graphs")
    if slot.broken:
        raise RuntimeError(
            "Model runner is in a broken state after a failed recapture; restart required"
        )
    _drain_overlap_results(scheduler)
    if not scheduler.is_fully_idle() or scheduler.prefill_launched_reqs:
        raise RuntimeError("Live reload requires a fully idle scheduler")
    if not scheduler.flush_cache():
        raise RuntimeError("flush_cache() refused while scheduler was not idle")


def _load_candidate_forward(
    path: str, sha256: str, original: Callable[..., Any]
) -> Tuple[str, Callable[..., Any]]:
    file_path = Path(path)
    raw = file_path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    expected = sha256.lower()
    if actual != expected:
        raise ValueError(
            f"SHA-256 mismatch for {path}: expected {expected}, got {actual}"
        )
    mod_name = f"_sglang_live_forward_{expected}_{next(_LOAD_SEQ)}"
    module = types.ModuleType(mod_name)
    module.__file__ = str(file_path)
    sys.modules[mod_name] = module
    try:
        exec(compile(raw, str(file_path), "exec"), module.__dict__)
        make_forward = module.__dict__.get("make_forward")
        if not callable(make_forward):
            raise TypeError(f"{path}: make_forward must be callable")
        new_forward = make_forward(original)
        if not callable(new_forward):
            raise TypeError(f"{path}: make_forward() must return a callable")
    except Exception:
        sys.modules.pop(mod_name, None)
        raise
    return mod_name, new_forward


def hot_reload_forward(scheduler: Any, *, path: str, sha256: str) -> str:
    """Hot-reload ``model.forward`` from a SHA-256-verified Python module."""
    runner = scheduler.tp_worker.model_runner
    slot = _get_slot(runner)

    def _prepare() -> Tuple[str, Callable[..., Any]]:
        _preflight_and_flush(scheduler, runner, slot)
        mod_name, new_forward = _load_candidate_forward(path, sha256, slot.original)
        try:
            slot.boot_guard.verify(runner.model)
        except Exception:
            sys.modules.pop(mod_name, None)
            raise
        return mod_name, new_forward

    # Phase 1: agree across all TP ranks before mutating model.forward or entering GPU capture.
    mod_name, new_forward = _all_ranks_agree(scheduler, _prepare)
    prev_forward = runner.model.forward
    prev_mod = slot.module_name

    # Phase 2: swap and recapture directly (never enter a gloo barrier after an asymmetric GPU failure).
    try:
        runner.model.forward = new_forward
        t0 = time.perf_counter()
        runner.recapture_decode_cuda_graph()
        capture_s = time.perf_counter() - t0
        drift = slot.boot_guard.verify(runner.model)
    except Exception:
        slot.broken = True
        runner.model.forward = prev_forward
        sys.modules.pop(mod_name, None)
        raise

    if prev_mod and prev_mod != mod_name:
        sys.modules.pop(prev_mod, None)
    slot.active = sha256.lower()
    slot.module_name = mod_name
    return json.dumps(
        {
            "active": slot.active,
            "capture_s": round(capture_s, 4),
            "env_changed": list(drift.env_changed),
        }
    )


def restore_forward(scheduler: Any) -> str:
    """Restore the original ``model.forward``, flush caches, and recapture decode graphs."""
    runner = scheduler.tp_worker.model_runner
    slot = _get_slot(runner)
    _all_ranks_agree(scheduler, lambda: _preflight_and_flush(scheduler, runner, slot))

    try:
        runner.model.forward = slot.original
        t0 = time.perf_counter()
        runner.recapture_decode_cuda_graph()
        capture_s = time.perf_counter() - t0
        drift = slot.boot_guard.verify(runner.model)
    except Exception:
        slot.broken = True
        if slot.module_name:
            sys.modules.pop(slot.module_name, None)
            slot.module_name = None
        slot.active = "broken"
        raise

    if slot.module_name:
        sys.modules.pop(slot.module_name, None)
        slot.module_name = None
    slot.active = "original"
    return json.dumps(
        {
            "active": "original",
            "capture_s": round(capture_s, 4),
            "env_changed": list(drift.env_changed),
        }
    )


def _zero_mamba_pool(mamba_pool: Any) -> None:
    if mamba_pool is None:
        return
    cache = mamba_pool.mamba_cache
    if cache is not None:
        for value in vars(cache).values():
            if value is None:
                continue
            tensors = value if isinstance(value, (list, tuple)) else (value,)
            for t in tensors:
                if torch.is_tensor(t) and t.numel() > 0:
                    t.zero_()
    for sibling in mamba_pool._slot_siblings:
        for _, buffer, _, _ in sibling.iter_transfer_state_entries():
            if torch.is_tensor(buffer) and buffer.numel() > 0:
                buffer.zero_()


def reset_runtime_state(
    scheduler: Any,
    *,
    seed: Optional[int] = None,
    empty_cache: bool = True,
) -> str:
    """Drain overlap, flush caches, zero Mamba/SSM pools, and reseed RNGs across ranks."""

    def _reset_phase() -> None:
        _drain_overlap_results(scheduler)
        if scheduler.prefill_launched_reqs:
            raise RuntimeError(
                "Cannot reset_runtime_state while prefill requests are in flight"
            )
        if not scheduler.flush_cache(empty_cache=empty_cache):
            raise RuntimeError("flush_cache() refused while scheduler was not idle")
        _zero_mamba_pool(getattr(scheduler.req_to_token_pool, "mamba_pool", None))
        for pool in scheduler.tp_worker.model_runner.mtp_draft_mamba_pools:
            _zero_mamba_pool(pool)

    _all_ranks_agree(scheduler, _reset_phase)
    effective_seed = scheduler.random_seed if seed is None else seed
    if effective_seed is not None:
        set_random_seed(effective_seed)
    return json.dumps({"reset": True, "seed": effective_seed})


def register_builtin_live_reload() -> None:
    """Register built-in live-reload RPCs without overriding existing plugin handlers."""
    for name, fn in (
        ("hot_reload_forward", hot_reload_forward),
        ("restore_forward", restore_forward),
        ("reset_runtime_state", reset_runtime_state),
    ):
        if get_rpc(name) is None:
            register_rpc(name, fn)
