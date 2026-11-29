"""Opt-in live-runtime plugin registries for SGLang SRT (import-safe)."""

from __future__ import annotations

import hashlib
import logging
import os
import sys
import threading
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple

logger = logging.getLogger(__name__)
_LOCK = threading.RLock()
_UNSET = object()

BUILTIN_RPC_METHODS = ("save_remote_model", "save_sharded_model")

_RPC_HANDLERS: Dict[str, Callable[..., Any]] = {}
_WEIGHT_TRANSPORTS: Dict[str, Callable[..., Any]] = {}
_QUIESCE_HOOKS: list[Callable[[frozenset[str]], Any]] = []
_RESUME_HOOKS: list[Callable[[frozenset[str]], Any]] = []


def _reg_named(
    table: Dict[str, Callable[..., Any]], name: str, fn: Callable[..., Any], kind: str
) -> None:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"{kind} name must be a non-empty string, got {name!r}")
    if not callable(fn):
        raise TypeError(f"{kind} handler for {name!r} must be callable")
    with _LOCK:
        table[name] = fn


def register_rpc(name: str, handler: Callable[..., Any]) -> None:
    """Register an opt-in scheduler RPC handler (requires --enable-live-runtime)."""
    if name in BUILTIN_RPC_METHODS:
        raise ValueError(f"RPC {name!r} cannot shadow built-in RPC_METHODS")
    _reg_named(_RPC_HANDLERS, name, handler, "RPC")


def get_rpc(name: str) -> Optional[Callable[..., Any]]:
    with _LOCK:
        return _RPC_HANDLERS.get(name)


def unregister_rpc(name: str) -> bool:
    with _LOCK:
        return _RPC_HANDLERS.pop(name, None) is not None


def register_weight_transport(name: str, handler: Callable[..., Any]) -> None:
    """Register a general-plugin weight transport for ``plugin_weight_update``."""
    _reg_named(_WEIGHT_TRANSPORTS, name, handler, "weight transport")


def get_weight_transport(name: str) -> Optional[Callable[..., Any]]:
    with _LOCK:
        return _WEIGHT_TRANSPORTS.get(name)


def unregister_weight_transport(name: str) -> bool:
    with _LOCK:
        return _WEIGHT_TRANSPORTS.pop(name, None) is not None


def _edit_hook(
    hooks: list[Callable[[frozenset[str]], Any]],
    fn: Callable[[frozenset[str]], Any],
    add: bool,
) -> bool:
    if add and not callable(fn):
        raise TypeError("Lifecycle hook must be callable")
    with _LOCK:
        present = fn in hooks
        if add and not present:
            hooks.append(fn)
        elif not add and present:
            hooks.remove(fn)
        return add or present


def register_quiesce_hook(fn: Callable[[frozenset[str]], Any]) -> None:
    _edit_hook(_QUIESCE_HOOKS, fn, True)


def unregister_quiesce_hook(fn: Callable[[frozenset[str]], Any]) -> bool:
    return _edit_hook(_QUIESCE_HOOKS, fn, False)


def get_quiesce_hooks() -> Tuple[Callable[[frozenset[str]], Any], ...]:
    with _LOCK:
        return tuple(_QUIESCE_HOOKS)


def register_resume_hook(fn: Callable[[frozenset[str]], Any]) -> None:
    _edit_hook(_RESUME_HOOKS, fn, True)


def unregister_resume_hook(fn: Callable[[frozenset[str]], Any]) -> bool:
    return _edit_hook(_RESUME_HOOKS, fn, False)


def get_resume_hooks() -> Tuple[Callable[[frozenset[str]], Any], ...]:
    with _LOCK:
        return tuple(_RESUME_HOOKS)


def _run_hooks(
    hooks: list[Callable[[frozenset[str]], Any]], tags: frozenset[str], phase: str
) -> None:
    with _LOCK:
        snap = list(hooks)
    for fn in snap:
        try:
            fn(tags)
        except Exception:
            logger.exception("Live-runtime %s hook %r failed", phase, fn)


def run_quiesce_hooks(tags: frozenset[str] = frozenset()) -> None:
    _run_hooks(_QUIESCE_HOOKS, tags, "quiesce")


def run_resume_hooks(tags: frozenset[str] = frozenset()) -> None:
    _run_hooks(_RESUME_HOOKS, tags, "resume")


def reset_live_runtime_registries() -> None:
    with _LOCK:
        for coll in (_RPC_HANDLERS, _WEIGHT_TRANSPORTS, _QUIESCE_HOOKS, _RESUME_HOOKS):
            coll.clear()


def parameter_layout(
    model: Optional[Any],
) -> Dict[str, Tuple[int, Tuple[int, ...], Tuple[int, ...], str]]:
    """Fingerprint parameter and buffer ``(data_ptr, shape, stride, dtype)``."""
    if model is None:
        return {}
    return {
        f"{k}:{n}": (t.data_ptr(), tuple(t.shape), tuple(t.stride()), str(t.dtype))
        for k, it in (("p", model.named_parameters()), ("b", model.named_buffers()))
        for n, t in it
    }


def _env_digest() -> Tuple[str, Dict[str, str]]:
    """Hash env vars without retaining or logging secret values."""
    per_key, agg = {}, hashlib.sha256()
    for k in sorted(os.environ):
        vh = hashlib.sha256(os.environ[k].encode("utf-8", "replace")).hexdigest()[:16]
        per_key[k] = vh
        agg.update(f"{k}={vh}\n".encode("utf-8", "replace"))
    return agg.hexdigest(), per_key


def _capture_flags() -> Dict[str, Any]:
    import torch

    flags: Dict[str, Any] = {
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
    if torch.cuda.is_initialized():
        dev = torch.cuda.current_device()
        flags["cuda_stream"] = (dev, int(torch.cuda.current_stream(dev).cuda_stream))
    return flags


class ProcessStateDriftError(RuntimeError):
    """Raised when ProcessStateGuard detects fatal state or weight-layout drift."""


@dataclass(frozen=True)
class ProcessStateDrift:
    fatal: Tuple[str, ...] = ()
    advisory: Tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.fatal


class ProcessStateGuard:
    """Fingerprints and verifies torch/CUDA flags, sys.path, env digest, and model layout."""

    def __init__(
        self, model: Optional[Any] = None, *, restore_on_error: bool = False
    ) -> None:
        self._model, self._restore_on_error = model, restore_on_error
        self.flags = _capture_flags()
        self.sys_path = tuple(sys.path)
        self.env_digest, self._env_key_digests = _env_digest()
        self.weight_layout = parameter_layout(model)

    @classmethod
    def capture(
        cls, model: Optional[Any] = None, *, restore_on_error: bool = False
    ) -> ProcessStateGuard:
        return cls(model=model, restore_on_error=restore_on_error)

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
            cur_l = parameter_layout(target)
            if cur_l != self.weight_layout:
                fatal.append(
                    f"weight_layout:missing={sorted(self.weight_layout.keys() - cur_l.keys())[:5]},"
                    f"extra={sorted(cur_l.keys() - self.weight_layout.keys())[:5]},"
                    f"changed={sorted(k for k in self.weight_layout.keys() & cur_l.keys() if self.weight_layout[k] != cur_l[k])[:5]}"
                )
        advisory: list[str] = []
        cur_dig, cur_keys = _env_digest()
        if cur_dig != self.env_digest:
            changed = sorted(
                k
                for k in self._env_key_digests.keys() | cur_keys.keys()
                if self._env_key_digests.get(k) != cur_keys.get(k)
            )
            msg = f"env_digest:keys_changed={changed}({self.env_digest[:12]}->{cur_dig[:12]})"
            advisory.append(msg)
            logger.warning("Advisory process state drift: %s", msg)
        return ProcessStateDrift(fatal=tuple(fatal), advisory=tuple(advisory))

    def verify(self, model: Optional[Any] = _UNSET) -> ProcessStateDrift:
        drift = self.check(model=model)
        if drift.fatal:
            raise ProcessStateDriftError("; ".join(drift.fatal))
        return drift

    def restore(self) -> None:
        import torch

        sys.path[:] = list(self.sys_path)
        torch.set_float32_matmul_precision(self.flags["float32_matmul_precision"])
        torch.backends.cuda.matmul.allow_tf32 = self.flags["cuda_allow_tf32"]
        torch.backends.cudnn.allow_tf32 = self.flags["cudnn_allow_tf32"]
        torch.backends.cudnn.deterministic = self.flags["cudnn_deterministic"]
        torch.backends.cudnn.benchmark = self.flags["cudnn_benchmark"]
        torch.backends.cudnn.enabled = self.flags["cudnn_enabled"]
        torch.use_deterministic_algorithms(
            self.flags["deterministic_algorithms"],
            warn_only=self.flags["deterministic_algorithms_warn_only"],
        )
        torch.set_grad_enabled(self.flags["grad_enabled"])

    def __enter__(self) -> ProcessStateGuard:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, _exc_tb: Any) -> None:
        if exc_type is None:
            self.verify()
            return
        if self._restore_on_error:
            self.restore()
        drift = self.check()
        if drift.fatal:
            raise ProcessStateDriftError(
                f"Fatal state drift after {exc_type.__name__}: {'; '.join(drift.fatal)}"
            ) from exc_val
