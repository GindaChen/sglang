"""Opt-in live-runtime scheduler RPC registry for SGLang SRT (import-safe)."""

from __future__ import annotations

import threading
from typing import Any, Callable, Dict, Optional

_LOCK = threading.RLock()

BUILTIN_RPC_METHODS = ("save_remote_model", "save_sharded_model")

_RPC_HANDLERS: Dict[str, Callable[..., Any]] = {}


def _reg_rpc(name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"RPC name must be a non-empty string, got {name!r}")
    if not callable(fn):
        raise TypeError(f"RPC handler for {name!r} must be callable")
    with _LOCK:
        _RPC_HANDLERS[name] = fn
    return fn


def register_rpc(name: str, handler: Optional[Callable[..., Any]] = None) -> Any:
    """Register an opt-in scheduler RPC handler (direct call or decorator)."""
    if name in BUILTIN_RPC_METHODS:
        raise ValueError(f"RPC {name!r} cannot shadow built-in RPC_METHODS")
    if handler is not None:
        return _reg_rpc(name, handler)

    def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        return _reg_rpc(name, fn)

    return _decorator


def get_rpc(name: str) -> Optional[Callable[..., Any]]:
    with _LOCK:
        return _RPC_HANDLERS.get(name)


def unregister_rpc(name: str) -> bool:
    with _LOCK:
        return _RPC_HANDLERS.pop(name, None) is not None


def reset_live_runtime_registries() -> None:
    with _LOCK:
        _RPC_HANDLERS.clear()
