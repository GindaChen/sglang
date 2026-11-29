"""Opt-in live-runtime plugin registries for SGLang SRT (import-safe)."""

from __future__ import annotations

import logging
import threading
from typing import Any, Callable, Dict, Optional, Tuple

logger = logging.getLogger(__name__)
_LOCK = threading.RLock()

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
