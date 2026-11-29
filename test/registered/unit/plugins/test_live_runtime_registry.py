"""Unit tests for opt-in live-runtime scheduler RPC registry and dispatch (CPU)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt import runtime_context as rc
from sglang.srt.entrypoints.engine import Engine
from sglang.srt.managers.io_struct import RpcReqInput, RpcReqOutput
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.tokenizer_control_mixin import TokenizerControlMixin
from sglang.srt.plugins.live_runtime import (
    get_rpc,
    register_rpc,
    reset_live_runtime_registries,
    unregister_rpc,
)
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def _publish_args(**kwargs):
    sa = ServerArgs(model_path="dummy", **kwargs)
    rc.publish(sa, role="test")
    return sa


class TestLiveRuntimeFlag(CustomTestCase):
    def setUp(self):
        rc.reset_context()

    def tearDown(self):
        rc.reset_context()

    def test_enable_live_runtime_default_false(self):
        sa_off = _publish_args()
        self.assertFalse(sa_off.enable_live_runtime)
        self.assertFalse(rc.get_exec().features.enable_live_runtime)

        sa_on = _publish_args(enable_live_runtime=True)
        self.assertTrue(sa_on.enable_live_runtime)
        self.assertTrue(rc.get_exec().features.enable_live_runtime)


class TestLiveRuntimeRpcRegistry(CustomTestCase):
    def setUp(self):
        rc.reset_context()
        reset_live_runtime_registries()

    def tearDown(self):
        reset_live_runtime_registries()
        rc.reset_context()

    def test_rpc_registration_and_shadow_prevention(self):
        def ping(_sched, x=1):
            return f"pong:{x}"

        register_rpc("live_ping", ping)
        self.assertIs(get_rpc("live_ping"), ping)
        self.assertTrue(unregister_rpc("live_ping"))
        self.assertFalse(unregister_rpc("live_ping"))

        @register_rpc("live_decorated")
        def decorated(_sched):
            return "dec"

        self.assertIs(get_rpc("live_decorated"), decorated)
        self.assertTrue(unregister_rpc("live_decorated"))

        for reserved in ("save_remote_model", "save_sharded_model"):
            with self.assertRaises(ValueError):
                register_rpc(reserved, ping)

        # Scheduler attribute cannot be shadowed even if registered under that name.
        _publish_args(enable_live_runtime=True)
        register_rpc("flush_cache", ping)
        sched = MagicMock(spec=Scheduler)
        with patch(
            "sglang.srt.managers.scheduler.control_request_all_gather_object",
            side_effect=lambda err: [err],
        ):
            out = Scheduler.handle_rpc_request(
                sched, RpcReqInput(method="flush_cache", parameters={})
            )
        self.assertFalse(out.success)
        self.assertIn("not an RPC method", out.message)

    def test_rpc_disabled_and_enabled_multirank_aggregation(self):
        _publish_args(enable_live_runtime=False)
        register_rpc("live_ping", lambda _sched: "pong")

        sched = MagicMock(spec=Scheduler)
        sched.weight_updater = MagicMock()
        with patch(
            "sglang.srt.managers.scheduler.control_request_all_gather_object",
            side_effect=lambda err: [err],
        ):
            out_off = Scheduler.handle_rpc_request(
                sched, RpcReqInput(method="live_ping", parameters={})
            )
        self.assertFalse(out_off.success)

        _publish_args(enable_live_runtime=True)
        register_rpc("live_ping", lambda _sched, tag="ok": f"rank:{tag}")
        with patch(
            "sglang.srt.managers.scheduler.control_request_all_gather_object",
            side_effect=lambda err: [err, None],
        ):
            out_ok = Scheduler.handle_rpc_request(
                sched, RpcReqInput(method="live_ping", parameters={"tag": "a"})
            )
        self.assertTrue(out_ok.success)
        self.assertEqual(out_ok.message, "rank:a")

        register_rpc(
            "live_fail", lambda _sched: (_ for _ in ()).throw(RuntimeError("rank-boom"))
        )
        with patch(
            "sglang.srt.managers.scheduler.control_request_all_gather_object",
            side_effect=lambda err: [None, err],
        ):
            out_err = Scheduler.handle_rpc_request(
                sched, RpcReqInput(method="live_fail", parameters={})
            )
        self.assertFalse(out_err.success)
        self.assertEqual(out_err.message, "rank-boom")

    def test_collective_rpc_returns_rank0_message(self):
        class _DummyTM(TokenizerControlMixin):
            def __init__(self):
                self.auto_create_handle_loop = MagicMock()

                async def _comm(_obj):
                    return [
                        RpcReqOutput(success=True, message="payload-0"),
                        RpcReqOutput(success=True, message="payload-1"),
                    ]

                self.rpc_communicator = _comm

        tm = _DummyTM()
        dummy_engine = SimpleNamespace(
            loop=SimpleNamespace(run_until_complete=asyncio.run),
            tokenizer_manager=tm,
        )
        self.assertEqual(Engine.collective_rpc(dummy_engine, "live_ping"), "payload-0")
