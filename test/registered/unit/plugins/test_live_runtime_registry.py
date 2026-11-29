"""Unit tests for opt-in live-runtime plugin registries, RPC dispatch, and weight hooks (CPU)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt import runtime_context as rc
from sglang.srt.entrypoints.engine import Engine
from sglang.srt.managers.io_struct import (
    PluginWeightUpdateReqInput,
    ReleaseMemoryOccupationReqInput,
    ResumeMemoryOccupationReqInput,
    RpcReqInput,
    RpcReqOutput,
)
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.weight_updater import (
    SchedulerWeightUpdaterManager,
)
from sglang.srt.managers.tokenizer_control_mixin import TokenizerControlMixin
from sglang.srt.plugins.live_runtime import (
    get_quiesce_hooks,
    get_resume_hooks,
    get_rpc,
    get_weight_transport,
    register_quiesce_hook,
    register_resume_hook,
    register_rpc,
    register_weight_transport,
    reset_live_runtime_registries,
    unregister_quiesce_hook,
    unregister_resume_hook,
    unregister_rpc,
    unregister_weight_transport,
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


class TestLiveRuntimeRegistriesAndRpc(CustomTestCase):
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

        for reserved in ("save_remote_model", "save_sharded_model"):
            with self.assertRaises(ValueError):
                register_rpc(reserved, ping)

        # Scheduler attribute cannot be shadowed even if registered under that name.
        _publish_args(enable_live_runtime=True)
        register_rpc("flush_cache", ping)
        sched = MagicMock(spec=Scheduler)
        with patch(
            "sglang.srt.managers.scheduler.control_request_all_gather_object",
            side_effect=lambda item: [item],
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
        with (
            patch(
                "sglang.srt.managers.scheduler.get_parallel",
                return_value=SimpleNamespace(tp_rank=0),
            ),
            patch(
                "sglang.srt.managers.scheduler.control_request_all_gather_object",
                side_effect=lambda item: [item, (None, "")],
            ),
        ):
            out_ok = Scheduler.handle_rpc_request(
                sched, RpcReqInput(method="live_ping", parameters={"tag": "a"})
            )
        self.assertTrue(out_ok.success)
        self.assertEqual(out_ok.message, "rank:a")

        register_rpc(
            "live_fail", lambda _sched: (_ for _ in ()).throw(RuntimeError("rank-boom"))
        )
        with (
            patch(
                "sglang.srt.managers.scheduler.get_parallel",
                return_value=SimpleNamespace(tp_rank=1),
            ),
            patch(
                "sglang.srt.managers.scheduler.control_request_all_gather_object",
                side_effect=lambda item: [(None, "ok"), item],
            ),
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


class TestWeightTransportAndLifecycleHooks(CustomTestCase):
    def setUp(self):
        rc.reset_context()
        reset_live_runtime_registries()

    def tearDown(self):
        reset_live_runtime_registries()
        rc.reset_context()

    def _make_manager(self):
        fake_runner = SimpleNamespace(
            weight_updater=SimpleNamespace(
                load_rejection=lambda _op: None,
                load_weights_from_distributed=lambda _w: (True, "ok"),
            ),
            model=torch.nn.Linear(2, 2),
        )
        fake_tp_worker = SimpleNamespace(
            weight_update_runners=lambda: [("target", fake_runner)],
            model_runner=fake_runner,
        )
        with patch(
            "sglang.srt.managers.scheduler_components.weight_updater.get_parallel",
            return_value=SimpleNamespace(
                tp_group=SimpleNamespace(cpu_group=None),
                tp_rank=0,
                tp_size=1,
            ),
        ):
            return SchedulerWeightUpdaterManager(
                tp_worker=fake_tp_worker,
                draft_worker=None,
                memory_saver_adapter=MagicMock(),
                flush_cache=MagicMock(return_value=True),
                is_fully_idle=MagicMock(return_value=True),
                scheduler=SimpleNamespace(
                    wait_for_launched_forward=MagicMock(),
                    record_weight_version_change=MagicMock(),
                    pause_state=SimpleNamespace(paused=False),
                    disaggregation_mode=None,
                    request_lists=lambda: {},
                ),
            )

    def test_weight_transport_fallback_and_lifecycle_hooks(self):
        mgr = self._make_manager()
        mgr._session = SimpleNamespace(selector="target", loaded_weights=False)
        received = []

        def my_transport(*, context, payload):
            received.append((context.tp_rank, payload))
            return []

        register_weight_transport("custom_ipc", my_transport)
        self.assertIs(get_weight_transport("custom_ipc"), my_transport)

        _publish_args(enable_live_runtime=False)
        req = PluginWeightUpdateReqInput(handler="custom_ipc", payload={"k": 1})
        with patch(
            "sglang.srt.managers.scheduler_components.weight_updater.current_platform"
        ) as mock_plat:
            mock_plat.get_weight_update_handlers.return_value = {}
            self.assertFalse(mgr.plugin_weight_update(req).success)
        self.assertEqual(received, [])

        _publish_args(enable_live_runtime=True)
        with (
            patch(
                "sglang.srt.managers.scheduler_components.weight_updater.current_platform"
            ) as mock_plat,
            patch(
                "sglang.srt.managers.scheduler_components.weight_updater.get_parallel",
                return_value=SimpleNamespace(tp_rank=0, tp_size=1),
            ),
            patch.object(
                SchedulerWeightUpdaterManager,
                "_agree_across_tp_ranks",
                return_value=(True, "Success", [0]),
            ),
        ):
            mock_plat.get_weight_update_handlers.return_value = {}
            self.assertTrue(mgr.plugin_weight_update(req).success)
        self.assertEqual(received, [(0, {"k": 1})])
        self.assertTrue(unregister_weight_transport("custom_ipc"))

        events = []
        q_hook = lambda tags: events.append(("quiesce", sorted(tags)))
        r_hook = lambda tags: events.append(("resume", sorted(tags)))
        register_quiesce_hook(q_hook)
        register_resume_hook(r_hook)
        self.assertEqual(get_quiesce_hooks(), (q_hook,))
        self.assertEqual(get_resume_hooks(), (r_hook,))
        with (
            patch(
                "sglang.srt.managers.scheduler_components.weight_updater.control_request_all_gather_object",
                return_value=[True],
            ),
            patch(
                "sglang.srt.managers.scheduler_components.weight_updater.control_request_barrier"
            ),
            patch(
                "sglang.srt.managers.scheduler_components.weight_updater.torch.get_device_module"
            ),
        ):
            self.assertTrue(
                mgr.release_memory_occupation(
                    ReleaseMemoryOccupationReqInput(tags=["kv_cache"])
                ).success
            )
            mgr.resume_memory_occupation(
                ResumeMemoryOccupationReqInput(tags=["kv_cache"])
            )
        self.assertEqual(events, [("quiesce", ["kv_cache"]), ("resume", ["kv_cache"])])
        self.assertTrue(unregister_quiesce_hook(q_hook))
        self.assertTrue(unregister_resume_hook(r_hook))
        self.assertEqual(get_quiesce_hooks(), ())
        self.assertEqual(get_resume_hooks(), ())
