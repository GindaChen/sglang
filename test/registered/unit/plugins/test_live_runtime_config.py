"""Unit tests for boot-capped live config updates via SetInternalStateReq (CPU)."""

from __future__ import annotations

import dataclasses
from collections import deque
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt import runtime_context as rc
from sglang.srt.managers.io_struct import SetInternalStateReq
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.internal_state import (
    SchedulerInternalStateController,
)
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def _publish_args(**kwargs):
    sa = ServerArgs(model_path="dummy", **kwargs)
    rc.publish(sa, role="test")
    return sa


def _fake_scheduler(**overrides):
    defaults = dict(
        max_running_requests=16,
        max_prefill_tokens=4096,
        chunked_prefill_size=1024,
        schedule_policy="fcfs",
        enable_priority_scheduling=False,
        chunked_req=None,
        chunked_reqs=[],
        prefill_launched_reqs=[],
        running_batch=SimpleNamespace(
            reqs=[], is_empty=lambda: True, filter_batch=MagicMock()
        ),
        last_batch=None,
        waiting_queue=[],
        pause_state=SimpleNamespace(paused=False),
        enable_overlap=False,
        enable_overlap_mlx=False,
        result_queue=deque(),
        random_seed=42,
        min_free_slots_delayer=None,
        dynamic_chunk_sizer=None,
        load_inquirer=None,
        kv_events_publisher=None,
        spec_algorithm=SimpleNamespace(is_dflash_family=lambda: False),
        wait_for_launched_forward=MagicMock(),
        init_schedule_policy=MagicMock(),
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


class TestBoundedLiveConfig(CustomTestCase):
    def setUp(self):
        rc.reset_context()

    def tearDown(self):
        rc.reset_context()

    def test_controller_boot_caps_and_guards(self):
        _publish_args(enable_live_runtime=False, chunked_prefill_size=1024)
        sched = _fake_scheduler(
            running_batch=SimpleNamespace(
                reqs=[object(), object()],
                is_empty=lambda: False,
                filter_batch=MagicMock(),
            )
        )
        ctrl = SchedulerInternalStateController(sched, record_step_time=False)
        self.assertFalse(hasattr(sched, "_boot_max_running_requests"))
        self.assertFalse(
            ctrl.set_internal_state(
                SetInternalStateReq(server_args={"max_running_requests": 8})
            ).updated
        )

        _publish_args(
            enable_live_runtime=True,
            chunked_prefill_size=1024,
            pp_max_micro_batch_size=16,
        )
        # Exceeding boot cap fails; lowering below running reqs (2 -> 1) fails.
        self.assertFalse(
            ctrl.set_internal_state(
                SetInternalStateReq(server_args={"max_running_requests": 32})
            ).updated
        )
        self.assertFalse(
            ctrl.set_internal_state(
                SetInternalStateReq(server_args={"max_running_requests": 1})
            ).updated
        )
        # None chunked_prefill_size is rejected (never writes None into get_schedule()).
        self.assertFalse(
            ctrl.set_internal_state(
                SetInternalStateReq(server_args={"chunked_prefill_size": None})
            ).updated
        )
        # Non-empty waiting_queue rejects schedule_policy and chunked_prefill_size changes.
        sched.waiting_queue = [object()]
        self.assertFalse(
            ctrl.set_internal_state(
                SetInternalStateReq(server_args={"schedule_policy": "lpm"})
            ).updated
        )
        self.assertFalse(
            ctrl.set_internal_state(
                SetInternalStateReq(server_args={"chunked_prefill_size": 512})
            ).updated
        )
        sched.waiting_queue = []

        # Lowering max_running_requests succeeds even when pp_max_micro_batch_size == boot cap (16),
        # and updates frozen-dataclass components like SchedulerLoadInquirer via dataclasses.replace.
        @dataclasses.dataclass(frozen=True)
        class _FrozenLoadInquirer:
            max_running_requests: int

        sched.load_inquirer = _FrozenLoadInquirer(max_running_requests=16)
        sched.kv_events_publisher = SimpleNamespace(max_running_requests=16)
        sched.dynamic_chunk_sizer = SimpleNamespace(chunked_prefill_size=1024)
        res = ctrl.set_internal_state(
            SetInternalStateReq(
                server_args={
                    "max_running_requests": 4,
                    "max_prefill_tokens": 2048,
                    "chunked_prefill_size": 512,
                    "schedule_policy": "lpm",
                }
            )
        )
        self.assertTrue(res.updated)
        self.assertEqual(sched.max_running_requests, 4)
        self.assertEqual(sched.load_inquirer.max_running_requests, 4)
        self.assertEqual(sched.kv_events_publisher.max_running_requests, 4)
        self.assertEqual(rc.get_parallel().pp_max_micro_batch_size, 4)
        self.assertEqual(sched.dynamic_chunk_sizer.chunked_prefill_size, 512)
        self.assertEqual(rc.get_schedule().chunked_prefill_size, 512)
        sched.init_schedule_policy.assert_called_once()

        # Scheduler.get_num_allocatable_reqs enforces lowered max_running_requests even if pp_budget > max_running_requests.
        sched.req_to_token_pool = SimpleNamespace(available_size=lambda: 16)
        sched.beam_coordinator = SimpleNamespace(
            pending_member_rows=lambda _b: 0,
            pending_member_rows_of=lambda _r: 0,
        )
        with patch(
            "sglang.srt.managers.scheduler.get_parallel",
            return_value=SimpleNamespace(pp_max_micro_batch_size=16),
        ):
            self.assertEqual(Scheduler.get_num_allocatable_reqs(sched, running_bs=2), 2)

        # Refuse under pp_size > 1 or num_dp_ranks > 1.
        for bad_par in (
            SimpleNamespace(pp_size=2, num_dp_ranks=1, dp_size=1, attn_dp_size=1),
            SimpleNamespace(pp_size=1, num_dp_ranks=2, dp_size=2, attn_dp_size=1),
        ):
            with patch(
                "sglang.srt.managers.scheduler_components.internal_state.get_parallel",
                return_value=bad_par,
            ):
                self.assertFalse(
                    ctrl.set_internal_state(
                        SetInternalStateReq(server_args={"max_running_requests": 4})
                    ).updated
                )
