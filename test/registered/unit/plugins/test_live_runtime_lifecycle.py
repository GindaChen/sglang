"""Unit tests for step_gap_barrier, reset_runtime_state, and ProcessStateGuard (CPU)."""

from __future__ import annotations

import os
import sys
from collections import deque
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.managers.scheduler import Scheduler, _zero_mamba_pool
from sglang.srt.plugins import live_runtime
from sglang.srt.plugins.live_runtime import (
    ProcessStateDriftError,
    ProcessStateGuard,
    parameter_layout,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def _fake_scheduler(**overrides):
    defaults = dict(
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
        wait_for_launched_forward=MagicMock(),
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


class TestProcessStateGuard(CustomTestCase):
    def test_layout_data_ptr_buffer_and_flag_drift(self):
        class _Mod(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = torch.nn.Linear(4, 3)
                self.register_buffer("scale", torch.ones(3))

        model = _Mod()
        layout = parameter_layout(model)
        self.assertIn("p:lin.weight", layout)
        self.assertIn("b:scale", layout)
        self.assertEqual(layout["p:lin.weight"][0], model.lin.weight.data_ptr())

        # Must not initialize CUDA when capturing on CPU.
        with patch("torch.cuda.is_initialized", return_value=False):
            guard = ProcessStateGuard.capture(model)
            self.assertNotIn("cuda_stream", guard.flags)
            self.assertTrue(guard.verify(model).ok)

            # Replacing parameter storage changes data_ptr -> fatal drift.
            model.lin.weight = torch.nn.Parameter(model.lin.weight.detach().clone())
            with self.assertRaises(ProcessStateDriftError):
                guard.verify(model)

            # Buffer shape/pointer change -> fatal drift.
            guard2 = ProcessStateGuard.capture(model)
            model.scale = torch.ones(4)
            with self.assertRaises(ProcessStateDriftError):
                guard2.verify(model)

        # Env drift is advisory and never leaks secret values.
        guard3 = ProcessStateGuard.capture(model)
        secret_val = "super_secret_token_value_12345"
        with (
            patch.dict(os.environ, {"SGLANG_TEST_SECRET": secret_val}),
            self.assertLogs(live_runtime.__name__, level="WARNING") as cm,
        ):
            drift = guard3.verify(model)
        self.assertTrue(drift.ok)
        self.assertNotIn(secret_val, "\n".join(cm.output))

        # Flag + sys.path drift is fatal; restore recovers; refused candidate surfaces fatal drift.
        orig_grad = torch.is_grad_enabled()
        orig_path = list(sys.path)
        try:
            torch.set_grad_enabled(not orig_grad)
            sys.path.append("/tmp/nonexistent-live-runtime-test")
            with self.assertRaises(ProcessStateDriftError):
                guard3.verify(model)
            guard3.restore()
            self.assertTrue(guard3.verify(model).ok)

            with self.assertRaises(ProcessStateDriftError) as ctx:
                with ProcessStateGuard.capture(model, restore_on_error=False):
                    torch.set_grad_enabled(not orig_grad)
                    raise ValueError("candidate refused")
            self.assertIsInstance(ctx.exception.__cause__, ValueError)
        finally:
            torch.set_grad_enabled(orig_grad)
            sys.path[:] = orig_path


class TestSchedulerLifecycleSeams(CustomTestCase):
    def test_step_gap_barrier_error_sync_and_mamba_sibling_zeroing(self):
        conv_t = torch.ones((2, 4))
        sibling_buf = torch.ones((2, 4))
        sibling = SimpleNamespace(
            iter_transfer_state_entries=lambda: [("side", sibling_buf, 0, 0)]
        )
        mamba_pool = SimpleNamespace(
            mamba_cache=SimpleNamespace(conv=[conv_t], temporal=torch.ones((2, 4))),
            _slot_siblings=[sibling],
        )
        _zero_mamba_pool(mamba_pool)
        self.assertEqual(float(conv_t.abs().sum()), 0.0)
        self.assertEqual(float(sibling_buf.abs().sum()), 0.0)

        sched = _fake_scheduler(
            flush_cache=MagicMock(return_value=True),
            is_fully_idle=lambda ignore_waiting=False: True,
            _drain_overlap_results=MagicMock(),
            req_to_token_pool=SimpleNamespace(mamba_pool=mamba_pool),
            tp_worker=SimpleNamespace(
                model_runner=SimpleNamespace(mtp_draft_mamba_pools=())
            ),
        )

        # pp_size > 1 fails closed.
        with patch(
            "sglang.srt.managers.scheduler.get_parallel",
            return_value=SimpleNamespace(pp_size=2),
        ):
            with self.assertRaises(RuntimeError):
                Scheduler.step_gap_barrier(sched, lambda: None)

        # Error on one rank propagates to all ranks via all_gather without post-fn barrier.
        with (
            patch(
                "sglang.srt.managers.scheduler.get_parallel",
                return_value=SimpleNamespace(pp_size=1),
            ),
            patch("sglang.srt.managers.scheduler.current_platform"),
            patch(
                "sglang.srt.managers.scheduler.control_request_all_gather_object",
                side_effect=[[True], [None, "boom"]],
            ),
            patch("sglang.srt.managers.scheduler.control_request_barrier") as mock_bar,
        ):
            with self.assertRaises(RuntimeError):
                Scheduler.step_gap_barrier(sched, lambda: "ok")
        self.assertEqual(mock_bar.call_count, 1)

        # Successful reset_runtime_state reseeds RNG deterministically.
        with patch("sglang.srt.managers.scheduler.current_platform"):
            self.assertTrue(
                Scheduler.reset_runtime_state(sched, empty_cache=False, seed=77)
            )
            sample_a = torch.randn((4,))
            self.assertTrue(
                Scheduler.reset_runtime_state(sched, empty_cache=False, seed=77)
            )
            sample_b = torch.randn((4,))
        torch.testing.assert_close(sample_a, sample_b)

        # Non-empty prefill_launched_reqs refuses reset_runtime_state.
        sched.prefill_launched_reqs = [object()]
        with patch("sglang.srt.managers.scheduler.current_platform"):
            self.assertFalse(Scheduler.reset_runtime_state(sched, empty_cache=False))
