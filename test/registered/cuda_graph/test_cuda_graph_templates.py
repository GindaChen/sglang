"""Unit and GPU tests for CUDA graph template retention and selective recapture."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt import runtime_context as rc
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import (
    FullCudaGraphBackend,
    _create_cuda_graph,
)
from sglang.srt.model_executor.runner_backend.utils import resolve_decode_backend
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=30, stage="base-b", runner_config="1-gpu-small-amd")


def _publish_args(**kwargs):
    sa = ServerArgs(model_path="dummy", **kwargs)
    rc.publish(sa, role="test")
    return sa


class TestCudaGraphTemplatesUnit(CustomTestCase):
    def setUp(self):
        rc.reset_context()

    def tearDown(self):
        rc.reset_context()

    def test_keep_graph_flag_fallback_and_backend_routing(self):
        sa_off = _publish_args()
        self.assertFalse(sa_off.keep_cuda_graph_templates)
        self.assertFalse(rc.get_exec().graph.keep_cuda_graph_templates)

        with patch(
            "torch.cuda.CUDAGraph",
            side_effect=[RuntimeError("keep_graph unsupported"), "fallback"],
        ) as ctor:
            g, needs_inst = _create_cuda_graph(keep_graph=True)
        self.assertEqual(g, "fallback")
        self.assertFalse(needs_inst)
        self.assertEqual(ctor.call_count, 2)

        runner = SimpleNamespace(
            device_module=MagicMock(),
            model_runner=SimpleNamespace(device="cuda"),
        )
        with patch(
            "sglang.srt.model_executor.runner_backend.full_cuda_graph_backend.get_parallel",
            return_value=SimpleNamespace(tp_group=MagicMock()),
        ):
            _publish_args(keep_cuda_graph_templates=False)
            backend_off = resolve_decode_backend(runner)
            self.assertIsInstance(backend_off, FullCudaGraphBackend)
            self.assertFalse(backend_off._keep_graph)

            _publish_args(keep_cuda_graph_templates=True)
            backend_on = resolve_decode_backend(runner)
            self.assertIsInstance(backend_on, FullCudaGraphBackend)
            self.assertTrue(backend_on._keep_graph)

    def test_recapture_validation_and_cfg_restore(self):
        _publish_args()
        rc.get_context().override(
            "test",
            cuda_graph_config=CudaGraphConfig(
                decode=PhaseConfig(backend=Backend.FULL, bs=[1, 2, 4, 8])
            ),
        )
        prev_runner = SimpleNamespace()
        new_runner = SimpleNamespace()
        captured_bs = []
        mr = SimpleNamespace(
            is_draft_worker=False,
            decode_cuda_graph_runner=prev_runner,
            eager_runner=object(),
            graph_shared_output=SimpleNamespace(max_rows=8),
            decode_num_tokens_per_req=lambda: 1,
            _filter_decode_capture_bs=lambda bs: ModelRunner._filter_decode_capture_bs(
                mr, bs
            ),
        )

        def _init():
            captured_bs.append(list(rc.get_exec().graph.cuda_graph_config.decode.bs))
            mr.decode_cuda_graph_runner = new_runner

        mr.init_decode_cuda_graph = _init

        # Invalid capture_bs raises BEFORE init_decode_cuda_graph and preserves cfg.decode.bs.
        with self.assertRaises(ValueError):
            ModelRunner.recapture_decode_cuda_graph(mr, capture_bs=[16])
        self.assertIs(mr.decode_cuda_graph_runner, prev_runner)
        self.assertEqual(rc.get_exec().graph.cuda_graph_config.decode.bs, [1, 2, 4, 8])

        # Valid recapture deduplicates/sorts bs and restores cfg.decode.bs in finally.
        ModelRunner.recapture_decode_cuda_graph(mr, capture_bs=[4, 2, 2])
        self.assertEqual(captured_bs, [[2, 4]])
        self.assertEqual(rc.get_exec().graph.cuda_graph_config.decode.bs, [1, 2, 4, 8])
        self.assertIs(mr.decode_cuda_graph_runner, new_runner)

        # Failed recapture (even from a real graph runner) restores eager_runner and clears capture state.
        mr.decode_cuda_graph_runner = new_runner
        mr.decode_cuda_graph_captured = True
        mr.decode_cuda_graph_capture_bs = [2, 4]

        def _fail():
            mr.decode_cuda_graph_runner = None
            raise RuntimeError("oom")

        mr.init_decode_cuda_graph = _fail
        with self.assertRaises(RuntimeError):
            ModelRunner.recapture_decode_cuda_graph(mr, capture_bs=[2])
        self.assertIs(mr.decode_cuda_graph_runner, mr.eager_runner)
        self.assertFalse(mr.decode_cuda_graph_captured)
        self.assertEqual(mr.decode_cuda_graph_capture_bs, [])


class TestCudaGraphTemplatesGpu(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA/ROCm GPU required")

    def setUp(self):
        rc.reset_context()
        _publish_args(keep_cuda_graph_templates=True)
        rc.get_context().override(
            "test",
            cuda_graph_config=CudaGraphConfig(
                decode=PhaseConfig(backend=Backend.FULL, bs=[1, 2, 4, 8])
            ),
        )

    def tearDown(self):
        rc.reset_context()

    def test_keep_graph_instantiate_and_replay(self):
        x = torch.ones((2, 4), device="cuda", dtype=torch.float32)
        y = torch.zeros_like(x)
        stream = torch.cuda.Stream()
        pool = torch.cuda.graph_pool_handle()

        runner = SimpleNamespace(
            device_module=torch.cuda,
            enable_profile_cuda_graph=False,
        )
        with (
            patch(
                "sglang.srt.model_executor.runner_backend.full_cuda_graph_backend.get_parallel",
                return_value=SimpleNamespace(tp_group=MagicMock()),
            ),
            patch(
                "sglang.srt.model_executor.runner_backend.full_cuda_graph_backend.get_foundry_adapter",
                return_value=SimpleNamespace(enabled=False),
            ),
        ):
            backend = FullCudaGraphBackend(runner, keep_graph=True)
            backend._pool = pool
            with backend.capture_session(stream):
                backend.capture_one("bs2", lambda: y.copy_(x * 2))

        graph = backend._graphs["bs2"]
        if hasattr(graph, "raw_cuda_graph_exec"):
            self.assertNotEqual(graph.raw_cuda_graph_exec(), 0)

        fb = SimpleNamespace(req_pool_indices=torch.tensor([0, 1], device="cuda"))
        out = backend.replay("bs2", fb)
        torch.cuda.synchronize()
        torch.testing.assert_close(out, torch.full_like(x, 2.0))
        backend.cleanup()
