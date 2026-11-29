"""Unit tests for the built-in live-reload plugin RPCs and Engine helpers (CPU)."""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import sys
import tempfile
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt import runtime_context as rc
from sglang.srt.entrypoints.engine import Engine
from sglang.srt.plugins import builtin_live_reload
from sglang.srt.plugins.builtin_live_reload import (
    _FORWARD_SLOTS,
    ProcessStateDriftError,
    ProcessStateGuard,
    _all_ranks_agree,
    hot_reload_forward,
    parameter_layout,
    register_builtin_live_reload,
    reset_runtime_state,
    restore_forward,
)
from sglang.srt.plugins.live_runtime import (
    get_rpc,
    register_rpc,
    reset_live_runtime_registries,
)
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def _publish_args(**kwargs):
    sa = ServerArgs(model_path="dummy", **kwargs)
    rc.publish(sa, role="test")
    return sa


class _ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(4, 3)
        self.register_buffer("scale", torch.ones(3))

    def forward(self, x):
        return self.lin(x) * self.scale


class _FakeRunner:
    def __init__(self, model=None, *, recapture_side_effect=None):
        self.model = model if model is not None else _ToyModel()
        self.eager_runner = object()
        self.prefill_cuda_graph_runner = None
        self.mtp_draft_mamba_pools = ()
        self.recapture_decode_cuda_graph = MagicMock(side_effect=recapture_side_effect)


def _fake_scheduler(runner=None, **overrides):
    runner = runner if runner is not None else _FakeRunner()
    defaults = dict(
        tp_size=1,
        tp_group=SimpleNamespace(cpu_group=None),
        tp_worker=SimpleNamespace(model_runner=runner),
        running_batch=SimpleNamespace(
            reqs=[], is_empty=lambda: True, filter_batch=MagicMock()
        ),
        waiting_queue=[],
        prefill_launched_reqs=[],
        last_batch=None,
        enable_overlap=False,
        enable_overlap_mlx=False,
        result_queue=deque(),
        random_seed=42,
        req_to_token_pool=SimpleNamespace(),
        is_fully_idle=MagicMock(return_value=True),
        wait_for_launched_forward=MagicMock(),
        process_batch_result=MagicMock(),
        flush_cache=MagicMock(return_value=True),
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults), runner


def _write_candidate(tmpdir: str, name: str, source: str) -> tuple[str, str]:
    path = Path(tmpdir) / name
    path.write_text(source, encoding="utf-8")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return str(path), digest


class TestBuiltinLiveReload(CustomTestCase):
    def setUp(self):
        rc.reset_context()
        reset_live_runtime_registries()
        _FORWARD_SLOTS.clear()

    def tearDown(self):
        _FORWARD_SLOTS.clear()
        reset_live_runtime_registries()
        rc.reset_context()

    def test_registration_is_idempotent_and_non_overriding(self):
        custom = lambda _sched: "custom"
        register_rpc("hot_reload_forward", custom)
        register_builtin_live_reload()
        self.assertIs(get_rpc("hot_reload_forward"), custom)
        self.assertIs(get_rpc("restore_forward"), restore_forward)
        self.assertIs(get_rpc("reset_runtime_state"), reset_runtime_state)

    def test_all_ranks_agree_tp2_does_not_pickle_lambda_return(self):
        sched, _ = _fake_scheduler(
            tp_size=2,
            tp_group=SimpleNamespace(cpu_group=object()),
        )

        def _fake_all_gather(out_list, obj, group=None):
            # Force real pickling just like torch.distributed.all_gather_object.
            rt = pickle.loads(pickle.dumps(obj))
            out_list[0] = rt
            out_list[1] = None

        with patch(
            "sglang.srt.plugins.builtin_live_reload.dist.all_gather_object",
            side_effect=_fake_all_gather,
        ):
            local_closure = _all_ranks_agree(sched, lambda: lambda x: x + 1)
        self.assertEqual(local_closure(41), 42)

    def test_hot_reload_and_restore_roundtrip(self):
        _publish_args(enable_live_runtime=True)
        sched, runner = _fake_scheduler()
        x = torch.ones((2, 4))
        orig_out = runner.model(x).clone()

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("sglang.srt.plugins.builtin_live_reload.current_platform"),
        ):
            path, digest = _write_candidate(
                tmp,
                "cand.py",
                "def make_forward(orig):\n    return lambda x: orig(x) * 2.0\n",
            )
            res = json.loads(hot_reload_forward(sched, path=path, sha256=digest))
            self.assertEqual(res["active"], digest)
            self.assertIn("capture_s", res)
            self.assertEqual(res["env_changed"], [])
            mod_name = _FORWARD_SLOTS[runner].module_name
            self.assertIsNotNone(mod_name)
            self.assertTrue(mod_name.startswith(f"_sglang_live_forward_{digest}_"))
            self.assertIn(mod_name, sys.modules)
            torch.testing.assert_close(runner.model(x), orig_out * 2.0)

            # Reloading the same sha256 uses a distinct monotonic module name.
            res2 = json.loads(hot_reload_forward(sched, path=path, sha256=digest))
            self.assertEqual(res2["active"], digest)
            mod_name2 = _FORWARD_SLOTS[runner].module_name
            self.assertNotEqual(mod_name, mod_name2)
            self.assertNotIn(mod_name, sys.modules)
            self.assertIn(mod_name2, sys.modules)

            restored = json.loads(restore_forward(sched))
            self.assertEqual(restored["active"], "original")
            self.assertNotIn(mod_name2, sys.modules)
            torch.testing.assert_close(runner.model(x), orig_out)

    def test_sha256_mismatch_and_sys_modules_cleanup(self):
        _publish_args(enable_live_runtime=True)
        sched, _ = _fake_scheduler()
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("sglang.srt.plugins.builtin_live_reload.current_platform"),
        ):
            path, digest = _write_candidate(
                tmp,
                "bad.py",
                "def make_forward(orig):\n    return 123\n",
            )
            before_mods = set(sys.modules)
            with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                hot_reload_forward(sched, path=path, sha256="0" * 64)
            self.assertEqual(set(sys.modules) - before_mods, set())

            with self.assertRaisesRegex(RuntimeError, "must return a callable"):
                hot_reload_forward(sched, path=path, sha256=digest)
            self.assertEqual(set(sys.modules) - before_mods, set())

    def test_process_state_guard_layout_flag_and_advisory_env(self):
        model = _ToyModel()
        layout = parameter_layout(model)
        self.assertIn("p:lin.weight", layout)
        self.assertIn("b:scale", layout)

        guard = ProcessStateGuard.capture(model)
        self.assertNotIn("cuda_stream", guard.flags)
        self.assertTrue(guard.verify(model).ok)

        model.lin.weight = torch.nn.Parameter(model.lin.weight.detach().clone())
        with self.assertRaises(ProcessStateDriftError):
            guard.verify(model)

        guard2 = ProcessStateGuard.capture(model)
        secret_val = "live_reload_secret_98765"
        with (
            patch.dict(os.environ, {"SGLANG_LIVE_TEST_SECRET": secret_val}),
            self.assertLogs(builtin_live_reload.__name__, level="WARNING") as cm,
        ):
            drift = guard2.verify(model)
        self.assertTrue(drift.ok)
        self.assertIn("SGLANG_LIVE_TEST_SECRET", drift.env_changed)
        self.assertNotIn(secret_val, "\n".join(cm.output))

        orig_grad = torch.is_grad_enabled()
        orig_path = list(sys.path)
        try:
            torch.set_grad_enabled(not orig_grad)
            sys.path.append("/tmp/nonexistent-builtin-live-reload")
            with self.assertRaises(ProcessStateDriftError):
                guard2.verify(model)
        finally:
            torch.set_grad_enabled(orig_grad)
            sys.path[:] = orig_path

    def test_preflight_rejections_and_broken_on_recapture_or_restore_failure(self):
        _publish_args(enable_live_runtime=False)
        sched, runner = _fake_scheduler()
        with self.assertRaisesRegex(RuntimeError, "--enable-live-runtime"):
            hot_reload_forward(sched, path="/tmp/x.py", sha256="a" * 64)

        _publish_args(enable_live_runtime=True)
        for bad_par in (
            SimpleNamespace(pp_size=2, dp_size=1, attn_dp_size=1),
            SimpleNamespace(pp_size=1, dp_size=2, attn_dp_size=1),
            SimpleNamespace(pp_size=1, dp_size=1, attn_dp_size=2),
        ):
            with patch(
                "sglang.srt.plugins.builtin_live_reload.get_parallel",
                return_value=bad_par,
            ):
                with self.assertRaisesRegex(RuntimeError, "pp_size==1, dp_size==1"):
                    hot_reload_forward(sched, path="/tmp/x.py", sha256="a" * 64)

        runner.prefill_cuda_graph_runner = object()
        with self.assertRaisesRegex(RuntimeError, "prefill CUDA graphs"):
            hot_reload_forward(sched, path="/tmp/x.py", sha256="a" * 64)
        runner.prefill_cuda_graph_runner = None

        sched.is_fully_idle.return_value = False
        with (
            patch("sglang.srt.plugins.builtin_live_reload.current_platform"),
            self.assertRaisesRegex(RuntimeError, "fully idle"),
        ):
            hot_reload_forward(sched, path="/tmp/x.py", sha256="a" * 64)
        sched.is_fully_idle.return_value = True

        # Failed recapture in hot_reload_forward marks slot.broken = True immediately (no deadlock rollback recapture).
        runner.recapture_decode_cuda_graph.side_effect = RuntimeError("recapture oom")
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("sglang.srt.plugins.builtin_live_reload.current_platform"),
        ):
            path, digest = _write_candidate(
                tmp,
                "ok.py",
                "def make_forward(orig):\n    return lambda x: orig(x)\n",
            )
            with self.assertRaisesRegex(RuntimeError, "recapture oom"):
                hot_reload_forward(sched, path=path, sha256=digest)
            self.assertTrue(_FORWARD_SLOTS[runner].broken)
            self.assertEqual(runner.recapture_decode_cuda_graph.call_count, 1)
            with self.assertRaisesRegex(RuntimeError, "broken state"):
                restore_forward(sched)

        # Failed restore_forward also marks slot.broken = True and clears module_name/active.
        _FORWARD_SLOTS.clear()
        sched2, runner2 = _fake_scheduler()
        runner2.recapture_decode_cuda_graph.side_effect = RuntimeError("restore oom")
        with (
            patch("sglang.srt.plugins.builtin_live_reload.current_platform"),
            self.assertRaisesRegex(RuntimeError, "restore oom"),
        ):
            restore_forward(sched2)
        self.assertTrue(_FORWARD_SLOTS[runner2].broken)
        self.assertEqual(_FORWARD_SLOTS[runner2].active, "broken")
        self.assertIsNone(_FORWARD_SLOTS[runner2].module_name)

    def test_reset_runtime_state_mamba_and_reseed(self):
        conv_buf = torch.ones((2, 4))
        sib_buf = torch.ones((2, 4))
        draft_buf = torch.ones((2, 4))
        mamba_pool = SimpleNamespace(
            mamba_cache=SimpleNamespace(conv=[conv_buf]),
            _slot_siblings=[
                SimpleNamespace(
                    iter_transfer_state_entries=lambda: [("s", sib_buf, 0, 0)]
                )
            ],
        )
        draft_pool = SimpleNamespace(
            mamba_cache=SimpleNamespace(temporal=draft_buf),
            _slot_siblings=(),
        )
        sched, runner = _fake_scheduler(
            req_to_token_pool=SimpleNamespace(mamba_pool=mamba_pool),
        )
        runner.mtp_draft_mamba_pools = (draft_pool,)

        with patch("sglang.srt.plugins.builtin_live_reload.current_platform"):
            res = json.loads(reset_runtime_state(sched, seed=99, empty_cache=False))
            self.assertEqual(res, {"reset": True, "seed": 99})
            self.assertEqual(float(conv_buf.abs().sum()), 0.0)
            self.assertEqual(float(sib_buf.abs().sum()), 0.0)
            self.assertEqual(float(draft_buf.abs().sum()), 0.0)
            sample_a = torch.randn((4,))
            reset_runtime_state(sched, seed=99, empty_cache=False)
            sample_b = torch.randn((4,))
        torch.testing.assert_close(sample_a, sample_b)

        sched.prefill_launched_reqs = [object()]
        with patch("sglang.srt.plugins.builtin_live_reload.current_platform"):
            with self.assertRaisesRegex(RuntimeError, "in flight"):
                reset_runtime_state(sched, empty_cache=False)

    def test_engine_convenience_methods(self):
        calls = []

        def _fake_rpc(method, **kwargs):
            calls.append((method, kwargs))
            return json.dumps({"ok": method})

        dummy_engine = SimpleNamespace(collective_rpc=_fake_rpc)
        with tempfile.TemporaryDirectory() as tmp:
            path, digest = _write_candidate(tmp, "e.py", "x = 1\n")
            self.assertEqual(
                Engine.hot_reload_forward(dummy_engine, path),
                {"ok": "hot_reload_forward"},
            )
            self.assertEqual(
                calls[-1], ("hot_reload_forward", {"path": path, "sha256": digest})
            )
        self.assertEqual(
            Engine.restore_forward(dummy_engine), {"ok": "restore_forward"}
        )
        self.assertEqual(
            Engine.reset_runtime_state(dummy_engine, seed=7, empty_cache=False),
            {"ok": "reset_runtime_state"},
        )
        self.assertEqual(
            calls[-1], ("reset_runtime_state", {"seed": 7, "empty_cache": False})
        )
