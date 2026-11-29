"""Readback and runtime updates for the scheduler's internal state.

Holds the live ``Scheduler`` because both sides answer about the state at call
time; it only reads it.
"""

from __future__ import annotations

import dataclasses
import logging
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional

from sglang.srt.arg_groups.fields.schedule import SCHEDULE_POLICY_CHOICES
from sglang.srt.environ import envs, exportable_env_vars
from sglang.srt.managers.io_struct import (
    GetInternalStateReq,
    GetInternalStateReqOutput,
    SetInternalStateReq,
    SetInternalStateReqOutput,
)
from sglang.srt.managers.min_free_slots_delayer import (
    MinFreeSlotsDelayer,
    resolve_min_free_slots,
)
from sglang.srt.managers.scheduler_components.memory_usage import build_memory_usage
from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    get_parallel,
    get_schedule,
)
from sglang.srt.server_args import compute_world_size, redact_server_args_secrets
from sglang.srt.utils.msgspec_utils import msgspec_to_builtins

if TYPE_CHECKING:
    from sglang.srt.managers.scheduler import Scheduler

logger = logging.getLogger(__name__)

# The CUDA graph phases whose captured memory a PD router attributes to decode.
_DECODE_GRAPH_PHASES = ("decode", "target_verify", "draft_decode", "draft_extend")
_LIVE_CONFIG_KEYS = frozenset(
    {
        "max_running_requests",
        "max_prefill_tokens",
        "schedule_policy",
        "chunked_prefill_size",
    }
)


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


class UpdateRejected(Exception):
    """A requested update is not applicable to this scheduler."""


class SchedulerInternalStateController:
    def __init__(self, scheduler: Scheduler, record_step_time: bool) -> None:
        self.scheduler = scheduler
        self.record_step_time = record_step_time
        self._boot_max_running_requests = scheduler.max_running_requests
        self._boot_max_prefill_tokens = scheduler.max_prefill_tokens
        self._boot_chunked_prefill_size = scheduler.chunked_prefill_size

    # ---------------------------------------------------------------- readback

    def get_internal_state(self, recv_req: GetInternalStateReq):
        # Resolved config (pristine server_args + post-publish overrides) so a
        # readback reflects values changed via /set_internal_state, not startup.
        # Every reader reports it (`internal_states` in `/server_info` and
        # `Engine.get_server_info`), so the credentials stay out.
        state = redact_server_args_secrets(get_context().resolved_server_args_dict())
        for contribute in (
            self._add_topology,
            self._add_memory_usage,
            self._add_disaggregation,
            self._add_elastic_ep,
            self._add_speculative,
            self._add_step_times,
            self._add_rust_server,
            self._add_env_vars,
        ):
            contribute(state)
        # A bound signal handler is not msgpack-serializable, and no reader
        # consumes it.
        state.pop("custom_sigquit_handler", None)
        return GetInternalStateReqOutput(internal_state=msgspec_to_builtins(state))

    def _add_topology(self, state: Dict[str, Any]) -> None:
        scheduler = self.scheduler
        state["world_size"] = compute_world_size(
            dp_size=get_parallel().dp_size,
            tp_size=get_parallel().tp_size,
            pp_size=get_parallel().pp_size,
        )
        state["startup_time"] = scheduler.startup_time
        state["effective_max_running_requests_per_dp"] = scheduler.max_running_requests
        state["last_gen_throughput"] = scheduler.metrics_reporter.last_gen_throughput

    def _add_memory_usage(self, state: Dict[str, Any]) -> None:
        scheduler = self.scheduler
        draft_worker = scheduler.draft_worker
        state["memory_usage"] = build_memory_usage(
            weight_gb=scheduler.tp_worker.model_runner.weight_load_mem_usage,
            kv_cache_gb=scheduler.token_to_kv_pool_allocator.get_kvcache().mem_usage,
            startup_available_gb=scheduler.startup_available_gpu_memory_gb,
            token_capacity=scheduler.max_total_num_tokens,
            token_capacity_swa=scheduler.swa_tokens_per_layer,
            token_capacity_window=scheduler.window_token_capacities(),
            target_graph_memory_usage=scheduler.tp_worker.graph_memory_usage,
            draft_graph_memory_usage=(
                None if draft_worker is None else draft_worker.graph_memory_usage
            ),
        )

    def _add_disaggregation(self, state: Dict[str, Any]) -> None:
        # PD role switch: report this instance's role and the decode CUDA graph
        # batch sizes it captured, which a router feeds back as
        # PdRoleSwitchReqInput.decode_cuda_graph_bs. Unset until
        # init_disaggregation runs, which also re-derives it on every flip.
        mode = getattr(self.scheduler, "disaggregation_mode", None)
        if mode is None:
            return
        graph_memory = state["memory_usage"]["graph"]
        state["disaggregation_mode"] = mode.value
        state["decode_cuda_graph_bs"] = (
            self.scheduler.tp_worker.get_decode_cuda_graph_bs()
        )
        state["decode_cuda_graph_memory_gb"] = round(
            sum(graph_memory[phase] for phase in _DECODE_GRAPH_PHASES), 3
        )

    def _add_elastic_ep(self, state: Dict[str, Any]) -> None:
        if get_exec().moe.elastic_ep_backend is None:
            return
        from sglang.srt.elastic_ep.elastic_ep import ElasticEPStateManager

        state["is_scaling_elastic_ep"] = ElasticEPStateManager.is_scaling()
        state["effective_ep_size"] = ElasticEPStateManager.get_effective_ep_size()
        state["pending_ep_size"] = ElasticEPStateManager.get_pending_ep_size()
        state["scale_phase"] = ElasticEPStateManager.get_scale_phase()
        state["elastic_ep_last_error"] = ElasticEPStateManager.get_last_error()

    def _add_speculative(self, state: Dict[str, Any]) -> None:
        scheduler = self.scheduler
        if scheduler.spec_algorithm.is_none():
            return
        accept_length = self._average_accept_length()
        if accept_length is not None:
            state["avg_spec_accept_length"] = accept_length
        if (
            scheduler.spec_algorithm.is_dflash_family()
            and scheduler.draft_worker is not None
        ):
            info_record = scheduler.draft_worker.dump_info_records()
            if info_record is not None:
                state["dspark_info_record"] = info_record

    def _add_step_times(self, state: Dict[str, Any]) -> None:
        if self.record_step_time:
            state["step_time_dict"] = self.scheduler.metrics_reporter.step_time_dict

    def _add_rust_server(self, state: Dict[str, Any]) -> None:
        if self.scheduler.rust_server is not None:
            state["rust_mm_transport"] = self.scheduler.rust_server.mm_transport_stats()
            state["rust_server_startup_time"] = self.scheduler.rust_server.startup_time

    def _add_env_vars(self, state: Dict[str, Any]) -> None:
        if envs.SGLANG_EXPOSE_OWN_ENV_VARS.get():
            state["env_vars"] = exportable_env_vars()

    # ------------------------------------------------------------------ update

    def set_internal_state(self, recv_req: SetInternalStateReq):
        handlers = self._update_handlers()
        requested = recv_req.server_args
        try:
            for key, value in requested.items():
                handler = handlers.get(key)
                if handler is None:
                    raise UpdateRejected(f"Updating {key} is not supported.")
                handler.validate(key, value)
            live_requested = {
                k: v for k, v in requested.items() if k in _LIVE_CONFIG_KEYS
            }
            if live_requested:
                self._validate_live_config(live_requested)
        except UpdateRejected as rejection:
            logger.warning(str(rejection))
            return SetInternalStateReqOutput(updated=False)

        if any(k in _LIVE_CONFIG_KEYS for k in requested):
            self.scheduler.wait_for_launched_forward()

        # Worker commands apply directly; config keys land in one override.
        overrides = {}
        for key, value in requested.items():
            overrides.update(handlers[key].apply(key, value) or {})
        if overrides:
            get_context().override(source="update_server_args", **overrides)
            if "schedule_policy" in overrides or "chunked_prefill_size" in overrides:
                self.scheduler.init_schedule_policy()
            logger.info(f"Config updated via context override: {overrides}")
        return SetInternalStateReqOutput(updated=True)

    def _update_handlers(self) -> Dict[str, _UpdateHandler]:
        handlers = {
            "pp_max_micro_batch_size": _UpdateHandler(
                self._validate_pp_micro_batch_size, _override
            ),
            "speculative_accept_threshold_single": _UpdateHandler(
                self._validate_accept_threshold, self._apply_accept_threshold
            ),
            "speculative_accept_threshold_acc": _UpdateHandler(
                self._validate_accept_threshold, self._apply_accept_threshold
            ),
            "dspark_force_budget_frac": _UpdateHandler(
                self._validate_dspark_budget_frac, self._apply_dspark_budget_frac
            ),
            "dspark_clear_info_records": _UpdateHandler(
                self._validate_dspark_clear_records, self._apply_dspark_clear_records
            ),
        }
        if get_exec().features.enable_live_runtime:
            for key in _LIVE_CONFIG_KEYS:
                handlers[key] = _UpdateHandler(
                    lambda _k, _v: None, self._apply_live_config_field
                )
        return handlers

    def _validate_live_config(self, values: Dict[str, Any]) -> None:
        par, sched, cfg = get_parallel(), self.scheduler, get_schedule()
        if (
            par.pp_size > 1
            or par.num_dp_ranks > 1
            or par.dp_size > 1
            or par.attn_dp_size > 1
        ):
            raise UpdateRejected("Live config requires pp_size==1 and dp_size==1.")

        def _chk(name: str, val: Any, cap: Optional[int], lo: int = 1) -> None:
            if not _is_strict_int(val) or val < lo:
                raise UpdateRejected(f"{name}={val!r} < {lo} or non-int.")
            if cap is not None and val > cap:
                raise UpdateRejected(f"{name}={val} > boot cap {cap}.")

        if "max_running_requests" in values:
            _chk(
                "max_running_requests",
                values["max_running_requests"],
                self._boot_max_running_requests,
                max(1, len(sched.running_batch.reqs)),
            )
        eff_pref = values.get("max_prefill_tokens", sched.max_prefill_tokens)
        if "max_prefill_tokens" in values:
            _chk("max_prefill_tokens", eff_pref, self._boot_max_prefill_tokens)
        eff_chunk = values.get("chunked_prefill_size", sched.chunked_prefill_size)
        if "chunked_prefill_size" in values:
            if (
                self._boot_chunked_prefill_size is None
                or self._boot_chunked_prefill_size <= 0
            ):
                raise UpdateRejected("chunked_prefill_size disabled at boot.")
            _chk("chunked_prefill_size", eff_chunk, self._boot_chunked_prefill_size)
            if (
                sched.chunked_req is not None
                or sched.chunked_reqs
                or sched.waiting_queue
            ):
                raise UpdateRejected("chunked_prefill_size requires idle queues.")
        if (
            eff_chunk is not None
            and eff_chunk > 0
            and eff_pref is not None
            and eff_pref < eff_chunk
        ):
            raise UpdateRejected(f"max_prefill_tokens {eff_pref} < chunk {eff_chunk}.")
        if "schedule_policy" in values:
            pol = values["schedule_policy"]
            if pol not in SCHEDULE_POLICY_CHOICES or sched.waiting_queue:
                raise UpdateRejected(
                    f"Invalid schedule_policy {pol!r} or non-empty queue."
                )
            if sched.enable_priority_scheduling and pol not in ("fcfs", "lof"):
                raise UpdateRejected(
                    f"schedule_policy={pol!r} breaks priority scheduling."
                )
            if cfg.shortest_prefill_aging_factor and pol != "shortest-prefill-first":
                raise UpdateRejected(f"schedule_policy={pol!r} breaks aging factor.")
            if cfg.enable_uniboost_gamma_ada and pol != "uniboost":
                raise UpdateRejected(f"schedule_policy={pol!r} breaks gamma_ada.")

    def _apply_live_config_field(self, key: str, value: Any) -> Dict[str, Any]:
        scheduler = self.scheduler
        if key == "max_running_requests":
            scheduler.max_running_requests = value
            if scheduler.load_inquirer is not None:
                scheduler.load_inquirer = dataclasses.replace(
                    scheduler.load_inquirer, max_running_requests=value
                )
            if scheduler.kv_events_publisher is not None:
                scheduler.kv_events_publisher.max_running_requests = value
            min_slots = resolve_min_free_slots(
                get_schedule().min_free_slots_delay,
                value,
                is_dflash_family=scheduler.spec_algorithm.is_dflash_family(),
            )
            scheduler.min_free_slots_delayer = (
                MinFreeSlotsDelayer(min_free_slots=min_slots)
                if min_slots is not None
                else None
            )
            return {
                "max_running_requests": value,
                "pp_max_micro_batch_size": value,
            }
        elif key == "max_prefill_tokens":
            scheduler.max_prefill_tokens = value
        elif key == "chunked_prefill_size":
            scheduler.chunked_prefill_size = value
            scheduler.is_mixed_chunk = get_schedule().enable_mixed_chunk
            if scheduler.dynamic_chunk_sizer is not None:
                scheduler.dynamic_chunk_sizer.chunked_prefill_size = value
        elif key == "schedule_policy":
            scheduler.schedule_policy = value
        return {key: value}

    def _validate_pp_micro_batch_size(self, key: str, value: Any) -> None:
        upper = self.scheduler.max_running_requests // get_parallel().pp_size
        if value < 1 or value > upper:
            raise UpdateRejected(
                f"Updating {key} to {value} is rejected because it is out of "
                f"the valid range [1, {upper}]."
            )

    def _validate_accept_threshold(self, key: str, value: Any) -> None:
        # A relaxed threshold stops acceptance from sampling exactly from the
        # target policy, which is what a captured sampling mask describes.
        if not self.scheduler.spec_algorithm.is_dflash() or float(value) == 1.0:
            return
        if self._has_active_sampling_mask_request():
            raise UpdateRejected(
                f"Updating {key} is rejected while DFlash sampling-mask "
                "requests are active."
            )

    def _apply_accept_threshold(self, key: str, value: Any) -> Dict[str, Any]:
        # Acceptance statistics describe the previous threshold; start over.
        accept_length = self._average_accept_length()
        if accept_length is not None:
            logger.info(f"avg_spec_accept_length={accept_length}")
        metrics_reporter = self.scheduler.metrics_reporter
        metrics_reporter.spec_total_num_accept_tokens = (
            metrics_reporter.spec_total_num_forward_ct
        ) = 0
        return {key: value}

    def _validate_dspark_budget_frac(self, key: str, value: Any) -> None:
        self._require_dspark_worker(key, "set_dspark_forced_budget_frac")
        if value is not None and not (0.0 < float(value) <= 1.0):
            raise UpdateRejected(f"{key} must be in (0, 1] or null, got {value}.")
        simulate_acc_len = envs.SGLANG_SIMULATE_ACC_LEN.get()
        if value is not None and simulate_acc_len > 0 and simulate_acc_len != 1.0:
            # A pinned budget trims verify lengths, and a simulated correct_len
            # above 0 can run past them.
            raise UpdateRejected(
                f"{key} cannot pin a verify budget with "
                f"SGLANG_SIMULATE_ACC_LEN={simulate_acc_len}; use 1.0 or unset it."
            )

    def _apply_dspark_budget_frac(self, key: str, value: Any) -> None:
        # A worker command, not a server arg: keep it out of the override.
        self.scheduler.draft_worker.set_dspark_forced_budget_frac(
            None if value is None else float(value)
        )

    def _validate_dspark_clear_records(self, key: str, value: Any) -> None:
        self._require_dspark_worker(key, "clear_info_records")

    def _apply_dspark_clear_records(self, key: str, value: Any) -> None:
        if value:
            self.scheduler.draft_worker.clear_info_records()

    def _require_dspark_worker(self, key: str, command: str) -> None:
        if not self.scheduler.spec_algorithm.is_dflash_family() or not hasattr(
            self.scheduler.draft_worker, command
        ):
            raise UpdateRejected(f"{key} requires a DSpark or DFLASH draft worker.")

    # ------------------------------------------------------------------ shared

    def _average_accept_length(self) -> Optional[float]:
        metrics_reporter = self.scheduler.metrics_reporter
        if (
            self.scheduler.spec_algorithm.is_none()
            or metrics_reporter.spec_total_num_forward_ct <= 0
        ):
            return None
        return (
            metrics_reporter.spec_total_num_accept_tokens
            / metrics_reporter.spec_total_num_forward_ct
        )

    def _has_active_sampling_mask_request(self) -> bool:
        """Whether any unfinished live request holds a sampling mask."""
        return any(
            req.return_sampling_mask and not req.finished()
            for reqs in self.scheduler.request_lists().values()
            for req in reqs
        )


class _UpdateHandler:
    def __init__(
        self,
        validate: Callable[[str, Any], None],
        apply: Callable[[str, Any], Optional[Dict[str, Any]]],
    ) -> None:
        self.validate = validate
        self.apply = apply


def _override(key: str, value: Any) -> Dict[str, Any]:
    return {key: value}
