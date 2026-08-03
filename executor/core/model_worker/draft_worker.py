# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""DSpark worker for one-pass block speculative decoding."""

import logging
import time
from contextlib import contextmanager
from typing import Dict, List, Tuple

import torch

from executor.core.forward_data_info import Batch, MTPInfo
from executor.utils.forward_metadata import get_forward_metadata, set_forward_metadata
from .mtp_worker import MTPWorker

logger = logging.getLogger(__name__)


class DraftWorker(MTPWorker):
    """Run a DSpark draft model while reusing target verification bookkeeping."""

    def __init__(self, infer_config, device):
        super().__init__(infer_config, device)
        self.context_window = 128
        self.draft_kv_advance = 0
        self._request_slots = {}
        self._graph_callable_created = False
        self._graph_capture_completed = False
        self._graph_replay_completed = False
        self._graph_invocation_count = 0

    def share_weights_from_main_model(self, main_model):
        super().share_weights_from_main_model(main_model)
        draft_model = self.mtp_model_worker.model
        draft_model.embed_tokens = main_model.model.embed_tokens
        draft_model.rotary_emb = main_model.model.rotary_emb
        draft_model.model.rotary_emb = main_model.model.rotary_emb

    @staticmethod
    def _pad_rows(tensor: torch.Tensor, target_rows: int, value=0) -> torch.Tensor:
        if tensor.shape[0] >= target_rows:
            return tensor[:target_rows]
        pad_shape = (target_rows - tensor.shape[0], *tensor.shape[1:])
        padding = torch.full(
            pad_shape, value, dtype=tensor.dtype, device=tensor.device)
        return torch.cat([tensor, padding], dim=0)

    @contextmanager
    def _proposal_metadata(self, positions: torch.Tensor, is_prefill: bool):
        """Install shape-consistent private metadata and restore target state."""
        saved_metadata = get_forward_metadata()
        batch_size, seq_len = positions.shape
        safe_last_positions = positions.max(dim=1).values.clamp_min(0)
        if is_prefill:
            actual_seq_lengths_q = torch.full(
                (batch_size,), seq_len, dtype=torch.long, device=positions.device)
            actual_seq_lengths_kv = actual_seq_lengths_q.clone()
        else:
            actual_seq_lengths_q = torch.ones(
                batch_size, dtype=torch.long, device=positions.device)
            actual_seq_lengths_kv = safe_last_positions + 1
        actual_seq_lengths_cu_q = actual_seq_lengths_q.cumsum(0)
        actual_seq_lengths_cu_kv = actual_seq_lengths_kv.cumsum(0)
        set_forward_metadata(
            is_prefill=is_prefill,
            kv_len=safe_last_positions,
            actual_seq_lengths_kv=actual_seq_lengths_kv,
            actual_seq_lengths_q=actual_seq_lengths_q,
            actual_seq_lengths_cu_kv=actual_seq_lengths_cu_kv,
            actual_seq_lengths_cu_q=actual_seq_lengths_cu_q,
            actual_seq_lengths_cu_list_kv=None,
            actual_seq_lengths_cu_list_q=None,
            actual_seq_lengths_list_kv=None,
            actual_seq_lengths_list_q=None,
            block_table={} if is_prefill else None,
            slot_mapping={} if is_prefill else None,
            cp_metadata=None,
        )
        try:
            yield
        finally:
            set_forward_metadata(**vars(saved_metadata))

    def _ensure_compiled(self):
        model = self.mtp_model_worker.model
        if self.exe_mode not in ("ge_graph", "npugraph_ex"):
            return
        if model.compiled_forward_spec_decode is not None:
            self._graph_callable_created = True
            return
        from executor.utils.graph_utils import compile_model_forward

        custom_params = self.infer_config.model_config.custom_params
        capture_limit = int(custom_params.get("dspark_graph_capture_limit", 1))
        if capture_limit < 1:
            raise ValueError(
                f"dspark_graph_capture_limit must be at least 1, got {capture_limit}"
            )
        logger.info(
            "DSPARK_GRAPH_COMPILE_START backend=%s batch=%s target_width=%s "
            "draft_width=%s context_window=%s capture_limit=%s",
            self.exe_mode,
            self.batch_size_per_dp_rank,
            self.next_n + 1,
            self.next_n,
            self.context_window,
            capture_limit,
        )
        try:
            model.compiled_forward_spec_decode = compile_model_forward(
                model.forward_spec_decode_graph,
                self.infer_config,
                npugraph_options={
                    "force_eager": False,
                    "inplace_pass": True,
                    "input_inplace_pass": True,
                    "pattern_fusion_pass": True,
                    "reuse_graph_pool_in_same_fx": True,
                    "clone_input": True,
                    "clone_output": False,
                    "remove_noop_ops": True,
                    "capture_limit": capture_limit,
                },
            )
        except Exception as exc:
            raise RuntimeError(
                f"DSPARK_GRAPH_COMPILE_FAILED backend={self.exe_mode}"
            ) from exc
        self._graph_callable_created = True
        logger.info(
            "DSPARK_GRAPH_COMPILE_READY backend=%s; the first decode invocation will capture the graph",
            self.exe_mode,
        )

    def _validate_decode_graph_inputs(
        self,
        input_dict: Dict,
        main_next_tokens: torch.Tensor,
        target_hidden_states: torch.Tensor,
    ):
        """Fail before capture if a caller breaks the fixed-shape graph contract."""
        batch_size = self.batch_size_per_dp_rank
        target_width = self.next_n + 1
        expected_shapes = {
            "input_ids": (batch_size, 1),
            "main_next_tokens": (batch_size, 1),
            "target_hidden_states_prefix": (batch_size, target_width),
            "target_hidden_positions": (batch_size, target_width),
        }
        actual_shapes = {
            "input_ids": tuple(input_dict["input_ids"].shape),
            "main_next_tokens": tuple(main_next_tokens.shape),
            "target_hidden_states_prefix": tuple(target_hidden_states.shape[:2]),
            "target_hidden_positions": tuple(input_dict["target_hidden_positions"].shape),
        }
        mismatches = [
            f"{name}: got {actual_shapes[name]}, expected {expected_shape}"
            for name, expected_shape in expected_shapes.items()
            if actual_shapes[name] != expected_shape
        ]
        if mismatches:
            raise RuntimeError(
                "DSpark npugraph_ex requires fixed decode shapes; " + "; ".join(mismatches)
            )

    def assert_graph_ready(self, require_replay: bool = False):
        """Require a successful real capture (and optionally a replay) on NPU."""
        if self.exe_mode != "npugraph_ex":
            return
        compiled_forward = self.mtp_model_worker.model.compiled_forward_spec_decode
        if (
            not self._graph_callable_created
            or compiled_forward is None
            or not self._graph_capture_completed
        ):
            raise RuntimeError(
                "DSpark npugraph_ex warm-up did not complete graph capture; inference is stopped"
            )
        if require_replay and not self._graph_replay_completed:
            raise RuntimeError(
                "DSpark npugraph_ex warm-up captured a graph but did not verify graph replay; "
                "inference is stopped"
            )

    def _timed_propose(
        self,
        input_dict: Dict,
        main_next_tokens: torch.Tensor,
        target_hidden_states: torch.Tensor,
    ) -> Tuple[Dict, float]:
        is_decode_graph = (
            not input_dict["is_prefill"] and self.exe_mode == "npugraph_ex"
        )
        if not input_dict["is_prefill"]:
            if is_decode_graph:
                self._validate_decode_graph_inputs(
                    input_dict, main_next_tokens, target_hidden_states)
            self._ensure_compiled()
        is_first_graph_call = is_decode_graph and not self._graph_capture_completed
        self.mtp_model_worker._barrier_before_timing()
        torch.npu.synchronize()
        start_time = time.time()
        try:
            output = self.mtp_model_worker.model.propose(
                input_dict,
                main_next_tokens=main_next_tokens,
                target_hidden_states=target_hidden_states,
            )
            torch.npu.synchronize()
        except Exception as exc:
            if is_decode_graph:
                phase = "CAPTURE" if is_first_graph_call else "REPLAY"
                raise RuntimeError(
                    f"DSPARK_GRAPH_{phase}_FAILED backend={self.exe_mode} "
                    f"invocation={self._graph_invocation_count + 1}"
                ) from exc
            raise
        if is_decode_graph:
            self._graph_invocation_count += 1
            if is_first_graph_call:
                # torch.compile is lazy: returning from the first synchronized
                # invocation is the evidence that backend capture completed.
                self._graph_capture_completed = True
                logger.info(
                    "DSPARK_GRAPH_CAPTURE_SUCCESS backend=npugraph_ex invocation=%s",
                    self._graph_invocation_count,
                )
            elif not self._graph_replay_completed:
                self._graph_replay_completed = True
                logger.info(
                    "DSPARK_GRAPH_REPLAY_SUCCESS backend=npugraph_ex invocation=%s",
                    self._graph_invocation_count,
                )
        return output, time.time() - start_time

    def _build_prefill_context(
        self,
        batch: Batch,
        target_hidden_states: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[int]]:
        if batch.seq_lens is None:
            raise RuntimeError("seq_lens is required for DSpark packed prefill.")
        seq_lens = batch.seq_lens.to(device=self.device, dtype=torch.long)
        actual_batch = seq_lens.numel()
        target_batch = self.batch_size_per_dp_rank
        hidden_size = target_hidden_states.shape[-1]
        context = target_hidden_states.new_zeros(
            (target_batch, self.context_window, hidden_size))
        positions = torch.full(
            (target_batch, self.context_window), -1,
            dtype=torch.long, device=self.device)
        input_ids = torch.zeros(
            (target_batch, self.context_window), dtype=torch.long, device=self.device)

        packed_hidden = target_hidden_states.reshape(-1, hidden_size)
        packed_input_ids = batch.input_ids.to(self.device).reshape(-1)
        offset = 0
        request_slots = []
        for request_idx, seq_len_tensor in enumerate(seq_lens):
            slot_idx = batch.request_offset + request_idx
            if slot_idx >= target_batch:
                raise RuntimeError(
                    f"DSpark request slot {slot_idx} exceeds configured per-rank batch {target_batch}"
                )
            request_slots.append(slot_idx)
            request = batch.requests[request_idx]
            if request is not None:
                self._request_slots[request.request_id] = slot_idx
            seq_len = int(seq_len_tensor.item())
            tail_len = min(seq_len, self.context_window)
            tail_start = offset + seq_len - tail_len
            context[slot_idx, :tail_len].copy_(
                packed_hidden[tail_start:offset + seq_len])
            input_ids[slot_idx, :tail_len].copy_(
                packed_input_ids[tail_start:offset + seq_len])
            positions[slot_idx, :tail_len] = torch.arange(
                seq_len - tail_len, seq_len, dtype=torch.long, device=self.device)
            offset += seq_len
        if offset != packed_hidden.shape[0]:
            raise RuntimeError(
                "DSpark target hidden-state count does not match packed prefill: "
                f"hidden_tokens={packed_hidden.shape[0]}, prompt_tokens={offset}"
            )
        if actual_batch > target_batch:
            raise RuntimeError(
                f"DSpark prefill batch {actual_batch} exceeds configured per-rank batch {target_batch}"
            )
        return input_ids, positions, context, request_slots

    def _get_decode_slots(self, batch: Batch) -> List[int]:
        request_slots = []
        for request in batch.requests:
            if request.request_id not in self._request_slots:
                raise RuntimeError(
                    f"DSpark cache slot is missing for request {request.request_id}; "
                    "the request must complete DSpark prefill before decode"
                )
            request_slots.append(self._request_slots[request.request_id])
        return request_slots

    def _build_decode_update(
        self,
        batch: Batch,
        request_slots: List[int],
        accepted_num: torch.Tensor,
        model_inputs_main: Dict,
        target_hidden_states: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        q_len = self.next_n + 1
        target_batch = self.batch_size_per_dp_rank
        hidden_size = target_hidden_states.shape[-1]
        expected_tokens = target_batch * q_len
        packed_hidden = target_hidden_states.reshape(-1, hidden_size)
        if packed_hidden.shape[0] != expected_tokens:
            raise RuntimeError(
                "Unexpected DSpark decode target hidden shape: "
                f"got {packed_hidden.shape[0]} tokens, expected {expected_tokens}"
            )
        source_hidden = packed_hidden.view(target_batch, q_len, hidden_size)
        source_positions = model_inputs_main["position_ids"].reshape(target_batch, q_len)
        hidden = source_hidden.new_zeros(source_hidden.shape)
        positions = torch.full_like(source_positions, -1)

        actual_batch = len(batch.requests)
        valid_counts = accepted_num[:actual_batch].to(self.device) + 1
        valid_mask = (
            torch.arange(q_len, device=self.device).view(1, q_len)
            < valid_counts.view(-1, 1)
        )
        for batch_idx, slot_idx in enumerate(request_slots):
            hidden[slot_idx].copy_(source_hidden[batch_idx])
            positions[slot_idx].copy_(source_positions[batch_idx])
            hidden[slot_idx].masked_fill_(~valid_mask[batch_idx].unsqueeze(-1), 0)
            positions[slot_idx].masked_fill_(~valid_mask[batch_idx], -1)
        return hidden, positions

    def inference(
        self,
        batch: Batch,
        main_next_tokens: torch.Tensor,
        accepted_num: torch.Tensor,
        model_inputs_main: Dict,
        prev_hidden_states: torch.Tensor,
        warm_up: bool = False,
    ):
        if prev_hidden_states is None:
            raise RuntimeError("DSpark requires auxiliary hidden states from the target model.")
        if not warm_up:
            self.assert_graph_ready(require_replay=True)
        if not batch.mtp_infos:
            batch.mtp_infos = MTPInfo()

        target_batch = self.batch_size_per_dp_rank
        main_next_tokens = main_next_tokens.to(self.device)
        accepted_num = accepted_num.to(self.device)
        infer_times = []

        if batch.is_prefill:
            context_ids, context_positions, context_hidden, request_slots = self._build_prefill_context(
                batch, prev_hidden_states.to(self.device))
            slot_next_tokens = torch.zeros(
                (target_batch, main_next_tokens.shape[1]),
                dtype=main_next_tokens.dtype,
                device=self.device,
            )
            for batch_idx, slot_idx in enumerate(request_slots):
                slot_next_tokens[slot_idx].copy_(main_next_tokens[batch_idx])
            prefill_inputs = {
                "input_ids": context_ids,
                "kv_len": context_positions,
                "target_hidden_positions": context_positions,
                "cache_data": None,
                "is_prefill": True,
            }
            with self._proposal_metadata(context_positions, is_prefill=True):
                _, infer_time = self._timed_propose(
                    prefill_inputs, slot_next_tokens, context_hidden)
            infer_times.append(infer_time)

            q_len = self.next_n + 1
            update_hidden = context_hidden.new_zeros(
                (target_batch, q_len, context_hidden.shape[-1]))
            update_positions = torch.full(
                (target_batch, q_len), -1, dtype=torch.long, device=self.device)
            last_indices = (batch.seq_lens.to(self.device) - 1).clamp_min(0)
            for request_idx, slot_idx in enumerate(request_slots):
                tail_len = min(int(batch.seq_lens[request_idx].item()), self.context_window)
                update_hidden[slot_idx, 0].copy_(context_hidden[slot_idx, tail_len - 1])
                update_positions[slot_idx, 0] = last_indices[request_idx]
            anchor_tokens = slot_next_tokens[:, :1]
        else:
            request_slots = self._get_decode_slots(batch)
            update_hidden, update_positions = self._build_decode_update(
                batch,
                request_slots,
                accepted_num,
                model_inputs_main,
                prev_hidden_states.to(self.device),
            )
            padded_main_tokens = self._pad_rows(main_next_tokens, target_batch)
            batch_anchor_tokens = torch.gather(
                padded_main_tokens,
                dim=1,
                index=self._pad_rows(accepted_num, target_batch, value=0).long()
                .clamp(0, self.next_n).view(-1, 1),
            )
            anchor_tokens = torch.zeros_like(batch_anchor_tokens)
            for batch_idx, slot_idx in enumerate(request_slots):
                anchor_tokens[slot_idx].copy_(batch_anchor_tokens[batch_idx])

        decode_inputs = {
            "input_ids": anchor_tokens,
            "kv_len": update_positions.max(dim=1).values.clamp_min(0),
            "target_hidden_positions": update_positions,
            "cache_data": None,
            "is_prefill": False,
        }
        with self._proposal_metadata(update_positions[:, :1], is_prefill=False):
            proposal, infer_time = self._timed_propose(
                decode_inputs, anchor_tokens, update_hidden)
        infer_times.append(infer_time)

        if warm_up and self.exe_mode == "npugraph_ex":
            logger.info("Warm-up [DSpark]: replaying the captured proposal graph...")
            with self._proposal_metadata(update_positions[:, :1], is_prefill=False):
                _, replay_time = self._timed_propose(
                    decode_inputs, anchor_tokens, update_hidden)
            infer_times.append(replay_time)
            self.assert_graph_ready(require_replay=True)

        actual_batch = len(batch.requests)
        spec_tokens = torch.stack(
            [proposal["spec_tokens"][slot_idx] for slot_idx in request_slots], dim=0)
        batch.mtp_infos.set_mtp_info(
            accepted_num=accepted_num[:actual_batch],
            spec_tokens=spec_tokens,
            is_prefill=False,
            draft_kv_advance=self.draft_kv_advance,
        )
        return infer_times
