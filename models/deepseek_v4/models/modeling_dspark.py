# coding=utf-8
# Adapted from
# https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-DSpark/tree/main
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# Copyright (c) 2023 DeepSeek. All rights reserved.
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

"""DeepSeek-V4 DSpark proposal model.

The target model supplies selected hidden states, DSpark proposes a token block,
and the target model verifies that block before the next proposal step.
"""

from typing import Dict, Iterable, Optional, Set, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_npu
from torch import nn
from transformers.utils import logging

from executor.core.config import CommManager, InferenceConfig
from executor.utils.forward_metadata import get_forward_metadata
from executor.utils.stream_utils import npu_stream_switch, record_event, record_stream, wait_event
from executor.model_loader.weight_utils import default_weight_loader
from module.fuse_moe_gmm import FusedMoEGMM
from module.linear import ColumnParallelLinear, ReplicatedLinear, VocabParallelEmbedding
from .configuration_deepseek import DeepseekV3Config
from .modeling_deepseek import Attention, DeepseekV3ForCausalLM, DeepseekV3MoE
from .modules import DeepseekV3RMSNorm
from .modules.registry import OpKernel

try:
    import ascend_ops as ops  # noqa: F401
except ImportError:
    ops = None

logger = logging.get_logger(__name__)

HADAMARD_SIZE = 128
MXFP8_GROUP_SIZE = 32


def _data_params(infer_config) -> Dict:
    if isinstance(infer_config, dict):
        return infer_config.get("data_config", {})
    return {"temperature": infer_config.data_config.temperature}


def _parallel_value(infer_config, key: str, default=None):
    if isinstance(infer_config, dict):
        return infer_config.get("parallel_config", {}).get(key, default)
    return getattr(infer_config.parallel_config, key, default)


def _get_group(comm_manager: Optional[CommManager], group_name: str, fallback: Optional[Dict] = None):
    if comm_manager is not None:
        return comm_manager.get_group(group_name)
    if fallback is not None:
        return fallback.get(group_name)
    return None


def _get_group_rank(comm_manager: Optional[CommManager], group_name: str, fallback: Optional[Dict] = None):
    group = _get_group(comm_manager, group_name, fallback)
    return dist.get_rank(group) if group is not None else 0


def _get_dspark_sas_op(name: str):
    """Resolve fused DSpark operators across supported installation namespaces."""
    for namespace in ("_ascend_dsv4", "_ascend_v4", "custom"):
        op_namespace = getattr(torch.ops, namespace, None)
        if op_namespace is not None and hasattr(op_namespace, name):
            return getattr(op_namespace, name)
    return getattr(torch.ops.custom, name)


def _dequant_dspark_wo_a_weight(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return (
        weight
        .unflatten(0, (-1, HADAMARD_SIZE))
        .unflatten(-1, (-1, HADAMARD_SIZE))
        .float()
        .mul(scale[:, None, :, None].float())
        .flatten(2, 3)
        .flatten(0, 1)
        .bfloat16()
    )


def _slice_rope_tensor(tensor: torch.Tensor, bsz: int, total_len: int, start: int, end: int):
    return tensor.view(bsz, total_len, *tensor.shape[1:])[:, start:end].flatten(0, 1).contiguous()


class DSparkAttention(Attention):
    """
    DSpark attention follows the official proposal cache contract:
    projected main-model hidden states write the verified-token/window KV,
    while draft tokens attend over that window plus the block-local KV.
    """
    def __init__(self, config: DeepseekV3Config, infer_config: InferenceConfig, layer_idx: Optional[int] = None,
                 prefix: Optional[str] = "", comm_manager: CommManager = None,
                 dspark_stage_idx: int = 0, **kwargs):
        super().__init__(config, infer_config, comm_manager, layer_idx, prefix, **kwargs)
        # This fixed-size ring cache belongs to the proposal model, not the
        # framework-managed target-model paged KV cache.
        self.register_buffer("dspark_kv_cache", None, persistent=False)
        self.wait_for_dspark_metadata = dspark_stage_idx == 0
        self.dspark_sparse_attn_ops = _get_dspark_sas_op("npu_sparse_attn_sharedkv")
        self.dspark_sparse_attn_metadata_ops = _get_dspark_sas_op("npu_sparse_attn_sharedkv_metadata")
        self._validate_fused_fa_contract()

    def _validate_fused_fa_contract(self):
        if self.num_heads_per_rank != 64 or self.head_dim != 512:
            raise ValueError("DSpark SparseAttnSharedKV requires 64 local heads and head_dim=512.")
        if self.window_size != 128:
            raise ValueError("DSpark SparseAttnSharedKV requires window_size=128.")
        if self.block_size % 16 != 0 or self.block_size > 1024:
            raise ValueError("DSpark SparseAttnSharedKV requires block_size aligned to 16 and no larger than 1024.")

    def _should_rebuild_dspark_kv_cache(self, bsz: int, device: torch.device, dtype: torch.dtype) -> bool:
        cache = self.dspark_kv_cache
        if cache is None:
            return True
        return cache.shape[0] < bsz or cache.device != device or cache.dtype != dtype

    def _ensure_dspark_kv_cache(self, bsz: int, device: torch.device, dtype: torch.dtype):
        if self._should_rebuild_dspark_kv_cache(bsz, device, dtype):
            cache_bsz = max(bsz, self.batch_size_per_rank)
            self.dspark_kv_cache = torch.zeros(
                cache_bsz, self.window_size, self.head_dim, dtype=dtype, device=device)
        return self.dspark_kv_cache

    def _write_dspark_cache(self, main_kv: torch.Tensor, positions: torch.Tensor):
        """Write eager/prefill KV into ring slots selected by absolute positions."""
        bsz, seqlen = main_kv.shape[:2]
        cache = self._ensure_dspark_kv_cache(bsz, main_kv.device, main_kv.dtype)

        positions = positions.to(device=main_kv.device, dtype=torch.long).reshape(bsz, seqlen)
        for batch_idx in range(bsz):
            valid = positions[batch_idx] >= 0
            if not bool(valid.any().item()):
                continue
            cur_pos = positions[batch_idx, valid]
            if cur_pos.numel() > self.window_size:
                cur_pos = cur_pos[-self.window_size:]
                valid_indices = valid.nonzero(as_tuple=False).flatten()[-self.window_size:]
            else:
                valid_indices = valid.nonzero(as_tuple=False).flatten()
            cache_indices = cur_pos.remainder(self.window_size)
            cache[batch_idx, cache_indices] = main_kv[batch_idx, valid_indices]

    def _write_dspark_cache_static(self, main_kv: torch.Tensor, cache_update_inputs: Tuple):
        """Update ring slots with static-shape weights inside the decode graph."""
        bsz = main_kv.shape[0]
        cache = self._ensure_dspark_kv_cache(bsz, main_kv.device, main_kv.dtype)
        cache_view = cache[:bsz]
        slot_weight, slot_has_update = cache_update_inputs
        updated_kv = (main_kv.unsqueeze(2) * slot_weight).sum(dim=1)
        cache_view.copy_(torch.where(slot_has_update.unsqueeze(-1), updated_kv, cache_view))

    @staticmethod
    def _merge_rope_tensors(main_tensor: torch.Tensor, draft_tensor: torch.Tensor, bsz: int):
        main_tensor = main_tensor.view(bsz, -1, *main_tensor.shape[1:])
        draft_tensor = draft_tensor.view(bsz, -1, *draft_tensor.shape[1:])
        return torch.cat([main_tensor, draft_tensor], dim=1).flatten(0, 1).contiguous()

    def _apply_c1a_rope(self, tensor: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        rope_input = tensor.flatten(0, 1).unsqueeze(2) if tensor.dim() == 4 \
            else tensor.view(-1, 1, 1, self.head_dim)
        torch.ops.custom.inplace_partial_rotary_mul(
            rope_input, cos, sin,
            rotary_mode="interleave",
            partial_slice=self.partial_slice,
        )
        return tensor

    def _project_dspark_kv(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        kv = self.wkv(x)
        kv = self.kv_norm(kv)
        return self._apply_c1a_rope(kv, cos, sin)

    def _project_dspark_q(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        qa = self.wq_a(x)
        qr, qr_scale = self.apply_norm_dynamic_quant(qa)
        q = self.wq_b(qr, dynamic_scale=qr_scale).unflatten(-1, (self.num_heads_per_rank, self.head_dim))
        q = q * torch.rsqrt(q.square().mean(-1, keepdim=True) + self.eps)
        return self._apply_c1a_rope(q, cos, sin)

    def _project_dspark_q_kv_multistream(
        self,
        x: torch.Tensor,
        main_x: torch.Tensor,
        attn_metadata: Dict,
    ):
        enable_multistream = self.enable_multi_streams and self.enable_npugraph_ex
        mla_stream = attn_metadata.get("mla_stream")
        rope_slices = attn_metadata["dspark_rope_slices"]
        main_cos, main_sin = rope_slices["main"]
        draft_cos, draft_sin = rope_slices["draft"]
        kv_input = torch.cat([main_x, x], dim=1)
        main_len = main_x.shape[1]

        # Keep Q projection on the current stream while main/draft KV projection
        # runs on the MLA stream. Both paths join before fused attention.
        qa = self.wq_a(x)
        record_stream(enable_multistream, kv_input, mla_stream)
        record_event(enable_multistream, self.mla_events, 0)
        cur_stream = torch.npu.current_stream()
        with npu_stream_switch(enable_multistream, mla_stream):
            wait_event(enable_multistream, self.mla_events, 0)
            kv = self.wkv(kv_input)
            kv = self.kv_norm(kv)
            kv_cos = self._merge_rope_tensors(main_cos, draft_cos, x.shape[0])
            kv_sin = self._merge_rope_tensors(main_sin, draft_sin, x.shape[0])
            kv = self._apply_c1a_rope(kv, kv_cos, kv_sin)
            main_kv, draft_kv = kv.split([main_len, x.shape[1]], dim=1)
            record_stream(enable_multistream, main_kv, cur_stream)
            record_stream(enable_multistream, draft_kv, cur_stream)
            record_event(enable_multistream, self.mla_events, 1)

        qr, qr_scale = self.apply_norm_dynamic_quant(qa)
        q = self.wq_b(qr, dynamic_scale=qr_scale).unflatten(-1, (self.num_heads_per_rank, self.head_dim))
        q = q * torch.rsqrt(q.square().mean(-1, keepdim=True) + self.eps)
        q = self._apply_c1a_rope(q, draft_cos, draft_sin)
        wait_event(enable_multistream, self.mla_events, 1)
        return main_kv, q, draft_kv

    def generate_dspark_fused_fa_metadata(self, attn_metadata: Dict):
        """Generate one metadata object shared by all DSpark proposal layers."""
        metadata_inputs = attn_metadata["dspark_fused_fa_inputs"]
        seqused_kv = metadata_inputs["seqused_kv"]
        metadata = self.dspark_sparse_attn_metadata_ops(
            num_heads_q=self.num_heads_per_rank,
            num_heads_kv=1,
            head_dim=self.head_dim,
            cu_seqlens_q=None,
            seqused_kv=seqused_kv,
            batch_size=metadata_inputs["batch_size"],
            max_seqlen_q=metadata_inputs["max_seqlen_q"],
            max_seqlen_kv=metadata_inputs["max_seqlen_kv"],
            cmp_ratio=1,
            ori_mask_mode=0,
            cmp_mask_mode=3,
            ori_win_left=self.window_size - 1,
            ori_win_right=0,
            layout_q="BSND",
            layout_kv="PA_BNBD",
            has_ori_kv=True,
            has_cmp_kv=False,
        )
        attn_metadata["dspark_fused_fa_metadata"] = (
            metadata_inputs["block_num_per_batch"],
            metadata_inputs["block_table"],
            seqused_kv,
            metadata,
        )

    def _dspark_fused_attention(self, q: torch.Tensor, context_kv: torch.Tensor,
                                draft_kv: torch.Tensor, attn_metadata: Dict):
        bsz, draft_len = q.shape[:2]
        total_tokens = context_kv.shape[1] + draft_len
        wait_event(
            self.enable_multi_streams and self.wait_for_dspark_metadata,
            attn_metadata.get("metadata_event"),
            1,
        )
        block_num_per_batch, block_table, seqused_kv, metadata = \
            attn_metadata["dspark_fused_fa_metadata"]
        padded_tokens = block_num_per_batch * self.block_size
        if not attn_metadata["dspark_use_main_context"]:
            # Pack every request's valid (possibly short) context directly
            # before its draft block. seqused_kv masks unused ring slots.
            ring_inputs = attn_metadata["dspark_ring_inputs"]
            context_kv = context_kv * ring_inputs["context_valid_mask"].unsqueeze(-1)
            kv = context_kv.new_zeros((bsz, total_tokens, self.head_dim))
            kv[:, :context_kv.shape[1]].copy_(context_kv)
            draft_start = attn_metadata["dspark_context_lengths"].to(torch.long).view(bsz, 1)
            draft_indices = draft_start + torch.arange(
                draft_len, device=draft_kv.device, dtype=torch.long).view(1, draft_len)
            kv.scatter_(
                1,
                draft_indices.unsqueeze(-1).expand(-1, -1, self.head_dim),
                draft_kv,
            )
        else:
            kv = torch.cat([context_kv, draft_kv], dim=1)
        # SparseAttnSharedKV consumes PA blocks, so pad only the physical KV
        # storage while seqused_kv keeps the logical token count unchanged.
        if padded_tokens > total_tokens:
            pad = draft_kv.new_zeros((bsz, padded_tokens - total_tokens, self.head_dim))
            kv = torch.cat([kv, pad], dim=1)
        kv = kv.view(bsz * block_num_per_batch, self.block_size, 1, self.head_dim).contiguous()

        return self.dspark_sparse_attn_ops(
            q=q,
            ori_kv=kv,
            cmp_kv=None,
            ori_sparse_indices=None,
            cmp_sparse_indices=None,
            ori_block_table=block_table,
            cmp_block_table=None,
            cu_seqlens_q=None,
            cu_seqlens_ori_kv=None,
            cu_seqlens_cmp_kv=None,
            seqused_q=None,
            seqused_kv=seqused_kv,
            sinks=self.attn_sink,
            metadata=metadata,
            softmax_scale=self.softmax_scale,
            cmp_ratio=1,
            ori_mask_mode=0,
            cmp_mask_mode=3,
            ori_win_left=self.window_size - 1,
            ori_win_right=0,
            layout_q="BSND",
            layout_kv="PA_BNBD",
            return_softmax_lse=False,
        )[0].to(q.dtype)

    def _dspark_attn_post_eager(self, attn_output: torch.Tensor, attn_metadata: Dict):
        if self.oproj_tp_size > 1:
            return self.attn_post(attn_output, attn_metadata, is_prefill=False)

        bsz, seq_len = attn_output.shape[:2]
        cos_sin = attn_metadata["cos_sin"]
        cos = cos_sin["c1a"][0] if self.compress_ratio == 1 else cos_sin["comp"][0]
        sin = cos_sin["c1a_neg_sin"] if self.compress_ratio == 1 else cos_sin["comp_neg_sin"]
        torch.ops.custom.inplace_partial_rotary_mul(
            attn_output.flatten(0, 1).unsqueeze(2),
            cos,
            sin,
            rotary_mode="interleave",
            partial_slice=self.partial_slice,
        )
        group_dim = self.num_heads_per_rank * self.head_dim // self.num_groups_per_rank
        attn_output = attn_output.view(bsz * seq_len, self.num_groups_per_rank, group_dim).to(torch.bfloat16)

        if self.mm_quant_mode == "w8a8mxfloat8" and hasattr(self.wo_a, "weight_scale"):
            attn_output, output_scale = torch_npu.npu_dynamic_mx_quant(
                attn_output, dst_type=torch.float8_e4m3fn)
            attn_output = torch_npu.npu_transpose_quant_batchmatmul(
                attn_output,
                self.wo_a.weight,
                dtype=torch.bfloat16,
                x1_scale=output_scale.view(torch.float8_e8m0fnu),
                x2_scale=self.wo_a.weight_scale.view(torch.float8_e8m0fnu),
                group_sizes=(0, 0, MXFP8_GROUP_SIZE),
                perm_x1=(1, 0, 2),
                perm_x2=(0, 1, 2),
                perm_y=(1, 0, 2),
            ).view(bsz, seq_len, -1)
        else:
            attn_output = torch_npu.npu_transpose_batchmatmul(
                attn_output,
                self.wo_a.weight,
                perm_x1=(1, 0, 2),
                perm_y=(1, 0, 2),
            ).view(bsz, seq_len, -1)
        return self.wo_b(attn_output)

    def _write_dspark_prefill_cache(self, main_kv: torch.Tensor):
        """Initialize the ring cache with the prompt tail in absolute-position order."""
        bsz, seqlen = main_kv.shape[:2]
        cache = self._ensure_dspark_kv_cache(bsz, main_kv.device, main_kv.dtype)
        cache[:bsz].zero_()
        if seqlen <= self.window_size:
            cache[:bsz, :seqlen] = main_kv
        else:
            cutoff = seqlen % self.window_size
            tail = main_kv[:, -self.window_size:]
            cache[:bsz, cutoff:self.window_size], cache[:bsz, :cutoff] = \
                tail.split([self.window_size - cutoff, cutoff], dim=1)

    def _draft_attn_metadata(self, attn_metadata: Dict):
        rope_slices = attn_metadata["dspark_rope_slices"]
        draft_metadata = dict(attn_metadata)
        draft_metadata["cos_sin"] = {
            "c1a": rope_slices["draft"],
            "c1a_neg_sin": rope_slices["draft_neg_sin"],
        }
        return draft_metadata

    def forward(
        self,
        x: torch.Tensor,
        main_x: torch.Tensor,
        attn_metadata: Optional[Dict] = None,
        **kwargs,
    ):
        is_prefill = kwargs.get("is_prefill", True)
        target_hidden_positions = kwargs.get("target_hidden_positions")
        bsz = main_x.shape[0]
        cos_sin = attn_metadata["cos_sin"]
        if is_prefill:
            # Prefill only seeds the proposal cache; token proposals start in decode.
            cos, sin = cos_sin["c1a"]
            main_kv = self._project_dspark_kv(main_x, cos, sin)
            position_ids = attn_metadata.get("position_ids")
            if position_ids is None:
                self._write_dspark_prefill_cache(main_kv)
            else:
                cache_positions = position_ids
                if target_hidden_positions is not None:
                    cache_positions = target_hidden_positions.to(
                        device=main_kv.device, dtype=torch.int32).reshape(bsz, -1)
                cache = self._ensure_dspark_kv_cache(bsz, main_kv.device, main_kv.dtype)
                valid_rows = (cache_positions[:, :main_kv.shape[1]] >= 0).any(dim=1)
                cache[:bsz].masked_fill_(valid_rows.view(-1, 1, 1), 0)
                self._write_dspark_cache(main_kv, cache_positions[:, :main_kv.shape[1]])
            return x

        rope_slices = attn_metadata["dspark_rope_slices"]
        main_cos, main_sin = rope_slices["main"]
        draft_cos, draft_sin = rope_slices["draft"]

        enable_projection_multistream = self.enable_multi_streams and self.enable_npugraph_ex
        if enable_projection_multistream:
            main_kv, q, draft_kv = self._project_dspark_q_kv_multistream(
                x,
                main_x,
                attn_metadata,
            )
        else:
            main_kv = self._project_dspark_kv(main_x, main_cos, main_sin)
            q = self._project_dspark_q(x, draft_cos, draft_sin)
            draft_kv = self._project_dspark_kv(x, draft_cos, draft_sin)

        if not attn_metadata["dspark_use_main_context"]:
            # Normal decode updates and gathers the rolling context window.
            ring_inputs = attn_metadata["dspark_ring_inputs"]
            self._write_dspark_cache_static(main_kv, ring_inputs["cache_update"])
            cache = self._ensure_dspark_kv_cache(bsz, draft_kv.device, draft_kv.dtype)
            gather_idx = ring_inputs["window_cache_idx"].unsqueeze(-1).expand(-1, -1, self.head_dim)
            context_kv = torch.gather(cache[:bsz], 1, gather_idx)
        else:
            # A caller-provided context is already windowed and can be consumed
            # directly without another ring-cache update and gather.
            context_kv = main_kv

        if q.dtype not in (torch.bfloat16, torch.float16):
            raise TypeError(f"DSpark SparseAttnSharedKV does not support query dtype {q.dtype}.")
        attn_output = self._dspark_fused_attention(q, context_kv, draft_kv, attn_metadata)

        output = self._dspark_attn_post_eager(
            attn_output,
            self._draft_attn_metadata(attn_metadata),
        )
        return output


class DSparkMarkovHead(nn.Module):
    """Add a token-conditioned low-rank vocabulary bias to each proposal step.

    Embedding and vocabulary projections follow the model TP groups so the
    returned logits retain the full-vocabulary layout expected by sampling.
    """

    def __init__(
        self,
        config: DeepseekV3Config,
        infer_config: InferenceConfig,
        prefix: str,
        comm_manager: CommManager = None,
        hccl_comm_dict=None,
    ):
        super().__init__()
        self.comm_manager = comm_manager
        self.hccl_comm_dict = hccl_comm_dict
        self.embed_tp_size = _parallel_value(infer_config, "embed_tp_size", 1)
        self.lmhead_tp_size = _parallel_value(infer_config, "lmhead_tp_size", self.embed_tp_size)
        world_size = _parallel_value(infer_config, "world_size", 1)
        attn_tp_size = _parallel_value(infer_config, "attn_tp_size", 1)
        self.attn_dp_size = _parallel_value(
            infer_config, "attn_dp_size", world_size // attn_tp_size
        )
        self.vocab_size = config.vocab_size
        self.vocab_size_per_rank = self.vocab_size // self.embed_tp_size
        self.global_rank = _parallel_value(infer_config, "global_rank", 0)
        self.markov_w1 = VocabParallelEmbedding(
            config.vocab_size,
            config.dspark_markov_rank,
            config.pad_token_id,
            torch.bfloat16,
            tp_size=self.embed_tp_size,
            tp_rank=_get_group_rank(comm_manager, "embed_tp_group", hccl_comm_dict) if self.embed_tp_size > 1 else 0,
        )
        self.markov_w2 = ColumnParallelLinear(
            config.dspark_markov_rank,
            config.vocab_size,
            bias=False,
            params_dtype=torch.float32,
            quant_config=None,
            tp_size=self.lmhead_tp_size,
            tp_rank=_get_group_rank(comm_manager, "lmhead_tp_group", hccl_comm_dict) if self.lmhead_tp_size > 1 else 0,
            prefix=f"{prefix}.markov_w2",
        )

    def forward(self, token_ids: torch.Tensor):
        if self.embed_tp_size > 1:
            new_token_ids = token_ids - (self.global_rank % self.embed_tp_size) * self.vocab_size_per_rank
            mask = (new_token_ids >= 0) & (new_token_ids < self.vocab_size_per_rank)
            markov_embed = self.markov_w1(new_token_ids * mask) * mask.unsqueeze(-1)
            dist.all_reduce(markov_embed, group=_get_group(self.comm_manager, "embed_tp_group", self.hccl_comm_dict))
        else:
            markov_embed = self.markov_w1(token_ids)

        if self.attn_dp_size == 1 or self.lmhead_tp_size == 1:
            markov_hidden = markov_embed
        else:
            markov_hidden = torch.empty_like(markov_embed).repeat(self.lmhead_tp_size, 1)
            dist.all_gather_into_tensor(
                markov_hidden,
                markov_embed,
                group=_get_group(self.comm_manager, "lmhead_tp_group", self.hccl_comm_dict),
            )

        logits = self.markov_w2(markov_hidden.float())
        if self.lmhead_tp_size > 1:
            if self.attn_dp_size == 1:
                gathered_logits = torch.empty_like(logits).repeat(self.lmhead_tp_size, 1)
                dist.all_gather_into_tensor(
                    gathered_logits,
                    logits,
                    group=_get_group(self.comm_manager, "lmhead_tp_group", self.hccl_comm_dict),
                )
            else:
                gathered_logits = torch.empty_like(logits).view(-1)
                dist.all_to_all_single(
                    gathered_logits,
                    logits.view(-1),
                    group=_get_group(self.comm_manager, "lmhead_tp_group", self.hccl_comm_dict),
                )
            logits = gathered_logits.reshape(
                self.lmhead_tp_size, markov_embed.shape[0], -1
            ).permute(1, 0, 2).reshape(markov_embed.shape[0], self.vocab_size)
        return logits, markov_embed


class DSparkConfidenceHead(nn.Module):
    """Score the contiguous proposal prefix used by confidence-based truncation."""

    def __init__(self, input_dim: int, prefix: str):
        super().__init__()
        self.proj = ReplicatedLinear(
            input_dim,
            1,
            bias=False,
            params_dtype=torch.float32,
            quant_config=None,
            prefix=f"{prefix}.proj",
        )

    def forward(self, hidden: torch.Tensor, markov_embed: torch.Tensor):
        hidden = torch.cat([hidden, markov_embed], dim=-1)
        return self.proj(hidden.float()).squeeze(-1)


class DeepseekV3ModelDSparkLayer(nn.Module):
    """One DSpark proposal block: HC attention, HC MoE, and optional output heads."""

    def __init__(self, config: DeepseekV3Config, infer_config: InferenceConfig, stage_idx: int, **kwargs):
        super().__init__()
        self.config = config
        self.infer_config = infer_config
        self.stage_idx = stage_idx
        self.prefix = f"mtp.{stage_idx}"
        self.hidden_size = config.hidden_size
        self.hc_mult = config.hc_mult
        self.hc_sinkhorn_iters = config.hc_sinkhorn_iters
        self.hc_eps = config.hc_eps
        self.norm_eps = config.rms_norm_eps
        self.dspark_num_layers = config.dspark_num_layers
        self.dspark_block_size = config.dspark_block_size
        self.dspark_markov_rank = config.dspark_markov_rank

        layer_idx = config.num_hidden_layers + stage_idx
        child_kwargs = {k: v for k, v in kwargs.items() if k != "comm_manager"}
        self.attn = DSparkAttention(
            config=config,
            infer_config=self.infer_config,
            comm_manager=kwargs.get("comm_manager"),
            layer_idx=layer_idx,
            prefix=f"{self.prefix}.attn",
            dspark_stage_idx=stage_idx,
            **child_kwargs,
        )
        self.ffn = DeepseekV3MoE(
            config,
            self.infer_config,
            comm_manager=kwargs.get("comm_manager"),
            prefix=f"{self.prefix}.ffn",
            layer_idx=layer_idx,
            **child_kwargs,
        )
        self.attn_norm = DeepseekV3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.ffn_norm = DeepseekV3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        mix_hc = (2 + self.hc_mult) * self.hc_mult
        hc_dim = self.hc_mult * config.hidden_size
        origin_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float32)
        self.hc_attn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim))
        self.hc_ffn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim))
        self.hc_attn_base = nn.Parameter(torch.empty(mix_hc))
        self.hc_ffn_base = nn.Parameter(torch.empty(mix_hc))
        self.hc_attn_scale = nn.Parameter(torch.empty(3))
        self.hc_ffn_scale = nn.Parameter(torch.empty(3))
        torch.set_default_dtype(origin_dtype)

        # Only the first block projects the target hidden states shared by all
        # proposal blocks. Output heads are owned by the final block.
        if stage_idx == 0:
            target_layer_num = len(config.dspark_target_layer_ids)
            self.main_proj = ReplicatedLinear(
                config.hidden_size * target_layer_num,
                config.hidden_size,
                bias=False,
                quant_config=config.quant_config,
                prefix=f"{self.prefix}.main_proj",
            )
            self.main_norm = DeepseekV3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        if stage_idx == self.dspark_num_layers - 1:
            self.norm = DeepseekV3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.markov_head = DSparkMarkovHead(
                config, self.infer_config, prefix=f"{self.prefix}.markov_head",
                comm_manager=kwargs.get("comm_manager"),
                hccl_comm_dict=kwargs.get("hccl_comm_dict"))
            self.confidence_head = DSparkConfidenceHead(
                config.hidden_size + self.dspark_markov_rank,
                prefix=f"{self.prefix}.confidence_head",
            )
            origin_dtype = torch.get_default_dtype()
            torch.set_default_dtype(torch.float32)
            self.hc_head_fn = nn.Parameter(torch.empty(self.hc_mult, hc_dim))
            self.hc_head_base = nn.Parameter(torch.empty(self.hc_mult))
            self.hc_head_scale = nn.Parameter(torch.empty(1))
            torch.set_default_dtype(origin_dtype)

    def project_main_hidden(self, main_hidden: torch.Tensor):
        if self.stage_idx != 0:
            raise ValueError("Only the first DSpark block owns main_proj/main_norm.")
        return self.main_norm(self.main_proj(main_hidden))

    def prefill_main_cache(self, main_x: torch.Tensor,
                           attn_metadata: Optional[Dict] = None,
                           cache_data: Optional[Tuple[Dict]] = None,
                           target_hidden_positions: Optional[torch.Tensor] = None):
        self.attn(
            x=main_x,
            main_x=main_x,
            attn_metadata=attn_metadata,
            cache_data=cache_data,
            is_prefill=True,
            target_hidden_positions=target_hidden_positions,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        main_x: torch.Tensor,
        attn_metadata: Optional[Dict] = None,
        **kwargs,
    ):
        cache_data = kwargs.get("cache_data")
        cur_topk_list = kwargs.get("cur_topk_list")
        input_ids = kwargs.get("input_ids")

        # Apply the HC mixture around proposal attention.
        residual = hidden_states
        hidden_states, post, comb = OpKernel.hc_pre(
            hidden_states, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base,
            self.hc_mult, self.hc_sinkhorn_iters, self.norm_eps, self.hc_eps)
        hidden_states = self.attn_norm(hidden_states)
        hidden_states = self.attn(
            x=hidden_states,
            main_x=main_x,
            attn_metadata=attn_metadata,
            cache_data=cache_data,
            is_prefill=False,
        )
        hidden_states = OpKernel.hc_post(hidden_states, residual, post, comb)

        # Apply the same HC residual pattern around the proposal MoE.
        residual = hidden_states
        hidden_states, post, comb = OpKernel.hc_pre(
            hidden_states, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base,
            self.hc_mult, self.hc_sinkhorn_iters, self.norm_eps, self.hc_eps)
        hidden_states = self.ffn_norm(hidden_states)
        ffn_output_shape = hidden_states.shape
        hidden_states = self.ffn(
            hidden_states.reshape(-1, hidden_states.shape[-1]),
            is_prefill=False,
            cur_topk_list=cur_topk_list,
            input_ids=input_ids,
            shared_expert_stream=attn_metadata.get('shared_expert_stream', None),
        )
        hidden_states = hidden_states.reshape(*ffn_output_shape[:-1], hidden_states.shape[-1])
        hidden_states = OpKernel.hc_post(hidden_states, residual, post, comb)
        return hidden_states

    def forward_head_hidden(
        self,
        hidden_states: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return pre-norm confidence features and normalized LM features."""
        hidden_states = hidden_states.flatten(2).float()
        rsqrt = torch.rsqrt(hidden_states.square().mean(-1, keepdim=True) + self.norm_eps)
        mixes = F.linear(hidden_states, self.hc_head_fn) * rsqrt
        pre = torch.sigmoid(mixes * self.hc_head_scale + self.hc_head_base) + self.hc_eps
        hidden_states = torch.sum(pre.unsqueeze(-1) * hidden_states.view(
            hidden_states.shape[0], hidden_states.shape[1], self.hc_mult, self.config.hidden_size), dim=2)
        confidence_hidden = hidden_states.to(torch.bfloat16)
        # Official DSpark feeds pre-norm HC output to the confidence head, while
        # the shared LM head consumes the normalized representation.
        lm_hidden = self.norm(confidence_hidden)
        return confidence_hidden, lm_hidden

    def forward_dspark_head(
        self,
        logits: torch.Tensor,
        confidence_hidden: torch.Tensor,
        input_ids: torch.Tensor,
        dspark_model: "DeepseekV3ModelDSpark",
        sample_noise: Optional[torch.Tensor] = None,
    ):
        """Generate the block autoregressively with Markov bias and confidence."""
        output_ids = input_ids.new_empty(input_ids.size(0), self.dspark_block_size + 1)
        output_ids[:, 0] = input_ids
        markov_embeds = []
        for idx in range(self.dspark_block_size):
            logits_bias, markov_embed = self.markov_head(output_ids[:, idx])
            logits[:, idx].add_(logits_bias.float())
            markov_embeds.append(markov_embed)
            step_noise = None if sample_noise is None else sample_noise[:, idx]
            output_ids[:, idx + 1] = dspark_model.sample(
                logits[:, idx], temperature=dspark_model.temperature, sample_noise=step_noise)
        markov_embed = torch.stack(markov_embeds, dim=1)
        confidence = self.confidence_head(confidence_hidden, markov_embed)
        return output_ids, confidence


class DeepseekV3ModelDSpark(DeepseekV3ForCausalLM):
    """
    DSpark proposal model entry.

    The infer pipeline calls ``propose`` after the main model produces verified
    hidden states. DSpark uses a block-level speculative head, which requires
    dedicated attention/cache kernels and DSpark weight mapping. Those kernels
    are intentionally not emulated with the existing token-by-token MTP path.
    """

    @staticmethod
    def create_draft_worker(infer_config: InferenceConfig, device):
        from executor.core.model_worker.draft_worker import DraftWorker

        return DraftWorker(infer_config, device)

    @staticmethod
    def update_model_cfg(config, infer_config: InferenceConfig):
        compress_ratios = getattr(config, "compress_ratios", None)
        if compress_ratios is None:
            raise ValueError("DSpark requires compress_ratios in the checkpoint config.")
        derived_num_layers = len(compress_ratios) - int(config.num_hidden_layers)
        configured_num_layers = getattr(config, "dspark_num_layers", None)
        if configured_num_layers is None:
            configured_num_layers = derived_num_layers
        configured_num_layers = int(configured_num_layers)
        if configured_num_layers <= 0 or configured_num_layers != derived_num_layers:
            raise ValueError(
                "Invalid DSpark stage count: "
                f"configured={configured_num_layers}, derived={derived_num_layers}"
            )
        config.dspark_num_layers = configured_num_layers
        DeepseekV3ForCausalLM.update_model_cfg(config, infer_config)

    def __init__(self, config: DeepseekV3Config, infer_config: InferenceConfig, **kwargs):
        super().__init__(config, infer_config, is_mtp=True, comm_manager=kwargs.get("comm_manager"))
        self.dspark_block_size = config.dspark_block_size
        self.dspark_target_layer_ids = config.dspark_target_layer_ids
        self.dspark_noise_token_id = config.dspark_noise_token_id
        self.dspark_markov_rank = config.dspark_markov_rank
        self.dspark_num_layers = config.dspark_num_layers
        self.temperature = _data_params(infer_config).get("temperature", 1.0)
        self.ignore_share_weight = True

        # Reused from the main model after runner initialization.
        self.embed_tokens = None
        self.lm_head = None
        self.rotary_emb = None
        self.compiled_forward_spec_decode = None

        dspark_kwargs = {
            **kwargs,
            "global_rank": self.global_rank,
            "is_mtp": True,
            "comm_manager": self.comm_manager,
        }
        self.mtp = nn.ModuleList([
            DeepseekV3ModelDSparkLayer(config, infer_config, stage_idx, **dspark_kwargs)
            for stage_idx in range(self.dspark_num_layers)
        ])

    def check_model_settings(self):
        super().check_model_settings()
        if self.infer_config.model_config.speculative_method != "dspark":
            raise ValueError("DeepseekV3ModelDSpark requires speculative_method='dspark'.")
        if self.infer_config.model_config.next_n != self.dspark_block_size:
            raise ValueError(
                "DSpark next_n must match the checkpoint block size: "
                f"next_n={self.infer_config.model_config.next_n}, "
                f"dspark_block_size={self.dspark_block_size}"
            )
        if self.infer_config.parallel_config.cp_size != 1:
            raise NotImplementedError("DSpark speculative decoding does not support context parallel prefill yet.")
        if self.infer_config.disagg_config.disaggregation_mode != "NONE":
            raise NotImplementedError("DSpark speculative decoding currently supports offline inference only.")
        if (
            self.infer_config.model_config.exe_mode == "npugraph_ex"
            and self.infer_config.model_config.enable_dynamic_graph
        ):
            raise ValueError(
                "DSpark npugraph_ex decode uses a fixed-shape capture contract; "
                "set enable_dynamic_graph=False."
            )
        target_layer_ids = list(self.dspark_target_layer_ids)
        if not target_layer_ids or len(set(target_layer_ids)) != len(target_layer_ids):
            raise ValueError(f"Invalid dspark_target_layer_ids={target_layer_ids}")
        if min(target_layer_ids) < 0 or max(target_layer_ids) >= self.config.num_hidden_layers:
            raise ValueError(
                f"dspark_target_layer_ids={target_layer_ids} must be within "
                f"[0, {self.config.num_hidden_layers - 1}]"
            )

    def get_cache_info(self):
        # DSpark owns fixed-size per-layer ring buffers and must not expose the
        # unused inherited MTP layer as framework-managed target KV cache.
        return None

    def prepare_inputs_for_generation(self, input_ids, **kwargs):
        cache_data = kwargs.get("cache_data")
        is_prefill = kwargs.get("is_prefill")
        kv_len = kwargs.get("kv_len")
        prev_hidden_states = kwargs.get("prev_hidden_states")
        batch_size, seq_len = input_ids.size()
        input_ids = input_ids.contiguous().reshape(-1).to(torch.int32)
        if kv_len is None:
            kv_len = get_forward_metadata().kv_len
        if kv_len is not None:
            kv_len = kv_len.to(device=input_ids.device, dtype=torch.long).reshape(batch_size, -1)
            if kv_len.shape[1] == seq_len:
                position_ids = kv_len.reshape(-1)
            else:
                start = kv_len[:, :1] - seq_len + 1
                offsets = torch.arange(seq_len, device=input_ids.device, dtype=torch.long).view(1, seq_len)
                position_ids = (start + offsets).clamp_min(0).reshape(-1)
        else:
            position_ids = torch.arange(seq_len, device=input_ids.device, dtype=torch.long).repeat(batch_size)

        model_inputs = {
            "input_ids": input_ids,
            "position_ids": position_ids,
            "forward_metadata": get_forward_metadata(),
            "prev_hidden_states": prev_hidden_states,
        }
        model_inputs = self.preprocess_model_inputs(
            model_inputs,
            is_prefill=bool(is_prefill),
            is_mtp=True,
        )
        model_inputs["cache_data"] = cache_data
        if not is_prefill and kv_len is not None:
            attn_metadata = model_inputs.get("attn_metadata")
            if attn_metadata is None:
                raise KeyError("attn_metadata")
            self._override_dspark_decode_attn_metadata(
                attn_metadata,
                kv_len,
                batch_size,
                input_ids.device,
            )
        return model_inputs

    def _override_dspark_decode_attn_metadata(
        self,
        attn_metadata: Dict,
        kv_len: torch.Tensor,
        batch_size: int,
        device: torch.device,
    ) -> None:
        """Build DSpark proposal metadata independently from main decode metadata.

        The framework decode metadata describes the current target-model query
        token. DSpark proposes a full block, so its attention metadata must keep
        the block-level q/k lengths used by the draft attention and lm-head
        postprocess path.
        """
        proposal_len = int(self.dspark_block_size) + 1
        kv_len = kv_len.to(device=device, dtype=torch.long).reshape(batch_size, -1)
        if kv_len.shape[1] >= proposal_len:
            position_ids = kv_len[:, :proposal_len]
        else:
            start = (kv_len[:, -1:] - 1).clamp_min(0)
            offsets = torch.arange(proposal_len, device=device, dtype=torch.long).view(1, proposal_len)
            position_ids = start + offsets

        seq_used_q = torch.full((batch_size,), proposal_len, device=device, dtype=torch.int32)
        actual_seq_q = torch.cumsum(seq_used_q, dim=0)
        cu_seq_lens_q = torch.cat([torch.zeros_like(actual_seq_q[:1]), actual_seq_q], dim=0)
        attn_metadata.update({
            "position_ids": position_ids.to(torch.int32),
            "kv_len": (position_ids + 1).to(torch.int32),
            "start_pos": position_ids[:, 0].to(torch.int32),
            "actual_seq_q": actual_seq_q.to(torch.int32),
            "actual_seq_k": (position_ids[:, -1] + 1).to(torch.int32),
            "cu_seq_lens_q": cu_seq_lens_q.to(torch.int32),
            "seq_used_q": seq_used_q,
        })

    def _prepare_dspark_decode_shared_inputs(
        self,
        attn_metadata: Dict,
        target_hidden_positions: Optional[torch.Tensor],
        target_hidden_states: torch.Tensor,
    ) -> None:
        """Prepare dynamic inputs once for all proposal layers.

        This builds absolute positions, graph-safe ring updates, and fused-FA
        layout metadata before entering the compiled decode forward.
        """
        batch_size, main_len = target_hidden_states.shape[:2]
        device = target_hidden_states.device
        dtype = target_hidden_states.dtype
        draft_len = int(self.dspark_block_size)
        # Explicit positions identify valid incremental updates (including
        # -1 padding). Normal executor decode still uses the private ring cache.
        use_main_context = False
        attn_metadata["dspark_use_main_context"] = use_main_context
        explicit_main_positions = None
        if target_hidden_positions is not None:
            explicit_main_positions = target_hidden_positions.to(
                device=device, dtype=torch.long).reshape(batch_size, main_len)
            valid_main_positions = torch.where(
                explicit_main_positions >= 0,
                explicit_main_positions,
                torch.zeros_like(explicit_main_positions),
            )
            last_context_pos = explicit_main_positions.max(dim=1).values
            draft_offsets = torch.arange(
                self.dspark_block_size,
                device=device,
                dtype=torch.long,
            ).view(1, self.dspark_block_size)
            draft_positions = last_context_pos.view(batch_size, 1) + 1 + draft_offsets
            position_ids = torch.cat([valid_main_positions, draft_positions], dim=1).to(torch.int32)
            attn_metadata["position_ids"] = position_ids
            attn_metadata["kv_len"] = position_ids + 1
            attn_metadata["start_pos"] = draft_positions[:, 0].to(torch.int32)

        first_attn = self.mtp[0].attn
        positions = attn_metadata["position_ids"].to(
            device=device, dtype=torch.long).reshape(batch_size, -1)
        total_len = main_len + draft_len
        if positions.shape[1] < total_len:
            base = attn_metadata["start_pos"].to(device=device, dtype=torch.long).reshape(batch_size, 1)
            offsets = torch.arange(total_len, device=device, dtype=torch.long).view(1, total_len)
            positions = base + offsets
        else:
            positions = positions[:, :total_len]
        main_positions = (
            explicit_main_positions
            if explicit_main_positions is not None
            else positions[:, :main_len]
        )
        draft_positions = positions[:, main_len:total_len]
        attn_metadata["dspark_last_position"] = positions[:, -1].to(torch.int32)

        if not use_main_context:
            valid = main_positions >= 0
            safe_positions = torch.where(valid, main_positions, torch.zeros_like(main_positions))
            cache_idx = safe_positions.remainder(first_attn.window_size)
            cache_slots = torch.arange(
                first_attn.window_size, device=device, dtype=torch.long).view(1, 1, -1)
            slot_match = valid.unsqueeze(-1) & (cache_idx.unsqueeze(-1) == cache_slots)
            slot_has_update = slot_match.any(dim=1)
            slot_weight = slot_match.to(dtype).unsqueeze(-1)

            block_start = draft_positions[:, :1]
            context_lengths = torch.clamp(
                block_start, min=0, max=first_attn.window_size).reshape(-1)
            context_start = block_start - context_lengths.view(-1, 1)
            window_offsets = torch.arange(
                first_attn.window_size, device=device, dtype=torch.long).view(1, -1)
            window_cache_idx = (context_start + window_offsets).remainder(first_attn.window_size)
            attn_metadata["dspark_ring_inputs"] = {
                "cache_update": (slot_weight, slot_has_update),
                "window_cache_idx": window_cache_idx,
                "context_valid_mask": window_offsets < context_lengths.view(-1, 1),
            }
            attn_metadata["dspark_context_lengths"] = context_lengths

        context_len = main_len if use_main_context else int(first_attn.window_size)
        total_tokens = context_len + draft_len
        block_num_per_batch = (total_tokens + first_attn.block_size - 1) // first_attn.block_size
        block_table = torch.arange(
            batch_size * block_num_per_batch,
            device=device,
            dtype=torch.int32,
        ).view(batch_size, block_num_per_batch)
        if use_main_context:
            seqused_kv = torch.full(
                (batch_size,), total_tokens, device=device, dtype=torch.int32)
        else:
            seqused_kv = (
                attn_metadata["dspark_context_lengths"] + draft_len
            ).to(torch.int32)
        attn_metadata["dspark_fused_fa_inputs"] = {
            "batch_size": batch_size,
            "max_seqlen_q": draft_len,
            "max_seqlen_kv": total_tokens,
            "block_num_per_batch": block_num_per_batch,
            "block_table": block_table,
            "seqused_kv": seqused_kv,
        }

    def sample(self, logits: torch.Tensor, temperature: float = 1.0,
               sample_noise: Optional[torch.Tensor] = None):
        if temperature > 0:
            logits = logits / max(temperature, 1e-5)
            probs = torch.softmax(logits, dim=-1, dtype=torch.float32)
            if sample_noise is None:
                sample_noise = torch.empty_like(probs).exponential_()
            return probs.div_(sample_noise).argmax(dim=-1)
        return torch.argmax(logits, dim=-1)

    def forward_spec_decode_graph(self, input_ids: torch.LongTensor, main_hidden: torch.Tensor, **kwargs):
        spec_tokens, logits, confidence, kv_len, kv_len_cached = \
            self._forward_spec_decode_impl(input_ids, main_hidden, kwargs)
        return spec_tokens, logits, confidence, kv_len, kv_len_cached

    def forward_spec(self, input_ids: torch.LongTensor, main_hidden: torch.Tensor, **kwargs):
        attn_metadata = kwargs.get("attn_metadata")
        cache_data = kwargs.get("cache_data")
        is_prefill = kwargs.get("is_prefill", False)
        target_hidden_positions = kwargs.get("target_hidden_positions")
        # DSparkAttention uses its own proposal cache and does not consume the
        # target model's sparse-attention kernel metadata. Reuse only the
        # position/RoPE fields needed to build draft attention inputs.

        if is_prefill:
            main_x = self.mtp[0].project_main_hidden(main_hidden)
            prefill_attn_metadata = dict(attn_metadata)
            prefill_positions = target_hidden_positions
            if prefill_positions is not None:
                prefill_positions = prefill_positions.to(device=main_x.device, dtype=torch.int32).reshape(
                    main_x.shape[0], -1)[:, :main_x.shape[1]]
                prefill_kv_len = (prefill_positions.max(dim=1).values + 1).clamp_min(0).to(torch.int32)
                safe_prefill_positions = torch.where(
                    prefill_positions >= 0,
                    prefill_positions,
                    torch.zeros_like(prefill_positions),
                )
                prefill_attn_metadata["position_ids"] = safe_prefill_positions
                prefill_attn_metadata["kv_len"] = safe_prefill_positions + 1
                prefill_attn_metadata["start_pos"] = safe_prefill_positions[:, 0].to(torch.int32)
            else:
                prefill_kv_len = attn_metadata["kv_len"]
            cos_sin = self.model.generate_cos_sin(prefill_attn_metadata, main_x, is_mtp=True)
            prefill_attn_metadata.update({'cos_sin': cos_sin})
            for block in self.mtp:
                block.prefill_main_cache(
                    main_x,
                    attn_metadata=prefill_attn_metadata,
                    cache_data=cache_data,
                    target_hidden_positions=prefill_positions,
                )
            return {
                "cache_data": cache_data,
                "kv_len": prefill_kv_len,
                "kv_len_cached": prefill_kv_len,
                "spec_tokens": input_ids.new_empty(input_ids.shape[0], 0),
            }

        spec_tokens, logits, confidence, kv_len, kv_len_cached = \
            self._forward_spec_decode_impl(input_ids, main_hidden, kwargs)
        return {
            "spec_tokens": spec_tokens,
            "logits": logits,
            "confidence": confidence,
            "cache_data": cache_data,
            "kv_len": kv_len,
            "kv_len_cached": kv_len_cached,
        }

    def _forward_spec_decode_impl(
        self,
        input_ids: torch.LongTensor,
        main_hidden: torch.Tensor,
        decode_inputs: Dict,
    ):
        attn_metadata = decode_inputs.get("attn_metadata")
        cache_data = decode_inputs.get("cache_data")
        main_next_tokens = decode_inputs.get("main_next_tokens")
        cur_topk_list = decode_inputs.get("cur_topk_list")
        sample_noise = decode_inputs.get("sample_noise")
        is_prefill = False
        if main_next_tokens is None:
            main_next_tokens = input_ids[:, -1:]
        input_ids = main_next_tokens[:, :1].reshape(-1)
        batch_size = input_ids.shape[0]
        draft_input_ids = input_ids.new_full(
            (batch_size, self.dspark_block_size), self.dspark_noise_token_id)
        draft_input_ids[:, 0] = input_ids

        draft_attn_metadata = dict(attn_metadata)
        # Metadata runs independently and is consumed only when the first
        # proposal attention reaches its fused FA call.
        enable_metadata_stream = self.enable_multi_streams
        record_event(enable_metadata_stream, draft_attn_metadata.get("metadata_event"), 0)
        with npu_stream_switch(
            enable_metadata_stream,
            draft_attn_metadata.get("metadata_stream"),
        ):
            wait_event(enable_metadata_stream, draft_attn_metadata.get("metadata_event"), 0)
            self.mtp[0].attn.generate_dspark_fused_fa_metadata(draft_attn_metadata)
            record_event(enable_metadata_stream, draft_attn_metadata.get("metadata_event"), 1)

        main_x = self.mtp[0].project_main_hidden(main_hidden)
        hidden_states = self.model.calc_input_embeddings(draft_input_ids, is_prefill)

        # RoPE is shared by all DSpark layers and is generated once before the layer loop.
        cos_sin = self.model.generate_cos_sin(
            draft_attn_metadata,
            torch.cat([main_x, hidden_states], dim=1),
            is_mtp=True,
        )
        draft_attn_metadata["cos_sin"] = cos_sin
        main_len = main_x.shape[1]
        draft_len = hidden_states.shape[1]
        total_len = main_len + draft_len
        main_cos = _slice_rope_tensor(cos_sin["c1a"][0], batch_size, total_len, 0, main_len)
        main_sin = _slice_rope_tensor(cos_sin["c1a"][1], batch_size, total_len, 0, main_len)
        draft_cos = _slice_rope_tensor(cos_sin["c1a"][0], batch_size, total_len, main_len, total_len)
        draft_sin = _slice_rope_tensor(cos_sin["c1a"][1], batch_size, total_len, main_len, total_len)
        draft_neg_sin = _slice_rope_tensor(
            cos_sin["c1a_neg_sin"], batch_size, total_len, main_len, total_len)
        draft_attn_metadata["dspark_rope_slices"] = {
            "main": (main_cos, main_sin),
            "draft": (draft_cos, draft_sin),
            "draft_neg_sin": draft_neg_sin,
        }

        hidden_states = hidden_states.unsqueeze(2).repeat(1, 1, self.config.hc_mult, 1)
        # All proposal blocks reuse projected target context, RoPE, and FA metadata.
        for block in self.mtp:
            hidden_states = block(
                hidden_states,
                main_x=main_x,
                attn_metadata=draft_attn_metadata,
                cache_data=cache_data,
                cur_topk_list=cur_topk_list,
                input_ids=draft_input_ids,
            )
        last_block = self.mtp[-1]
        # The final block produces separate pre-norm confidence and normalized
        # LM inputs, and owns the token-conditioned Markov/confidence heads.
        confidence_hidden, lm_hidden = last_block.forward_head_hidden(hidden_states)
        logits = self.forward_lm_head(
            outputs=lm_hidden,
            kv_len=draft_attn_metadata["kv_len"],
            is_prefill=False,
            attn_metadata=draft_attn_metadata,
        ).float()
        output_ids, confidence = last_block.forward_dspark_head(
            logits, confidence_hidden, input_ids, self, sample_noise=sample_noise)
        last_position = draft_attn_metadata.get("dspark_last_position")
        if last_position is not None:
            kv_len_cached = last_position + 1
        else:
            kv_len_cached = draft_attn_metadata["kv_len"]
            if kv_len_cached.dim() > 1:
                kv_len_cached = kv_len_cached[:, -1]
            kv_len_cached = kv_len_cached.to(torch.int32) + self.dspark_block_size
        kv_len = kv_len_cached
        return output_ids[:, 1:], logits, confidence, kv_len, kv_len_cached

    def _load_weight_map(self):
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            ("gate_up_proj", "w1", 0),
            ("gate_up_proj", "w3", 1),
        ]

        mtp_unique_weight_mapping = []

        # Params for weights, int8 weight scales
        # (param_name, weight_name, expert_id, shard_id)
        expert_params_mapping = FusedMoEGMM.make_expert_params_mapping(
            ckpt_gate_proj_name="w1",
            ckpt_down_proj_name="w2",
            ckpt_up_proj_name="w3",
            num_experts=self.config.n_routed_experts)

        repeat_loaded_weights_mapping = [] # (origin_name: repeat_loaded_name)
        return stacked_params_mapping, mtp_unique_weight_mapping, expert_params_mapping, repeat_loaded_weights_mapping

    def _validate_dspark_loaded_weights(self, loaded_params: Set[str]):
        for stage_idx in range(self.dspark_num_layers):
            if not any(name.startswith(f"mtp.{stage_idx}.") for name in loaded_params):
                raise ValueError(f"DSpark speculative decoding stage mtp.{stage_idx} weights missing from checkpoint.")

        last_stage_idx = self.dspark_num_layers - 1
        required_params = {
            "mtp.0.main_proj.weight",
            "mtp.0.main_norm.weight",
            f"mtp.{last_stage_idx}.norm.weight",
            f"mtp.{last_stage_idx}.hc_head_fn",
            f"mtp.{last_stage_idx}.hc_head_base",
            f"mtp.{last_stage_idx}.hc_head_scale",
            f"mtp.{last_stage_idx}.markov_head.markov_w1.weight",
            f"mtp.{last_stage_idx}.markov_head.markov_w2.weight",
            f"mtp.{last_stage_idx}.confidence_head.proj.weight",
        }
        missing_required = sorted(required_params - loaded_params)
        if missing_required:
            raise ValueError(
                f"DSpark speculative decoding required weights missing from checkpoint load: {missing_required}"
            )

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> Set[str]:
        """Load DSpark stage weights and adapt checkpoint tensor layouts."""
        stacked_params_mapping, _, expert_params_mapping, repeat_loaded_weights_mapping = self._load_weight_map()
        params_dict = adapt_safetensors_field_dspark(dict(self.named_parameters()))
        loaded_params: Set[str] = set()
        dequant_cache = {}
        is_replace_expert_scale_name = any("w13_weight_scale" in key for key in params_dict)

        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name:
                continue
            if self.ignore_share_weight and any(substring in name for substring in ["lm_head.weight", "emb.tok_emb"]):
                continue
            if not name.startswith("mtp."):
                continue

            # Map stacked dense/MoE shards first, then handle DSpark-specific
            # projection layouts and direct one-to-one parameters.
            loaded_name = name
            for (origin_name, repeat_loaded_name) in repeat_loaded_weights_mapping:
                if origin_name not in loaded_name:
                    continue
                mapped_name = loaded_name.replace(origin_name, repeat_loaded_name)
                if mapped_name not in params_dict:
                    continue
                param = params_dict[mapped_name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
                loaded_params.add(mapped_name)

            stacked_loaded = False
            for (param_name, weight_name, shard_id) in stacked_params_mapping:
                if weight_name not in loaded_name:
                    continue
                if ("ffn.experts." in loaded_name) and loaded_name not in params_dict:
                    continue
                mapped_name = loaded_name.replace(weight_name, param_name)
                if self.mm_quant_mode != "w8a8float8":
                    mapped_name = mapped_name.replace(".scale", ".weight_scale")
                if mapped_name not in params_dict:
                    continue
                param = params_dict[mapped_name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight, shard_id)
                loaded_params.add(mapped_name)
                stacked_loaded = True
            if stacked_loaded:
                continue

            for (param_name, weight_name, expert_id, shard_id) in expert_params_mapping:
                if weight_name not in loaded_name:
                    continue
                if expert_id != -1 and f"experts.{expert_id}." not in loaded_name:
                    continue
                mapped_name = loaded_name.replace(weight_name, param_name)
                if is_replace_expert_scale_name:
                    mapped_name = mapped_name.replace("scale", "weight_scale")
                elif self.mm_quant_mode != "w8a8float8":
                    mapped_name = mapped_name.replace(".scale", ".weight_scale")
                if mapped_name not in params_dict:
                    continue
                is_gmm_w4mxfloat = ("w4" in self.config.quant_config.gmm_quant_mode and
                                    "mxfloat" in self.config.quant_config.gmm_quant_mode)
                if is_gmm_w4mxfloat:
                    loaded_weight = loaded_weight.view(torch.uint8)
                param = params_dict[mapped_name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight, mapped_name, shard_id=shard_id, expert_id=expert_id)
                loaded_params.add(mapped_name)

            if ".attn.wo_a." in loaded_name:
                base_name, attr = loaded_name.rsplit(".", 1)
                if attr in ("weight", "scale"):
                    if base_name not in dequant_cache:
                        dequant_cache[base_name] = {}
                    dequant_cache[base_name][attr] = loaded_weight
                    if "weight" in dequant_cache[base_name] and "scale" in dequant_cache[base_name]:
                        data = dequant_cache.pop(base_name)
                        mapped_name = f"{base_name}.weight"
                        if mapped_name in params_dict:
                            param = params_dict[mapped_name]
                            dequant_weight = _dequant_dspark_wo_a_weight(data["weight"], data["scale"])
                            weight_loader = getattr(param, "weight_loader", default_weight_loader)
                            weight_loader(param, dequant_weight)
                            loaded_params.add(mapped_name)
                    continue

            mapped_name = loaded_name
            if self.mm_quant_mode != "w8a8float8":
                mapped_name = mapped_name.replace(".scale", ".weight_scale")
            if mapped_name in params_dict:
                param = params_dict[mapped_name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
                loaded_params.add(mapped_name)

        missing = set(params_dict.keys()) - loaded_params
        optional_keys = ("model.", "head.", "embed_tokens", "lm_head")
        missing = {name for name in missing if not any(key in name for key in optional_keys)}
        # Official DSpark checkpoints use q_norm followed by an explicit RMS on q,
        # so the inherited target-attention q_b_norm parameter is intentionally unused.
        missing = {name for name in missing if "attn.q_b_norm." not in name}
        if missing:
            logger.warning(f"DSpark weights not initialized from checkpoint: {missing}")
        self._validate_dspark_loaded_weights(loaded_params)
        return loaded_params

    def propose(self, input_dict, main_next_tokens: torch.Tensor, target_hidden_states: torch.Tensor,
                cycle_idx=None, warm_up=False):
        """Initialize proposal cache in prefill or return one draft block in decode.

        Dynamic positions and metadata are prepared before the compiled decode
        callable so its tensor shapes remain stable across proposal steps.
        """
        if target_hidden_states is None:
            raise ValueError("DSpark proposal requires target_hidden_states collected from the main model.")
        input_ids = input_dict["input_ids"]
        kv_len = input_dict.get("kv_len")
        if not input_dict.get("is_prefill", False) and kv_len is not None and input_ids.shape[1] > 1:
            if kv_len.shape[-1] != input_ids.shape[1]:
                base_kv_len = kv_len.reshape(-1)
                offsets = torch.arange(input_ids.shape[1], device=kv_len.device, dtype=kv_len.dtype)
                kv_len = base_kv_len.unsqueeze(1) + offsets
        model_inputs = self.prepare_inputs_for_generation(
            input_ids=input_ids,
            attention_mask=input_dict.get("attention_mask"),
            cache_data=input_dict.get("cache_data"),
            prev_hidden_states=input_dict.get("prev_hidden_states"),
            is_prefill=input_dict.get("is_prefill", False),
            kv_len=kv_len,
            input_lens=input_dict.get("input_lens"),
        )
        stable_main_next_tokens = torch.empty(
            (main_next_tokens.shape[0], 1),
            dtype=main_next_tokens.dtype,
            device=main_next_tokens.device,
        )
        stable_main_next_tokens.copy_(main_next_tokens[:, :1])
        main_next_tokens = stable_main_next_tokens
        target_hidden_states = target_hidden_states.contiguous()
        target_hidden_positions = input_dict.get("target_hidden_positions")
        if target_hidden_positions is not None:
            target_hidden_positions = target_hidden_positions.contiguous()
        if not input_dict.get("is_prefill", False):
            self._prepare_dspark_decode_shared_inputs(
                model_inputs["attn_metadata"],
                target_hidden_positions,
                target_hidden_states,
            )
        with torch.no_grad():
            if not input_dict.get("is_prefill", False) and self.compiled_forward_spec_decode is not None:
                sample_noise = None
                if self.temperature > 0:
                    sample_noise = torch.empty(
                        model_inputs["input_ids"].shape[0],
                        self.dspark_block_size,
                        self.config.vocab_size,
                        dtype=torch.float32,
                        device=model_inputs["input_ids"].device,
                    ).exponential_()
                spec_tokens, logits, confidence, new_kv_len, new_kv_len_cached = \
                    self.compiled_forward_spec_decode(
                    input_ids=model_inputs["input_ids"],
                    main_hidden=target_hidden_states,
                    attn_metadata=model_inputs["attn_metadata"],
                    cache_data=model_inputs["cache_data"],
                    main_next_tokens=main_next_tokens,
                    cur_topk_list=None,
                    sample_noise=sample_noise,
                )
                return {
                    "spec_tokens": spec_tokens,
                    "logits": logits,
                    "confidence": confidence,
                    "cache_data": model_inputs["cache_data"],
                    "kv_len": new_kv_len,
                    "kv_len_cached": new_kv_len_cached,
                }
            return self.forward_spec(
                input_ids=model_inputs["input_ids"],
                main_hidden=target_hidden_states,
                attn_metadata=model_inputs["attn_metadata"],
                cache_data=model_inputs["cache_data"],
                is_prefill=input_dict.get("is_prefill", False),
                main_next_tokens=main_next_tokens,
                cycle_idx=cycle_idx,
                warm_up=warm_up,
                target_hidden_positions=target_hidden_positions,
            )


def adapt_safetensors_field_dspark(params_dict: Dict):
    """Normalize checkpoint field names without changing parameter values."""
    fix_dict = {}
    for k, v in params_dict.items():
        if "model." in k and not k.startswith("model."):
            k = k.replace("model.", "")
        if "tid2eid" in k:
            k = k.replace("tid2eid", "gate.tid2eid")
        if "e_score_correction_bias" in k:
            k = k.replace("e_score_correction_bias", "bias")
        if "shared_experts.down_proj" in k:
            k = k.replace("shared_experts.down_proj", "shared_experts.w2")
        if "input_layernorm" in k:
            k = k.replace("input_layernorm", "attn_norm")
        if "post_attention_layernorm" in k:
            k = k.replace("post_attention_layernorm", "ffn_norm")
        fix_dict[k] = v
    return fix_dict
