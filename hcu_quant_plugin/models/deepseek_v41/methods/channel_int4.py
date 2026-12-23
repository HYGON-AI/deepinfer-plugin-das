# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Channel-INT4 attention, MoE and host Engram policies."""

import torch
import torch.distributed as dist

from hcu_quant_plugin.integrations.bindings import bind
from hcu_quant_plugin.kernels.channel_int4_emu import expert_w4a8, grouped_wv, restore_engram_bf16
from hcu_quant_plugin.layers.channel_int4 import is_int4_weight, is_int8_weight


def install_attention():
    from deepinfer.model_executor.layers.layernorm import RMSNorm
    from deepinfer.model_executor.layers.linear import ReplicatedLinear
    from deepinfer.model_executor.models.v4_modules.attn import V4AttentionBase

    original_norm_init = RMSNorm.__init__
    original_init = V4AttentionBase.__init__
    original_permute = V4AttentionBase._permute_q_b_proj_for_fused
    original_wv = V4AttentionBase._init_wv_o_proj
    original_wv_forward = V4AttentionBase._wv_and_o_proj

    def norm_init(self, hidden_size, eps=1e-6, weight=None, use_fp8=False, out_scale=1.0):
        return original_norm_init(self, hidden_size, eps, weight, False, out_scale)

    def init(self, attn_module, layer_idx, cfg):
        original_init(self, attn_module, layer_idx, cfg)
        self.use_fused_norm_rope_attn_rope_cast = False
        self.use_v41f_qkv_lora = False
        self.use_v41f_wv_o_proj = False
        q_a_norm = getattr(self, 'q_a_norm', None)
        if q_a_norm is not None and getattr(q_a_norm, 'use_fp8', False):
            q_a_norm.use_fp8 = False

    def permute(self):
        weight = self.q_b_proj.weight
        if is_int8_weight(weight) or weight.dtype == torch.bfloat16:
            return
        return original_permute(self)

    def wv(self, attn_module, cfg):
        source = attn_module.Wv.weight
        if source.dtype != torch.bfloat16:
            return original_wv(self, attn_module, cfg)
        weight = source.view(self.n_wv_group, self.o_head_dim, self.wv_group_dim)
        self.wv_weight = torch.nn.Parameter(weight, requires_grad=False)
        self.einsum_out_clamp_value = getattr(attn_module, 'einsum_out_clamp_value', None)
        self.use_fp8_einsum_output = False
        self.out_proj = ReplicatedLinear(
            self.n_wv_group * self.o_head_dim,
            cfg.hidden_size,
            weight=attn_module.out_proj.weight,
        )
        self.use_v41f_wv_o_proj = False

    def wv_forward(self, context, positions, *, is_prompt=False):
        if self.wv_weight.dtype != torch.bfloat16:
            return original_wv_forward(self, context, positions, is_prompt=is_prompt)
        if isinstance(context, tuple):
            raise TypeError('BF16 Wv expects unquantized attention context')
        if not self.use_fused_norm_rope_attn_rope_cast:
            self.rotary_emb(positions, context[..., -self.qk_rope_head_dim :], conjugate=True)
        wv = grouped_wv(context, self.wv_weight)
        if self.einsum_out_clamp_value is not None:
            wv.clamp_(min=-self.einsum_out_clamp_value, max=self.einsum_out_clamp_value)
        return self.out_proj(wv.flatten(1, 2))

    bind(RMSNorm, '__init__', norm_init)
    bind(V4AttentionBase, '__init__', init)
    bind(V4AttentionBase, '_permute_q_b_proj_for_fused', permute)
    bind(V4AttentionBase, '_init_wv_o_proj', wv)
    bind(V4AttentionBase, '_wv_and_o_proj', wv_forward)


def install_moe():
    from deepinfer.model_executor.models.v4_modules import mlp

    original_init = mlp.DeepseekMoE.__init__
    original_post = mlp.DeepseekMoE.post_load_weights
    original_routed = mlp.DeepseekMoE.routed_experts_forward
    original_shared = mlp.DeepseekMoE.shared_forward

    def post_load(self):
        weight = getattr(self, 'gate_up_proj_weight', None)
        if weight is not None and is_int4_weight(weight):
            return
        return original_post(self)

    def init(self, moe_module, layer_idx, cfg):
        original_init(self, moe_module, layer_idx, cfg)
        if is_int4_weight(self.gate_up_proj_weight):
            self.use_mega_moe = False
            self.use_fp4_weight = False
            self.use_fp8_act = False
            self._hcu_channel_int4 = True

    def routed(self, hidden_states, topk_weights, psum_num_recv_tokens_per_expert, expected_m):
        if not getattr(self, '_hcu_channel_int4', False):
            return original_routed(self, hidden_states, topk_weights, psum_num_recv_tokens_per_expert, expected_m)
        if isinstance(hidden_states, tuple):
            raise TypeError('Channel-INT4 MoE expects BF16 dispatched activations')
        counts = psum_num_recv_tokens_per_expert.reshape(-1)
        output = torch.zeros(
            (hidden_states.shape[0], hidden_states.shape[-1]),
            dtype=torch.bfloat16,
            device=hidden_states.device,
        )
        from deepinfer.utils import allow_cuda_sync

        with allow_cuda_sync():
            ends = [int(value) for value in counts.detach().cpu().tolist()]
        start = 0
        for expert in range(self.gate_up_proj_weight.shape[0]):
            end = ends[expert]
            if end < start:
                raise ValueError('Expert prefix sums must be non-decreasing')
            if end > start:
                tokens = hidden_states[start:end]
                weights = topk_weights[start:end]
                gate_up = self.gate_up_proj_weight[expert]
                down = self.down_proj_weight[expert]
                hidden = gate_up.shape[0] // 2
                projected = expert_w4a8(
                    tokens,
                    gate_up[:hidden],
                    self.gate_up_proj_weight.sf[expert][:hidden],
                    gate_up[hidden:],
                    self.gate_up_proj_weight.sf[expert][hidden:],
                    down,
                    self.down_proj_weight.sf[expert],
                    swiglu_limit=self.swiglu_clamp_value,
                )
                output[start:end] = (projected * weights.reshape(-1, 1).to(projected.dtype)).to(torch.bfloat16)
            start = end
        return output

    def shared(self, hidden_states):
        if not getattr(self, '_hcu_channel_int4', False):
            return original_shared(self, hidden_states)
        if not self.has_shared:
            return None
        if isinstance(hidden_states, tuple):
            raise TypeError('Channel-INT4 shared experts expect BF16 activations')
        hidden = self.shared_gate_up_proj(hidden_states)
        gate, up = hidden.chunk(2, dim=-1)
        if self.swiglu_clamp_value is not None:
            gate = gate.clamp(max=self.swiglu_clamp_value)
            up = up.clamp(-self.swiglu_clamp_value, self.swiglu_clamp_value)
        activated = torch.nn.functional.silu(gate) * up
        return self.shared_down_proj(activated)

    bind(mlp.DeepseekMoE, 'post_load_weights', post_load)
    bind(mlp.DeepseekMoE, '__init__', init)
    bind(mlp.DeepseekMoE, 'routed_experts_forward', routed)
    bind(mlp.DeepseekMoE, 'shared_forward', shared)


def _bytes(value):
    return value.contiguous().view(torch.uint8)


def _cpu_table(storage):
    if storage.device.type == 'cpu':
        return storage.detach().contiguous()
    return storage.detach().to(device='cpu').contiguous()


class HostEngramBuffer:
    graph_capture_enabled = False
    retain_gpu_storage = False

    def __init__(
        self,
        group,
        num_gpu_bytes,
        num_rdma_storage_bytes,
        use_cpu_rdma_storage,
        num_allocated_qps,
        qp_depth,
        restrict_rd_atomic=False,
        allow_hybrid_mode=True,
        explicitly_destroy=False,
    ):
        self.group = group
        self.rank_idx, self.num_ranks = group.rank(), group.size()
        self.num_gpu_bytes = num_gpu_bytes
        self.num_rdma_storage_bytes = num_rdma_storage_bytes
        self.use_cpu_rdma_storage = use_cpu_rdma_storage
        self.storages = self.sfs = None
        self.config = None

    @staticmethod
    def get_storage_size_hint(
        group,
        num_entries_per_layer,
        hidden,
        num_max_tokens,
        num_entries_per_token,
        dtype=torch.bfloat16,
        num_sf_packs=0,
    ):
        query_bytes = (
            group.size()
            * num_max_tokens
            * num_entries_per_token
            * (hidden * dtype.itemsize + 8)
            * len(num_entries_per_layer)
        )
        sf_bytes = sum(num_entries_per_layer) * group.size() * num_sf_packs * 4
        table_bytes = sum(num_entries_per_layer) * hidden * dtype.itemsize
        return query_bytes + sf_bytes, table_bytes

    @staticmethod
    def get_theoretical_config(group, num_layers, num_max_tokens, num_entries_per_token):
        return 1, 1, False

    def set_config(
        self,
        num_entries_per_layer,
        hidden,
        num_max_tokens,
        num_entries_per_token,
        dtype=torch.bfloat16,
        num_sf_packs=0,
    ):
        if self.storages is not None:
            raise RuntimeError('Engram configuration cannot change after write')
        if dtype not in (torch.bfloat16, torch.float8_e4m3fn):
            raise TypeError('Engram candidate supports BF16/FP8 tables only')
        self.config = (
            tuple(num_entries_per_layer),
            hidden,
            num_max_tokens,
            num_entries_per_token,
            dtype,
            num_sf_packs,
        )

    def write(self, storages, sfs=None):
        if self.config is None or self.storages is not None:
            raise RuntimeError('Configure Engram exactly once before write')
        entries, hidden, _, _, dtype, packs = self.config
        if len(storages) != len(entries) or (packs > 0) != (sfs is not None):
            raise ValueError('Engram layer/scale count does not match configuration')
        if sfs is not None and len(sfs) != len(entries):
            raise ValueError('Engram scaling-factor layer count mismatch')
        tables = []
        for storage, rows in zip(storages, entries, strict=True):
            table = _cpu_table(storage)
            if table.shape != (rows, hidden) or table.dtype != dtype:
                raise ValueError('Engram tables must match the configured CPU shard layout')
            tables.append(table)
        packed_sfs = None
        if sfs is not None:
            packed_sfs = []
            for sf, rows in zip(sfs, entries, strict=True):
                if (
                    not sf.is_cuda
                    or sf.shape != (rows * self.num_ranks, packs)
                    or sf.dtype != torch.int32
                ):
                    raise ValueError('Engram SF must be replicated packed int32 table')
                packed_sfs.append(sf.detach())
        self.storages = tables
        self.sfs = packed_sfs

    def fetch(self, indices, num_qps=0, use_tma_aligned_col_major_sf=True):
        if self.storages is None:
            raise RuntimeError('Engram write must complete before fetch')
        if num_qps not in (0, 1):
            raise NotImplementedError('Engram candidate supports default transport only')
        if torch.cuda.is_current_stream_capturing() and not self.graph_capture_enabled:
            raise NotImplementedError('CPU Engram tables do not support graph capture')
        from deepinfer.utils import allow_cuda_sync

        with allow_cuda_sync():
            entries, hidden, max_tokens, per_token, dtype, packs = self.config
            layers, tokens, width = indices.shape
            if layers != len(entries) or tokens > max_tokens or width != per_token:
                raise ValueError('Engram query exceeds configured layer/token/entry dimensions')
            if indices.dtype not in (torch.int32, torch.int64) or not indices.is_cuda:
                raise ValueError('Engram indices must be int32/int64 CUDA tensors')
            padded = indices.new_full((layers, max_tokens, per_token), -1)
            padded[:, :tokens].copy_(indices)
            global_queries = indices.new_empty((self.num_ranks * layers, max_tokens, per_token))
            dist.all_gather_into_tensor(global_queries, padded, group=self.group)
            global_queries = global_queries.view(self.num_ranks, layers, max_tokens, per_token)
            hooks = []
            for layer, (rows, storage) in enumerate(zip(entries, self.storages, strict=True)):
                query = global_queries[:, layer].contiguous().flatten()
                local = query - self.rank_idx * rows
                selected = _bytes(storage).index_select(0, local.clamp(0, rows - 1).cpu().long())
                payload = torch.where(((local >= 0) & (local < rows))[:, None].cpu(), selected, 0)
                payload = payload.to(device=indices.device, non_blocking=False)
                work = dist.all_reduce(payload, op=dist.ReduceOp.MAX, group=self.group, async_op=True)
                row_sf = None
                if packs:
                    local_query = indices[layer].flatten().long()
                    row_sf = self.sfs[layer].index_select(0, local_query.clamp(0, rows * self.num_ranks - 1))
                    row_sf = torch.where(
                        ((local_query >= 0) & (local_query < rows * self.num_ranks))[:, None],
                        row_sf,
                        0,
                    )
                    row_sf = row_sf.reshape(tokens, per_token * packs)

                def wait(payload=payload, work=work, row_sf=row_sf):
                    work.wait()
                    result = payload.view(self.num_ranks, max_tokens, per_token * hidden * dtype.itemsize)
                    result = result[self.rank_idx, :tokens].view(dtype)
                    if row_sf is None:
                        return result
                    restored = restore_engram_bf16(result.reshape(tokens, -1), row_sf)
                    return restored.reshape(-1, restored.shape[-1])

                hooks.append(wait)
            return hooks

    def destroy(self):
        self.storages = self.sfs = self.config = None


def _initialize_host_engram(self):
    embeddings = [layer.ngram_embedding for layer in self._layers]
    if self._buffer is None:
        self._buffer = self.allocate(embeddings)
    weights = []
    for embedding in embeddings:
        weight = embedding.weight
        if weight.device.type != 'cpu':
            weight = weight.cpu()
        weights.append(weight.contiguous())
    sfs = [embedding.gather_sf() for embedding in embeddings]
    self._buffer.write(weights, sfs=sfs)
    for embedding in embeddings:
        embedding.release_storage()


def install_engram():
    import deep_ep
    from deepinfer.model_executor.models.v4_modules import engram

    provider = deep_ep.EngramBuffer
    bind(provider, '__init__', HostEngramBuffer.__init__)
    bind(provider, 'set_config', HostEngramBuffer.set_config)
    bind(provider, 'write', HostEngramBuffer.write)
    bind(provider, 'fetch', HostEngramBuffer.fetch)
    bind(provider, 'destroy', HostEngramBuffer.destroy)
    bind(provider, 'get_storage_size_hint', HostEngramBuffer.get_storage_size_hint)
    bind(provider, 'get_theoretical_config', HostEngramBuffer.get_theoretical_config)
    bind(engram.EngramRuntime, 'initialize', _initialize_host_engram)
