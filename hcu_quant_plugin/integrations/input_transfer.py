# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from .bindings import bind


def install():
    import sys
    from ..kernels.input_transfer_emu import cumulative_lengths
    from deepinfer import envs
    from deepinfer.model_executor.input_metadata import prepare_tensor_input_zos as module
    from deepinfer.worker.zos_status import MetadataZOS
    from ..kernels.packed_upload import upload

    original = module.prepare_decode_inputs_zos

    def prepare(args, metadata_zos, nextn, block_table_compress_ratio):
        remap_cpu = None if metadata_zos is None else metadata_zos.remap_cpu
        if metadata_zos is not None:
            assert (remap_cpu is None) == (metadata_zos.remap is None)
        values = module.prepare_decode_zos_inputs(
            args, remap_cpu, metadata_zos is None, nextn + 1, block_table_compress_ratio)
        if len(values) != 13:
            raise RuntimeError('Unsupported DeepInfer ZOS metadata return contract')
        q, k, cu, state, placeholder, offsets, blocks, ids, fresh, ngrams, window, current, total = values
        q, k, cu, state, placeholder, offsets, blocks, fresh, window, current = upload(
            [q, k, cu, state, placeholder, offsets, blocks, fresh, window, current])
        if metadata_zos is None:
            metadata_zos = MetadataZOS(
                remap_cpu=None, remap=None, seqlens_q=q, seqlens_k=k,
                prev_sampled_token_ids=None, prev_predict_token_ids=None,
                prev_num_accepted_tokens=None)
        else:
            assert q is None and k is None
            if envs.DEEPINFER_ENABLE_MTP_VARLEN:
                assert metadata_zos.seqlens_q.shape == cu.shape
                cumulative_lengths(metadata_zos.seqlens_q, cu)
        return module.DecodeInputsZOS(
            metadata_zos, total, cu, blocks, offsets, state, placeholder,
            ids, fresh, ngrams, window, current)

    for name, holder in list(sys.modules.items()):
        if name.startswith('deepinfer.') and getattr(holder, 'prepare_decode_inputs_zos', None) is original:
            bind(holder, 'prepare_decode_inputs_zos', prepare)
    if module.prepare_decode_inputs_zos is original:
        bind(module, 'prepare_decode_inputs_zos', prepare)
