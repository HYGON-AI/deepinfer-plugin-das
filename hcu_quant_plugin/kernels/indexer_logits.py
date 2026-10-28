"""Explicit FP32 Indexer scoring policy; preserve native output before top-k."""

import functools

import torch
import triton
import triton.language as tl

_COUNTS = {}


def usage():
    return dict(_COUNTS)


def fp32_provider(provider, *, sparse_decode=None):
    if provider.__name__ == 'fp8_fp4_mqa_logits':
        return _dense_fp32_provider(provider)
    if provider.__name__ in ('fp8_fp4_paged_mqa_logits', 'fp8_fp4_paged_sparse_mqa_logits'):
        return _paged_fp32_provider(provider, sparse_decode)
    if provider.__name__ == 'fp8_fp4_sparse_mqa_logits':
        return _sparse_fp32_provider(provider)

    @functools.wraps(provider)
    def forward(*args, **kwargs):
        if 'output_dtype' in kwargs:
            raise ValueError('Indexer output dtype is fixed by the plugin policy')
        result = provider(*args, **kwargs, output_dtype=torch.float32)
        if result.dtype != torch.float32:
            raise RuntimeError('Indexer FP32 provider rounded its result')
        name = provider.__name__
        _COUNTS[name] = _COUNTS.get(name, 0) + 1
        return result

    return forward


def _sparse_fp32_provider(provider):
    @functools.wraps(provider)
    def forward(q, kv, weights, metadata, num_max_sparse_blocks,
                sparse_block_kv, use_unaligned_ks=False):
        if (q[0].shape[0] > 0 and q[0].dtype == torch.int8
                and q[0].shape[-1] == 64 and q[0].shape[-2] in (8, 16, 32)
                and q[1] is not None and q[1].dtype == torch.int32
                and kv[0].dtype == torch.int8 and kv[0].shape[0] > 0
                and sparse_block_kv in (8, 16) and 0 < num_max_sparse_blocks <= 4096
                and num_max_sparse_blocks % 4 == 0):
            if (not isinstance(metadata, dict) or metadata['block_kv'] != sparse_block_kv
                    or metadata['unaligned'] != use_unaligned_ks):
                raise ValueError('Sparse Indexer metadata mismatch')
            from .indexer_pages import sparse_linear

            result = sparse_linear(q, kv, weights, metadata, num_max_sparse_blocks, sparse_block_kv)
            _COUNTS['sparse_page64_fp32'] = _COUNTS.get('sparse_page64_fp32', 0) + 1
            if (q[0].shape[-2] == 32 and num_max_sparse_blocks == 2048
                    and sparse_block_kv == 8 and q[0].stride(0) == 2048
                    and q[0].stride(-2) == 64 and q[1].stride(0) == 32
                    and q[1].stride(-1) == 1 and result.stride(0) == 16384):
                # Eligibility evidence only; the native kernel name in the
                # profile confirms the branch that actually ran.
                _COUNTS['sparse_page64_fixed_geometry'] = _COUNTS.get('sparse_page64_fixed_geometry', 0) + 1
        else:
            result = provider(q, kv, weights, metadata, num_max_sparse_blocks,
                              sparse_block_kv, use_unaligned_ks, output_dtype=torch.float32)
        if result.dtype != torch.float32:
            raise RuntimeError('Indexer FP32 provider rounded its result')
        name = provider.__name__
        _COUNTS[name] = _COUNTS.get(name, 0) + 1
        return result

    return forward


def _dense_fp32_provider(provider):
    @functools.wraps(provider)
    def forward(q, kv, weights, cu_seq_len_k_start, cu_seq_len_k_end,
                max_seqlen_k, schedule_meta=None):
        # The HCU packed kernel requires a four-column allocation alignment.
        # DeepInfer's logical capacity can end in +1; preserve ks/ke and return
        # the original width with the padded row stride, as SGLang does.
        width = max_seqlen_k
        padded = (width + 3) // 4 * 4 if width > 0 and kv[0].dtype == torch.int8 else width
        result = provider(q, kv, weights, cu_seq_len_k_start, cu_seq_len_k_end,
                          padded, schedule_meta, output_dtype=torch.float32)
        if result.dtype != torch.float32:
            raise RuntimeError('Indexer FP32 provider rounded its result')
        name = provider.__name__
        _COUNTS[name] = _COUNTS.get(name, 0) + 1
        if padded != width:
            _COUNTS['dense_padded_width'] = _COUNTS.get('dense_padded_width', 0) + 1
        return result[:, :width]

    return forward


@triton.jit
def _block_max(X, Length, Out, Counts, WIDTH: tl.constexpr, XS: tl.constexpr,
               BLOCK_SIZE: tl.constexpr, BLOCKS: tl.constexpr,
               STRIDE: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1) * TILE + tl.arange(0, TILE)
    col = block[:, None] * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)[None, :]
    length = tl.load(Length + row)
    x = tl.load(X + row * XS + col,
                (col < WIDTH) & (col < length), other=-float('inf'))
    scores = tl.max(x, 1)
    # Explicitly retain NaN propagation from torch.amax, including masked
    # padding semantics; downstream DeepSelect must still detect bad values.
    scores = tl.where(tl.sum((x != x).to(tl.int32), 1) > 0, float('nan'), scores)
    scores = tl.minimum(scores, 3.4028234663852886e38, propagate_nan=tl.PropagateNan.ALL)
    count = tl.minimum((length + BLOCK_SIZE - 1) // BLOCK_SIZE, BLOCKS)
    scores = tl.where((count > 0) & (block == count - 1), float('inf'), scores)
    tl.store(Out + row * STRIDE + block,
             tl.where(block < BLOCKS, scores, -float('inf')), block < STRIDE)
    if tl.program_id(1) == 0:
        tl.store(Counts + row, count)


def candidate_block_max_fp32(logits, valid_lens, block_size):
    """FP32 block maxima, newest block forced in, matching SGLang selection."""
    if (logits.ndim != 2 or logits.dtype != torch.float32 or logits.stride(-1) != 1
            or block_size not in (8, 16) or valid_lens.shape != (logits.shape[0],)
            or valid_lens.dtype != torch.int32 or valid_lens.device != logits.device):
        raise ValueError('FP32 candidate scoring requires dense logits and int32 lengths')
    rows, width = logits.shape
    blocks = (width + block_size - 1) // block_size
    stride = (blocks + 255) // 256 * 256
    storage = torch.empty((rows, stride), dtype=torch.float32, device=logits.device)
    count = torch.empty((rows,), dtype=torch.int32, device=logits.device)
    if rows and stride:
        _block_max[(rows, triton.cdiv(stride, 128))](
            logits, valid_lens, storage, count, width, logits.stride(0),
            block_size, blocks, stride, 128, num_warps=4)
    elif rows:
        count.zero_()
    _COUNTS['candidate_block_max_fp32'] = _COUNTS.get('candidate_block_max_fp32', 0) + 1
    return storage, count


def _paged_fp32_provider(provider, sparse_decode):
    @functools.wraps(provider)
    def forward(q, cache, weights, *args, **kwargs):
        from .native_pages import indexer_view
        from hcu_adapter.kernels.packed_indexer import paged_dense

        if provider.__name__ == 'fp8_fp4_paged_mqa_logits':
            lens, table, schedule, width = args
            native, mapped = indexer_view(cache, table)
            result = paged_dense(q, native, weights, lens, mapped, width, output_dtype=torch.float32)
        else:
            metadata, capacity, block = args
            if sparse_decode is None:
                raise RuntimeError("Sparse Indexer metadata bridge is required")
            result = sparse_decode(q, cache, weights, metadata, capacity, block)
        name = provider.__name__ + '.direct_page64'
        _COUNTS[name] = _COUNTS.get(name, 0) + 1
        return result
    return forward
