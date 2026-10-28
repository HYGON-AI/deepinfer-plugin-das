"""Preserve LightOp selection, fuse its index-only validation/order bridge."""
import sys
import torch
import triton
import triton.language as tl

_ORIGINAL = None


@triton.jit
def _scores(X, L, Y, Flags, WIDTH: tl.constexpr, XS: tl.constexpr,
            K: tl.constexpr, NT: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    length = tl.load(L + row)
    x = tl.load(X + row * XS + col, col < WIDTH, other=0).to(tl.float32)
    bad = tl.sum(((x != x) & (col < WIDTH) & (col < length) & (length > K)).to(tl.int32), 0)
    tl.store(Flags + row * NT + tile, (bad == 0) & (length >= 0) & (length <= WIDTH))
    tl.store(Y + row * WIDTH + col, tl.where(length <= K, 0., x), col < WIDTH)


@triton.jit
def _ordered(I, O, Offset, WIDTH: tl.constexpr, K: tl.constexpr,
             HAS_OFFSET: tl.constexpr, FILL: tl.constexpr, OS: tl.constexpr,
             BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    index = tl.load(I + row * K + col, col < K, other=-1)
    key = tl.where(index >= 0, tl.minimum(index, WIDTH - 1), WIDTH)
    key = tl.sort(key, descending=False)
    mapped = key.to(tl.int64)
    if HAS_OFFSET:
        mapped += tl.load(Offset + row).to(tl.int64)
    tl.store(O + row * OS + col, tl.where(key < WIDTH, mapped, FILL), col < K)


def topk(input, topk, sorted=False, begin=None, end=None, indices_type=torch.int64,
         sorted_index=False, hint=None, output_idx=None, output_idx_offset=None,
         idx_oob_fill_value=2147483647, value_oob_fill_value=float('-inf'),
         return_value=True, abort_when_nan_found=True):
    if (return_value or sorted or not sorted_index or begin is not None or hint is not None
            or not abort_when_nan_found or topk not in (512, 1024, 2048) or not input.numel()):
        return _ORIGINAL(input, topk, sorted, begin, end, indices_type, sorted_index, hint,
                         output_idx, output_idx_offset, idx_oob_fill_value, value_oob_fill_value,
                         return_value, abort_when_nan_found)
    from kernels.deepselect import _aligned
    from lightop.fuse_topk_transform import topk_transform_ragged_v2

    if (input.ndim != 2 or input.stride(-1) != 1 or not input.is_cuda
            or input.dtype not in (torch.float32, torch.bfloat16)
            or indices_type not in (torch.int32, torch.int64)):
        raise ValueError('Unsupported native top-k bridge input')
    rows, width = input.shape
    lengths = torch.full((rows,), width, device=input.device, dtype=torch.int32) if end is None else end
    if lengths.shape != (rows,) or lengths.dtype != torch.int32 or lengths.device != input.device:
        raise ValueError('Top-k lengths must be int32 device vector')
    lengths = lengths.contiguous()
    scores = torch.empty((rows, width), device=input.device, dtype=torch.float32)
    tiles = triton.cdiv(width, 1024)
    flags = torch.empty((rows, tiles), device=input.device, dtype=torch.bool)
    _scores[(rows, tiles)](input, lengths, scores, flags, width, input.stride(0), topk, tiles, 1024)
    torch._assert_async(flags.all(), 'Top-k: invalid length or NaN in a long input row')
    selected = torch.empty((rows, topk), device=input.device, dtype=torch.int32)
    zeros = torch.zeros(rows, device=input.device, dtype=torch.int32)
    topk_transform_ragged_v2(scores, lengths, out_offsets=zeros, out_indices=selected)
    if output_idx is None:
        output_idx = _aligned(rows, topk, indices_type, input.device)
    elif (output_idx.shape != (rows, topk) or output_idx.dtype != indices_type
          or output_idx.device != input.device or output_idx.stride(-1) != 1):
        raise ValueError('Top-k output mismatch')
    if output_idx_offset is not None and (output_idx_offset.shape != (rows,)
            or output_idx_offset.dtype != torch.int32 or output_idx_offset.device != input.device
            or not output_idx_offset.is_contiguous()):
        raise ValueError('Top-k offsets must be contiguous int32 device vector')
    _ordered[(rows,)](selected, output_idx, output_idx_offset if output_idx_offset is not None else selected,
                     width, topk, output_idx_offset is not None, idx_oob_fill_value,
                     output_idx.stride(0), triton.next_power_of_2(topk), num_warps=4)
    return None, output_idx


def install():
    global _ORIGINAL
    from deep_select import interface

    if _ORIGINAL is not None:
        return
    _ORIGINAL = interface.topk
    if _ORIGINAL.__module__ != 'kernels.lightop_ops':
        raise RuntimeError('Top-k bridge requires the qualified LightOp provider')
    for name, module in list(sys.modules.items()):
        if name.startswith(('deepinfer.', 'deep_select')) and getattr(module, 'topk', None) is _ORIGINAL:
            module.topk = topk
