"""Fuse integer-only layout bridges around the SGLang FP32 Indexer.

Keep the accepted DeepInfer index/count/sentinel contract. Floating-point
logits, candidate selection and native SGLang attention are unchanged.
"""
import triton
import triton.language as tl


@triton.jit
def _floor_div(x, d: tl.constexpr):
    return x // d - ((x < 0) & (x % d != 0)).to(x.dtype)


@triton.jit
def _load_index(P, O, T, WIDTH: tl.constexpr, BS: tl.constexpr,
                TABLE: tl.constexpr, NT: tl.constexpr,
                P0: tl.constexpr, P1: tl.constexpr,
                O0: tl.constexpr, O1: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    offset = tl.load(P + row * P0).to(tl.int64)
    count = tl.load(P + row * P0 + P1).to(tl.int64)
    if TABLE:
        pos = offset + tl.minimum(col, count)
        block = _floor_div(pos, BS)
        physical = tl.load(T + tl.minimum(tl.maximum(block, 0), NT - 1)).to(tl.int64)
        value = physical * BS + pos - block * BS
    elif BS > 0:
        pos = offset + col
        value = _floor_div(offset, BS) * BS + pos - _floor_div(pos, BS) * BS
    else:
        value = offset + col
    tl.store(O + row * O0 + col * O1, tl.where(col < count, value, -1), col < WIDTH)


def load_kv_index(pivots, output, table, *, block_size, has_block_tables):
    if not output.numel():
        return
    if has_block_tables and (table.ndim != 1 or table.stride(0) != 1 or not table.numel()):
        raise ValueError('Expected nonempty contiguous flat block table')
    _load_index[(output.shape[0], triton.cdiv(output.shape[1], 256))](
        pivots, output, table if has_block_tables else output,
        output.shape[1], block_size, has_block_tables,
        table.numel() if has_block_tables else 0,
        *pivots.stride(), *output.stride(), 256)


@triton.jit
def _compact(B, L, O, N: tl.constexpr, BS: tl.constexpr,
             B0: tl.constexpr, B1: tl.constexpr, LS: tl.constexpr,
             OS: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, TILE)
    block = tl.load(B + row * B0 + col * B1, col < N, other=-1)
    length = tl.load(L + row * LS)
    tokens = tl.minimum(tl.maximum(length - block * BS, 0), BS)
    tokens = tl.where((col < N) & (block >= 0), tokens, 0).to(tl.int32)
    tl.store(O + row * OS, tl.sum(tokens, 0))


def candidate_compact_lens(blocks, lengths, output, *, block_size):
    if blocks.shape[0]:
        _compact[(blocks.shape[0],)](
            blocks, lengths, output, blocks.shape[1], block_size,
            *blocks.stride(), lengths.stride(0), output.stride(0),
            triton.next_power_of_2(blocks.shape[1]), num_warps=4)


@triton.jit
def _restore(X, B, Offset, N: tl.constexpr, NB: tl.constexpr,
             BS: tl.constexpr, HAS_OFFSET: tl.constexpr,
             X0: tl.constexpr, X1: tl.constexpr, B0: tl.constexpr,
             B1: tl.constexpr, OS: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    index = tl.load(X + row * X0 + col * X1, col < N, other=-1)
    valid = (index >= 0) & (index < NB * BS)
    safe = tl.minimum(tl.maximum(index, 0), NB * BS - 1)
    block = tl.load(B + row * B0 + (safe // BS).to(tl.int64) * B1, col < N, other=-1)
    value = block * BS + safe % BS
    if HAS_OFFSET:
        value += tl.load(Offset + row * OS)
    tl.store(X + row * X0 + col * X1, tl.where(valid & (block >= 0), value, -1), col < N)


def restore_candidate_indices(indices, blocks, offset, *, block_size, has_offset):
    if indices.numel():
        _restore[(indices.shape[0], triton.cdiv(indices.shape[1], 256))](
            indices, blocks, offset if has_offset else indices,
            indices.shape[1], blocks.shape[1], block_size, has_offset,
            *indices.stride(), *blocks.stride(), offset.stride(0) if has_offset else 0, 256)


@triton.jit
def _convert(X, L, T, S: tl.constexpr, K: tl.constexpr,
             NB: tl.constexpr, BS: tl.constexpr,
             X0: tl.constexpr, X1: tl.constexpr, X2: tl.constexpr,
             L0: tl.constexpr, L1: tl.constexpr,
             T0: tl.constexpr, T1: tl.constexpr, TILE: tl.constexpr):
    batch = tl.program_id(0).to(tl.int64)
    pos = tl.program_id(1) * TILE + tl.arange(0, TILE)
    seq, col = pos // K, pos % K
    index = tl.load(X + batch * X0 + seq * X1 + col * X2, pos < S * K, other=0)
    logical = tl.minimum(tl.maximum(_floor_div(index, BS), 0), NB - 1).to(tl.int64)
    physical = tl.load(T + batch * T0 + logical * T1, pos < S * K, other=0)
    value = physical * BS + index - _floor_div(index, BS) * BS
    count = tl.load(L + batch * L0 + seq * L1, pos < S * K, other=0)
    tl.store(X + batch * X0 + seq * X1 + col * X2,
             tl.where(col < count, value, -1), pos < S * K)


def convert_kv_index(indices, lengths, tables, block_size):
    if indices.numel():
        _convert[(indices.shape[0], triton.cdiv(indices.shape[1] * indices.shape[2], 256))](
            indices, lengths, tables, indices.shape[1], indices.shape[2],
            tables.shape[1], block_size, *indices.stride(), *lengths.stride(),
            *tables.stride(), 256)


def install():
    """Bind before tilelang factory closures are created during model setup."""
    from kernels import index_ops

    names = ('load_kv_index', 'candidate_compact_lens',
             'restore_candidate_indices', 'convert_kv_index')
    for name in names:
        setattr(index_ops, name, globals()[name])
    return list(names)
