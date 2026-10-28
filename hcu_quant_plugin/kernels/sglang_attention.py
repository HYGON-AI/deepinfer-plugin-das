"""Pinned SGLang BF16 attention boundaries; paged decode layout is separate.

RoPE kernel copied from HYGON-AI/sglang-das 7b91060a,
python/sglang/kernels/ops/attention/deepseek_v4_rope.py (Apache-2.0).
The original DeepInfer FP32 fused-attention contract remains a separate policy.
"""
import torch
from .tensor_contract import version
import triton
import triton.language as tl

@triton.jit
def apply_rotary_emb_flat_kernel(
    x_ptr,
    fr_ptr,
    pos_ptr,
    n_rows,
    n_heads,
    sx_tok,
    sx_head,
    sx_d,
    sfr_pos,
    sfr_d,
    USE_POS: tl.constexpr,
    IS_INVERSE: tl.constexpr,
    RD: tl.constexpr,
    RDH: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    # FLAT-row GPT-J rope: iterate over (token, head) pairs flattened as
    # row = token * n_heads + head, BLOCK_ROWS *consecutive* rows per program.
    # Consecutive rows are sx_head apart in memory (vs sx_tok == n_heads*sx_head
    # for the per-head contig kernel), so the read/write is far less scattered ->
    # ~2x higher achieved HBM bandwidth (cold) on the 128-head attention output
    # (production rope ~168us -> ~59us).
    pid = tl.program_id(0)
    row = pid * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    rmask = row < n_rows
    tok = row // n_heads
    head = row % n_heads
    d = tl.arange(0, RD)
    base = tok[:, None] * sx_tok + head[:, None] * sx_head
    xo = base + d[None, :] * sx_d
    x = tl.load(x_ptr + xo, mask=rmask[:, None], other=0.0).to(tl.float32)

    if USE_POS:
        pos = tl.load(pos_ptr + tok, mask=rmask, other=0)
    else:
        pos = tok
    cos_idx = (d // 2) * 2
    cos = tl.load(
        fr_ptr + pos[:, None] * sfr_pos + cos_idx[None, :] * sfr_d,
        mask=rmask[:, None],
        other=0.0,
    )
    sin = tl.load(
        fr_ptr + pos[:, None] * sfr_pos + (cos_idx[None, :] + 1) * sfr_d,
        mask=rmask[:, None],
        other=0.0,
    )

    x_sin = x * sin
    even = (d % 2 == 0)[None, :]
    if IS_INVERSE:
        x_neg = tl.where(even, -x_sin, x_sin)
    else:
        x_neg = tl.where(even, x_sin, -x_sin)
    x_neg = tl.reshape(x_neg, (BLOCK_ROWS, RDH, 2))
    x_neg = tl.flip(x_neg, 2)
    x_rot = tl.reshape(x_neg, (BLOCK_ROWS, RD))

    out = x * cos + x_rot
    tl.store(x_ptr + xo, out.to(x_ptr.dtype.element_ty), mask=rmask[:, None])

_ROPE = {}
_COUNTS = {'prefill': 0, 'decode_paged': 0, 'wv_bf16': 0}


def prepare_rope(cache):
    if cache.dtype != torch.float32 or cache.ndim != 2 or cache.shape[1] != 64:
        raise ValueError('Pinned SGLang rotary requires FP32 cos/sin table [L,64]')
    key = (cache.device, cache.data_ptr())
    entry = _ROPE.get(key)
    if entry is None:
        freqs = torch.stack((cache[:, :32], cache[:, 32:]), -1).flatten(1).contiguous()
        _ROPE[key] = (cache, version(cache), freqs)
    elif entry[0] is not cache or entry[1] != version(cache):
        raise RuntimeError('Rotary table changed after preparation')


def rotary(x, cache, positions, inverse=False):
    if (x.dtype != torch.bfloat16 or x.ndim != 3 or x.shape[-1] != 64
            or positions.shape != (x.shape[0],) or positions.device != x.device):
        raise ValueError('Pinned SGLang rotary requires BF16 [T,H,64] and positions[T]')
    entry = _ROPE.get((cache.device, cache.data_ptr()))
    if entry is None or entry[1] != version(cache):
        raise RuntimeError('Prepare rotary table outside Graph capture first')
    freqs = entry[2]
    rows = x.shape[0] * x.shape[1]
    if rows:
        apply_rotary_emb_flat_kernel[(triton.cdiv(rows, 16),)](
            x, freqs, positions, rows, x.shape[1], *x.stride(), *freqs.stride(),
            USE_POS=True, IS_INVERSE=inverse, RD=64, RDH=32, BLOCK_ROWS=16,
            num_warps=1)
    return x


def query(q, args):
    if (args['enable_q_norm'] or args['is_rope_neox_style']
            or args['rope_dim'] != 64 or q.dtype != torch.bfloat16
            or q.shape[1] not in (64, 128) or q.shape[2] != 512):
        raise ValueError('SGLang BF16 candidate requires the pinned unnormalized H64/H128 D512 query')
    if args.get('query_layout', 'permuted') == 'logical':
        heads = q.clone()
    elif args.get('query_layout', 'permuted') == 'permuted':
        heads = q.reshape(q.shape[0], 32, q.shape[1], 16).permute(0, 2, 1, 3).reshape(q.shape).contiguous()
    else:
        raise ValueError('Unknown Q layout')
    rotary(heads[..., -64:], args['cos_sin_cache'], args['token_positions'])
    return heads


@triton.jit
def _valid_indices(X, Y, N: tl.constexpr, LIMIT: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(X + i, i < N, other=-1)
    tl.store(Y + i, tl.where((value >= 0) & (value < LIMIT), value, -1), i < N)


def sparse(q, kv, indices, scale, sink, length):
    from flash_mla.flash_mla_interface import flash_mla_sparse_fwd

    if not q.shape[0]:
        return torch.empty_like(q), torch.empty(q.shape[:2], dtype=torch.float32, device=q.device)
    # DeepInfer may use INT_MAX for padded selections; the native SGLang
    # attention ABI masks with -1. Normalize the boundary before dereferencing.
    source = indices.contiguous()
    indices = torch.empty_like(source)
    if source.numel():
        _valid_indices[(triton.cdiv(source.numel(), 1024),)](
            source, indices, source.numel(), kv.shape[0], 1024)
    out, _, lse = flash_mla_sparse_fwd(q, kv, indices, scale, d_v=512,
                                      attn_sink=sink, topk_length=length)
    if out.dtype != torch.bfloat16:
        raise RuntimeError('SGLang BF16 boundary requires the native BF16 attention API')
    return out, lse


def prefill(query_input, kv, indices, scale, sink, length, args):
    q = query(query_input, args)
    out = sparse(q, kv, indices.unsqueeze(1), scale, sink, length)
    _COUNTS['prefill'] += 1
    return out


def decode_paged(query_input, cache, indices, scale, sink, length,
                 extra_cache, extra_indices, extra_length, args, *, sched_meta):
    from .sglang_paged_cache import decode

    q = query(query_input, args)
    result = decode(q, cache, indices, scale, sink, length,
                    extra_cache, extra_indices, extra_length, metadata=sched_meta)
    _COUNTS['decode_paged'] += 1
    return result


def unpermute_wv(weight, group_size, head_dim):
    if weight.dtype != torch.bfloat16 or head_dim != 512 or weight.shape[-1] != group_size * head_dim:
        raise ValueError('Invalid permuted BF16 Wv weight')
    g, r, _ = weight.shape
    return weight.reshape(g, r, head_dim // 32, group_size, 32).permute(0, 1, 3, 2, 4).contiguous().reshape(weight.shape)


def project_wv(context, weight, positions, cache, clamp=None):
    if context.dtype != torch.bfloat16 or context.ndim != 3 or context.shape[2] != 512:
        raise ValueError('Expected native BF16 attention output')
    rotary(context[..., -64:], cache, positions, inverse=True)
    groups = weight.shape[0]
    value = context.reshape(context.shape[0], groups, weight.shape[-1])
    result = torch.einsum('tgd,grd->tgr', value, weight)
    if clamp is not None:
        result.clamp_(min=-clamp, max=clamp)
    _COUNTS['wv_bf16'] += 1
    return result.flatten(1, 2)


def usage():
    return {**_COUNTS, 'rope_tables': len(_ROPE),
            'scope': 'Python calls including Graph capture; replay does not increment'}
