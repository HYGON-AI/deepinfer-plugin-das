"""SGLang V4 quantization with directly readable native SWA256/C1-256/C2-128 storage.

Internal record: 448 E4M3 bytes, 64 BF16 values, seven UE8M0 bytes + pad.
Data and scales are written into separate native page regions.
Indexer caches are intentionally outside this module.
"""
import torch
import triton
import triton.language as tl

from .native_pages import main_page_tokens


def validate(cache):
    if (cache.dtype != torch.uint8 or cache.ndim != 4 or cache.shape[2:] != (1, 584)
            or cache.stride(-1) != 1 or cache.stride(1) != 584 or not cache.is_cuda):
        raise ValueError('Expected plugin V4 logical uint8 cache [P,S,1,584]')


def quantize(x):
    from lightop import quant

    if x.dtype != torch.bfloat16 or x.shape[-1] != 512 or not x.is_cuda:
        raise ValueError('SGLang V4 quantization requires BF16 [...,512]')
    if not x.numel():
        return (torch.empty((0,448),dtype=torch.uint8,device=x.device),
                torch.empty((0,64),dtype=torch.bfloat16,device=x.device),
                torch.empty((0,7),dtype=torch.uint8,device=x.device))
    return quant.quantize_nope_fp8_rope_bf16_pack(x.reshape(-1,512).contiguous(), 1e-8)


def roundtrip(x):
    data, rope, scale = quantize(x)
    scale = scale.reshape(-1,7).to(torch.int32).bitwise_left_shift(23).view(torch.float32)
    nope = data.view(torch.float8_e4m3fn).float().reshape(-1,7,64) * scale.unsqueeze(-1)
    return torch.cat((nope.flatten(1).to(torch.bfloat16), rope.reshape(-1,64)),1).reshape(x.shape)


@triton.jit
def _store(data, rope, scale, slots, cache, N: tl.constexpr, P: tl.constexpr,
           S: tl.constexpr, PS: tl.constexpr, DS: tl.constexpr,
           RS: tl.constexpr, SS: tl.constexpr, LS: tl.constexpr,
           PAGE: tl.constexpr, PAGE_BYTES: tl.constexpr):
    row = tl.program_id(0)
    # Model cache slabs exceed 4 GiB; widen before byte-offset arithmetic.
    loc = tl.load(slots + row * LS).to(tl.int64)
    valid = (loc >= 0) & (loc < P*S)
    base = loc // S * PS + (loc % S // PAGE) * PAGE_BYTES
    token = loc % S % PAGE
    data_base = base + token * 576
    scale_base = base + PAGE * 576 + token * 8
    d = tl.arange(0,512)
    v = tl.load(data + row*DS + d, d<448, 0)
    tl.store(cache+data_base+d, v, valid & (d<448))
    r = tl.arange(0,128)
    v = tl.load(rope + row*RS + r)
    tl.store(cache+data_base+448+r, v, valid)
    s = tl.arange(0,8)
    v = tl.load(scale+row*SS+s, s<7, 0)
    tl.store(cache+scale_base+s, v, valid)


def store(x, cache, slots):
    validate(cache)
    n = x.numel() // 512
    if (slots.shape != (n,) or slots.dtype not in (torch.int32,torch.int64)
            or slots.device != cache.device or x.device != cache.device):
        raise ValueError('KV slots must match the input rows and cache device')
    data, rope, scales = quantize(x)
    data = data.view(torch.uint8).reshape(n,448)
    rope = rope.reshape(n,64).view(torch.uint8)
    scales = scales.reshape(n,7)
    if n:
        _store[(n,)](data,rope,scales,slots,cache,n,cache.shape[0],cache.shape[1],
                     cache.stride(0),data.stride(0),rope.stride(0),scales.stride(0),
                     slots.stride(0),main_page_tokens(cache.shape[1]),
                     triton.cdiv(main_page_tokens(cache.shape[1])*584,576)*576,num_warps=4)


@triton.jit
def _load_segments(cache, segments, out, P: tl.constexpr, S: tl.constexpr,
                   PS: tl.constexpr, TOTAL: tl.constexpr, PAGE: tl.constexpr, PAGE_BYTES: tl.constexpr):
    seg = tl.program_id(0)
    row = tl.program_id(1)
    block = tl.load(segments+seg*4).to(tl.int64)
    begin = tl.load(segments+seg*4+1)
    end = tl.load(segments+seg*4+2)
    dest = tl.load(segments+seg*4+3).to(tl.int64)+row
    active = (row < end-begin) & (dest >= 0) & (dest < TOTAL)
    valid = active & (block >= 0) & (block < P) & (begin+row >= 0) & (begin+row < S)
    base = block*PS + ((begin+row)//PAGE)*PAGE_BYTES
    token = (begin+row)%PAGE
    data_base = base + token*576
    scale_base = base + PAGE*576 + token*8
    d = tl.arange(0,512)
    raw = tl.load(cache+data_base+d, valid & (d<448), 0)
    value = raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    sf = tl.load(cache+scale_base+d//64, valid & (d<448), 0).to(tl.int32)
    value = value * (sf << 23).to(tl.float32, bitcast=True)
    lo = tl.load(cache+data_base+448+(d-448)*2, valid & (d>=448), 0).to(tl.uint16)
    hi = tl.load(cache+data_base+449+(d-448)*2, valid & (d>=448), 0).to(tl.uint16)
    rope = (lo | (hi << 8)).to(tl.bfloat16, bitcast=True).to(tl.float32)
    tl.store(out+dest*512+d, tl.where(d<448,value,rope), active)


def load(cache, segments, total_k, out=None):
    validate(cache)
    if (segments.dtype != torch.int32 or segments.ndim != 2 or segments.shape[1] != 4
            or not segments.is_contiguous() or segments.device != cache.device or total_k < 0):
        raise ValueError('Expected contiguous int32 segments[N,4] on cache device')
    if out is None:
        out = torch.empty((total_k,512),dtype=torch.bfloat16,device=cache.device)
    if (out.numel() != total_k*512 or out.dtype != torch.bfloat16
            or not out.is_contiguous() or out.device != cache.device):
        raise ValueError('Expected contiguous BF16 output with total_k*512 elements')
    if segments.shape[0] and total_k:
        _load_segments[(segments.shape[0],cache.shape[1])](
            cache,segments,out,cache.shape[0],cache.shape[1],cache.stride(0),total_k,main_page_tokens(cache.shape[1]),
            triton.cdiv(main_page_tokens(cache.shape[1])*584,576)*576,num_warps=4)
    return out.reshape(total_k,512)


def store_native(packed, cache, slots):
    """Copy native page-size-one payloads into owned token records, without requantization."""
    validate(cache)
    n = packed.shape[0]
    if (packed.dtype != torch.uint8 or packed.shape != (n, 1152)
            or slots.shape != (n,) or slots.dtype not in (torch.int32, torch.int64)
            or packed.device != cache.device or slots.device != cache.device):
        raise ValueError('Native SWA payload/slots do not match owned storage')
    if n:
        _store[(n,)](packed, packed[:, 448:576], packed[:, 576:583], slots,
                     cache, n, cache.shape[0], cache.shape[1], cache.stride(0),
                     packed.stride(0), packed.stride(0), packed.stride(0),
                     slots.stride(0), main_page_tokens(cache.shape[1]),
                     triton.cdiv(main_page_tokens(cache.shape[1])*584,576)*576, num_warps=4)


def native_roundtrip(packed):
    """Expose the already-quantized SWA rows to CP and BF16 prefill attention."""
    out = torch.empty((packed.shape[0], 512), dtype=torch.bfloat16, device=packed.device)
    if packed.shape[0]:
        _unpack_native[(packed.shape[0],)](packed, out, packed.stride(0), num_warps=4)
    return out


@triton.jit
def _unpack_native(Packed, Out, PS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, 512)
    raw = tl.load(Packed + row * PS + d, d < 448, 0)
    sf = tl.load(Packed + row * PS + 576 + d // 64, d < 448, 0).to(tl.int32)
    value = raw.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    value *= (sf << 23).to(tl.float32, bitcast=True)
    lo = tl.load(Packed + row * PS + 448 + (d - 448) * 2, d >= 448, 0).to(tl.uint16)
    hi = tl.load(Packed + row * PS + 449 + (d - 448) * 2, d >= 448, 0).to(tl.uint16)
    rope = (lo | hi << 8).to(tl.bfloat16, bitcast=True).to(tl.float32)
    tl.store(Out + row * 512 + d, tl.where(d < 448, value, rope))
