# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""SGLang V4 quantization with directly readable native SWA256/C1-256/C2-128 storage.

Internal record: 448 E4M3 bytes, 64 BF16 values, seven UE8M0 bytes + pad.
Data and scales are written into separate native page regions.
Indexer caches are intentionally outside this module.
"""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=['N'])
def _store(data, rope, scale, slots, cache, N, P: tl.constexpr,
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


@triton.jit(do_not_specialize=['TOTAL'])
def _load_segments(cache, segments, out, P: tl.constexpr, S: tl.constexpr,
                   PS: tl.constexpr, TOTAL, PAGE: tl.constexpr, PAGE_BYTES: tl.constexpr):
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
