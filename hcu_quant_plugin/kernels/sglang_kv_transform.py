"""Pinned SGLang 7b91060a numerical primitives (Apache-2.0).

Copied from layernorm/rmsnorm_fp32.py and attention/dsv4/torch_quant.py.
Compressed KV fake-FP4 is a runtime latent policy, not checkpoint quantization.
"""
import torch
from .tensor_contract import version
import triton
import triton.language as tl
FP4_MAX = 6.0
FP8_MAX = 448.0


@triton.jit
def _rmsnorm_fp32_kernel(X, W, Y, D: tl.constexpr, EPS: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, B)
    x = tl.load(X + row * D + col, col < D, 0).to(tl.float32)
    weight = tl.load(W + col, col < D, 0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) / D + EPS)
    normalized = x * inv_rms
    tl.store(Y + row * D + col, normalized * weight, col < D)


def rmsnorm_fp32(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Match ``weight * (x.float() * rsqrt(mean(x.float()**2) + eps))``."""
    assert x.is_cuda and x.is_contiguous() and weight.is_contiguous()
    assert x.dtype in (torch.bfloat16, torch.float32)
    assert weight.dtype in (torch.bfloat16, torch.float32)
    assert x.device == weight.device and weight.shape == (x.shape[-1],)
    output = torch.empty_like(x)
    dim = x.shape[-1]
    rows = x.numel() // dim
    if rows:
        _rmsnorm_fp32_kernel[(rows,)](
            x,
            weight,
            output,
            dim,
            eps,
            triton.next_power_of_2(dim),
            num_warps=4,
            enable_fp_fusion=False,
        )
    return output


def round_fp4(x: torch.Tensor) -> torch.Tensor:
    """Round fp32 values in [-6, 6] onto the e2m1 grid with round-to-nearest-even."""
    magnitude = x.abs()
    step = torch.where(magnitude < 2.0, 0.5, torch.where(magnitude < 4.0, 1.0, 2.0))
    return torch.round(magnitude / step) * step * torch.sign(x)


def fake_quant_compressed_kv(x: torch.Tensor) -> torch.Tensor:
    """FP4 round-trip with one E4M3FN scale per 16 compressed-KV elements.

    Round amax / 6 to E4M3 with ties to even, clamping the scale to its
    positive finite range [2**-9, 448]. Zero blocks remain zero.
    """
    blocks = x.float().unflatten(-1, (-1, 16))
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    scale = (amax * (1.0 / FP4_MAX)).clamp(min=2**-9, max=FP8_MAX)
    scale = scale.to(torch.float8_e4m3fn).float()
    scaled = (blocks / scale).clamp(-FP4_MAX, FP4_MAX)
    deq = round_fp4(scaled) * scale
    return deq.flatten(-2).to(x.dtype)


def compressed_values(x, weight, eps, cache, positions):
    """Pinned low-ratio fallback: normalize, publish pre-RoPE, then FP4 roundtrip."""
    from .sglang_attention import _ROPE

    if x.ndim != 2 or x.shape[1] != 512 or positions.shape != (x.shape[0],):
        raise ValueError('Expected low-ratio compressed rows [T,512]')
    normed = rmsnorm_fp32(x.to(torch.bfloat16).contiguous(), weight, eps)
    entry = _ROPE.get((cache.device, cache.data_ptr()))
    if entry is None or entry[1] != version(cache):
        raise RuntimeError('Prepare rotary table before compressed KV capture')
    from .sglang_native import prepare

    freqs = entry[2][positions].contiguous()
    value = torch.empty_like(normed)
    if normed.shape[0]:
        prepare().compressed_rope(normed, freqs, value)
    return normed, value
