# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Modified by Hygon Information Technology Co., Ltd., 2026.

# Modifications Copyright 2026 Hygon Information Technology Co., Ltd.
#
# Hygon modifications to this file are licensed under the Apache License,
# Version 2.0 (the "License"); you may not use these modifications except
# in compliance with the License. You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Pinned SGLang HCU mHC post/combine candidate, separate from stats policy."""
import torch
import triton
from .sglang_mhc_boundary_triton import _hc_combine_kernel


def post(x, residual, post_mix, comb, out):
    from aiter.ops.mhc import mhc_post

    if (x.dtype != torch.bfloat16 or residual.dtype != torch.bfloat16
            or residual.shape != (x.shape[0], 4, x.shape[1])
            or post_mix.shape != (x.shape[0], 4, 1)
            or comb.shape != (x.shape[0], 4, 4)
            or out.shape != residual.shape or out.dtype != residual.dtype
            or post_mix.dtype != torch.float32 or comb.dtype != torch.float32
            or not x.is_cuda
            or any(t.device != x.device for t in (residual, post_mix, comb, out))
            or not all(t.is_contiguous() for t in (x, residual, post_mix, comb, out))):
        raise ValueError('SGLang HCU mHC post requires contiguous mult4 BF16 rows')
    if x.shape[0]:
        mhc_post(out, x, residual, post_mix.squeeze(-1), comb)


def combine(residual, pre):
    m, hc, h = residual.shape
    if (hc != 4 or pre.shape != (m, hc, 1) or residual.dtype != torch.bfloat16
            or pre.dtype != torch.float32 or pre.device != residual.device
            or not residual.is_cuda or not residual.is_contiguous()):
        raise ValueError('SGLang mHC combine requires BF16 residual[M,4,H], FP32 pre[M,4,1]')
    x = residual.flatten(1)
    pre = pre.squeeze(-1)
    y = torch.empty((m, h), dtype=torch.bfloat16, device=x.device)
    if m:
        _hc_combine_kernel[(m, triton.cdiv(h, 1024))](
            x, pre, y, h, x.stride(0), pre.stride(0), pre.stride(1), y.stride(0),
            HC=hc, BLOCK_H=1024)
    return y


def normalize(x, weight, eps, scale, out=None):
    """Pinned SGLang RMSNorm.forward_hip, with no extra output scaling."""
    from lightop import op

    if (scale != 1.0 or x.dtype != torch.bfloat16 or weight.dtype != x.dtype
            or weight.shape != (x.shape[-1],) or weight.device != x.device
            or not x.is_cuda or not x.is_contiguous() or not weight.is_contiguous()):
        raise ValueError('SGLang mHC RMSNorm requires BF16 rows/weight and unit output scale')
    if out is None:
        out = torch.empty_like(x)
    elif (out.shape != x.shape or out.dtype != x.dtype or out.device != x.device
          or not out.is_contiguous()):
        raise ValueError('RMSNorm output must be contiguous and match input metadata')
    if x.shape[0]:
        op.rms_norm_opt(out, x, weight, eps)
    return out
