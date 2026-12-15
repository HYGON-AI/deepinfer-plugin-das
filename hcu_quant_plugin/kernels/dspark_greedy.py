# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import torch

from .dspark_greedy_emu import sample as torch_sample

_COUNTS = {'fused_calls': 0, 'torch_calls': 0}


def usage():
    return dict(_COUNTS)


def _supported(logits, temperatures, out, tokens_out, is_verify, draft_logprobs, draft_ids, read_rows):
    if (logits.ndim != 2 or not logits.is_cuda
            or logits.dtype not in (torch.float32, torch.bfloat16)
            or not 0 < logits.shape[1] < 2147483647
            or temperatures.dtype != torch.float32
            or temperatures.shape != (logits.shape[0],)
            or temperatures.device != logits.device):
        return False
    if out is not None and (out.shape != logits.shape or out.dtype != torch.float32
                            or out.device != logits.device or out.stride(1) != 1
                            or (out.shape[0] > 1 and out.stride(0) < out.shape[1])):
        return False
    if tokens_out is not None and (tokens_out.shape != (logits.shape[0],)
                                   or tokens_out.dtype != torch.int32
                                   or tokens_out.device != logits.device):
        return False
    if draft_logprobs is None:
        return True
    if (is_verify is None or draft_ids is None or is_verify.dtype != torch.bool
            or is_verify.shape != (logits.shape[0],) or is_verify.device != logits.device
            or draft_logprobs.ndim != 2 or draft_logprobs.shape[1] != logits.shape[1]
            or draft_logprobs.dtype != torch.float32 or draft_logprobs.device != logits.device
            or draft_ids.ndim != 1 or draft_ids.shape[0] != draft_logprobs.shape[0]
            or draft_ids.dtype not in (torch.int32, torch.int64) or draft_ids.device != logits.device):
        return False
    return read_rows is None or (read_rows.shape == (logits.shape[0],)
                                and read_rows.dtype in (torch.int32, torch.int64)
                                and read_rows.device == logits.device)


def sample(logits, temperatures, logprobs_out, candidate_token_ids_out, is_verify,
           draft_logprobs, draft_ids, read_rows):
    if draft_logprobs is not None and read_rows is None:
        rows = logits.shape[0]
        if draft_logprobs.shape[0] != rows or draft_ids is None or draft_ids.shape != (rows,):
            raise ValueError('Greedy verification without read_rows requires one draft row and token ID per logit row')
    arguments = (logits, temperatures, logprobs_out, candidate_token_ids_out,
                 is_verify, draft_logprobs, draft_ids, read_rows)
    if _supported(*arguments):
        from .dspark_greedy_triton import sample as fused_sample

        _COUNTS['fused_calls'] += 1
        return fused_sample(*arguments)
    _COUNTS['torch_calls'] += 1
    return torch_sample(*arguments)
