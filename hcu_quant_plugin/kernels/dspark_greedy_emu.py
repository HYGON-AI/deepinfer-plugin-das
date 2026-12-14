# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import torch


def sample(logits, temperatures, logprobs_out, candidate_token_ids_out, is_verify,
           draft_logprobs, draft_ids, read_rows):
    work = logits.float() * (1.0 / temperatures).unsqueeze(1)
    logprobs = torch.log_softmax(work, dim=-1)
    if logprobs_out is not None:
        logprobs_out.copy_(logprobs)
        logprobs = logprobs_out
    tokens = logits.argmax(dim=-1).to(torch.int32)
    if candidate_token_ids_out is not None:
        candidate_token_ids_out.copy_(tokens)
        tokens = candidate_token_ids_out
    if draft_logprobs is None:
        return logprobs, tokens, None, None
    if is_verify is None or draft_ids is None:
        raise ValueError('Greedy verification requires draft IDs and verify mask')
    if read_rows is None:
        read_rows = torch.arange(logits.shape[0], device=logits.device)
    rows = read_rows.long()
    previous = draft_ids[rows]
    valid = (previous >= 0) & (previous < logits.shape[1])
    selected_lp = draft_logprobs[rows, previous.clamp(0, logits.shape[1] - 1).long()]
    selected_lp = torch.where(valid, selected_lp, -torch.inf)
    accepted = (~is_verify) | (valid & (previous == tokens))
    return logprobs, tokens, accepted, selected_lp
