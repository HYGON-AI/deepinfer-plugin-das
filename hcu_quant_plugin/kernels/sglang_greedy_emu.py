# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Greedy argmax with lowest-index ties and existing transformed logprobs."""
import torch


def sample(logits, temperatures, logprobs_out=None):
    work = logits.float() * (1.0 / temperatures).unsqueeze(1)
    lp = torch.log_softmax(work, dim=-1)
    if logprobs_out is not None:
        logprobs_out.copy_(lp)
        lp = logprobs_out
    tokens = logits.argmax(dim=-1).to(torch.int32)
    return lp, tokens
