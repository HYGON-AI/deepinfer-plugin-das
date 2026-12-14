# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import torch


def projection(x, fn, rms_eps):
    value = x.float()
    return (value @ fn.T) * torch.rsqrt(value.square().mean(-1, keepdim=True) + rms_eps)


def post(x, residual, post_mix, comb_res_mix, new_residual):
    trunk = x.float().unsqueeze(1) * post_mix
    trunk = trunk + torch.einsum("tij,tih->tjh", comb_res_mix, residual.float())
    new_residual.copy_(trunk)
    return new_residual.float()


def combine(trunk, mix):
    return (trunk * mix).sum(dim=1).to(torch.bfloat16)


def normalize(norm_input, rmsnorm_weight, rmsnorm_eps, rmsnorm_scale):
    value = norm_input.float()
    return (value * torch.rsqrt(value.square().mean(1) + rmsnorm_eps).unsqueeze(1)
            * (rmsnorm_weight.float() * rmsnorm_scale)).to(torch.bfloat16)
