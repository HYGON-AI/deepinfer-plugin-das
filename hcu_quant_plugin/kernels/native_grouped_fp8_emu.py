import torch


def padded_starts(starts, ends):
    counts = (ends - starts).clamp_min(0)
    padded_counts = (counts + 255) // 256 * 256
    padded_ends = padded_counts.cumsum(0)
    return torch.cat((padded_ends.new_zeros(1), padded_ends[:-1]))
