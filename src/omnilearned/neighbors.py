"""Exact within-event neighbors, bounded temporary distance memory."""

import math

import torch


def wrapped_delta_phi(left, right):
    """Angular difference in [-pi, pi); already-small differences stay exact."""
    delta = left - right
    return delta - (2 * math.pi) * torch.floor((delta + math.pi) / (2 * math.pi))


@torch.no_grad()
def knn(points, mask, k, chunk_size=256, *, periodic_phi=False):
    if k < 1:
        raise ValueError("k must be positive")
    b, n, _ = points.shape
    valid = mask.reshape(b, n).bool()
    work = points.float().masked_fill(~valid[..., None], 0)
    if n == 0:
        return (torch.empty(0, device=points.device, dtype=torch.long),
                valid.new_zeros((b, 0, k, 1)))
    norms = work.square().sum(-1)
    indices_all, masks_all = [], []
    take = min(k, n)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        # Keep geometry in FP32 even inside a BF16 model autocast region.
        with torch.autocast(device_type=points.device.type, enabled=False):
            if periodic_phi:
                d = work.new_zeros((b, end - start, n))
                for axis in range(work.shape[-1]):
                    left = work[:, start:end, None, axis]
                    right = work[:, None, :, axis]
                    delta = wrapped_delta_phi(left, right) if axis == 1 else left - right
                    d.add_(delta.square())
            else:
                d = (
                    norms[:, start:end, None]
                    + norms[:, None, :]
                    - 2 * work[:, start:end] @ work.transpose(1, 2)
                )
        d = d.clamp_min_(0).masked_fill(~valid[:, None, :], torch.inf)
        local = torch.arange(end - start, device=points.device)
        d[:, local, local + start] = torch.inf
        distances, indices = d.topk(take, dim=-1, largest=False, sorted=True)
        live = distances.isfinite() & valid[:, start:end, None]
        if take < k:
            indices = torch.nn.functional.pad(indices, (0, k - take))
            live = torch.nn.functional.pad(live, (0, k - take))
        centers = torch.arange(start, end, device=points.device)[None, :, None]
        indices_all.append(torch.where(live, indices, centers))
        masks_all.append(live)
    indices = (
        torch.cat(indices_all, 1)
        + torch.arange(b, device=points.device)[:, None, None] * n
    )
    return indices.reshape(-1), torch.cat(masks_all, 1).unsqueeze(-1)
