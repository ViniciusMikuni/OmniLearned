"""Packed LHC interaction bias; the owning layer keeps all learned parameters.

Geometry stays in FP32 under AMP, while the existing MLP follows autocast.
Only valid unordered pairs are projected. The dense head-sized result is
assembled once; no dense pair-by-hidden-width tensor or pair list is retained.
"""

import math

import torch
from torch.utils.checkpoint import checkpoint

from omnilearned.neighbors import wrapped_delta_phi


_COMPILE_OPTIONS = {
    "max_autotune": False,
    "max_autotune_gemm": False,
    "triton.cudagraphs": False,
}


def _packed_layout(valid):
    counts = valid.sum(1, dtype=torch.int64)
    zero = counts.new_zeros(1)
    particle_offsets = torch.cat((zero, counts.cumsum(0)))
    pair_offsets = torch.cat((zero, (counts * (counts + 1) // 2).cumsum(0)))
    flat_valid = valid.reshape(-1)
    flat_index = torch.arange(flat_valid.numel(), device=valid.device)
    prefix = flat_valid.to(torch.int64).cumsum(0)
    destination = torch.where(
        flat_valid, prefix - 1, particle_offsets[-1] + flat_index - prefix
    )
    lookup = torch.empty_like(flat_index).scatter_(0, destination, flat_index)
    return lookup, particle_offsets, pair_offsets


def _packed_indices(lookup, particle_offsets, pair_offsets, start, stop):
    pair_id = torch.arange(start, stop, device=lookup.device)
    event = torch.searchsorted(pair_offsets[1:].contiguous(), pair_id, right=True)
    local = pair_id - pair_offsets[event]
    high = ((torch.sqrt(local.float() * 8.0 + 1.0) - 1.0) * 0.5).to(torch.int64)
    high = torch.where(high * (high + 1) // 2 > local, high - 1, high)
    high = torch.where((high + 1) * (high + 2) // 2 <= local, high + 1, high)
    low = local - high * (high + 1) // 2
    offset = particle_offsets[event]
    return event, lookup[offset + low], lookup[offset + high]


_compiled_indices = torch.compile(
    _packed_indices, fullgraph=True, dynamic=True, options=_COMPILE_OPTIONS
)


def _lhc_features(left, right):
    # Use ordinary delta-eta and periodic delta-phi for the three features. Compute
    # log products without exp(log_pT), avoiding low-precision overflow.
    # Double precision remains available for reference/gradient tests.
    dtype = torch.float64 if left.dtype == torch.float64 else torch.float32
    left, right = left.to(dtype), right.to(dtype)
    deta = left[..., 0] - right[..., 0]
    dphi = wrapped_delta_phi(left[..., 1], right[..., 1])
    dr2 = deta.square() + dphi.square()
    log_dr = 0.5 * torch.log(torch.where(dr2 > 0, dr2, 1.0))
    # cosh(deta)-cos(dphi), written without subtracting nearly equal values.
    # This is the same massless pair mass, including at the diagonal.
    angular = 2.0 * (torch.sinh(0.5 * deta).square() + torch.sin(0.5 * dphi).square())
    log_mass2 = (
        math.log(2.0) + left[..., 2] + right[..., 2]
        + torch.log(torch.where(angular > 0, angular, 1.0))
    )
    log_mass2 = torch.where(angular > 0, log_mass2, 0.0)
    log_kt = torch.where(
        dr2 > 0, torch.minimum(left[..., 2], right[..., 2]) + log_dr, 0.0
    )
    return torch.stack((log_mass2, log_dr, log_kt), -1)


def _project_pairs(particles, lookup, particle_offsets, pair_offsets, start, stop, mlp):
    _, row, col = _packed_indices(lookup, particle_offsets, pair_offsets, start, stop)
    return mlp(_lhc_features(particles[row], particles[col]))


_compiled_project_pairs = torch.compile(
    _project_pairs, fullgraph=True, dynamic=True, options=_COMPILE_OPTIONS
)


class _SymmetricBias(torch.autograd.Function):
    @staticmethod
    def forward(ctx, lookup, particle_offsets, pair_offsets, batch, length, *chunks):
        result = chunks[0].new_zeros((batch, chunks[0].shape[-1], length, length))
        ctx.save_for_backward(lookup, particle_offsets, pair_offsets)
        ctx.length = length
        ctx.chunk_sizes = tuple(chunk.shape[0] for chunk in chunks)
        indices = _compiled_indices if lookup.is_cuda else _packed_indices
        start = 0
        for chunk in chunks:
            stop = start + chunk.shape[0]
            event, row, col = indices(lookup, particle_offsets, pair_offsets, start, stop)
            row, col = row - event * length, col - event * length
            result[event, :, row, col] = chunk
            result[event, :, col, row] = chunk
            start = stop
        return result

    @staticmethod
    def backward(ctx, grad_output):
        lookup, particle_offsets, pair_offsets = ctx.saved_tensors
        matrix = grad_output.permute(0, 2, 3, 1)
        indices = _compiled_indices if lookup.is_cuda else _packed_indices
        gradients, start = [], 0
        for count in ctx.chunk_sizes:
            stop = start + count
            event, row, col = indices(lookup, particle_offsets, pair_offsets, start, stop)
            row, col = row - event * ctx.length, col - event * ctx.length
            upper = matrix[event, row, col]
            lower = matrix[event, col, row].masked_fill((row == col)[:, None], 0)
            gradients.append(upper + lower)
            start = stop
        return (None, None, None, None, None, *gradients)


def lhc_interaction_bias(particles, mask, mlp):
    """Return [batch, heads, N, N], with zeros at every padded pair.

    CUDA geometry/projection chunks are compiled. Large sets checkpoint their
    chunks; sets up to 256 particles avoid recomputation for training speed.
    This includes OmniLearned's usual 150-particle autoencoder workload.
    """
    batch, length, _ = particles.shape
    valid = mask.reshape(batch, length).bool()
    # Only eta, phi and log(pT) enter the existing interaction features.
    flat = particles[..., :3].masked_fill(~valid[..., None], 0).reshape(-1, 3)
    lookup, particle_offsets, pair_offsets = _packed_layout(valid)
    # One scalar synchronization per interaction call, not per pair/chunk.
    count = int(pair_offsets[-1].item())
    if count == 0:
        dtype = (
            torch.get_autocast_dtype(particles.device.type)
            if torch.is_autocast_enabled(particles.device.type)
            else mlp.fc2.weight.dtype
        )
        zero = flat.sum() * 0.0
        for parameter in mlp.parameters():
            zero = zero + parameter.sum() * 0.0
        return particles.new_zeros(
            (batch, mlp.fc2.out_features, length, length), dtype=dtype
        ) + zero.to(dtype)
    chunk_size = 64 * length * batch
    project = _compiled_project_pairs if particles.is_cuda else _project_pairs
    recompute = length > 256 and torch.is_grad_enabled() and (
        flat.requires_grad or any(p.requires_grad for p in mlp.parameters())
    )
    chunks = []
    for start in range(0, count, chunk_size):
        args = (flat, lookup, particle_offsets, pair_offsets, start, min(start + chunk_size, count), mlp)
        chunks.append(
            checkpoint(project, *args, use_reentrant=False) if recompute else project(*args)
        )
    return _SymmetricBias.apply(lookup, particle_offsets, pair_offsets, batch, length, *chunks)
