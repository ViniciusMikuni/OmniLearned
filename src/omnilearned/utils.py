import math
import os
from copy import deepcopy

import torch
import torch.distributed as dist
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import nn

from .matching import gpu_linear_sum_assignment


def get_model_parameters(model_size):
    model_dict = {}
    if model_size == "small":
        model_dict["num_transformers"] = 8
        model_dict["num_transformers_head"] = 2
        model_dict["num_tokens"] = 4
        model_dict["num_heads"] = 8
        model_dict["base_dim"] = 128
        model_dict["mlp_ratio"] = 2

    elif model_size == "lite":
        model_dict["num_transformers"] = 8
        model_dict["num_transformers_head"] = 2
        model_dict["num_tokens"] = 4
        model_dict["num_heads"] = 8
        model_dict["base_dim"] = 128
        model_dict["mlp_ratio"] = 2
        model_dict["use_local"] = False

    elif model_size == "dense":
        model_dict["num_transformers"] = 8
        model_dict["num_transformers_head"] = 2
        model_dict["num_tokens"] = 4
        model_dict["num_heads"] = 8
        model_dict["base_dim"] = 128
        model_dict["mlp_ratio"] = 2
        model_dict["use_local"] = False
        model_dict["use_attn"] = False

    elif model_size == "medium":
        model_dict["num_transformers"] = 12
        model_dict["num_transformers_head"] = 2
        model_dict["num_tokens"] = 4
        model_dict["num_heads"] = 16
        model_dict["base_dim"] = 512
        model_dict["mlp_ratio"] = 2

    elif model_size == "large":
        model_dict["num_transformers"] = 28
        model_dict["num_transformers_head"] = 4
        model_dict["num_tokens"] = 4
        model_dict["num_heads"] = 32
        model_dict["base_dim"] = 1024
        model_dict["mlp_ratio"] = 2
    else:
        raise ValueError(f"Invalid model size: {model_size}")

    return model_dict


class CLIPLoss(nn.Module):
    def get_logits(
        self,
        clean_features: torch.FloatTensor,
        perturbed_features: torch.FloatTensor,
        logit_scale: float,
    ) -> tuple[torch.FloatTensor, torch.FloatTensor]:
        clean_features = F.normalize(clean_features, dim=-1, eps=1e-3)

        perturbed_features = F.normalize(perturbed_features, dim=-1, eps=1e-3)

        logits_per_clean = logit_scale * clean_features @ perturbed_features.T
        return logits_per_clean, logits_per_clean.T

    def forward(
        self,
        clean_features: torch.FloatTensor,
        perturbed_features: torch.FloatTensor,
        weight=None,
        logit_scale: float = 2.74,
        output_dict: bool = False,
    ) -> torch.FloatTensor:
        logits_per_clean, logits_per_perturbed = self.get_logits(
            clean_features, perturbed_features, logit_scale
        )

        labels = torch.arange(
            logits_per_clean.shape[0], device=clean_features.device, dtype=torch.long
        )
        total_loss = (
            F.cross_entropy(logits_per_clean, labels, reduction="none")
            + F.cross_entropy(logits_per_perturbed, labels, reduction="none")
        ) / 2
        if weight is not None:
            total_loss = torch.mean(weight.reshape(-1) * total_loss)
        else:
            total_loss = total_loss.mean()
        return {"contrastive_loss": total_loss} if output_dict else total_loss


def met_ht_loss(x_hat, x, mask, mask_logits, eps=1e-8):
    """Compare transverse momentum sums, normalized by the target HT."""

    def sums(features, weights):
        phi, log_pt = features[..., 1:3].unbind(-1)
        pt = log_pt.exp() * weights
        transverse = torch.stack(
            ((pt * phi.cos()).sum(-1), (pt * phi.sin()).sum(-1)), dim=-1
        )
        return torch.stack((transverse.norm(dim=-1), pt.sum(-1)), dim=-1)

    valid = mask.reshape(x.shape[:2]).bool()
    truth = sums(torch.where(valid[..., None], x, 0.0), valid)
    # Combine log-pT and log-presence before exponentiating.
    pred = torch.cat(
        (
            x_hat[..., :2],
            x_hat[..., 2:3] + F.logsigmoid(mask_logits.reshape(*x_hat.shape[:2], 1)),
        ),
        dim=-1,
    )
    prediction = sums(pred, 1.0)
    nonempty = valid.any(-1)
    scale = torch.where(nonempty, truth[:, 1].clamp_min(eps), 1.0)
    residual = torch.where(nonempty[:, None], prediction - truth, 0.0)
    error = residual / scale[:, None]
    per_event = F.smooth_l1_loss(
        error, torch.zeros_like(error), reduction="none"
    ).sum(-1)
    return per_event.sum() / nonempty.sum().clamp_min(1)


def jet_mass_loss(x_hat, x, mask, mask_logits, eps=1e-8):
    """Massless-constituent approximation; features: deta, dphi, log_pt, log_E."""

    def mass_and_scale(features, weights):
        # Zero padding before nonlinear operations.
        features = torch.where(weights[..., None] > 0, features, 0.0)
        eta, phi, log_pt = features[..., :3].unbind(-1)
        pt = log_pt.exp() * weights

        energy = (pt * eta.cosh()).sum(-1)
        px = (pt * phi.cos()).sum(-1)
        py = (pt * phi.sin()).sum(-1)
        pz = (pt * eta.sinh()).sum(-1)

        mass2 = energy.square() - px.square() - py.square() - pz.square()
        mass = (mass2.clamp_min(0) + eps).sqrt()
        return mass, pt.sum(-1)

    mask = mask.reshape(x.shape[:2]).bool()
    target_mass, target_scale = mass_and_scale(x, mask.float())
    pred_mass, _ = mass_and_scale(x_hat, mask_logits.reshape(x_hat.shape[:2]).sigmoid())

    valid = mask.any(-1)
    scale = target_scale.detach().clamp_min(eps)
    error = (pred_mass - target_mass) / scale

    per_jet = F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none")
    return (per_jet * valid).sum() / valid.sum().clamp_min(1)


def jet_efps(features, mask=None, mask_logits=None):
    """Four connected tree EFPs, with kappa=beta=1 and R=1.

    Order: single edge, two-edge path, three-edge star, three-edge path.
    Features start with (eta, phi, log pT); eta is used as in the massless
    mass/EMD losses. Normalized pT weights include sigmoid(mask_logits) for
    predictions, or a hard validity mask for targets. All four polynomials
    share the same angular matrix and take O(N**2) work, without matching.
    """
    with torch.autocast(device_type=features.device.type, enabled=False):
        if features.dtype in (torch.float16, torch.bfloat16):
            features = features.float()
        valid = (
            torch.ones(features.shape[:2], device=features.device, dtype=torch.bool)
            if mask is None
            else mask.reshape(features.shape[:2]).bool()
        )
        # Sanitize padding before any nonlinear operation, including log pT.
        x = torch.where(valid[..., None], features[..., :3], 0.0)
        if x.shape[1] == 0:
            return x.sum((1, 2))[:, None].expand(-1, 4)
        log_weight = x[..., 2]
        if mask_logits is not None:
            logits = mask_logits.reshape(valid.shape).to(x.dtype)
            logits = torch.where(valid, logits, 0.0)
            log_weight = log_weight + F.logsigmoid(logits)
        log_weight = log_weight.masked_fill(~valid, -torch.inf)
        # Softmax of an empty target must not evaluate (-inf) - (-inf).
        log_weight = torch.where(valid.any(-1, keepdim=True), log_weight, 0.0)
        z = log_weight.softmax(-1).masked_fill(~valid, 0.0)
        deta = x[:, :, None, 0] - x[:, None, :, 0]
        dphi = x[:, :, None, 1] - x[:, None, :, 1]
        dphi = (dphi + math.pi).remainder(2 * math.pi) - math.pi
        # vector_norm supplies a finite zero subgradient for coincident points.
        theta = torch.linalg.vector_norm(torch.stack((deta, dphi), -1), dim=-1)
        s = torch.bmm(theta, z.unsqueeze(-1)).squeeze(-1)
        zs = z * s
        return torch.stack(
            (
                zs.sum(-1),
                (zs * s).sum(-1),
                (zs * s.square()).sum(-1),
                (zs * torch.bmm(theta, zs.unsqueeze(-1)).squeeze(-1)).sum(-1),
            ),
            dim=-1,
        )


def jet_efp_loss(x_hat, x, mask, mask_logits, scales=None):
    """Mean of four standardized SmoothL1 errors over nonempty target jets.

    ``scales`` are fixed positive training-set standard deviations in jet_efps
    order. train.py estimates them once and stores them in the checkpoint;
    direct callers may omit them to use unscaled, dimensionless EFP errors.
    No statistics are estimated from predictions or the current loss batch.
    """
    valid = mask.reshape(x.shape[:2]).bool()
    pred = jet_efps(x_hat, mask_logits=mask_logits)
    with torch.no_grad():
        target = jet_efps(x, mask=valid)
    scale = (
        pred.new_ones(4)
        if scales is None
        else torch.as_tensor(scales, device=pred.device, dtype=pred.dtype).detach()
    )
    if scale.shape != (4,):
        raise ValueError("EFP scales must contain four positive values")
    error = (pred - target) / scale
    per_jet = F.smooth_l1_loss(error, torch.zeros_like(error), reduction="none").mean(
        -1
    )
    nonempty = valid.any(-1)
    return (per_jet * nonempty).sum() / nonempty.sum().clamp_min(1)


def emd_loss(
    x_hat,
    x,
    mask,
    mask_logits,
    R=1.0,
    blur=0.02,
    blur_start=None,
    n_iter=50,
    scaling=0.2,
    wrap_phi=True,
    unroll=True,
    eps=None,
):
    """Normalized-pT angular transport with the validated 90-step reference.

    Features start with (eta, phi, log pT, log E). The ground cost is DeltaR/R;
    log E and any later features do not enter it. Predicted transport masses
    are proportional to sigmoid(mask_logits)*pT, truth masses to valid truth
    pT. Log-space normalization avoids exp(log pT) overflow/underflow. There
    are no PID costs or charge categories.

    The default schedule is 20 updates at 25*blur, 20 at 5*blur, then n_iter
    updates at blur, followed by differentiable marginal correction. This is
    an entropic approximation, not an exact EMD or a debiased divergence.
    unroll=True differentiates all updates without activation checkpointing.
    Five consecutive updates are compiled together on CPU and CUDA. The default
    solve retains all 90 updates (20 + 20 + 50) and their full gradients.
    eps optionally overrides the minimum positive mass; by default the dtype's
    smallest normal value is used. Empty events are excluded from the average,
    preserving OmniLearned's existing reduction.
    """
    if x_hat.dim() != 3 or x.dim() != 3:
        raise ValueError("x_hat and x must be (B, *, F)")
    B, M, D = x_hat.shape
    N = x.shape[1]
    if x.shape[0] != B or x.shape[2] != D or D < 3:
        raise ValueError(
            "particle sets must share batch/feature dimensions and contain eta, phi, log pT"
        )
    if tuple(mask.shape) not in ((B, N), (B, N, 1)):
        raise ValueError("mask must have shape (B, N) or (B, N, 1)")
    if tuple(mask_logits.shape) not in ((B, M), (B, M, 1)):
        raise ValueError("mask_logits must have shape (B, M) or (B, M, 1)")
    if not math.isfinite(R) or R <= 0:
        raise ValueError("R must be finite and positive")
    if not math.isfinite(blur) or blur <= 0 or n_iter < 1 or int(n_iter) != n_iter:
        raise ValueError(
            "blur must be finite and positive and n_iter a positive integer"
        )
    if blur_start is not None and (not math.isfinite(blur_start) or blur_start <= 0):
        raise ValueError("blur_start must be finite and positive")
    if not math.isfinite(scaling) or not 0 < scaling <= 1:
        raise ValueError("scaling must be in (0, 1]")
    if eps is not None and (not math.isfinite(eps) or not 0 < eps < 1):
        raise ValueError("eps must be a finite mass floor between zero and one")
    valid = mask.reshape(B, N).bool()
    nonempty = valid.any(dim=1)
    if not nonempty.any():
        return x_hat.sum() * 0.0 + mask_logits.sum() * 0.0
    if M == 0:
        raise ValueError("angular transport needs predicted slots for nonempty targets")

    with torch.autocast(device_type=x_hat.device.type, enabled=False):
        dtype = torch.float64 if x_hat.dtype == torch.float64 else torch.float32
        pred = x_hat[nonempty].to(dtype)
        valid = valid[nonempty]
        truth = x[nonempty].to(dtype)
        truth = torch.where(valid[..., None], truth, 0.0)
        logits = mask_logits.reshape(B, M)[nonempty].to(dtype)
        tiny = torch.finfo(dtype).tiny
        floor = tiny if eps is None else max(tiny, eps)

        a = (pred[..., 2] + F.logsigmoid(logits)).softmax(dim=1).clamp_min(floor)
        b = truth[..., 2].masked_fill(~valid, -torch.inf).softmax(dim=1)
        b = b.clamp_min(floor).masked_fill(~valid, 0.0)
        a = a / a.sum(dim=1, keepdim=True)
        b = b / b.sum(dim=1, keepdim=True)
        log_a = a.log()
        log_b = b.clamp_min(tiny).log().masked_fill(~valid, -torch.inf)

        d_eta = pred[:, :, None, 0] - truth[:, None, :, 0]
        d_phi = pred[:, :, None, 1] - truth[:, None, :, 1]
        if wrap_phi:
            d_phi = torch.remainder(d_phi + math.pi, 2.0 * math.pi) - math.pi
        # Unlike sqrt(distance**2), vector_norm has a finite zero subgradient.
        C = torch.linalg.vector_norm(torch.stack((d_eta, d_phi), dim=-1), dim=-1) / R
        return _transport_cost(
            C,
            log_a,
            log_b,
            torch.ones(len(pred), dtype=torch.bool, device=pred.device),
            blur,
            blur_start,
            int(n_iter),
            scaling,
            unroll,
        )


def hungarian_loss(x_hat, x, mask, mask_logits, wrap_phi=True):
    """Return Hungarian-matched feature MSE and binary slot-presence targets.

    Inputs follow the other reconstruction losses: predicted features (B, M, D),
    truth features (B, N, D), truth mask (B, N) or (B, N, 1), and presence logits
    (B, M) or (B, M, 1). Matching includes -log(presence probability), computed
    stably as softplus(-mask_logits) with unit weight.

    Each valid truth particle is assigned to one distinct predicted slot using
    detached feature MSE plus the presence cost. CUDA inputs use the exact GPU
    Hungarian solver; CPU inputs use SciPy. Equally weighted feature errors are
    recomputed on the original device with gradients. The presence cost only
    selects assignments; it is not added to the returned MSE. Positive targets mark exactly
    the assigned slots; the caller trains presence with BCE over every slot.

    MSE is averaged over matched particles/features and then nonempty events,
    as in the replaced sliced-Wasserstein term. Empty events have all-zero
    presence targets; an entirely empty batch has a graph-connected zero MSE.
    Too few predicted slots raises instead of silently omitting truth particles.

    Features are eta, phi, log pT, log E (and any other continuous features).
    Phi residuals are wrapped to [-pi, pi) by default, as in OmniHEP. Set
    wrap_phi=False explicitly for generic nonangular features. MSE retains its
    normalization by the number of continuous features, normally four.
    No PID prediction, particle-type cost or charge partition is introduced.
    """
    if x_hat.ndim != 3 or x.ndim != 3:
        raise ValueError("x_hat and x must be (B, *, D)")
    B, M, D = x_hat.shape
    if x.shape[0] != B or x.shape[2] != D or D == 0:
        raise ValueError("x_hat and x must have matching batch and feature dimensions")
    if wrap_phi and D < 2:
        raise ValueError("wrap_phi requires feature 1 to contain phi")
    N = x.shape[1]
    if tuple(mask.shape) not in ((B, N), (B, N, 1)):
        raise ValueError("mask must have shape (B, N) or (B, N, 1)")
    if tuple(mask_logits.shape) not in ((B, M), (B, M, 1)):
        raise ValueError("mask_logits must have shape (B, M) or (B, M, 1)")
    valid = mask.reshape(B, N).bool()

    with torch.autocast(device_type=x_hat.device.type, enabled=False):
        dtype = torch.float64 if x_hat.dtype == torch.float64 else torch.float32
        pred, truth = x_hat.to(dtype), x.to(dtype)
        logits = mask_logits.reshape(B, M).to(dtype)
        backend = _hungarian_loss_gpu if pred.is_cuda else _hungarian_loss_cpu
        return backend(pred, truth, valid, logits, wrap_phi)


def _feature_mse(pred, target, wrap_phi):
    """Equal feature weights, with the existing optional periodic phi residual."""
    delta = pred - target
    if wrap_phi:
        phi = torch.remainder(delta[..., 1:2] + math.pi, 2 * math.pi) - math.pi
        delta = torch.cat((delta[..., :1], phi, delta[..., 2:]), dim=-1)
    return delta.square().mean(dim=-1)


def _hungarian_loss_cpu(pred, truth, valid, logits, wrap_phi):
    """Preserve the existing centered, transposed SciPy assignment."""
    B, M, _ = pred.shape
    presence_target = pred.new_zeros((B, M))
    event_losses = []
    for b in range(B):
        target = truth[b, valid[b]]
        if len(target) > M:
            raise ValueError(
                "num_part must accommodate every real particle in encoder mode: "
                f"event {b} has {len(target)} valid truth particles but {M} slots"
            )
        if len(target) == 0:
            continue
        with torch.no_grad():
            cost = _feature_mse(pred[b, :, None, :], target[None, :, :], wrap_phi)
            cost = cost + F.softplus(-logits[b])[:, None]
            # Every truth column is assigned once: subtracting its minimum
            # and transposing preserve the rectangular assignment objective.
            assignment_cost = cost.cpu().numpy().astype("float64")
            assignment_cost -= assignment_cost.min(axis=0, keepdims=True)
            cols, rows = linear_sum_assignment(assignment_cost.T.copy())
            rows = torch.as_tensor(rows, device=pred.device, dtype=torch.long)
            cols = torch.as_tensor(cols, device=pred.device, dtype=torch.long)
            presence_target[b, rows] = 1.0
        event_losses.append(_feature_mse(pred[b, rows], target[cols], wrap_phi).mean())

    mse = torch.stack(event_losses).mean() if event_losses else pred.sum() * 0.0
    return mse, presence_target


@torch.no_grad()
def _gpu_matching_cost(pred, truth, valid, logits, wrap_phi):
    """Build kinematic MSE + presence cost without a full 4D feature tensor."""
    batch, slots, features = pred.shape
    rows = truth.shape[1]
    cost = pred.new_empty((batch, rows, slots))
    presence = F.softplus(-logits)[:, None, :]
    # Limit each temporary broadcast feature tensor to approximately 32 MiB.
    chunk = max(
        1,
        min(
            32,
            (32 * 1024 * 1024)
            // max(1, batch * slots * features * pred.element_size()),
        ),
    )
    for start in range(0, rows, chunk):
        end = min(rows, start + chunk)
        target = torch.where(valid[:, start:end, None], truth[:, start:end], 0.0)
        cost[:, start:end] = (
            _feature_mse(pred[:, None], target[:, :, None], wrap_phi) + presence
        )
    return cost


def _hungarian_loss_gpu(pred, truth, valid, logits, wrap_phi):
    """GPU matching and gradients, retaining the nonempty-event reduction.

    Costs, masks, assignments and presence targets stay on the GPU. Process
    at most 128 MiB of dense costs at once, except if one event exceeds that.
    No value-dependent host branching or particle-index downloads are needed.
    """
    batch, slots, features = pred.shape
    rows = truth.shape[1]
    presence_target = pred.new_zeros((batch, slots))
    if not batch or not rows:
        return pred.sum() * 0.0, presence_target
    if not slots:
        torch._assert_async(
            ~valid.any(), "Hungarian matching needs slots for valid truth particles"
        )
        return pred.sum() * 0.0, presence_target
    events_per_chunk = max(
        1, (128 * 1024 * 1024) // max(1, rows * slots * pred.element_size())
    )
    assignments = []
    with torch.no_grad():
        for start in range(0, batch, events_per_chunk):
            end = min(batch, start + events_per_chunk)
            cost = _gpu_matching_cost(
                pred[start:end],
                truth[start:end],
                valid[start:end],
                logits[start:end],
                wrap_phi,
            )
            with torch.profiler.record_function("loss/hungarian_assignment_CUDA"):
                assignments.append(gpu_linear_sum_assignment(cost, valid[start:end]))
            del cost
        indices = torch.cat(assignments).clamp_min(0)
        presence_target.scatter_add_(1, indices, valid.to(pred.dtype))

    matched = pred.gather(1, indices[..., None].expand(-1, -1, features))
    # Sanitize padded rows before residuals, including nonfinite truth padding.
    matched = torch.where(valid[..., None], matched, 0.0)
    target = torch.where(valid[..., None], truth, 0.0)
    per_truth = _feature_mse(matched, target, wrap_phi)
    counts = valid.sum(dim=1)
    per_event = per_truth.sum(dim=1) / counts.clamp_min(1)
    return per_event.sum() / (counts > 0).sum().clamp_min(1), presence_target


def sliced_wasserstein_loss(
    x_hat,
    x,
    mask,
    mask_logits,
    n_projections=32,
    projections=None,
):
    """
    Weighted sliced Wasserstein-1 reconstruction loss.

    Args:
        x_hat: Predicted point cloud, (B, M, D).
        x: Target point cloud, (B, N, D).
        mask: Valid target particles, (B, N) or (B, N, 1).
        mask_logits: Predicted presence logits, (B, M) or (B, M, 1).
        n_projections: Number of random projection directions.
        projections: Optional fixed directions, (D, K).

    Returns:
        Scalar loss averaged over directions and nonempty events.

    Each projected weighted W1 distance is computed exactly.
    The average over finitely many directions approximates sliced W1.
    """
    B, M, D = x_hat.shape
    N = x.shape[1]

    if n_projections < 1:
        raise ValueError("n_projections must be positive")

    mask = mask.reshape(B, N).bool()
    logits = mask_logits.reshape(B, M)
    nonempty = mask.any(dim=1)

    if M == 0 or N == 0 or not nonempty.any():
        return x_hat.sum() * 0.0 + logits.sum() * 0.0

    with torch.autocast(device_type=x_hat.device.type, enabled=False):
        dtype = torch.float64 if x_hat.dtype == torch.float64 else torch.float32

        pred = x_hat[nonempty].to(dtype)
        valid = mask[nonempty]
        target = x[nonempty].to(dtype)
        target = torch.where(valid[..., None], target, 0.0)
        logits = logits[nonempty].to(dtype)

        # Normalize sigmoid probabilities without numerical underflow.
        pred_weights = F.logsigmoid(logits).softmax(dim=1)
        target_weights = valid.to(dtype)
        target_weights = target_weights / target_weights.sum(dim=1, keepdim=True)

        if projections is None:
            directions = torch.randn(D, n_projections, device=pred.device, dtype=dtype)
        else:
            directions = projections.to(device=pred.device, dtype=dtype)
            if (
                directions.ndim != 2
                or directions.shape[0] != D
                or directions.shape[1] == 0
            ):
                raise ValueError("projections must have shape (D, K), K > 0")

        norms = directions.norm(dim=0, keepdim=True)
        if (norms == 0).any():
            raise ValueError("Projection directions must be nonzero")
        directions = directions / norms

        # Merge the projected supports of the two distributions.
        positions = torch.cat((pred @ directions, target @ directions), dim=1)
        signed_weights = torch.cat((pred_weights, -target_weights), dim=1)
        signed_weights = signed_weights[..., None].expand_as(positions)

        positions, order = positions.sort(dim=1)
        signed_weights = signed_weights.gather(1, order)

        # W1 = integral of the absolute difference between the two CDFs.
        cdf_difference = signed_weights.cumsum(dim=1)[:, :-1]
        interval_widths = positions[:, 1:] - positions[:, :-1]

        return (cdf_difference.abs() * interval_widths).sum(dim=1).mean()


def _sinkhorn_update(kernel, log_a, log_b, v):
    u = log_a - torch.logsumexp(kernel + v[:, None, :], dim=2)
    v = log_b - torch.logsumexp(kernel + u[:, :, None], dim=1)
    return u, v


def _sinkhorn_five_updates(kernel, log_a, log_b, v):
    """The same five ordered log-Sinkhorn updates, compiled as one block."""
    for _ in range(5):
        u, v = _sinkhorn_update(kernel, log_a, log_b, v)
    return u, v


_compiled_sinkhorn_five_updates = torch.compile(
    _sinkhorn_five_updates,
    fullgraph=True,
    dynamic=True,
    options={"compile_threads": 1},
)


def _sinkhorn_plan(C, log_a, log_b, blur, blur_start, n_iter, scaling, unroll):
    """90 updates by default, grouped in fives, with no checkpoint recomputation.

    The schedule, log-domain normalization and differentiable marginal
    correction match the reference. Compilation applies on CPU and CUDA;
    it changes execution, not the transport objective or iteration count.
    """
    start = 25.0 * blur if blur_start is None else max(blur, float(blur_start))
    schedule = ((start, 20), (max(blur, start * scaling), 20), (blur, n_iter))
    v = torch.zeros_like(log_b).masked_fill(~torch.isfinite(log_b), -torch.inf)

    def solve(cost, la, lb, initial_v):
        v = initial_v
        previous = start
        for temperature, steps in schedule:
            v = v * (previous / temperature)
            kernel = -cost / temperature
            blocks, remainder = divmod(steps, 5)
            for _ in range(blocks):
                u, v = _compiled_sinkhorn_five_updates(kernel, la, lb, v)
            # Preserve custom n_iter values that are not multiples of five.
            for _ in range(remainder):
                u, v = _sinkhorn_update(kernel, la, lb, v)
            previous = temperature
        return u, v

    if unroll:
        u, v = solve(C, log_a, log_b, v)
    else:
        # Retain the previous explicit approximate-gradient opt-in. Training
        # uses the default unroll=True and differentiates every update.
        with torch.no_grad():
            _, v = solve(C, log_a, log_b, v)
        u, v = _sinkhorn_update(-C / blur, log_a, log_b, v.detach())

    plan = torch.exp(-C / blur + u[:, :, None] + v[:, None, :])
    a, b = log_a.exp(), log_b.exp()
    tiny = torch.finfo(C.dtype).tiny
    plan = plan * (a / plan.sum(2).clamp_min(tiny)).clamp_max(1.0)[:, :, None]
    plan = plan * (b / plan.sum(1).clamp_min(tiny)).clamp_max(1.0)[:, None, :]
    residual_a = (a - plan.sum(2)).clamp_min(0.0)
    residual_b = (b - plan.sum(1)).clamp_min(0.0)
    residual_mass = residual_a.sum(1).clamp_min(torch.finfo(C.dtype).eps)
    return (
        plan
        + residual_a[:, :, None] * residual_b[:, None, :] / residual_mass[:, None, None]
    )


def _transport_cost(
    C, log_a, log_b, valid_jet, blur, blur_start, n_iter, scaling, unroll
):
    plan = _sinkhorn_plan(C, log_a, log_b, blur, blur_start, n_iter, scaling, unroll)
    per_event = (plan * C).sum(dim=(1, 2))
    per_event = torch.where(valid_jet, per_event, torch.zeros_like(per_event))
    return per_event.sum() / valid_jet.sum().clamp_min(1)


def shadow_copy(model):
    ema_model = deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    return ema_model


def get_checkpoint_name(tag):
    return f"best_model_{tag}.pt"


def ddp_setup():
    local = int(os.environ.get("LOCAL_RANK", "0"))
    rank, size = (
        int(os.environ.get("RANK", "0")),
        int(os.environ.get("WORLD_SIZE", "1")),
    )
    if torch.cuda.is_available():
        torch.cuda.set_device(local)
    if size > 1 and not dist.is_initialized():
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
    return local, rank, size


def get_param_groups(model, wd, lr, lr_factor=1.0, fine_tune=False, freeze=False):
    groups = {}
    for name, p in model.named_parameters():
        if freeze and name.startswith("body."):
            keep_trainable = name.startswith(
                (
                    "body.embed.",
                    "body.local_physics.",
                    "body.cond_embed.",
                    "body.add_embed.",
                    "body.token",
                )
            )

            if not keep_trainable:
                p.requires_grad = False
        if p.requires_grad:
            decay = 0.0 if any(key in name for key in ("norm", "token")) else wd
            is_new_layer = name.startswith(
                (
                    "classifier.out",
                    "lca_head.",
                    "generator",
                    "body.cond",
                    "body.add_embed",
                    "body.local_physics",
                    "body.embed",
                    "body.interaction",
                )
            )
            rate = lr * lr_factor if fine_tune and is_new_layer else lr
            groups.setdefault((decay, rate), []).append(p)
    return [{"params": ps, "weight_decay": d, "lr": r} for (d, r), ps in groups.items()]


def lca_loss(logits, labels, particle_mask):
    """Mean cross entropy over distinct supervised particle pairs in the batch."""
    if labels is None or logits.shape[:3] != labels.shape:
        raise ValueError(
            "LCA logits and labels must share (batch, particles, particles)"
        )
    valid = (labels >= 0) & particle_mask[:, :, None] & particle_mask[:, None, :]
    valid = valid.triu(diagonal=1)
    # Sum also yields a differentiable zero when an entire batch has no pairs.
    total = F.cross_entropy(
        logits[valid].float(), labels[valid].long(), reduction="sum"
    )
    return total / valid.sum().clamp_min(1)


def b_assignment_targets(leaf_b_side, b_pdg_at_decay, particle_mask):
    """Map generator side indices to unrelated, pad, B+, B-, B0, anti-B0."""
    if leaf_b_side is None or b_pdg_at_decay is None:
        raise ValueError("LCA training requires both leaf_b_side and b_pdg_at_decay in the HDF5 files")
    if leaf_b_side.shape != particle_mask.shape or b_pdg_at_decay.shape != (len(particle_mask), 2):
        raise ValueError("Expected leaf_b_side [batch, particles] and b_pdg_at_decay [batch, 2]")

    # The loader validates the two signed PDGs. Mixing can give equal flavors.
    classes = 2 + 2 * (b_pdg_at_decay.abs() == 511).long() + (b_pdg_at_decay < 0)
    target = classes.gather(1, leaf_b_side.long().clamp_min(0))
    target.masked_fill_(leaf_b_side < 0, 0)
    return target.masked_fill_(~particle_mask, 1)


def b_assignment_loss(logits, leaf_b_side, b_pdg_at_decay, particle_mask):
    """Fixed flavor labels, with equal weight per nonempty event."""
    if logits.shape != (*particle_mask.shape, 6):
        raise ValueError("Expected six B assignment logits per particle")
    target = b_assignment_targets(leaf_b_side, b_pdg_at_decay, particle_mask)
    nll = F.cross_entropy(
        logits.float().flatten(0, 1), target.flatten(), ignore_index=1, reduction="none"
    ).view_as(target)
    counts = particle_mask.sum(dim=1)
    per_event = nll.sum(dim=1) / counts.clamp_min(1)
    return per_event.sum() / (counts > 0).sum().clamp_min(1)


def get_loss(
    outputs,
    y,
    mode,
    class_cost=None,
    gen_cost=None,
    use_event_loss=False,
    use_clip=False,
    clip_loss=None,
    logs=None,
    data_pid=None,
    efp_scales=None,
    lca_labels=None,
    leaf_b_side=None,
    b_pdg_at_decay=None,
):
    terms, zero = {}, outputs["x"].sum() * 0

    def class_loss(pred, weight=None):
        if "regression" in mode:
            per = (pred.float() - y.reshape_as(pred)).square().flatten(1).mean(1)
        else:
            target = y.long().reshape(-1)
            balance = (
                torch.bincount(target, minlength=pred.shape[-1])
                .float()
                .clamp_min(1)
                .reciprocal()[target]
            )
            balance = balance / balance.mean()
            if use_event_loss:
                per = torch.zeros(len(y), device=pred.device, dtype=torch.float32)
                for select, start, stop in (
                    (target < 200, 0, 200),
                    (target >= 200, 200, pred.shape[-1]),
                ):
                    if select.any():
                        per[select] = F.cross_entropy(
                            pred[select, start:stop],
                            target[select] - start,
                            reduction="none",
                        )
            else:
                per = F.cross_entropy(pred, target, reduction="none")
            per *= balance
        return (per if weight is None else per * weight.reshape(-1)).mean()

    if outputs.get("y_pred") is not None:
        terms["loss_class"] = class_loss(outputs["y_pred"])
    if outputs.get("y_perturb") is not None:
        terms["loss_perturbed"] = class_loss(
            outputs["y_perturb"], None if "regression" in mode else outputs["alpha"]
        )
    mask = outputs["mask"].squeeze(-1)
    if mode == "lca":
        terms["loss_lca"] = lca_loss(outputs["lca_logits"], lca_labels, mask)
        if "b_assignment_logits" in outputs:
            terms["loss_b_assignment"] = b_assignment_loss(
                outputs["b_assignment_logits"], leaf_b_side, b_pdg_at_decay, mask
            )
    if outputs.get("z_pred") is not None:
        pred = outputs["z_pred"]
        if data_pid is not None:
            if mode == "ftag":
                target = data_pid.reshape(mask.shape).long()
                live = mask & (target != -1)
                terms["loss_gen"] = (
                    F.cross_entropy(pred[live], target[live])
                    if live.any()
                    else pred.sum() * 0
                )
            else:
                target = data_pid.reshape_as(pred)
                err = (
                    (
                        torch.where(mask.unsqueeze(-1), pred.float(), 0.0)
                        - torch.where(mask.unsqueeze(-1), target, 0.0)
                    )
                    .square()
                    .mean(-1)
                )
                terms["loss_gen"] = (
                    (err * mask).sum(1) / mask.sum(1).clamp_min(1)
                ).mean()
        else:
            err = outputs["v_weight"] * (pred.float() - outputs["v"]).square()
            terms["loss_gen"] = (
                (err * mask.unsqueeze(-1)).sum((1, 2)) / mask.sum(1).clamp_min(1)
            ).mean()
    if outputs.get("x_hat") is not None:
        with torch.autocast(device_type=outputs["x"].device.type, enabled=False):
            args = (
                outputs["x_hat"].float(),
                outputs["x"].float(),
                outputs["mask"].reshape(*outputs["x"].shape[:2], 1),
                outputs["mask_logits"].reshape(outputs["x_hat"].shape[:2]).float(),
            )
            reconstruction_mse, presence_target = hungarian_loss(*args)
            reconstruction_emd = emd_loss(*args)
            reconstruction = reconstruction_emd + reconstruction_mse
            if mode == "encoder":
                transverse = met_ht_loss(*args)
                reconstruction = reconstruction + transverse
                if logs is not None:
                    logs["loss_met_ht"] = transverse.detach()
            else:
                mass_efp = jet_mass_loss(*args) + jet_efp_loss(*args, scales=efp_scales)
                presence = F.binary_cross_entropy_with_logits(
                    args[3].reshape_as(presence_target), presence_target
                )
                reconstruction = reconstruction + mass_efp + presence
                if logs is not None:
                    logs["loss_mass_efp"] = mass_efp.detach()
                    logs["loss_exist"] = presence.detach()
        if logs is not None:
            logs["loss_emd"] = reconstruction_emd.detach()
            # The legacy loss_ot key records Hungarian-matched feature MSE.
            logs["loss_ot"] = reconstruction_mse.detach()
        terms["loss_ae"] = reconstruction
    if (
        use_clip
        and outputs.get("x_body") is not None
        and outputs.get("z_body") is not None
    ):
        terms["loss_clip"] = (clip_loss or CLIPLoss())(
            outputs["x_body"].flatten(1), outputs["z_body"].flatten(1), outputs["alpha"]
        )

    loss = sum(terms.values(), zero)
    terms["loss"] = loss
    if logs is not None:
        for key, value in terms.items():
            logs[key] = logs.get(key, 0.0) + value.detach()
    return loss
