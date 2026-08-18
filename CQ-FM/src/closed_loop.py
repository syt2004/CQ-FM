"""Matrix-free consequence-geometric closed-loop correction for Stage 3."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class ClosedLoopStep:
    action: Tensor
    correction: Tensor
    residual_before: Tensor
    residual_after_linearized: Tensor
    residual_after_actual: Tensor
    correction_norm: Tensor
    trust_region_active: Tensor
    cg_iterations: int
    objective_before: Tensor
    objective_after: Tensor
    accepted_step_size: float


def _batch_dot(left: Tensor, right: Tensor) -> Tensor:
    return (left.flatten(1) * right.flatten(1)).sum(dim=1)


def _expand_batch_scalar(value: Tensor, reference: Tensor) -> Tensor:
    return value.reshape(value.shape[0], *([1] * (reference.ndim - 1)))


def conjugate_gradient(
    operator: Callable[[Tensor], Tensor],
    rhs: Tensor,
    iterations: int,
    tolerance: float = 1e-6,
) -> Tensor:
    """Batched conjugate gradient over arbitrary action tensor shapes."""
    solution = torch.zeros_like(rhs)
    residual = rhs.clone()
    direction = residual.clone()
    residual_energy = _batch_dot(residual, residual)
    for _ in range(iterations):
        product = operator(direction)
        denominator = _batch_dot(direction, product).clamp_min(1e-12)
        alpha = residual_energy / denominator
        solution = solution + _expand_batch_scalar(alpha, solution) * direction
        next_residual = residual - _expand_batch_scalar(alpha, residual) * product
        next_energy = _batch_dot(next_residual, next_residual)
        if bool(torch.all(next_energy.sqrt() <= tolerance)):
            residual = next_residual
            break
        beta = next_energy / residual_energy.clamp_min(1e-12)
        direction = next_residual + _expand_batch_scalar(beta, direction) * direction
        residual = next_residual
        residual_energy = next_energy
    return solution


def consequence_geometric_correction(
    consequence_fn: Callable[[Tensor], Tensor],
    action: Tensor,
    target_consequence: Tensor,
    *,
    base_action: Tensor | None = None,
    consequence_weight: Tensor | None = None,
    prior_weight: float = 0.0,
    smoothness_weight: float = 0.0,
    damping: float = 1e-2,
    step_size: float = 1.0,
    trust_radius: float = 0.2,
    cg_iterations: int = 12,
    action_low: float | Tensor = -1.0,
    action_high: float | Tensor = 1.0,
    backtracking_steps: int = 6,
) -> ClosedLoopStep:
    """One full Stage-3 correction for Eq. (18--20), without forming J.

    The objective combines target consequence, the original VLA action prior,
    and first-difference temporal smoothness.  The damped Gauss--Newton system
    is solved with JVP/VJP products and batched conjugate gradient.
    """
    if base_action is None:
        base_action = action.detach()
    if action.ndim < 3 and smoothness_weight:
        raise ValueError("Temporal smoothness expects an action chunk [B, H, D].")

    def apply_weight(value: Tensor) -> Tensor:
        if consequence_weight is None:
            return value
        weight = consequence_weight.to(device=value.device, dtype=value.dtype)
        return value * weight

    def temporal_laplacian(value: Tensor) -> Tensor:
        if value.ndim < 3 or value.shape[1] < 2:
            return torch.zeros_like(value)
        difference = value[:, 1:] - value[:, :-1]
        result = torch.zeros_like(value)
        result[:, :-1] -= difference
        result[:, 1:] += difference
        return result

    def objective(value: Tensor) -> Tensor:
        effect_residual = consequence_fn(value) - target_consequence
        consequence_cost = 0.5 * _batch_dot(effect_residual, apply_weight(effect_residual))
        prior_cost = 0.5 * prior_weight * _batch_dot(value - base_action, value - base_action)
        if value.ndim >= 3 and value.shape[1] > 1:
            difference = value[:, 1:] - value[:, :-1]
            smoothness_cost = 0.5 * smoothness_weight * _batch_dot(difference, difference)
        else:
            smoothness_cost = torch.zeros_like(consequence_cost)
        return consequence_cost + prior_cost + smoothness_cost

    # Optimize on the feasible set.  Callers may supply a proposal just
    # outside the actuator limits (for example, before an environment-side
    # safety clip); Gauss--Newton must linearize at the projected point rather
    # than report a correction around an infeasible action.
    action_point = action.detach().clamp(action_low, action_high).requires_grad_(True)
    consequence, vjp_fn = torch.func.vjp(consequence_fn, action_point)
    residual = consequence - target_consequence
    gradient = (
        vjp_fn(apply_weight(residual))[0]
        + prior_weight * (action_point - base_action)
        + smoothness_weight * temporal_laplacian(action_point)
    )

    def normal_operator(vector: Tensor) -> Tensor:
        _, jvp = torch.func.jvp(consequence_fn, (action_point,), (vector,))
        return (
            vjp_fn(apply_weight(jvp))[0]
            + (prior_weight + damping) * vector
            + smoothness_weight * temporal_laplacian(vector)
        )

    direction = conjugate_gradient(normal_operator, gradient, cg_iterations)
    proposed_correction = -step_size * direction
    raw_norm = proposed_correction.flatten(1).norm(dim=1)
    radius = torch.as_tensor(trust_radius, device=raw_norm.device, dtype=raw_norm.dtype)
    if radius.ndim == 0:
        radius = radius.expand_as(raw_norm)
    else:
        radius = radius.reshape_as(raw_norm)
    scale = (radius / raw_norm.clamp_min(1e-12)).clamp(max=1.0)
    proposed_correction = proposed_correction * _expand_batch_scalar(scale, proposed_correction)
    objective_before = objective(action_point).detach()
    accepted_step = step_size

    # Projection changes the actual step near an actuator bound.  Always use
    # that realized correction for diagnostics and the linearized residual.
    corrected_action = (action_point + proposed_correction).clamp(action_low, action_high).detach()
    correction = corrected_action - action_point.detach()
    objective_after = objective(corrected_action).detach()
    for _ in range(backtracking_steps):
        if bool(torch.all(objective_after <= objective_before + 1e-8)):
            break
        proposed_correction = proposed_correction * 0.5
        accepted_step *= 0.5
        corrected_action = (action_point + proposed_correction).clamp(action_low, action_high).detach()
        correction = corrected_action - action_point.detach()
        objective_after = objective(corrected_action).detach()

    # Backtracking is finite.  A pathological nonlinear sample must fall back
    # to the current feasible action instead of accepting an objective
    # increase and violating the monotonic Stage-3 gate.
    accepted = objective_after <= objective_before + 1e-8
    if not bool(torch.all(accepted)):
        mask = _expand_batch_scalar(accepted, corrected_action)
        corrected_action = torch.where(mask, corrected_action, action_point.detach())
        correction = corrected_action - action_point.detach()
        objective_after = torch.where(accepted, objective_after, objective_before)
        if not bool(torch.any(accepted)):
            accepted_step = 0.0
    _, linearized_change = torch.func.jvp(
        consequence_fn,
        (action_point,),
        (correction,),
    )
    residual_after_actual = consequence_fn(corrected_action).detach() - target_consequence
    return ClosedLoopStep(
        action=corrected_action,
        correction=correction.detach(),
        residual_before=residual.detach(),
        residual_after_linearized=(residual + linearized_change).detach(),
        residual_after_actual=residual_after_actual,
        correction_norm=correction.flatten(1).norm(dim=1).detach(),
        trust_region_active=(raw_norm > radius).detach(),
        cg_iterations=cg_iterations,
        objective_before=objective_before,
        objective_after=objective_after,
        accepted_step_size=accepted_step,
    )
