import torch

from cqfm_research_imports import load_research_module


closed_loop = load_research_module("closed_loop")


def test_matrix_free_correction_matches_linear_ridge_solution() -> None:
    torch.manual_seed(7)
    matrix = torch.randn(3, 6)
    action = torch.zeros(1, 2, 3)
    target = torch.randn(1, 3)
    damping = 0.05

    def consequence_fn(value: torch.Tensor) -> torch.Tensor:
        return value.flatten(1) @ matrix.T

    step = closed_loop.consequence_geometric_correction(
        consequence_fn,
        action,
        target,
        damping=damping,
        trust_radius=100.0,
        cg_iterations=20,
    )
    expected = torch.linalg.solve(
        matrix.T @ matrix + damping * torch.eye(6),
        matrix.T @ target[0],
    ).reshape_as(action)
    torch.testing.assert_close(step.correction, expected, atol=2e-4, rtol=2e-4)
    assert step.residual_after_linearized.norm() < step.residual_before.norm()
    torch.testing.assert_close(step.residual_after_actual, step.residual_after_linearized, atol=1e-6, rtol=1e-6)


def test_trust_region_and_action_projection() -> None:
    action = torch.full((1, 2, 2), 0.95)

    def consequence_fn(value: torch.Tensor) -> torch.Tensor:
        return value.flatten(1)

    target = torch.full((1, 4), 10.0)
    step = closed_loop.consequence_geometric_correction(
        consequence_fn,
        action,
        target,
        trust_radius=0.1,
        cg_iterations=8,
    )
    assert step.correction_norm.item() <= 0.10001
    assert step.trust_region_active.item()
    assert step.action.max().item() <= 1.0


def test_full_stage3_prior_and_temporal_smoothness_matches_dense_system() -> None:
    torch.manual_seed(11)
    matrix = torch.randn(4, 6)
    action = torch.randn(1, 3, 2) * 0.2
    base = action.clone()
    target = torch.randn(1, 4)
    beta, gamma, damping = 0.3, 0.6, 0.04

    def consequence_fn(value: torch.Tensor) -> torch.Tensor:
        return value.flatten(1) @ matrix.T

    step = closed_loop.consequence_geometric_correction(
        consequence_fn, action, target, base_action=base,
        prior_weight=beta, smoothness_weight=gamma, damping=damping,
        trust_radius=100.0, cg_iterations=40,
    )
    difference = torch.zeros(2, 3)
    difference[0, 0], difference[0, 1] = -1, 1
    difference[1, 1], difference[1, 2] = -1, 1
    difference = torch.kron(difference, torch.eye(2))
    residual = matrix @ action.flatten() - target.flatten()
    gradient = matrix.T @ residual + gamma * difference.T @ difference @ action.flatten()
    metric = matrix.T @ matrix + (beta + damping) * torch.eye(6) + gamma * difference.T @ difference
    expected = -torch.linalg.solve(metric, gradient).reshape_as(action)
    torch.testing.assert_close(step.correction, expected, atol=3e-4, rtol=3e-4)
    assert step.objective_after < step.objective_before
