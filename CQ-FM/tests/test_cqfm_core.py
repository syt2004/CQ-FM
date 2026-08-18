from pathlib import Path

import torch

from lerobot.policies.smolvla.cqfm import (
    ConsequencePullbackMetric,
    MultiSuiteConsequenceNet,
    consequence_pullback_loss,
)


def _write_checkpoint(path: Path) -> None:
    config = {
        "canonical_action_steps": 2,
        "visual_pca_dim": 2,
        "max_state_dim": 3,
        "max_action_dim": 2,
        "tasks": {"toy": {"state_dim": 3, "action_dim": 2}},
    }
    model = MultiSuiteConsequenceNet([config["tasks"]["toy"]], 2, 2, 3)
    torch.save(
        {
            "config": config,
            "task_names": ["toy"],
            "model": model.state_dict(),
            "normalization": [
                {
                    "state_mean": [0.0, 0.0, 0.0],
                    "state_std": [1.0, 1.0, 1.0],
                    "action_mean": [0.0, 0.0],
                    "action_std": [1.0, 1.0],
                }
            ],
        },
        path,
    )


def test_pullback_jvp_matches_explicit_jacobian_and_backpropagates(tmp_path: Path) -> None:
    checkpoint = tmp_path / "cq.pt"
    _write_checkpoint(checkpoint)
    metric = ConsequencePullbackMetric(
        checkpoint,
        "toy",
        [0.0, 0.0],
        [1.0, 1.0],
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        2,
    )
    state = torch.randn(1, 3)
    action = torch.randn(1, 2, 2)
    error = torch.randn(1, 2, 2, requires_grad=True)

    _, jvp = torch.func.jvp(lambda value: metric(state, value), (action,), (error,))
    jacobian = torch.autograd.functional.jacobian(lambda value: metric(state, value), action)
    explicit = torch.einsum("boijk,ijk->bo", jacobian, error)
    torch.testing.assert_close(jvp, explicit, atol=2e-5, rtol=2e-4)

    loss, stats = consequence_pullback_loss(metric, state, action, error)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(error.grad).all()
    assert error.grad.abs().sum() > 0
    assert set(stats) == {
        "cq_effect_error_rms",
        "cq_action_error_rms",
        "cq_rayleigh",
    }


def test_metric_remains_frozen_in_train_mode(tmp_path: Path) -> None:
    checkpoint = tmp_path / "cq.pt"
    _write_checkpoint(checkpoint)
    metric = ConsequencePullbackMetric(
        checkpoint,
        "toy",
        [0.0, 0.0],
        [1.0, 1.0],
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        2,
    ).train()
    assert not metric.training
    assert not any(parameter.requires_grad for parameter in metric.parameters())


def test_mt50_checkpoint_drives_multitask_visual_pullback(tmp_path: Path) -> None:
    from cqfm_research_imports import load_research_module

    mt50 = load_research_module("mt50_consequence")
    config = mt50.MT50ConsequenceConfig(
        num_tasks=4, visual_dim=3, physical_effect_dim=5, horizon=2,
        hidden_dim=24, action_hidden_dim=12, task_embedding_dim=6, dropout=0.0,
    )
    model = mt50.MT50ConsequenceNet(config)
    checkpoint = tmp_path / "stage1.pt"
    statistics = {
        "action_mean": [0.0] * 4, "action_std": [1.0] * 4,
        "state_mean": [0.0] * 4, "state_std": [1.0] * 4,
        "visual_context_mean": [0.0] * 3, "visual_context_std": [1.0] * 3,
    }
    torch.save(
        {
            "schema_version": "cqfm.mt50.stage1.v1", "config": config.to_dict(),
            "model": model.state_dict(), "statistics": statistics,
            "pca_mean": torch.zeros(7), "pca_components": torch.randn(7, 3),
        }, checkpoint,
    )
    metric = ConsequencePullbackMetric(
        checkpoint, None, [0.0] * 4, [1.0] * 4, [0.0] * 4, [1.0] * 4, 2,
    )
    state = torch.randn(2, 32)
    action = torch.randn(2, 4, 32, requires_grad=True)
    error = torch.randn_like(action)
    visual = torch.randn(2, 7, requires_grad=True)
    task = torch.tensor([1, 3])
    loss, stats = consequence_pullback_loss(metric, state, action, error, visual, task)
    loss.backward()
    assert torch.isfinite(loss)
    assert action.grad is not None and action.grad.abs().sum() > 0
    # The pulled-back metric is a frozen field. CQ gradients may shape the
    # action distribution, but cannot game the loss by moving visual features.
    assert visual.grad is None
    assert stats["cq_rayleigh"] > 0


def test_mt50_visual_adapter_is_used_as_frozen_coordinate_bridge(tmp_path: Path) -> None:
    from cqfm_research_imports import load_research_module

    mt50 = load_research_module("mt50_consequence")
    config = mt50.MT50ConsequenceConfig(
        num_tasks=2, visual_dim=3, physical_effect_dim=4, horizon=2,
        hidden_dim=24, action_hidden_dim=12, task_embedding_dim=6, dropout=0.0,
    )
    model = mt50.MT50ConsequenceNet(config)
    checkpoint = tmp_path / "stage1.pt"
    torch.save({
        "schema_version": "cqfm.mt50.stage1.v1", "config": config.to_dict(),
        "model": model.state_dict(),
        "statistics": {
            "action_mean": [0.0] * 4, "action_std": [1.0] * 4,
            "state_mean": [0.0] * 4, "state_std": [1.0] * 4,
            "visual_context_mean": [0.0] * 3, "visual_context_std": [1.0] * 3,
        },
        "pca_mean": torch.zeros(5), "pca_components": torch.zeros(5, 3),
    }, checkpoint)
    adapter = tmp_path / "adapter.pt"
    torch.save({
        "schema_version": "cqfm.stage3-visual-adapter.v1", "input_dim": 5, "output_dim": 3,
        "input_mean": torch.zeros(5), "input_std": torch.ones(5),
        "weight": torch.randn(5, 3), "bias": torch.randn(3),
    }, adapter)
    metric = ConsequencePullbackMetric(
        checkpoint, None, [0.0] * 4, [1.0] * 4, [0.0] * 4, [1.0] * 4, 2, adapter,
    )
    assert hasattr(metric, "visual_adapter_weight")
    visual = torch.randn(2, 5, requires_grad=True)
    action = torch.randn(2, 2, 4, requires_grad=True)
    error = torch.randn_like(action)
    loss, _ = consequence_pullback_loss(
        metric, torch.randn(2, 32), action, error, visual, torch.tensor([0, 1]),
    )
    loss.backward()
    assert action.grad is not None and action.grad.abs().sum() > 0
    assert visual.grad is None
