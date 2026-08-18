from pathlib import Path

import torch

from cqfm_research_imports import load_research_module


mt50 = load_research_module("mt50_consequence")
stage3 = load_research_module("stage3_controller")


def test_stage3_controller_loads_frozen_models_and_corrects_only_real_prefix(tmp_path: Path):
    torch.manual_seed(21)
    config = mt50.MT50ConsequenceConfig(
        num_tasks=3, visual_dim=3, physical_effect_dim=5, horizon=2,
        hidden_dim=24, action_hidden_dim=12, task_embedding_dim=6, dropout=0.2,
    )
    consequence = mt50.MT50ConsequenceNet(config)
    target = mt50.TargetConsequencePredictor(config)
    stage1_path, target_path = tmp_path / "stage1.pt", tmp_path / "target.pt"
    stats = {
        "action_mean": [0.0] * 4, "action_std": [1.0] * 4,
        "state_mean": [0.0] * 4, "state_std": [1.0] * 4,
        "visual_context_mean": [0.0] * 3, "visual_context_std": [1.0] * 3,
    }
    torch.save(
        {"schema_version": "cqfm.mt50.stage1.v1", "config": config.to_dict(),
         "model": consequence.state_dict(), "statistics": stats,
         "pca_mean": torch.zeros(7), "pca_components": torch.randn(7, 3)},
        stage1_path,
    )
    torch.save(
        {"schema_version": "cqfm.mt50.stage3-target.v1", "config": config.to_dict(),
         "model": target.state_dict(), "stage1_checkpoint": str(stage1_path)},
        target_path,
    )
    action_mean = [0.2, 0.3, -0.1, 0.4]
    action_std = [2.0, 2.2, 3.0, 0.7]
    constructor_rng_before = torch.random.get_rng_state().clone()
    controller = stage3.ConsequenceGeometricController(
        stage1_path, target_path, action_mean, action_std, [0.0] * 4, [1.0] * 4,
        correction_steps=2, cg_iterations=8,
    )
    torch.testing.assert_close(torch.random.get_rng_state(), constructor_rng_before)
    state, action, visual = torch.randn(2, 32), torch.randn(2, 50, 32) * 0.2, torch.randn(2, 7)
    output = controller(state, action, visual, torch.tensor([0, 2]))
    assert output.shape == action.shape and torch.isfinite(output).all()
    torch.testing.assert_close(output[:, 2:, :], action[:, 2:, :])
    torch.testing.assert_close(output[:, :2, 4:], action[:, :2, 4:])
    assert controller.last_stats["objective_after"] <= controller.last_stats["objective_before"] + 1e-6
    raw = output[:, :2, :4] * torch.tensor(action_std) + torch.tensor(action_mean)
    assert raw.abs().max() <= 1.00001
    assert controller.last_stats["update_index"] == 1.0
    controller.reset_diagnostics()
    assert controller.last_stats == {}

    # Strict OOD gating must recover the Stage-2 proposal exactly.  MC dropout
    # is evaluated inside a forked RNG scope so it cannot perturb later policy
    # samples in the receding-horizon rollout.
    controller.mc_samples = 4
    controller.confidence_floor = 0.25
    controller.max_ood_score = 1e-8
    safe_action = torch.zeros_like(action)
    rng_before = torch.random.get_rng_state().clone()
    gated = controller(state, safe_action, visual, torch.tensor([0, 2]))
    rng_after = torch.random.get_rng_state()
    torch.testing.assert_close(gated, safe_action)
    torch.testing.assert_close(rng_after, rng_before)
    assert controller.last_stats["gate_acceptance_fraction"] == 0.0
    assert controller.last_stats["correction_norm"] == 0.0
    assert 0.0 <= controller.last_stats["confidence"] <= 1.0

    # A fitted visual adapter bypasses the stale Stage-1 PCA projection and
    # maps the fine-tuned connector feature directly into normalized Stage-1
    # consequence coordinates.  Loading it must remain RNG-neutral.
    adapter_path = tmp_path / "visual_adapter.pt"
    adapter_weight = torch.randn(7, 3)
    adapter_bias = torch.randn(3)
    torch.save(
        {
            "schema_version": "cqfm.stage3-visual-adapter.v1",
            "stage1_sha256": stage3._sha256(stage1_path),
            "input_dim": 7,
            "output_dim": 3,
            "input_mean": torch.ones(7),
            "input_std": torch.full((7,), 2.0),
            "weight": adapter_weight,
            "bias": adapter_bias,
        },
        adapter_path,
    )
    rng_before = torch.random.get_rng_state().clone()
    adapted_controller = stage3.ConsequenceGeometricController(
        stage1_path, target_path, action_mean, action_std, [0.0] * 4, [1.0] * 4,
        correction_steps=1, visual_adapter_checkpoint=adapter_path,
    )
    torch.testing.assert_close(torch.random.get_rng_state(), rng_before)
    _, adapted_visual = adapted_controller._coordinates(state, visual)
    expected_visual = ((visual - 1.0) / 2.0) @ adapter_weight + adapter_bias
    torch.testing.assert_close(adapted_visual, expected_visual)
