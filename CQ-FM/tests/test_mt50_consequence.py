import torch

from cqfm_research_imports import load_research_module


consequence_module = load_research_module("mt50_consequence")
MT50ConsequenceConfig = consequence_module.MT50ConsequenceConfig
MT50ConsequenceNet = consequence_module.MT50ConsequenceNet
TargetConsequencePredictor = consequence_module.TargetConsequencePredictor


def test_multihorizon_consequence_shapes_and_action_gradient() -> None:
    config = MT50ConsequenceConfig(
        num_tasks=5,
        visual_dim=6,
        physical_effect_dim=9,
        horizon=4,
        hidden_dim=32,
        action_hidden_dim=16,
        task_embedding_dim=8,
        dropout=0.0,
    )
    model = MT50ConsequenceNet(config)
    state = torch.randn(3, 4)
    actions = torch.randn(3, 4, 4, requires_grad=True)
    visual = torch.randn(3, 6)
    task = torch.tensor([0, 2, 4])
    effect = model(state, actions, visual, task)
    assert effect.shape == (3, 4, 15)
    effect.square().mean().backward()
    assert torch.isfinite(actions.grad).all()
    assert actions.grad.abs().sum() > 0
    _, tangent = torch.func.jvp(
        lambda value: model(state, value, visual, task),
        (actions.detach(),),
        (torch.randn_like(actions),),
    )
    assert tangent.shape == effect.shape
    assert torch.isfinite(tangent).all()


def test_task_condition_changes_consequence() -> None:
    config = MT50ConsequenceConfig(
        num_tasks=2,
        visual_dim=4,
        physical_effect_dim=3,
        horizon=2,
        hidden_dim=24,
        action_hidden_dim=12,
        task_embedding_dim=6,
        dropout=0.0,
    )
    model = MT50ConsequenceNet(config).eval()
    state = torch.zeros(2, 4)
    actions = torch.zeros(2, 2, 4)
    visual = torch.zeros(2, 4)
    effect = model(state, actions, visual, torch.tensor([0, 1]))
    assert not torch.allclose(effect[0], effect[1])


def test_target_predictor_uses_stop_gradient_expert_consequence() -> None:
    config = MT50ConsequenceConfig(
        num_tasks=3, visual_dim=5, physical_effect_dim=7, horizon=3,
        hidden_dim=24, action_hidden_dim=12, task_embedding_dim=6, dropout=0.0,
    )
    consequence = MT50ConsequenceNet(config)
    target_predictor = TargetConsequencePredictor(config)
    state, visual = torch.randn(2, 4), torch.randn(2, 5)
    actions, task = torch.randn(2, 3, 4), torch.tensor([0, 2])
    target = target_predictor.target_from_expert(consequence, state, actions, visual, task)
    prediction = target_predictor(state, visual, task)
    assert prediction.shape == target.shape == (2, 3, 12)
    assert not target.requires_grad
    (prediction - target).square().mean().backward()
    assert all(parameter.grad is None for parameter in consequence.parameters())
    assert any(parameter.grad is not None for parameter in target_predictor.parameters())
