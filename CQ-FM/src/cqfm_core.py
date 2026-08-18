"""CQ-FM consequence geometry and pullback flow-matching objective."""

from __future__ import annotations

from collections.abc import Sequence
import importlib.util
from pathlib import Path
import sys
from typing import Any

import torch
from torch import Tensor, nn


def _load_mt50_module():
    path = Path(__file__).resolve().with_name("mt50_consequence.py")
    module_name = "cqfm_runtime_mt50_consequence"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class MultiSuiteConsequenceNet(nn.Module):
    """Predict task-relevant effects from state and an action chunk.

    The task-specific adapters preserve physical coordinates while the shared
    trunk learns a common low-dimensional consequence representation.
    """

    def __init__(
        self,
        task_specs: list[dict[str, Any]],
        visual_dim: int = 16,
        action_steps: int = 8,
        max_state_dim: int = 39,
    ) -> None:
        super().__init__()
        self.task_specs = task_specs
        self.visual_dim = visual_dim
        self.action_steps = action_steps
        self.max_state_dim = max_state_dim

        self.state_adapters = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(spec["state_dim"], 96),
                    nn.SiLU(),
                    nn.LayerNorm(96),
                )
                for spec in task_specs
            ]
        )
        self.action_adapters = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(spec["action_dim"], 48),
                    nn.SiLU(),
                    nn.LayerNorm(48),
                )
                for spec in task_specs
            ]
        )
        self.task_embedding = nn.Embedding(len(task_specs), 32)
        self.trunk = nn.Sequential(
            nn.Linear(96 + action_steps * 48 + visual_dim + 32, 512),
            nn.SiLU(),
            nn.LayerNorm(512),
            nn.Linear(512, 512),
            nn.SiLU(),
            nn.LayerNorm(512),
            nn.Linear(512, 256),
            nn.SiLU(),
        )
        self.physical_heads = nn.ModuleList(
            [nn.Linear(256, spec["state_dim"]) for spec in task_specs]
        )
        self.visual_head = nn.Linear(256, visual_dim)

    def forward(
        self,
        state: Tensor,
        actions: Tensor,
        visual: Tensor,
        task_id: Tensor,
    ) -> Tensor:
        output = state.new_zeros((len(state), self.max_state_dim + self.visual_dim))
        for task_index, spec in enumerate(self.task_specs):
            mask = task_id == task_index
            if not mask.any():
                continue

            state_embedding = self.state_adapters[task_index](
                state[mask, : spec["state_dim"]]
            )
            action_embedding = self.action_adapters[task_index](
                actions[mask, :, : spec["action_dim"]]
            ).flatten(1)
            task_embedding = self.task_embedding(task_id[mask])
            hidden = self.trunk(
                torch.cat(
                    [state_embedding, action_embedding, visual[mask], task_embedding],
                    dim=-1,
                )
            )
            output[mask, : spec["state_dim"]] = self.physical_heads[task_index](
                hidden
            ).to(output.dtype)
            output[mask, self.max_state_dim :] = self.visual_head(hidden).to(output.dtype)
        return output


class ConsequencePullbackMetric(nn.Module):
    """Frozen coordinate adapter for the learned consequence metric."""

    def __init__(
        self,
        checkpoint: str | Path,
        task_name: str | None,
        policy_action_mean: Sequence[float],
        policy_action_std: Sequence[float],
        policy_state_mean: Sequence[float],
        policy_state_std: Sequence[float],
        horizon_steps: int = 8,
        visual_adapter_checkpoint: str | Path | None = None,
    ) -> None:
        super().__init__()
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if payload.get("schema_version") == "cqfm.mt50.stage1.v1":
            mt50 = _load_mt50_module()
            config = mt50.MT50ConsequenceConfig(**payload["config"])
            if horizon_steps != config.horizon:
                raise ValueError("CQ horizon must match the Stage-1 consequence horizon")
            self.mode = "mt50"
            self.model = mt50.MT50ConsequenceNet(config)
            self.model.load_state_dict(payload["model"])
            self.model.eval().requires_grad_(False)
            self.horizon_steps = horizon_steps
            self.action_dim = config.action_dim
            self.state_dim = config.state_dim
            self.visual_dim = config.visual_dim
            self.effect_dim = config.effect_dim
            statistics = payload["statistics"]
            buffers = {
                "policy_action_mean": policy_action_mean,
                "policy_action_std": policy_action_std,
                "policy_state_mean": policy_state_mean,
                "policy_state_std": policy_state_std,
                "stage_action_mean": statistics["action_mean"],
                "stage_action_std": statistics["action_std"],
                "stage_state_mean": statistics["state_mean"],
                "stage_state_std": statistics["state_std"],
                "visual_context_mean": statistics["visual_context_mean"],
                "visual_context_std": statistics["visual_context_std"],
                "pca_mean": payload["pca_mean"],
                "pca_components": payload["pca_components"],
            }
            for name, value in buffers.items():
                self.register_buffer(name, torch.as_tensor(value, dtype=torch.float32))
            if visual_adapter_checkpoint is not None:
                adapter = torch.load(visual_adapter_checkpoint, map_location="cpu", weights_only=False)
                if adapter.get("schema_version") != "cqfm.stage3-visual-adapter.v1":
                    raise ValueError("Invalid CQ visual adapter checkpoint")
                if int(adapter["output_dim"]) != self.visual_dim:
                    raise ValueError(
                        f"CQ visual adapter output {adapter['output_dim']} does not match Stage-1 visual dim {self.visual_dim}"
                    )
                adapter_buffers = {
                    "visual_adapter_input_mean": adapter["input_mean"],
                    "visual_adapter_input_std": adapter["input_std"],
                    "visual_adapter_weight": adapter["weight"],
                    "visual_adapter_bias": adapter["bias"],
                }
                for name, value in adapter_buffers.items():
                    self.register_buffer(name, torch.as_tensor(value, dtype=torch.float32))
            return

        self.mode = "legacy"
        config = payload["config"]
        task_names = payload["task_names"]
        if task_name not in task_names:
            raise ValueError(
                f"Unknown CQ task {task_name!r}; available tasks: {task_names}"
            )
        if horizon_steps != config["canonical_action_steps"]:
            raise ValueError("CQ horizon must match the trained consequence horizon")

        self.task_id = task_names.index(task_name)
        self.spec = config["tasks"][task_name]
        self.action_dim = self.spec["action_dim"]
        task_specs = [config["tasks"][name] for name in task_names]
        self.model = MultiSuiteConsequenceNet(
            task_specs,
            config["visual_pca_dim"],
            config["canonical_action_steps"],
            config["max_state_dim"],
        )
        self.model.load_state_dict(payload["model"])
        self.model.eval()
        self.model.requires_grad_(False)

        self.horizon_steps = horizon_steps
        self.max_state_dim = config["max_state_dim"]
        self.max_action_dim = config["max_action_dim"]
        self.visual_dim = config["visual_pca_dim"]
        normalization = payload["normalization"][self.task_id]
        buffers = {
            "policy_action_mean": policy_action_mean,
            "policy_action_std": policy_action_std,
            "policy_state_mean": policy_state_mean,
            "policy_state_std": policy_state_std,
            "stage_action_mean": normalization["action_mean"],
            "stage_action_std": normalization["action_std"],
            "stage_state_mean": normalization["state_mean"],
            "stage_state_std": normalization["state_std"],
        }
        for name, value in buffers.items():
            self.register_buffer(name, torch.as_tensor(value, dtype=torch.float32))

    def train(self, mode: bool = True) -> ConsequencePullbackMetric:
        """Keep the learned metric frozen even when its parent policy trains."""
        super().train(False)
        self.model.eval()
        return self

    def forward(
        self,
        policy_state: Tensor,
        policy_actions: Tensor,
        visual_context: Tensor | None = None,
        task_id: Tensor | None = None,
    ) -> Tensor:
        if self.mode == "mt50":
            if visual_context is None or task_id is None:
                raise ValueError("MT50 CQ-FM requires visual_context and task_id")
            action = policy_actions[:, : self.horizon_steps, : self.action_dim]
            raw_action = action * self.policy_action_std[: self.action_dim] + self.policy_action_mean[: self.action_dim]
            stage_action = (raw_action - self.stage_action_mean) / self.stage_action_std.clamp_min(1e-8)
            visible_state = policy_state[:, : self.state_dim]
            raw_state = visible_state * self.policy_state_std[: self.state_dim] + self.policy_state_mean[: self.state_dim]
            stage_state = (raw_state - self.stage_state_mean) / self.stage_state_std.clamp_min(1e-8)
            if hasattr(self, "visual_adapter_weight"):
                standardized = (
                    visual_context.float() - self.visual_adapter_input_mean
                ) / self.visual_adapter_input_std.clamp_min(1e-8)
                stage_visual = standardized @ self.visual_adapter_weight + self.visual_adapter_bias
            else:
                projected_visual = (visual_context.float() - self.pca_mean) @ self.pca_components
                stage_visual = (projected_visual - self.visual_context_mean) / self.visual_context_std.clamp_min(1e-8)
            return self.model(stage_state, stage_action, stage_visual, task_id.reshape(-1).long())

        batch_size = policy_actions.shape[0]
        action_dim = self.spec["action_dim"]
        state_dim = self.spec["state_dim"]

        action = policy_actions[:, : self.horizon_steps, :action_dim]
        raw_action = (
            action * self.policy_action_std[:action_dim]
            + self.policy_action_mean[:action_dim]
        )
        stage_action = (
            raw_action - self.stage_action_mean
        ) / self.stage_action_std.clamp_min(1e-8)
        padded_action = action.new_zeros(
            (batch_size, self.horizon_steps, self.max_action_dim)
        )
        padded_action[:, :, :action_dim] = stage_action

        raw_state = self.stage_state_mean.expand(batch_size, -1).clone()
        visible_dim = min(policy_state.shape[-1], len(self.policy_state_mean), state_dim)
        raw_state[:, :visible_dim] = (
            policy_state[:, :visible_dim] * self.policy_state_std[:visible_dim]
            + self.policy_state_mean[:visible_dim]
        )
        stage_state = (
            raw_state - self.stage_state_mean
        ) / self.stage_state_std.clamp_min(1e-8)
        padded_state = policy_state.new_zeros((batch_size, self.max_state_dim))
        padded_state[:, :state_dim] = stage_state[:, :state_dim]

        visual = policy_state.new_zeros((batch_size, self.visual_dim))
        task_id = torch.full(
            (batch_size,),
            self.task_id,
            dtype=torch.long,
            device=policy_state.device,
        )
        return self.model(padded_state, padded_action, visual, task_id)


def consequence_pullback_loss(
    metric: ConsequencePullbackMetric,
    state: Tensor,
    action_point: Tensor,
    flow_error: Tensor,
    visual_context: Tensor | None = None,
    task_id: Tensor | None = None,
    eps: float = 1e-6,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Compute ||D_A E_phi(A)e||^2 / stopgrad(||e||^2 + eps) using a JVP.

    The consequence geometry is a frozen weighting field.  In particular, the
    policy must not reduce this loss by moving its observation representation
    into a low-Jacobian region.  State, visual context, and task identity are
    therefore treated as fixed coordinates; gradients remain available through
    the action point and the flow error only.
    """
    fixed_state = state.detach()
    fixed_visual = visual_context.detach() if visual_context is not None else None
    fixed_task = task_id.detach() if task_id is not None else None
    _, effect_error = torch.func.jvp(
        lambda actions: metric(fixed_state, actions, fixed_visual, fixed_task),
        (action_point,),
        (flow_error,),
    )
    effect_energy = effect_error.flatten(1).square().mean(dim=1)
    action_energy = flow_error[:, : metric.horizon_steps, : metric.action_dim].square().mean(dim=(1, 2))
    rayleigh = effect_energy / action_energy.detach().clamp_min(eps)
    return rayleigh.mean(), {
        "cq_effect_error_rms": effect_energy.mean().sqrt().detach(),
        "cq_action_error_rms": action_energy.mean().sqrt().detach(),
        "cq_rayleigh": rayleigh.mean().detach(),
    }
