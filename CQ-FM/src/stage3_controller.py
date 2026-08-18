"""Frozen Stage-3 target predictor and consequence-geometric action optimizer."""

from __future__ import annotations

import importlib.util
import hashlib
import sys
from pathlib import Path

import torch
from torch import Tensor, nn


def _load(name: str):
    module_name = f"cqfm_stage3_runtime_{name}"
    if module_name in sys.modules: return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, Path(__file__).with_name(f"{name}.py"))
    module = importlib.util.module_from_spec(spec); sys.modules[module_name] = module; spec.loader.exec_module(module)
    return module


mt50 = _load("mt50_consequence")
closed_loop = _load("closed_loop")


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class ConsequenceGeometricController(nn.Module):
    def __init__(
        self, stage1_checkpoint: str | Path, target_checkpoint: str | Path,
        policy_action_mean, policy_action_std, policy_state_mean, policy_state_std,
        *, correction_steps: int = 3, prior_weight: float = 0.15,
        smoothness_weight: float = 0.05, damping: float = 0.02,
        step_size: float = 1.0, trust_radius: float = 0.35,
        cg_iterations: int = 12, physical_weight: float = 1.0,
        visual_weight: float = 0.5, mc_samples: int = 1,
        uncertainty_temperature: float = 0.1, confidence_floor: float = 1.0,
        min_confidence: float = 0.0, max_ood_score: float = 1e9,
        max_linearization_error: float = 1e9,
        min_relative_decrease: float = 0.0, mc_seed: int = 1729,
        visual_adapter_checkpoint: str | Path | None = None,
    ) -> None:
        super().__init__()
        stage1 = torch.load(stage1_checkpoint, map_location="cpu", weights_only=False)
        target = torch.load(target_checkpoint, map_location="cpu", weights_only=False)
        if stage1.get("schema_version") != "cqfm.mt50.stage1.v1": raise ValueError("Invalid Stage-1 checkpoint")
        if target.get("schema_version") != "cqfm.mt50.stage3-target.v1": raise ValueError("Invalid Stage-3 target checkpoint")
        if target.get("config") != stage1.get("config"):
            raise ValueError("Stage-3 target checkpoint was trained with a different Stage-1 configuration")
        if target.get("stage1_sha256") is not None and target["stage1_sha256"] != _sha256(stage1_checkpoint):
            raise ValueError("Stage-3 target checkpoint does not match the supplied Stage-1 weights")
        if float(target.get("physical_weight", physical_weight)) != float(physical_weight):
            raise ValueError("Stage-3 physical consequence weight differs from target training")
        if float(target.get("visual_weight", visual_weight)) != float(visual_weight):
            raise ValueError("Stage-3 visual consequence weight differs from target training")
        config = mt50.MT50ConsequenceConfig(**stage1["config"])
        # Constructing PyTorch modules initializes parameters even though they
        # are overwritten immediately.  Isolate that initialization so adding
        # Stage 3 cannot shift the base policy's subsequent sampling noise.
        with torch.random.fork_rng(devices=[]):
            self.consequence = mt50.MT50ConsequenceNet(config)
            self.consequence.load_state_dict(stage1["model"])
            self.target = mt50.TargetConsequencePredictor(config)
            self.target.load_state_dict(target["model"])
        self.consequence.eval().requires_grad_(False); self.target.eval().requires_grad_(False)
        self.config = config; self.correction_steps = correction_steps
        self.prior_weight, self.smoothness_weight = prior_weight, smoothness_weight
        self.damping, self.step_size, self.trust_radius = damping, step_size, trust_radius
        self.cg_iterations = cg_iterations
        self.mc_samples = mc_samples
        self.uncertainty_temperature = uncertainty_temperature
        self.confidence_floor = confidence_floor
        self.min_confidence = min_confidence
        self.max_ood_score = max_ood_score
        self.max_linearization_error = max_linearization_error
        self.min_relative_decrease = min_relative_decrease
        self.mc_seed = mc_seed
        stats = stage1["statistics"]
        buffers = {
            "policy_action_mean": policy_action_mean, "policy_action_std": policy_action_std,
            "policy_state_mean": policy_state_mean, "policy_state_std": policy_state_std,
            "stage_action_mean": stats["action_mean"], "stage_action_std": stats["action_std"],
            "stage_state_mean": stats["state_mean"], "stage_state_std": stats["state_std"],
            "visual_context_mean": stats["visual_context_mean"], "visual_context_std": stats["visual_context_std"],
            "pca_mean": stage1["pca_mean"], "pca_components": stage1["pca_components"],
            "effect_weight": [physical_weight] * config.physical_effect_dim + [visual_weight] * config.visual_dim,
        }
        for name, value in buffers.items(): self.register_buffer(name, torch.as_tensor(value, dtype=torch.float32))
        self.visual_adapter_enabled = visual_adapter_checkpoint is not None
        if self.visual_adapter_enabled:
            adapter = torch.load(visual_adapter_checkpoint, map_location="cpu", weights_only=False)
            if adapter.get("schema_version") != "cqfm.stage3-visual-adapter.v1":
                raise ValueError("Invalid Stage-3 visual adapter checkpoint")
            if adapter.get("stage1_sha256") != _sha256(stage1_checkpoint):
                raise ValueError("Stage-3 visual adapter does not match the supplied Stage-1 weights")
            if int(adapter["output_dim"]) != config.visual_dim:
                raise ValueError("Stage-3 visual adapter output dimension does not match Stage 1")
            for name in ("input_mean", "input_std", "weight", "bias"):
                self.register_buffer(f"visual_adapter_{name}", torch.as_tensor(adapter[name], dtype=torch.float32))
        active_task_ids = sorted({int(row["task_index"]) for row in target.get("task_records", [])})
        self.register_buffer("active_task_ids", torch.as_tensor(active_task_ids, dtype=torch.long))
        self.last_stats: dict[str, float] = {}
        self._update_index = 0

    def train(self, mode: bool = True):
        super().train(False); self.consequence.eval(); self.target.eval(); return self

    def reset_diagnostics(self) -> None:
        self.last_stats = {}
        self._update_index = 0

    def _coordinates(self, policy_state: Tensor, raw_visual: Tensor):
        raw_state = policy_state[:, : self.config.state_dim] * self.policy_state_std + self.policy_state_mean
        state = (raw_state - self.stage_state_mean) / self.stage_state_std.clamp_min(1e-8)
        if self.visual_adapter_enabled:
            adapter_input = (
                raw_visual.float() - self.visual_adapter_input_mean
            ) / self.visual_adapter_input_std.clamp_min(1e-8)
            visual = adapter_input @ self.visual_adapter_weight + self.visual_adapter_bias
        else:
            visual = (raw_visual.float() - self.pca_mean) @ self.pca_components
            visual = (visual - self.visual_context_mean) / self.visual_context_std.clamp_min(1e-8)
        return state, visual

    def _target_distribution(self, state: Tensor, visual: Tensor, task_id: Tensor) -> tuple[Tensor, Tensor]:
        """MC-dropout target mean and weighted epistemic spread without changing global RNG."""
        if self.mc_samples <= 1 or self.config.dropout <= 0:
            return self.target(state, visual, task_id).detach(), state.new_zeros(state.shape[0])
        devices = [state.device.index] if state.is_cuda else []
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            torch.manual_seed(self.mc_seed + self._update_index)
            if state.is_cuda:
                torch.cuda.manual_seed_all(self.mc_seed + self._update_index)
            self.target.train(True)
            samples = torch.stack(
                [self.target(state, visual, task_id) for _ in range(self.mc_samples)], dim=0
            )
            self.target.eval()
        mean = samples.mean(dim=0)
        variance = samples.var(dim=0, unbiased=False)
        weight = self.effect_weight.to(device=variance.device, dtype=variance.dtype)
        uncertainty = (variance * weight).mean(dim=(1, 2)).clamp_min(0).sqrt()
        return mean.detach(), uncertainty.detach()

    def _ood_score(self, state: Tensor, visual: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        state_rms = state.square().mean(dim=1).sqrt()
        visual_rms = visual.square().mean(dim=1).sqrt()
        return (
            torch.maximum(state_rms, visual_rms).detach(),
            state_rms.detach(),
            visual_rms.detach(),
        )

    def _weighted_norm(self, value: Tensor) -> Tensor:
        weight = self.effect_weight.to(device=value.device, dtype=value.dtype)
        return (value.square() * weight).sum(dim=(1, 2)).clamp_min(0).sqrt()

    def forward(self, policy_state: Tensor, policy_actions: Tensor, raw_visual: Tensor, task_id: Tensor) -> Tensor:
        with torch.enable_grad():
            state, visual = self._coordinates(policy_state, raw_visual)
            task_id = task_id.reshape(-1).long()
            if self.active_task_ids.numel() and not bool(torch.isin(task_id, self.active_task_ids).all()):
                raise ValueError(f"Stage-3 received task id outside the trained MT50 task records: {task_id.tolist()}")
            target, target_uncertainty = self._target_distribution(state, visual, task_id)
            ood_score, state_ood_score, visual_ood_score = self._ood_score(state, visual)
            confidence = torch.exp(-target_uncertainty / self.uncertainty_temperature)
            effective_radius = self.trust_radius * (
                self.confidence_floor + (1.0 - self.confidence_floor) * confidence
            )

            # Eq. (18--20) is solved in executable Meta-World action units,
            # not in the policy's whitened coordinates.  Consequently the
            # prior, temporal smoothness, trust radius, and box projection all
            # share the physical [-1, 1] action geometry.  Only the interface
            # back to SmolVLA remains normalized.
            policy_base = policy_actions[:, : self.config.horizon, : self.config.action_dim].detach()
            base = policy_base * self.policy_action_std + self.policy_action_mean
            current = base.clamp(-1.0, 1.0)

            def effect(value: Tensor) -> Tensor:
                stage_action = (value - self.stage_action_mean) / self.stage_action_std.clamp_min(1e-8)
                return self.consequence(state, stage_action, visual, task_id)

            objective_history, correction_history, accepted_steps, trust_history = [], [], [], []
            gate_history, linearization_history, candidate_decrease_history = [], [], []
            confidence_gate_history, ood_gate_history = [], []
            linearization_gate_history, decrease_gate_history = [], []
            for _ in range(self.correction_steps):
                result = closed_loop.consequence_geometric_correction(
                    effect, current, target, base_action=base,
                    consequence_weight=self.effect_weight, prior_weight=self.prior_weight,
                    smoothness_weight=self.smoothness_weight, damping=self.damping,
                    step_size=self.step_size, trust_radius=effective_radius,
                    cg_iterations=self.cg_iterations, action_low=-1.0, action_high=1.0,
                )
                linearization_error = self._weighted_norm(
                    result.residual_after_actual - result.residual_after_linearized
                ) / self._weighted_norm(result.residual_before).clamp_min(1e-8)
                candidate_relative_decrease = (
                    (result.objective_before - result.objective_after)
                    / result.objective_before.abs().clamp_min(1e-8)
                )
                confidence_gate = confidence >= self.min_confidence
                ood_gate = ood_score <= self.max_ood_score
                linearization_gate = linearization_error <= self.max_linearization_error
                decrease_gate = candidate_relative_decrease >= self.min_relative_decrease
                gate = confidence_gate & ood_gate & linearization_gate & decrease_gate
                mask = gate.reshape(gate.shape[0], *([1] * (current.ndim - 1)))
                next_current = torch.where(mask, result.action, current)
                realized_correction = next_current - current
                selected_after = torch.where(gate, result.objective_after, result.objective_before)
                if not objective_history:
                    objective_history.append(float(result.objective_before.mean()))
                objective_history.append(float(selected_after.mean()))
                correction_history.append(float(realized_correction.flatten(1).norm(dim=1).mean()))
                accepted_steps.append(float(result.accepted_step_size) * float(gate.float().mean()))
                trust_history.append(float((result.trust_region_active & gate).float().mean()))
                gate_history.append(float(gate.float().mean()))
                confidence_gate_history.append(float(confidence_gate.float().mean()))
                ood_gate_history.append(float(ood_gate.float().mean()))
                linearization_gate_history.append(float(linearization_gate.float().mean()))
                decrease_gate_history.append(float(decrease_gate.float().mean()))
                linearization_history.append(float(linearization_error.mean()))
                candidate_decrease_history.append(float(candidate_relative_decrease.mean()))
                current = next_current.detach()
            normalized = (current - self.policy_action_mean) / self.policy_action_std.clamp_min(1e-8)
            output = policy_actions.clone(); output[:, : self.config.horizon, : self.config.action_dim] = normalized
            self._update_index += 1
            before, after = objective_history[0], objective_history[-1]
            self.last_stats = {
                "update_index": float(self._update_index),
                "objective_before": before,
                "objective_after": after,
                "objective_decrease": before - after,
                "relative_objective_decrease": (before - after) / max(abs(before), 1e-8),
                "correction_norm": correction_history[-1],
                "correction_norm_last": correction_history[-1],
                "correction_norm_mean": sum(correction_history) / len(correction_history),
                "correction_norm_max": max(correction_history),
                "accepted_step_size_min": min(accepted_steps),
                "accepted_step_size_mean": sum(accepted_steps) / len(accepted_steps),
                "trust_region_fraction": sum(trust_history) / len(trust_history),
                "gate_acceptance_fraction": sum(gate_history) / len(gate_history),
                "confidence_gate_fraction": sum(confidence_gate_history) / len(confidence_gate_history),
                "ood_gate_fraction": sum(ood_gate_history) / len(ood_gate_history),
                "linearization_gate_fraction": sum(linearization_gate_history) / len(linearization_gate_history),
                "decrease_gate_fraction": sum(decrease_gate_history) / len(decrease_gate_history),
                "target_uncertainty": float(target_uncertainty.mean()),
                "confidence": float(confidence.mean()),
                "ood_score": float(ood_score.mean()),
                "state_ood_score": float(state_ood_score.mean()),
                "visual_ood_score": float(visual_ood_score.mean()),
                "effective_trust_radius": float(effective_radius.mean()),
                "linearization_error": sum(linearization_history) / len(linearization_history),
                "candidate_relative_decrease": sum(candidate_decrease_history) / len(candidate_decrease_history),
            }
            return output.detach()
