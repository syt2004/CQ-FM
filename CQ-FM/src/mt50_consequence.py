"""Multi-task, multi-horizon consequence model for MetaWorld MT50."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn


class CausalActionDynamics(nn.Module):
    """JVP-safe causal temporal mixer for action chunks.

    Native fused GRU kernels do not support ``torch.func`` TensorWrappers on
    Windows.  Stage 2/3 require exact JVP/VJP products, so the consequence
    model uses causal convolutions built from differentiable primitive ops.
    """

    def __init__(self, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.convolutions = nn.ModuleList(
            [
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3),
                nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3),
            ]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim), nn.LayerNorm(hidden_dim)])
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens: Tensor) -> Tensor:
        hidden = tokens
        for convolution, norm in zip(self.convolutions, self.norms, strict=True):
            # Left-only padding guarantees output at t never observes A_{t+1:}.
            mixed = torch.nn.functional.pad(hidden.transpose(1, 2), (2, 0))
            mixed = convolution(mixed).transpose(1, 2)
            hidden = norm(hidden + self.dropout(torch.nn.functional.silu(mixed)))
        return hidden


@dataclass(frozen=True)
class MT50ConsequenceConfig:
    num_tasks: int = 50
    state_dim: int = 4
    action_dim: int = 4
    visual_dim: int = 32
    physical_effect_dim: int = 39
    horizon: int = 8
    hidden_dim: int = 256
    action_hidden_dim: int = 96
    task_embedding_dim: int = 64
    dropout: float = 0.05

    @property
    def effect_dim(self) -> int:
        return self.physical_effect_dim + self.visual_dim

    def to_dict(self) -> dict:
        return asdict(self)


class MT50ConsequenceNet(nn.Module):
    """Predict a causal trajectory of physical and visual consequences.

    Inputs are deployable observations: proprioception, frozen SmolVLA visual
    features, task identity, and a candidate action chunk.  Privileged 39-D
    simulator state is used only as a training target.
    """

    def __init__(self, config: MT50ConsequenceConfig) -> None:
        super().__init__()
        self.config = config
        self.state_encoder = nn.Sequential(
            nn.Linear(config.state_dim, 128),
            nn.SiLU(),
            nn.LayerNorm(128),
        )
        self.visual_encoder = nn.Sequential(
            nn.Linear(config.visual_dim, 128),
            nn.SiLU(),
            nn.LayerNorm(128),
        )
        self.task_embedding = nn.Embedding(config.num_tasks, config.task_embedding_dim)
        self.action_encoder = nn.Sequential(
            nn.Linear(config.action_dim, config.action_hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(config.action_hidden_dim),
        )
        self.action_dynamics = CausalActionDynamics(config.action_hidden_dim, config.dropout)
        context_dim = 128 + 128 + config.task_embedding_dim
        self.context_encoder = nn.Sequential(
            nn.Linear(context_dim, config.hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(config.hidden_dim),
        )
        self.effect_trunk = nn.Sequential(
            nn.Linear(config.hidden_dim + config.action_hidden_dim, config.hidden_dim),
            nn.SiLU(),
            nn.Dropout(config.dropout),
            nn.LayerNorm(config.hidden_dim),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.SiLU(),
        )
        self.physical_head = nn.Linear(config.hidden_dim, config.physical_effect_dim)
        self.visual_head = nn.Linear(config.hidden_dim, config.visual_dim)

    def forward(
        self,
        state: Tensor,
        actions: Tensor,
        visual: Tensor,
        task_id: Tensor,
    ) -> Tensor:
        if actions.shape[1] != self.config.horizon:
            raise ValueError(
                f"Expected horizon {self.config.horizon}, got {actions.shape[1]}"
            )
        task_id = task_id.reshape(-1).long()
        context = torch.cat(
            [
                self.state_encoder(state[..., : self.config.state_dim]),
                self.visual_encoder(visual[..., : self.config.visual_dim]),
                self.task_embedding(task_id),
            ],
            dim=-1,
        )
        context = self.context_encoder(context)
        action_tokens = self.action_encoder(actions[..., : self.config.action_dim])
        action_trajectory = self.action_dynamics(action_tokens)
        context = context[:, None, :].expand(-1, self.config.horizon, -1)
        hidden = self.effect_trunk(torch.cat([context, action_trajectory], dim=-1))
        return torch.cat([self.physical_head(hidden), self.visual_head(hidden)], dim=-1)

    def physical_effect(self, consequence: Tensor) -> Tensor:
        return consequence[..., : self.config.physical_effect_dim]

    def visual_effect(self, consequence: Tensor) -> Tensor:
        return consequence[..., self.config.physical_effect_dim :]


class TargetConsequencePredictor(nn.Module):
    """Stage-3 g_psi(o, l): predict successful target consequences.

    Its regression target is stop-gradient E_phi(s, A*) from successful expert
    demonstrations.  It deliberately has no action input, so it represents the
    desired task outcome rather than copying the policy proposal.
    """

    def __init__(self, config: MT50ConsequenceConfig) -> None:
        super().__init__()
        self.config = config
        self.state_encoder = nn.Sequential(
            nn.Linear(config.state_dim, 128), nn.SiLU(), nn.LayerNorm(128)
        )
        self.visual_encoder = nn.Sequential(
            nn.Linear(config.visual_dim, 128), nn.SiLU(), nn.LayerNorm(128)
        )
        self.task_embedding = nn.Embedding(config.num_tasks, config.task_embedding_dim)
        context_dim = 128 + 128 + config.task_embedding_dim
        self.predictor = nn.Sequential(
            nn.Linear(context_dim, config.hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(config.hidden_dim),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.horizon * config.effect_dim),
        )

    def forward(self, state: Tensor, visual: Tensor, task_id: Tensor) -> Tensor:
        task_id = task_id.reshape(-1).long()
        context = torch.cat(
            [
                self.state_encoder(state[..., : self.config.state_dim]),
                self.visual_encoder(visual[..., : self.config.visual_dim]),
                self.task_embedding(task_id),
            ],
            dim=-1,
        )
        return self.predictor(context).reshape(
            state.shape[0], self.config.horizon, self.config.effect_dim
        )

    @staticmethod
    def target_from_expert(
        consequence_model: MT50ConsequenceNet,
        state: Tensor,
        expert_actions: Tensor,
        visual: Tensor,
        task_id: Tensor,
    ) -> Tensor:
        with torch.no_grad():
            return consequence_model(state, expert_actions, visual, task_id).detach()
