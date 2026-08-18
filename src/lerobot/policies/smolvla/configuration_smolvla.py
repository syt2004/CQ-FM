# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass, field

from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature, PreTrainedConfig
from lerobot.optim import AdamWConfig, CosineDecayWithWarmupSchedulerConfig
from lerobot.utils.constants import OBS_IMAGES

from ..rtc.configuration_rtc import RTCConfig


@PreTrainedConfig.register_subclass("smolvla")
@dataclass
class SmolVLAConfig(PreTrainedConfig):
    # Input / output structure.
    n_obs_steps: int = 1
    chunk_size: int = 50
    n_action_steps: int = 50

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.MEAN_STD,
            "ACTION": NormalizationMode.MEAN_STD,
        }
    )

    # Shorter state and action vectors will be padded
    max_state_dim: int = 32
    max_action_dim: int = 32

    # Image preprocessing
    resize_imgs_with_padding: tuple[int, int] = (512, 512)

    # Add empty images. Used by smolvla_aloha_sim which adds the empty
    # left and right wrist cameras in addition to the top camera.
    empty_cameras: int = 0

    # Converts the joint and gripper values from the standard Aloha space to
    # the space used by the pi internal runtime which was used to train the base model.
    adapt_to_pi_aloha: bool = False

    # Converts joint dimensions to relative values with respect to the current state before passing to the model.
    # Gripper dimensions will remain in absolute values.
    use_delta_joint_actions_aloha: bool = False

    # Tokenizer
    tokenizer_max_length: int = 48

    # Decoding
    num_steps: int = 10

    # Attention utils
    use_cache: bool = True

    # Finetuning settings
    freeze_vision_encoder: bool = True
    train_expert_only: bool = True
    train_state_proj: bool = True

    # Training presets
    optimizer_lr: float = 1e-4
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 1e-10
    optimizer_grad_clip_norm: float = 10

    scheduler_warmup_steps: int = 1_000
    scheduler_decay_steps: int = 30_000
    scheduler_decay_lr: float = 2.5e-6

    vlm_model_name: str = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"  # Select the VLM backbone.
    load_vlm_weights: bool = False  # Set to False in case of training the expert from scratch. True when init from pretrained SmolVLA weights

    add_image_special_tokens: bool = False  # Whether to use special image tokens around image features.

    attention_mode: str = "cross_attn"

    prefix_length: int = -1

    pad_language_to: str = "longest"  # "max_length"

    num_expert_layers: int = -1  # Less or equal to 0 is the default where the action expert has the same number of layers of VLM. Otherwise the expert have less layers.
    num_vlm_layers: int = 16  # Number of layers used in the VLM (first num_vlm_layers layers)
    self_attn_every_n_layers: int = 2  # Interleave SA layers each self_attn_every_n_layers
    expert_width_multiplier: float = 0.75  # The action expert hidden size (wrt to the VLM)

    min_period: float = 4e-3  # sensitivity range for the timestep used in sine-cosine positional encoding
    max_period: float = 4.0

    # Real-Time Chunking (RTC) configuration
    rtc_config: RTCConfig | None = None

    compile_model: bool = False  # Whether to use torch.compile for model optimization
    compile_mode: str = "max-autotune"  # Torch compile mode

    # Consequence-Quotient Flow Matching (CQ-FM). Disabled by default so
    # existing checkpoints keep their original behavior.
    cq_enabled: bool = False
    cq_checkpoint: str | None = None
    cq_task_name: str | None = None
    cq_weight: float = 0.05
    cq_horizon_steps: int = 8
    cq_eps: float = 1e-6
    cq_policy_action_mean: list[float] | None = None
    cq_policy_action_std: list[float] | None = None
    cq_policy_state_mean: list[float] | None = None
    cq_policy_state_std: list[float] | None = None
    # Optional frozen bridge from the current policy connector coordinates to
    # the Stage-1 standardized visual consequence coordinates.
    cq_visual_adapter_checkpoint: str | None = None

    # Stage-3 consequence-geometric receding-horizon inference.  Network
    # weights stay frozen; only the temporary action chunk is optimized.
    stage3_enabled: bool = False
    stage3_target_checkpoint: str | None = None
    stage3_task_id: int = 0
    stage3_correction_steps: int = 3
    stage3_prior_weight: float = 0.15
    stage3_smoothness_weight: float = 0.05
    stage3_damping: float = 0.02
    stage3_step_size: float = 1.0
    stage3_trust_radius: float = 0.35
    stage3_cg_iterations: int = 12
    # Frozen-weight uncertainty gate. mc_samples=1 and confidence_floor=1
    # preserve the original deterministic Stage-3 behavior exactly.
    stage3_mc_samples: int = 1
    stage3_uncertainty_temperature: float = 0.1
    stage3_confidence_floor: float = 1.0
    stage3_min_confidence: float = 0.0
    stage3_max_ood_score: float = 1e9
    stage3_max_linearization_error: float = 1e9
    stage3_min_relative_decrease: float = 0.0
    stage3_mc_seed: int = 1729
    # Optional frozen affine map from the fine-tuned connector coordinate
    # system back to the Stage-1 consequence-model visual coordinate system.
    stage3_visual_adapter_checkpoint: str | None = None

    def __post_init__(self):
        super().__post_init__()

        """Input validation (not exhaustive)."""
        if self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"The chunk size is the upper bound for the number of action steps per model invocation. Got "
                f"{self.n_action_steps} for `n_action_steps` and {self.chunk_size} for `chunk_size`."
            )
        if self.use_delta_joint_actions_aloha:
            raise NotImplementedError(
                "`use_delta_joint_actions_aloha` is used by smolvla for aloha real models. It is not ported yet in LeRobot."
            )
        if self.cq_enabled:
            if not self.cq_checkpoint:
                raise ValueError("CQ-FM requires cq_checkpoint.")
            if self.cq_horizon_steps <= 0 or self.cq_horizon_steps > self.chunk_size:
                raise ValueError("cq_horizon_steps must be in [1, chunk_size].")
            if self.cq_weight < 0:
                raise ValueError("cq_weight must be non-negative.")
        if self.stage3_enabled and (not self.cq_checkpoint or not self.stage3_target_checkpoint):
            raise ValueError("Stage 3 requires cq_checkpoint and stage3_target_checkpoint.")
        if self.stage3_enabled:
            if self.stage3_correction_steps <= 0 or self.stage3_cg_iterations <= 0:
                raise ValueError("Stage-3 correction_steps and cg_iterations must be positive.")
            if self.stage3_prior_weight < 0 or self.stage3_smoothness_weight < 0 or self.stage3_damping <= 0:
                raise ValueError("Stage-3 beta/gamma must be non-negative and damping must be positive.")
            if self.stage3_step_size <= 0 or self.stage3_trust_radius <= 0:
                raise ValueError("Stage-3 step_size and trust_radius must be positive.")
            if self.stage3_mc_samples <= 0 or self.stage3_uncertainty_temperature <= 0:
                raise ValueError("Stage-3 MC samples and uncertainty temperature must be positive.")
            if not 0 <= self.stage3_confidence_floor <= 1 or not 0 <= self.stage3_min_confidence <= 1:
                raise ValueError("Stage-3 confidence floor/minimum must be in [0, 1].")
            if self.stage3_max_ood_score <= 0 or self.stage3_max_linearization_error <= 0:
                raise ValueError("Stage-3 OOD and linearization thresholds must be positive.")
            if self.stage3_min_relative_decrease < 0:
                raise ValueError("Stage-3 minimum relative decrease must be non-negative.")

    def validate_features(self) -> None:
        for i in range(self.empty_cameras):
            key = f"{OBS_IMAGES}.empty_camera_{i}"
            empty_camera = PolicyFeature(
                type=FeatureType.VISUAL,
                shape=(3, 480, 640),
            )
            self.input_features[key] = empty_camera

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.optimizer_lr,
            betas=self.optimizer_betas,
            eps=self.optimizer_eps,
            weight_decay=self.optimizer_weight_decay,
            grad_clip_norm=self.optimizer_grad_clip_norm,
        )

    def get_scheduler_preset(self):
        return CosineDecayWithWarmupSchedulerConfig(
            peak_lr=self.optimizer_lr,
            decay_lr=self.scheduler_decay_lr,
            num_warmup_steps=self.scheduler_warmup_steps,
            num_decay_steps=self.scheduler_decay_steps,
        )

    @property
    def observation_delta_indices(self) -> list:
        return [0]

    @property
    def action_delta_indices(self) -> list:
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        return None
