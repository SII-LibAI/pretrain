"""Policy and LeRobot adapter configurations for WSA1.5."""
from dataclasses import dataclass, field
import math

from lerobot.configs.default import DatasetConfig
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.retarget_actions import DEFAULT_IDLE_ROTATION_THRESHOLD
from lerobot.optim.optimizers import AdamWConfig
from lerobot.optim.schedulers import MultiGroupCosineDecayWithWarmupSchedulerConfig

from .attention import attention_visibility
from .utils.temporal import TemporalLayout


def migrate_saved_policy_config(config):
    """Drop retired fields while checking the MoT layout of legacy checkpoints."""
    previous_action_path = config.pop("openhuman_action_checkpoint", None)
    if previous_action_path:
        if config.get("action_init_checkpoint_path") not in (None, previous_action_path):
            raise ValueError("Saved config contains two different Action initialization paths")
        config["action_init_checkpoint_path"] = previous_action_path
    config.pop("goal_sampler_steps", None)
    if config.pop("goal_conditioning", "joint") != "joint":
        raise ValueError("Only joint O/R/M/G mixed-attention 3D conditioning is supported")
    action_depth = config.pop("action_num_layers", None)
    if config.get("enable_action") and action_depth is not None and (
        type(action_depth) is not int or action_depth != config.get("num_layers", 30)
    ):
        raise ValueError("Parallel MoT requires the saved action depth to equal num_layers")


@PreTrainedConfig.register_subclass("WSA_1_5")
@dataclass
class WSA1_5Config(PreTrainedConfig):
    wan_model_path: str = ""
    openhuman_video_checkpoint: str | None = None
    action_init_checkpoint_path: str | None = None
    vae_path: str = ""
    text_encoder_path: str = ""
    tokenizer_path: str = ""
    omega_checkpoint_path: str = ""
    dtype: str = "bfloat16"
    trainable_weights_fp32: bool = False
    load_text_encoder: bool = False
    rgb_hidden_dim: int = 3072
    rgb_ffn_dim: int = 14336
    motion_hidden_dim: int = 768
    motion_ffn_dim: int = 3072
    goal_hidden_dim: int = 768
    goal_ffn_dim: int = 3072
    num_layers: int = 30
    num_heads: int = 24
    head_dim: int = 128
    latent_channels: int = 48
    text_dim: int = 4096
    freq_dim: int = 256
    max_text_length: int = 128
    rgb_height: int = 384
    rgb_width: int = 320
    rgb_view_mode: str = "multi_view_predict"
    packed_wrist_encode_separately: bool = False
    motion_height: int = 192
    motion_width: int = 160
    future_frames: int = 8
    teacher_layers: tuple[int, ...] = (4, 11, 17, 23)
    student_layers: tuple[int, ...] | None = None
    enable_rgb: bool = True
    enable_motion: bool = True
    enable_3d_queries: bool = True  # Expert/query existence, including zero-loss ablations.
    lambda_rgb: float = 1.0
    lambda_motion: float = 1.0
    lambda_3d: float = 1.0  # Zero skips teacher targets and distillation.
    feature_mse_weight: float = 1.0
    feature_cosine_weight: float = 1.0
    freeze_rgb: bool = False
    freeze_motion: bool = False
    freeze_3d: bool = False
    freeze_heads: bool = False
    motion_initialization: str = "wan_width_interpolation"
    goal_initialization: str = "wan_width_interpolation"
    attention_backend: str = "sdpa"
    attention_mask: str = "causual"
    gradient_checkpointing: bool = True
    gradient_accumulation_steps: int = 1
    flow_shift: float = 5.0
    sampler_steps: int = 20
    rgb_lr: float = 1e-5
    motion_lr: float = 5e-5
    goal_lr: float = 5e-5
    heads_lr: float = 1e-4
    optimizer_weight_decay: float = 0.01
    scheduler_warmup_steps: int = 2000
    scheduler_decay_steps: int = 600000
    scheduler_decay_lr_ratio: float = 0.1
    enable_action: bool = False
    max_state_dim: int = 79
    max_action_dim: int = 79
    action_hidden_dim: int = 1024
    action_ffn_dim: int = 4096
    action_chunk_size: int = 32
    action_frame_stride: int = 1
    action_sampler_steps: int = 10
    action_flow_shift: float = 5.0  # WSA-L action scheduler, independent of RGB shift.
    action_mode: str = "delta"
    num_history_frame: int = 4
    history_frame_stride: int = 4
    sparse_frame_encoding: str = "joint"  # joint video VAE | independent one-frame VAE calls.
    lambda_action: float = 1.0
    action_lr: float = 1e-4
    action_scheduler_warmup_steps: int | None = None
    action_scheduler_decay_steps: int | None = None
    action_scheduler_decay_lr_ratio: float | None = None
    rgb_finetune_mode: str = "lora"  # Applied only when enable_action=True.
    rgb_lora_rank: int = 16
    rgb_lora_alpha: int = 32
    rgb_lora_dropout: float = 0.0
    rgb_lora_target_modules: tuple[str, ...] = ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o")
    init_checkpoint_path: str | None = None  # Weight-only initialization; optimizer and step start fresh.

    def __post_init__(self):
        super().__post_init__()
        attention_visibility(self.attention_mask)
        if self.rgb_view_mode not in {"single_view", "multi_view_condition", "multi_view_predict"}:
            raise ValueError("rgb_view_mode must be single_view, multi_view_condition or multi_view_predict")
        if self.rgb_view_mode != "single_view" and self.rgb_height % 3:
            raise ValueError("Multi-view RGB height must be divisible by 3 for the WSA canvas")
        if self.rgb_view_mode == "multi_view_condition" and self.num_history_frame:
            raise ValueError("multi_view_condition uses current observations and requires num_history_frame=0")
        if self.init_checkpoint_path and self.openhuman_video_checkpoint:
            raise ValueError("Use openhuman_video_checkpoint or init_checkpoint_path for video initialization")
        if self.action_init_checkpoint_path and not self.enable_action:
            raise ValueError("action_init_checkpoint_path requires enable_action=true")
        if type(self.enable_action) is not bool:
            raise TypeError("enable_action must be boolean")
        if self.sparse_frame_encoding not in {"joint", "independent"}:
            raise ValueError("sparse_frame_encoding must be joint or independent")
        if any(type(width) is not int or width != 79 for width in (self.max_state_dim, self.max_action_dim)):
            raise ValueError("WSA1.5 requires 79D state/action: unified72 plus 7D head EEF")
        if self.enable_action:
            for name in ["action_hidden_dim", "action_ffn_dim", "action_chunk_size",
                         "action_frame_stride", "action_sampler_steps", "history_frame_stride",
                         "rgb_lora_rank", "rgb_lora_alpha"]:
                if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                    raise ValueError(f"Action post-training requires explicit positive integer {name}")
            if type(self.num_history_frame) is not int or self.num_history_frame < 0:
                raise ValueError("num_history_frame must be a non-negative integer")
            if self.sparse_frame_encoding == "joint" and self.num_history_frame % 4:
                raise ValueError("PrismWAM video history requires num_history_frame to be a multiple of 4 (history + current = 4n+1)")
            if self.action_mode not in {"abs", "delta"}:
                raise ValueError("action_mode must be abs or delta")
            if self.rgb_finetune_mode not in {"frozen", "lora", "full"}:
                raise ValueError("rgb_finetune_mode must be frozen, lora or full")
            if self.freeze_rgb and self.rgb_finetune_mode != "frozen":
                raise ValueError("freeze_rgb conflicts with rgb_finetune_mode; select frozen explicitly")
            for name in ["lambda_action", "action_lr", "action_flow_shift", "rgb_lora_dropout"]:
                if not math.isfinite(getattr(self, name)):
                    raise ValueError(f"{name} must be finite")
            if self.lambda_action < 0 or min(self.action_lr, self.action_flow_shift) <= 0:
                raise ValueError("Action loss weight must be non-negative and LR/flow shift positive")
            if not 0 <= self.rgb_lora_dropout < 1 or not self.rgb_lora_target_modules:
                raise ValueError("Invalid RGB LoRA dropout or empty target modules")
        TemporalLayout(future_frames=self.future_frames)
        if self.n_obs_steps != 1:
            raise ValueError("Only one observed RGB timepoint is supported")
        for name in ["trainable_weights_fp32", "load_text_encoder"]:
            if type(getattr(self, name)) is not bool:
                raise TypeError(f"{name} must be boolean")
        if type(self.enable_3d_queries) is not bool:
            raise ValueError("3D query switch must be boolean")
        scalars = ["lambda_rgb", "lambda_motion", "lambda_3d", "feature_mse_weight", "feature_cosine_weight",
                   "rgb_lr", "motion_lr", "goal_lr", "heads_lr", "optimizer_weight_decay", "flow_shift",
                   "scheduler_decay_lr_ratio"]
        for name in scalars:
            if not math.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        dimensions = ["rgb_hidden_dim", "rgb_ffn_dim", "motion_hidden_dim", "motion_ffn_dim",
                      "goal_hidden_dim", "goal_ffn_dim", "latent_channels", "text_dim", "freq_dim", "max_text_length",
                      "num_layers", "num_heads", "head_dim", "gradient_accumulation_steps", "sampler_steps",
                      "rgb_height", "rgb_width", "motion_height", "motion_width"]
        if any(type(getattr(self, name)) is not int or getattr(self, name) <= 0 for name in dimensions):
            raise ValueError("Model dimensions and step counts must be positive integers")
        if self.freq_dim % 2:
            raise ValueError("Wan sinusoidal frequency dimension must be even")
        if self.flow_shift <= 0 or self.optimizer_weight_decay < 0:
            raise ValueError("Flow shift must be positive and weight decay non-negative")
        if (type(self.scheduler_warmup_steps) is not int or type(self.scheduler_decay_steps) is not int
                or self.scheduler_warmup_steps < 0 or self.scheduler_decay_steps <= self.scheduler_warmup_steps):
            raise ValueError("Scheduler requires integer 0 <= warmup < decay steps")
        if not 0 <= self.scheduler_decay_lr_ratio <= 1:
            raise ValueError("scheduler_decay_lr_ratio must be within [0, 1]")
        if self.enable_action:
            warmup, decay, ratio = self._action_schedule()
            if type(warmup) is not int or type(decay) is not int or not 0 <= warmup < decay:
                raise ValueError("Action scheduler requires integer 0 <= warmup < decay steps")
            if not 0 <= ratio <= 1:
                raise ValueError("action_scheduler_decay_lr_ratio must be within [0, 1]")
        if self.dtype not in {"float32", "bfloat16", "float16"}:
            raise ValueError("Unsupported WSA dtype")
        if not any((self.enable_rgb, self.enable_motion, self.enable_3d_queries)):
            raise ValueError("Enable at least one supervised modality")
        if self.motion_initialization not in {"wan_width_interpolation", "random"} or self.goal_initialization not in {"wan_width_interpolation", "random"}:
            raise ValueError("Unknown expert initialization rule")
        if self.goal_hidden_dim % 2:
            raise ValueError("goal_hidden_dim must be even for 3D slot positional encoding")
        rope_width = (self.head_dim - 2 * (self.head_dim // 3)) // 2 + 2 * ((self.head_dim // 3) // 2)
        if self.head_dim % 2 or rope_width != self.head_dim // 2:
            raise ValueError("head_dim must support the Wan three-axis RoPE partition")
        if self.teacher_layers != (4, 11, 17, 23):
            raise ValueError("Audited Omega checkpoint caches layers (4,11,17,23)")
        if any(size <= 0 or size % 32 for size in [self.rgb_height, self.rgb_width, self.motion_height, self.motion_width]):
            raise ValueError("Image dimensions must be positive multiples of VAE factor 16 * patch size 2")
        if min(self.lambda_rgb, self.lambda_motion, self.lambda_3d, self.feature_mse_weight, self.feature_cosine_weight) < 0:
            raise ValueError("Loss weights cannot be negative")
        if min(self.rgb_lr, self.motion_lr, self.goal_lr, self.heads_lr) <= 0:
            raise ValueError("Per-module learning rates must be positive")
        effective = [self.lambda_rgb if self.enable_rgb else 0, self.lambda_motion if self.enable_motion else 0,
                     self.lambda_3d * (self.feature_mse_weight + self.feature_cosine_weight) if self.use_3d_supervision else 0]
        if self.enable_action:
            effective.append(self.lambda_action)
        if not any(weight > 0 for weight in effective):
            raise ValueError("At least one enabled modality must have positive effective loss weight")

    @property
    def use_3d_supervision(self):
        return (self.enable_3d_queries and self.lambda_3d > 0
                and self.feature_mse_weight + self.feature_cosine_weight > 0)

    @property
    def observation_delta_indices(self):
        return None

    @property
    def action_delta_indices(self):
        return None

    @property
    def reward_delta_indices(self):
        return None

    def validate_features(self):
        # World-model pretraining requires no action or robot-state feature.
        if self.n_obs_steps != 1:
            raise ValueError("Only one observed RGB timepoint is supported")

    def get_optimizer_preset(self):
        return AdamWConfig(lr=self.motion_lr, weight_decay=self.optimizer_weight_decay, grad_clip_norm=1.0)

    def _action_schedule(self):
        return tuple(
            shared if override is None else override
            for override, shared in (
                (self.action_scheduler_warmup_steps, self.scheduler_warmup_steps),
                (self.action_scheduler_decay_steps, self.scheduler_decay_steps),
                (self.action_scheduler_decay_lr_ratio, self.scheduler_decay_lr_ratio),
            )
        )

    def get_scheduler_preset(self):
        rates = {"rgb": self.rgb_lr, "motion": self.motion_lr, "3d": self.goal_lr, "heads": self.heads_lr}
        schedules = {name: {
            "peak_lr": lr, "decay_lr": lr * self.scheduler_decay_lr_ratio,
            "num_warmup_steps": self.scheduler_warmup_steps, "num_decay_steps": self.scheduler_decay_steps,
        } for name, lr in rates.items()}
        if self.enable_action:
            warmup, decay, ratio = self._action_schedule()
            schedules["action"] = {
                "peak_lr": self.action_lr, "decay_lr": self.action_lr * ratio,
                "num_warmup_steps": warmup, "num_decay_steps": decay,
            }
        return MultiGroupCosineDecayWithWarmupSchedulerConfig(
            auto_scale_to_training_steps=False, group_schedules=schedules)


@DatasetConfig.register_subclass("wsa1_5")
@dataclass
class WSA1_5DatasetConfig(DatasetConfig):
    # Canonical schema names, in WSA top / bottom-left / bottom-right order.
    view_names: list[str] = field(default_factory=lambda: [
        "observation.images.image0", "observation.images.image1", "observation.images.image2"
    ])
    # Optional source keys in precisely the same order; empty entries mean absent.
    view_keys: list[str] = field(default_factory=list)
    future_frames: int = 8
    frame_stride: int = 4
    rgb_height: int = 384
    rgb_width: int = 320
    motion_height: int = 192
    motion_width: int = 160
    motion_key: str = "observation.motion"
    sidecar_file: str = "meta/sidecar.json"
    text_embedding_dir: str = "meta/wsa1_5_text_embeddings"
    use_imagenet_stats: bool = False  # Normalization is explicit in the adapter.
    use_external_stats: bool = False
    video_decode_threads: int = 1
    prefetch_factor: int = 2
    use_subtask: bool = False  # Use the current subtask as additional text conditioning.
    retarget_stats_dir: str | None = None  # One statistics file per retarget embodiment.
    embodiments: list[str] = field(default_factory=list)
    idle_motion_threshold: float | None = None  # Wrist XYZ threshold in annotation units; None disables filtering.
    idle_rotation_threshold: float = DEFAULT_IDLE_ROTATION_THRESHOLD  # Mean wrist rotation in rad/s.
    annotation_row_group_cache_size: int = 2
    image_augment: bool = False
    object_paste: bool = False
    image_augmentation_config: str = "configs/augmentation/robotwin_conservative.yaml"

    def __post_init__(self):
        super().__post_init__()
        if self.annotation_row_group_cache_size < 0:
            raise ValueError("annotation_row_group_cache_size must be non-negative")
        if self.idle_motion_threshold is not None and (
            not math.isfinite(self.idle_motion_threshold) or self.idle_motion_threshold <= 0
        ):
            raise ValueError("idle_motion_threshold must be finite and positive")
        if not math.isfinite(self.idle_rotation_threshold) or self.idle_rotation_threshold <= 0:
            raise ValueError("idle_rotation_threshold must be finite and positive (rad/s)")
        if type(self.use_subtask) is not bool:
            raise TypeError("use_subtask must be boolean")
        if type(self.image_augment) is not bool or type(self.object_paste) is not bool:
            raise TypeError("image_augment and object_paste must be boolean")
        if (self.image_augment or self.object_paste) and (
            not isinstance(self.image_augmentation_config, str) or not self.image_augmentation_config.strip()
        ):
            raise ValueError("image_augmentation_config must be a nonempty YAML path when augmentation is enabled")
        TemporalLayout(future_frames=self.future_frames)
        if self.streaming:
            raise ValueError("WSA endpoint sampling requires map-style LeRobot data")
        if self.use_imagenet_stats or self.image_transforms.enable:
            raise ValueError("WSA uses explicit Wan [-1,1] image normalization; image stats/transforms are unsupported")
        if any(group.inputs or group.outputs for group in [self.repack_transforms, self.data_transforms, self.model_transforms]):
            raise ValueError("WSA adapter does not support custom transform groups; refusing to ignore them")
        for name in ["future_frames", "frame_stride", "rgb_height", "rgb_width", "motion_height", "motion_width",
                     "video_decode_threads", "prefetch_factor"]:
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if len(self.view_names) != 3 or len(set(self.view_names)) != 3:
            raise ValueError("view_names must specify three distinct ordered schema views")
        if self.view_names[0] != "observation.images.image0":
            raise ValueError("The first view must be the schema's image0 main camera")
        if self.view_keys and len(self.view_keys) != 3:
            raise ValueError("view_keys must specify exactly three ordered source keys")
        present = [key for key in self.view_keys if key]
        if len(set(present)) != len(present):
            raise ValueError("A source RGB view cannot occupy two slots")
        if min(self.rgb_height, self.rgb_width, self.motion_height, self.motion_width) <= 0:
            raise ValueError("Image sizes must be positive")
