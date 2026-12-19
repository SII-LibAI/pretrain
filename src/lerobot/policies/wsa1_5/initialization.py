"""Checkpoint loading, expert initialization and RGB LoRA adapters."""
from pathlib import Path
import logging
import math

import torch
from torch import nn
import torch.nn.functional as F


ACTION_IO_PREFIXES = ("action_encoder.", "head.")


def read_checkpoint(path):
    path = Path(path)
    files = sorted(path.glob("diffusion_pytorch_model*.safetensors")) if path.is_dir() else [path]
    if not files:
        raise FileNotFoundError(f"No Wan safetensor shards found in {path}")
    state = {}
    for file in files:
        if not file.exists():
            raise FileNotFoundError(file)
        if file.suffix == ".safetensors":
            from safetensors.torch import load_file
            shard = load_file(str(file), device="cpu")
        else:
            shard = torch.load(file, map_location="cpu", weights_only=True)
        if isinstance(shard, dict):
            wrappers = [key for key in ["model_state", "state_dict", "model"] if key in shard]
            if len(wrappers) > 1:
                raise ValueError(f"Ambiguous checkpoint state containers in {file}: {wrappers}")
            if wrappers:
                shard = shard[wrappers[0]]
        if not isinstance(shard, dict):
            raise TypeError(f"Checkpoint {file} is not a state dictionary")
        duplicate = state.keys() & shard.keys()
        if duplicate:
            raise ValueError(f"Duplicate checkpoint shard keys: {sorted(duplicate)}")
        state.update(shard)
    return state


def read_openhuman_video_weights(path):
    """Read the Vanilla video DiT from the trainer's weight-only checkpoint."""
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if isinstance(payload, dict) and isinstance(payload.get("mot"), dict):
        prefix = "mixtures.video."
        state = {key.removeprefix(prefix): value for key, value in payload["mot"].items() if key.startswith(prefix)}
        if state:
            return state
    if isinstance(payload, dict) and isinstance(payload.get("dit"), dict) and payload["dit"]:
        return payload["dit"]
    raise ValueError(f"OpenHuman-WAM checkpoint has no mot/mixtures.video or dit weights: {path}")


def load_openhuman_action_backbone(action_expert, path):
    """Transfer the W0 ActionDiT backbone into the target action space."""
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    mot = payload.get("mot") if isinstance(payload, dict) else None
    prefix = "mixtures.action."
    if not isinstance(mot, dict) or not any(key.startswith(prefix) for key in mot):
        raise ValueError(f"Open-HumanWAM checkpoint has no mot/mixtures.action weights: {path}")
    backbone = {key.removeprefix(prefix): value for key, value in mot.items()
                if key.startswith(prefix) and not key.removeprefix(prefix).startswith(ACTION_IO_PREFIXES)}
    target_io = {key: value for key, value in action_expert.state_dict().items()
                 if key.startswith(ACTION_IO_PREFIXES)}
    load_report(action_expert, {**backbone, **target_io},
                name=f"OpenHuman-WAM Action backbone ({path})", strict=True)


def load_action_expert_weights(policy, path):
    """Load a HumanWAM ActionDiT file or a WSA Action checkpoint directory."""
    import json
    from safetensors import safe_open

    directory = Path(path)
    if directory.is_file():
        load_openhuman_action_backbone(policy.action_expert, directory)
        return
    if not directory.is_dir():
        raise FileNotFoundError(f"Action initialization checkpoint does not exist: {path}")
    source = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if source.get("type") != "WSA_1_5" or not source.get("enable_action"):
        raise ValueError("action_init_checkpoint_path requires a trained WSA1.5 Action checkpoint")
    if source.get("action_space") == "unified72" and source.get("active_head") is True:
        for name in ("state_dim", "action_dim"):
            source.setdefault(f"max_{name}", source.get(name))
    for field in ("max_state_dim", "max_action_dim"):
        if source.get(field) != getattr(policy.config, field):
            raise ValueError(f"Action checkpoint {field} does not match the target policy")
    with safe_open(str(directory / "model.safetensors"), framework="pt", device="cpu") as checkpoint:
        for prefix, expert in (("action_expert.", policy.action_expert), ("proprio_encoder.", policy.proprio_encoder)):
            state = {key.removeprefix(prefix): checkpoint.get_tensor(key)
                     for key in checkpoint.keys() if key.startswith(prefix)}
            load_report(expert, state, name=f"WSA Action initialization {prefix[:-1]}", strict=True)
    if source.get("action_mode") != policy.config.action_mode:
        logging.info("[WSA init] Action weight transfer across action modes: %s -> %s",
                     source.get("action_mode"), policy.config.action_mode)


def load_stage1_policy(module, directory):
    """Load matching world weights; omit source UMT5 only for an offline-text target."""
    import json

    directory = Path(directory)
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if config.get("enable_action", False):
        raise ValueError("init_checkpoint_path expects Stage-1; use policy.path/resume for Stage-2")
    state = read_checkpoint(directory / "model.safetensors")
    omitted_text = set()
    if config.get("load_text_encoder", False) is True and not module.config.load_text_encoder and module.text_encoder is None:
        omitted_text = {key for key in state if key.startswith("text_encoder.")}
        for key in omitted_text:
            del state[key]
    expected = module.state_dict()
    added = {key for key in expected if key.startswith(("action_expert.", "proprio_encoder.")) or ".lora_a" in key or ".lora_b" in key}
    missing, unexpected = set(expected) - set(state), set(state) - set(expected)
    if missing != added or unexpected:
        raise ValueError(f"Stage-1 initialization mismatch: missing={sorted(missing - added)}, unexpected={sorted(unexpected)}")
    for key, value in state.items():
        if value.shape != expected[key].shape:
            raise ValueError(f"Stage-1 shape mismatch for {key}: {tuple(value.shape)} != {tuple(expected[key].shape)}")
    report = load_report(module, state, name="Stage-1 -> Action post-training", strict=False)
    logging.info("[WSA init] loaded=%d new_action_or_lora=%d omitted_frozen_umt5=%d; "
                 "optimizer/scheduler/RNG/step start fresh", len(state), len(added), len(omitted_text))
    return report


def _merge_rgb_lora(module, config, state):
    """Fold source adapters before fresh weight-only initialization."""
    if config.get("enable_action", False) and config.get("rgb_finetune_mode") == "lora":
        rank, alpha = config["rgb_lora_rank"], config["rgb_lora_alpha"]
        if type(rank) is not int or rank <= 0 or type(alpha) is not int or alpha <= 0:
            raise ValueError("Invalid source RGB LoRA rank/alpha")
        prefixes = set()
        for target in config["rgb_lora_target_modules"]:
            matches = {f"flow.rgb.{name}" for name, layer in module.flow.rgb.named_modules()
                       if name.startswith("blocks.") and name.endswith("." + target) and isinstance(layer, nn.Linear)}
            if not matches or prefixes & matches:
                raise ValueError(f"Source RGB LoRA target mismatch: {target}")
            prefixes.update(matches)
        for prefix in sorted(prefixes):
            keys = [f"{prefix}.{suffix}" for suffix in ("weight", "lora_a", "lora_b")]
            if any(key not in state for key in keys):
                raise ValueError(f"Incomplete source RGB LoRA weights: {prefix}")
            weight, a, b = [state[key] for key in keys]
            if (weight.ndim != 2 or a.shape != (rank, weight.shape[1])
                    or b.shape != (weight.shape[0], rank)):
                raise ValueError(f"Source RGB LoRA shape mismatch: {prefix}")
            if not all(torch.isfinite(value).all() for value in (weight, a, b)):
                raise ValueError(f"Non-finite source RGB LoRA weights: {prefix}")
            state[keys[0]] = (weight.float() + (b.float() @ a.float()) * (alpha / rank)).to(weight.dtype)
            del state[keys[1]], state[keys[2]]
        return len(prefixes)
    return 0


def _prepare_frozen_text(module, config, state):
    text_keys = {key for key in state if key.startswith("text_encoder.")}
    restored_text = 0
    omitted_text = 0
    if config.get("load_text_encoder", False):
        if not module.config.load_text_encoder and module.text_encoder is None:
            omitted_text = len(text_keys)
            for key in text_keys:
                del state[key]
    elif text_keys:
        raise ValueError("Source checkpoint has undeclared text_encoder weights")
    elif module.config.load_text_encoder:
        # Offline-text Stage-2 checkpoints omit the frozen UMT5, never initialize it randomly.
        if module.text_encoder is None or not module.config.text_encoder_path:
            raise ValueError("Provide text_encoder_path to restore frozen UMT5 for Stage-1")
        text_state = read_checkpoint(module.config.text_encoder_path)
        state.update({f"text_encoder.{key}": value for key, value in text_state.items()})
        restored_text = len(text_state)
    return omitted_text, restored_text


def load_action_initialization(module, directory):
    """Start from Stage-1 or a matching mid-training policy, with fresh optimizer state."""
    import json

    directory = Path(directory)
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if not config.get("enable_action", False):
        load_stage1_policy(module, directory)
        return False
    replace_action = bool(module.config.action_init_checkpoint_path)
    fields = ("max_state_dim", "max_action_dim")
    if not replace_action and any(config.get(key) != getattr(module.config, key) for key in fields):
        raise ValueError("Action checkpoint layout differs; use a matching WSA1.5 checkpoint")
    state = read_checkpoint(directory / "model.safetensors")
    merged = _merge_rgb_lora(module, config, state)
    omitted, restored = _prepare_frozen_text(module, config, state)
    expected = module.state_dict()
    allowed_missing = {key for key in expected if ".lora_a" in key or ".lora_b" in key}
    if replace_action:
        prefixes = ("action_expert.", "proprio_encoder.")
        state = {key: value for key, value in state.items() if not key.startswith(prefixes)}
        allowed_missing.update(key for key in expected if key.startswith(prefixes))
    missing, unexpected = expected.keys() - state.keys(), state.keys() - expected.keys()
    if missing != allowed_missing or unexpected:
        raise ValueError(f"Action initialization mismatch: missing={sorted(missing - allowed_missing)}, "
                         f"unexpected={sorted(unexpected)}, unexpectedly_loaded={sorted(allowed_missing - missing)}")
    load_report(module, state, name="Action checkpoint -> post-training", strict=False)
    logging.info("[WSA init] restored WSA Action/Proprio=%s; merged_rgb_lora=%d omitted_frozen_umt5=%d "
                 "restored_frozen_umt5=%d; optimizer/scheduler/RNG/step start fresh",
                 not replace_action, merged, omitted, restored)
    return not replace_action


def load_world_policy(module, directory):
    """Initialize Stage-1 from saved world weights, merging any RGB LoRA first."""
    import json

    directory = Path(directory)
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    state = read_checkpoint(directory / "model.safetensors")
    omitted_action = {key for key in state if key.startswith(("action_expert.", "proprio_encoder."))} if config.get("enable_action", False) else set()
    for key in omitted_action:
        del state[key]
    merged = _merge_rgb_lora(module, config, state)
    _, restored_text = _prepare_frozen_text(module, config, state)

    report = load_report(module, state, name="Checkpoint -> Stage-1 world initialization", strict=True)
    logging.info("[WSA init] loaded=%d omitted_action=%d merged_rgb_lora=%d restored_frozen_umt5=%d; "
                 "optimizer/scheduler/RNG/step start fresh", len(state), len(omitted_action), merged, restored_text)
    return report


def resize_axes(value, shape):
    """Linear interpolation along each changed axis, never silent slicing.

    Attention head geometry is preserved by the target shape; only expert width
    and FFN axes change. Modulation/time-projection groups are handled separately.
    """
    if value.ndim != len(shape):
        raise ValueError(f"Cannot interpolate different tensor ranks: {value.shape} -> {shape}")
    result = value.float()
    for axis, size in enumerate(shape):
        if result.shape[axis] == size:
            continue
        moved = result.movedim(axis, -1)
        prefix = moved.shape[:-1]
        moved = F.interpolate(moved.reshape(-1, 1, moved.shape[-1]), size=size, mode="linear",
                              align_corners=True).reshape(*prefix, size)
        result = moved.movedim(-1, axis)
    return result.to(value.dtype)


def interpolate_wan_state(source, target_state, *, apply_alpha_scaling=False):
    """Preserve modulation groups/head geometry; optionally apply WSA last-axis scaling."""
    converted, rules = {}, {}
    for key, target in target_state.items():
        if key not in source:
            continue
        value = source[key]
        if not torch.is_tensor(value) or not torch.isfinite(value).all():
            raise ValueError(f"Invalid/non-finite checkpoint tensor {key}")
        fixed_axes = []
        if key == "patch_embedding.weight":
            fixed_axes = list(range(1, target.ndim))  # latent channels and patch geometry
        elif key == "text_embedding.0.weight" or key == "time_embedding.0.weight":
            fixed_axes = [1]  # UMT5 width and sinusoidal frequency width
        elif ".self_attn." in key or ".cross_attn." in key:
            suffix = key.rsplit(".", 2)[-2:]
            if suffix[0] in {"q", "k", "v", "norm_q", "norm_k"}:
                fixed_axes = [0]  # head count * head dimension
            elif suffix == ["o", "weight"]:
                fixed_axes = [1]
        if value.ndim != target.ndim or any(value.shape[axis] != target.shape[axis] for axis in fixed_axes):
            raise ValueError(f"Fixed checkpoint geometry mismatch for {key}: {value.shape} -> {target.shape}")
        if value.shape == target.shape:
            converted[key], rules[key] = value, "copy"
        elif key == "time_projection.1.weight":
            converted[key] = resize_axes(value.reshape(6, value.shape[0] // 6, value.shape[1]),
                                         (6, target.shape[0] // 6, target.shape[1])).reshape(target.shape)
            rules[key] = "six separate modulation matrices"
        elif key == "time_projection.1.bias":
            converted[key] = resize_axes(value.reshape(6, -1), (6, target.numel() // 6)).reshape(target.shape)
            rules[key] = "six separate modulation vectors"
        elif key.startswith("head.head."):
            # The latent-channel/patch axes must never be resized.
            if value.shape[0] != target.shape[0]:
                raise ValueError(f"Output patch/channel mismatch for {key}")
            converted[key], rules[key] = resize_axes(value, target.shape), "preserve latent channels; interpolate hidden input"
        else:
            converted[key], rules[key] = resize_axes(value, target.shape), "axiswise linear width interpolation"
        if apply_alpha_scaling and value.ndim >= 2 and value.shape[-1] != target.shape[-1]:
            alpha = (value.shape[-1] / target.shape[-1]) ** 0.5
            converted[key] = (converted[key].float() * alpha).to(target.dtype)
            rules[key] += f"; alpha scaling {alpha:.6g}"
    return converted, rules


def load_report(module, state, *, name, strict=True):
    expected = module.state_dict()
    missing = sorted(expected.keys() - state.keys())
    unexpected = sorted(state.keys() - expected.keys())
    logging.info("[WSA load] %s missing=%s unexpected=%s", name, missing, unexpected)
    mismatched = [(key, tuple(value.shape), tuple(expected[key].shape)) for key, value in state.items()
                  if key in expected and torch.is_tensor(value) and value.shape != expected[key].shape]
    if mismatched:
        raise RuntimeError(f"{name} checkpoint shape mismatches: {mismatched}")
    if strict and (missing or unexpected):
        raise RuntimeError(f"Incomplete {name} checkpoint: missing={missing}, unexpected={unexpected}")
    for key, value in state.items():
        if key in expected and (not torch.is_tensor(value) or not torch.isfinite(value).all()):
            raise ValueError(f"Invalid/non-finite {name} checkpoint tensor {key}")
    report = module.load_state_dict(state, strict=False)
    if strict and (report.missing_keys or report.unexpected_keys):
        raise RuntimeError(f"Incomplete {name} checkpoint: missing={report.missing_keys}, unexpected={report.unexpected_keys}")
    return report


def initialize_action_from_rgb(action_expert, source):
    """Transfer the loaded RGB/Wan backbone; only action input/output layers are new."""
    state = action_expert.state_dict()
    backbone = {key: value for key, value in state.items() if not key.startswith(ACTION_IO_PREFIXES)}
    converted, _ = interpolate_wan_state(source, backbone, apply_alpha_scaling=True)
    missing = backbone.keys() - converted.keys()
    if missing:
        raise RuntimeError(f"Incomplete Action RGB backbone: missing={sorted(missing)}")
    load_report(action_expert, {**state, **converted}, name="Action <- RGB backbone", strict=True)
    logging.info("[WSA init] Action <- RGB backbone=%d tensors (width interpolation + Alpha Scaling); "
                 "new layers=%s", len(converted), ACTION_IO_PREFIXES)


class LoRALinear(nn.Linear):
    def __init__(self, base, rank, alpha, dropout):
        super().__init__(base.in_features, base.out_features, bias=base.bias is not None,
                         device=base.weight.device, dtype=base.weight.dtype)
        self.weight, self.bias = base.weight, base.bias
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)
        self.lora_a = nn.Parameter(base.weight.new_empty(rank, base.in_features))
        self.lora_b = nn.Parameter(base.weight.new_zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.scale = alpha / rank
        self.dropout = nn.Dropout(dropout)

    def forward(self, value):
        return F.linear(value, self.weight, self.bias) + F.linear(F.linear(self.dropout(value), self.lora_a), self.lora_b) * self.scale


def configure_rgb(rgb, config):
    mode = config.rgb_finetune_mode
    rgb.requires_grad_(mode == "full")
    if mode != "lora":
        return []
    matches = []
    for target in config.rgb_lora_target_modules:
        found = [(name, module) for name, module in rgb.named_modules()
                 if name.startswith("blocks.") and name.endswith("." + target) and isinstance(module, nn.Linear)]
        if not found:
            raise ValueError(f"RGB LoRA target does not match any actual Linear: {target}")
        for name, module in found:
            if isinstance(module, LoRALinear):
                raise ValueError(f"Overlapping RGB LoRA targets: {name}")
            parent, attr = name.rsplit(".", 1)
            setattr(rgb.get_submodule(parent), attr, LoRALinear(module, config.rgb_lora_rank,
                                                               config.rgb_lora_alpha, config.rgb_lora_dropout))
            matches.append(name)
    return matches
