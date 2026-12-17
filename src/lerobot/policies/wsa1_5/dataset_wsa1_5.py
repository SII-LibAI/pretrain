"""A thin, target-isolating adapter over the existing LeRobot V3 reader.

All timestamps come from the source frame table. Missing media is accompanied
by masks; decoding failures never become unmarked ground truth.
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torch.utils.data._utils.collate import default_collate

from lerobot.dataset_schemas import get_registry, get_schema
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.retarget_actions import (
    HEAD_EEF_MASK, RetargetActionSource, action_offsets, retarget_body_names, retarget_idle_bounds,
)
from lerobot.datasets.synthetic_embodiment import (
    HUMAN_EEF_EMBODIMENT, SyntheticActionTable, embodiment_schema_prefix, load_embodiment_schemas,
)
from lerobot.transforms.core import NormalizeTransformFn

from .action_geometry import (
    EEF_STATS_REPRESENTATION, LEGACY_EEF_STATS_REPRESENTATION,
    action_stats_metadata, eef_from_xyzw, eef_to_xyzw, transform_action,
)
from .configuration_wsa1_5 import WSA1_5DatasetConfig
from .text_embeddings import PROMPT_VERSION, TextEmbeddingCache
from .utils.temporal import history_indices
from .utils.video import decode_video_frames
from .utils.visual_augmentation import (
    CAMERA_WEIGHTS, apply_pixel_augmentation, load_visual_augmentation, sample_pixel_augmentation,
)

HAND_NAMES = {0: "left hand", 1: "right hand", 2: "both hands"}


def compose_rgb_views(views, valid, height=384, width=320, *, view_mode="multi_view_predict"):
    """Build the Wan input from one head image or a WSA T-shaped canvas."""
    if len(views) != 3 or len(valid) != 3:
        raise ValueError("Expected three ordered views and a valid WSA canvas size")
    if view_mode == "single_view":
        sizes = [(height, width)]
        regions = [(slice(None), slice(None))]
    else:
        if height % 3 or width % 2:
            raise ValueError("Expected three ordered views and a valid WSA canvas size")
        split = height * 2 // 3
        sizes = [(split, width), (height - split, width // 2), (height - split, width // 2)]
        regions = [(slice(0, split), slice(None)), (slice(split, None), slice(0, width // 2)),
                   (slice(split, None), slice(width // 2, None))]
    length = views[0].shape[0]
    canvas = views[0].new_zeros((length, 3, height, width), dtype=torch.float32)
    pixels_valid = torch.zeros((length, 1, height, width), dtype=torch.bool, device=views[0].device)
    for view, is_valid, size, (rows, cols) in zip(views[:len(sizes)], valid[:len(sizes)], sizes, regions, strict=True):
        if view.ndim != 4 or view.shape[1] != 3:
            raise ValueError("Each view must have shape [T,3,H,W]")
        mask = torch.as_tensor(is_valid, device=view.device)
        if mask.dtype != torch.bool:
            raise TypeError("RGB view validity must be boolean")
        mask = mask.expand(view.shape[0]).reshape(-1, 1, 1, 1)
        if mask.any():
            if view_mode == "single_view":
                from torchvision.transforms import functional as VF
                from torchvision.transforms import InterpolationMode

                h, w = view.shape[-2:]
                scale = max(height / h, width / w)
                resized = VF.resize(view.float(), [int(h * scale + .5), int(w * scale + .5)],
                                    interpolation=InterpolationMode.BICUBIC, antialias=True)
                patch = VF.center_crop(resized, size).clamp(0, 1)
            else:
                patch = F.interpolate(view.float(), size=size, mode="bilinear", align_corners=False)
            canvas[:, :, rows, cols] = patch.masked_fill(~mask, 0)
            pixels_valid[:, :, rows, cols] = mask
    return canvas, pixels_valid


def build_inference_condition(observed_rgb, text, *, observed_valid=None):
    """Explicit signature prevents accepting motion or target fields as conditions."""
    condition = {"observed_rgb": observed_rgb, "condition_text": text}
    if observed_valid is not None:
        condition["observed_valid"] = observed_valid
    return condition


@dataclass(frozen=True)
class Segment:
    episode: int
    first: int  # Relative index in the actual loaded HF table.
    last: int  # Inclusive endpoint.
    subtask: int
    text: str
    metadata_valid: bool


def condition_text(episode, subtask=None):
    # Only read fields verified in the real sample. Unknown optional fields are empty.
    task = episode.get("task_instruction")
    if not isinstance(task, str) or not task.strip():
        raise ValueError("Prompt requires a nonempty original task instruction")
    prefix = f"A video recorded from a robot's point of view executing the following instruction: {task}"
    if subtask is None:
        return prefix
    instruction = subtask.get("subtask_text", "") or ""
    hand = HAND_NAMES.get(subtask.get("hand_used"), "")
    scene = episode.get("scene", "") or ""
    return f"{prefix}\nSubtask: {instruction}\nHand: {hand}\nScene: {scene}"


def episode_task_texts(annotation, metadata):
    """Use the sidecar's original task, or the tasks recorded by LeRobot."""
    task = annotation.get("task_instruction")
    if task is not None and not isinstance(task, str):
        raise ValueError("Original task_instruction must be a string")
    tasks = [task] if task and task.strip() else metadata.get("tasks", [])
    if (not isinstance(tasks, list) or not tasks
            or any(not isinstance(value, str) or not value.strip() for value in tasks)):
        raise ValueError("Missing or invalid original task in sidecar and episode metadata")
    return list(dict.fromkeys(tasks))


def resolve_subtask_annotation(annotation, metadata):
    """Resolve the original task before rendering any valid subtask prompt."""
    tasks = episode_task_texts(annotation, metadata)
    if len(tasks) != 1:
        raise ValueError("Subtask requires an unambiguous original task_instruction when episode metadata has multiple tasks")
    return {**annotation, "task_instruction": tasks[0]}


def load_sidecar_annotations(path):
    path = Path(path)
    sidecar = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    if not isinstance(sidecar, list):
        raise ValueError("Verified sidecar schema is a list of episode objects")
    annotations = {}
    for row in sidecar:
        if not isinstance(row, dict) or row.get("episode_index") is None:
            logging.warning("[WSA sidecar] dropped annotation without episode_index")
            continue
        try:
            ep = int(row["episode_index"])
        except (TypeError, ValueError):
            raise ValueError("Invalid non-null sidecar episode_index") from None
        if isinstance(row["episode_index"], bool) or isinstance(row["episode_index"], float) and row["episode_index"] != ep:
            raise ValueError("Sidecar episode_index must be integral, never rounded")
        if ep in annotations:
            raise ValueError(f"Duplicate sidecar episode_index {ep}")
        annotations[ep] = row
    return annotations


def control_mode(schema):
    # The current registry names control space `action_mode`, not abs/delta.
    modes = {"joint": "joint", "end_effector": "endpose_effector", "endpose_effector": "endpose_effector",
             "joint_and_endpose_effector": "joint_and_endpose_effector"}
    if schema.action_mode not in modes:
        raise ValueError(f"Unsupported control mode {schema.action_mode!r} for schema {schema.robot_type}")
    return modes[schema.action_mode]


def robot_prompt_suffix(schema, action_mode, *, with_eef=False):
    embodiment = schema.embodiment_name or schema.robot_type
    if schema.unified_action_mode:
        schema = replace(schema, action_mode=schema.unified_action_mode)
    control = "joint_and_endpose_effector" if with_eef else control_mode(schema)
    return f"\nRobot Embodiment: {embodiment}\nControl Mode: {control}\nAction Mode: {action_mode}"


def world_prompt_suffix(robot_type):
    return f"\nRobot Embodiment: {robot_type or 'unknown'}\nControl Mode: none\nAction Mode: none"


def robot_prompt_suffixes(root, robot_type, action_mode, embodiments=()):
    if action_mode == "none":
        return [world_prompt_suffix(robot_type)]
    annotation = Path(root) / "meta/annotations/action.parquet"
    if not annotation.is_file():
        return [robot_prompt_suffix(get_schema(robot_type), action_mode)]
    table = SyntheticActionTable.from_parquet(annotation)
    prefix = embodiment_schema_prefix(robot_type)
    names = retarget_body_names(table, prefix, embodiments, "unified72")
    schemas = load_embodiment_schemas([table.specs[table.names.index(name)] for name in names], prefix)
    return list(dict.fromkeys(
        robot_prompt_suffix(schema.for_action_space("unified72"), action_mode,
                            with_eef=HUMAN_EEF_EMBODIMENT in table.names)
        for schema in schemas
    ))


def _reorder(value, spec, dim):
    if spec is None:
        if value.shape[-1] > dim:
            raise ValueError(f"Schema vector dimension {value.shape[-1]} exceeds configured {dim}")
        return F.pad(value, (0, dim - value.shape[-1]))
    out = value.new_zeros(*value.shape[:-1], dim)
    used = set()
    for lo, hi, start, end in spec:
        if not (0 <= lo < hi <= value.shape[-1] and 0 <= start < end <= dim and hi - lo == end - start):
            raise ValueError("Invalid schema state/action reorder bounds")
        if used.intersection(range(start, end)):
            raise ValueError("Overlapping schema reorder destinations")
        used.update(range(start, end))
        out[..., start:end] = value[..., lo:hi]
    return out


class ActionCodec:
    """Use schema mappings and the stats already selected by the dataset factory."""

    def __init__(self, meta, config, *, schema=None):
        if schema is None:
            schema = get_schema(meta.robot_type)
            keys = schema.get_state_keys() + schema.get_action_keys()
            if schema.feature_dims or any(key in meta.features for key in keys):
                schema = schema.for_action_space("unified72")
        schema.validate_feature_shapes(meta.features)
        self.schema = schema
        self.config = config
        self.state_keys, self.action_keys = self.schema.get_state_keys(), self.schema.get_action_keys()
        present = [key in meta.features for key in self.action_keys]
        if any(present) and not all(present):
            raise ValueError(f"Partial action schema for {meta.robot_type}: {self.action_keys}")
        self.has_action = all(present)
        self.has_state = all(key in meta.features for key in self.state_keys)
        if self.has_action and not self.has_state:
            raise ValueError("Action supervision requires the current state features declared by the schema")
        self.stats = {}
        if not self.has_state and not self.has_action:
            return  # Masked placeholders for world-only sources in a mixed dataset.
        stats = meta.stats
        expected_metadata = action_stats_metadata(schema, config.action_mode) if self.has_action else {}
        for key in self.state_keys + (self.action_keys if self.has_action else []):
            shape = tuple(meta.features[key]["shape"])
            if len(shape) != 1:
                raise ValueError(f"State/action source {key} must be a vector feature")
            if key not in stats:
                raise KeyError(f"{schema.robot_type}: missing normalization statistics for {key}")
            source_stats = stats[key]
            representation = source_stats.get("representation")
            if key in self.action_keys and (expected_metadata or representation in {
                EEF_STATS_REPRESENTATION, LEGACY_EEF_STATS_REPRESENTATION,
            }):
                actual_metadata = {name: source_stats.get(name) for name in ("representation", "action_mode")}
                if actual_metadata == {"representation": LEGACY_EEF_STATS_REPRESENTATION, "action_mode": "abs"}:
                    actual_metadata["representation"] = EEF_STATS_REPRESENTATION
                if actual_metadata != expected_metadata:
                    raise ValueError(
                        f"{schema.robot_type}: incompatible statistics for {key}; "
                        f"expected {expected_metadata}, found {actual_metadata}; recompute WSA1.5 statistics"
                    )
            entry = {name: np.asarray(source_stats[name], dtype=np.float32) for name in ("mean", "std")}
            invalid_stats = any(value.shape != shape or not np.isfinite(value).all() for value in entry.values())
            if invalid_stats or (entry["std"] < 0).any():
                raise ValueError(f"Invalid mean/std statistics for {key}")
            self.stats[key] = entry
        self.normalize_state = NormalizeTransformFn(selected_keys=self.state_keys, mode="mean_std", norm_stats=self.stats)
        self.normalize_action = NormalizeTransformFn(selected_keys=self.action_keys, mode="mean_std", norm_stats=self.stats)
        self.state_sizes = [meta.features[k]["shape"][0] for k in self.state_keys]
        state_size = sum(self.state_sizes)
        _reorder(torch.zeros(state_size), self.schema.state_reorder, config.max_state_dim)
        if self.has_action:
            self.action_sizes = [meta.features[k]["shape"][0] for k in self.action_keys]
            self.action_size = sum(self.action_sizes)
            if config.action_mode == "delta" and (self.schema.action_mask.numel() != self.action_size
                                                  or state_size != self.action_size):
                raise ValueError("Delta action requires an explicit schema mask and aligned state/action coordinates")
            self.action_dims_valid = _reorder(torch.ones(self.action_size, dtype=torch.bool),
                                              self.schema.action_reorder, config.max_action_dim)
            self.action_inverse = ([(lo, hi, start, end) for start, end, lo, hi in self.schema.action_reorder]
                                   if self.schema.action_reorder is not None else None)

    def encode(self, state, action=None):
        cfg = self.config
        schema = self.schema
        raw_state = torch.cat([torch.as_tensor(state[k], dtype=torch.float32) for k in self.state_keys], -1)
        if raw_state.ndim != 1 or not torch.isfinite(raw_state).all():
            raise ValueError("Current state must be a finite vector")
        raw_state = eef_to_xyzw(raw_state, schema.eef_quaternion_order, schema.eef_quaternion_starts)
        state_fields = dict(zip(self.state_keys, raw_state.split(self.state_sizes), strict=True))
        normalized_state = self.normalize_state(state_fields)
        state_vector = torch.cat([normalized_state[k] for k in self.state_keys], -1)
        result = {"state": _reorder(state_vector, schema.state_reorder, cfg.max_state_dim),
                  "state_valid": torch.tensor(True)}
        if action is None:
            return result
        chunk = torch.cat([torch.as_tensor(action[k], dtype=torch.float32) for k in self.action_keys], -1)
        if chunk.ndim != 2 or not torch.isfinite(chunk).all():
            raise ValueError("Actions must be a finite [chunk,source_action_dim] tensor")
        chunk = eef_to_xyzw(chunk, schema.eef_quaternion_order, schema.eef_quaternion_starts)
        chunk = transform_action(chunk, raw_state, schema, cfg.action_mode)
        action_fields = dict(zip(self.action_keys, chunk.split(self.action_sizes, -1), strict=True))
        normalized_action = self.normalize_action(action_fields)
        action_vector = torch.cat([normalized_action[k] for k in self.action_keys], -1)
        result["action"] = _reorder(action_vector, schema.action_reorder, cfg.max_action_dim)
        return result

    def decode(self, action, state):
        """Return unpadded absolute actions in native source order and units."""
        if action.shape[-1] != self.config.max_action_dim or not torch.isfinite(action).all():
            raise ValueError("Invalid normalized action chunk")
        mean = torch.cat([torch.from_numpy(self.stats[k]["mean"]) for k in self.action_keys])
        std = torch.cat([torch.from_numpy(self.stats[k]["std"]) + 1e-6 for k in self.action_keys])
        native = (_reorder(action, self.action_inverse, self.action_size) if self.action_inverse is not None
                  else action[..., :self.action_size])
        out = native.float() * std.to(action.device) + mean.to(action.device)
        raw = None
        if self.config.action_mode == "delta":
            raw = torch.cat([torch.as_tensor(state[k], device=action.device, dtype=torch.float32)
                             for k in self.state_keys], -1)
            if action.ndim == 3 and raw.ndim == 1 and action.shape[0] == 1:
                raw = raw[None]
            if raw.shape[:-1] != action.shape[:-2] or not torch.isfinite(raw).all():
                raise ValueError("Raw current state batch must match the action batch exactly")
            raw = eef_to_xyzw(raw, self.schema.eef_quaternion_order, self.schema.eef_quaternion_starts)
        out = transform_action(out, raw, self.schema, self.config.action_mode, inverse=True)
        return eef_from_xyzw(out, self.schema.eef_quaternion_order, self.schema.eef_quaternion_starts)


class LoadedEpisodeMetadata:
    """Expose loaded-sample offsets to existing mixing/sampling code.

    Video path methods stay bound to the original LeRobot metadata, preserving
    global episode IDs and chunk offsets after an episodes=[...] filter.
    """
    def __init__(self, source, episode_ids, starts, ends):
        self.source = source
        self.entries = {}
        for ep, start, end in zip(episode_ids, starts, ends, strict=True):
            self.entries[int(ep)] = {**source.episodes[int(ep)], "dataset_from_index": int(start),
                                     "dataset_to_index": int(end)}
        self.total_frames = int(ends[-1]) if len(ends) else 0
        self.total_episodes = len(self.entries)
        self.episodes = self

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "source"), name)

    def __getitem__(self, key):
        if isinstance(key, str):
            return [entry[key] for entry in self.entries.values()]
        return self.entries[int(key)]


class WSA1_5Dataset(Dataset):
    def __init__(self, base, config: WSA1_5DatasetConfig, *, include_3d_targets=True, text_embedding_shape=None,
                 action_config=None, training=True, rgb_view_mode="multi_view_predict"):
        self.base, self.config = base, config
        self.rgb_view_mode = rgb_view_mode
        if type(training) is not bool:
            raise TypeError("training must be boolean")
        self.augmentation_config = (
            load_visual_augmentation(config.image_augmentation_config,
                                     image_augment=config.image_augment, object_paste=config.object_paste)
            if training else None
        )
        self.action_config = action_config
        self.action_codec = None
        self.retarget_source = None
        if action_config is not None:
            if (Path(base.root) / "meta/annotations/action.parquet").is_file():
                if not config.retarget_stats_dir:
                    raise ValueError("Provide dataset.retarget_stats_dir for per-embodiment normalization")
                self.retarget_source = RetargetActionSource(
                    base.root, action_config.action_chunk_size, stride=action_config.action_frame_stride,
                    embodiments=config.embodiments or None, action_mode=action_config.action_mode, active_head=True,
                    idle_motion_threshold=config.idle_motion_threshold,
                    idle_rotation_threshold=config.idle_rotation_threshold,
                    stats_dir=config.retarget_stats_dir, row_group_cache_size=config.annotation_row_group_cache_size)
                self.retarget_codecs = {body: self._retarget_codec(body) for body in self.retarget_source.active_bodies}
            else:
                self.action_codec = ActionCodec(base.meta, action_config)
        self.robot_suffixes = {}
        if self.retarget_source is not None:
            self.robot_suffixes = {
                body: robot_prompt_suffix(codec.schema, action_config.action_mode,
                                          with_eef=self.retarget_source.with_eef[body])
                for body, codec in self.retarget_codecs.items()
            }
        elif self.action_codec is not None:
            self.robot_suffixes[None] = robot_prompt_suffix(self.action_codec.schema, action_config.action_mode)
        else:
            self.robot_suffixes[None] = world_prompt_suffix(base.meta.robot_type)
        if type(include_3d_targets) is not bool:
            raise TypeError("include_3d_targets must be boolean")
        self.include_3d_targets = include_3d_targets
        self.repo_id = base.repo_id
        self.meta = base.meta
        self.root = Path(base.root)
        base._ensure_hf_dataset_loaded()
        if self.retarget_source is None and self.action_codec is not None and self.action_codec.has_action:
            action_table = base.hf_dataset.select_columns(self.action_codec.action_keys).with_format("arrow")[:]
            if any(column.null_count for column in action_table.columns) and not action_table.drop_null().num_rows:
                raise ValueError("Source declares action features but has no valid action rows; mark world-only sources explicitly")
        # Arrow bypasses the HF per-scalar Torch transform and honors filtered row order.
        columns = ["timestamp", "frame_index", "episode_index"]
        table = base.hf_dataset.select_columns(columns).with_format("arrow")[:]
        for name in columns:
            if table.column(name).null_count:
                raise ValueError(f"Dataset column {name} contains null values")
        for name in ["frame_index", "episode_index"]:
            column = table.column(name)
            if not pa.types.is_integer(column.type):
                raise TypeError(f"Dataset {name} must contain integer indices")
            if (pa.types.is_unsigned_integer(column.type) and len(column)
                    and int(column.to_numpy().max()) > np.iinfo(np.int64).max):
                raise ValueError(f"Dataset {name} exceeds int64 range")
        self.timestamps = np.asarray(table.column("timestamp").to_numpy(), dtype=np.float64)
        if not np.isfinite(self.timestamps).all():
            raise ValueError("Dataset timestamps must be finite")
        self.frame_indices = np.asarray(table.column("frame_index").to_numpy(), dtype=np.int64)
        self.episode_indices = np.asarray(table.column("episode_index").to_numpy(), dtype=np.int64)
        changes = np.flatnonzero(self.episode_indices[1:] != self.episode_indices[:-1]) + 1
        bounds = np.concatenate(([0], changes, [len(self.episode_indices)]))
        self.episode_starts, self.episode_ends = bounds[:-1], bounds[1:]
        if not len(self.episode_indices):
            self.episode_starts, self.episode_ends = bounds[:0], bounds[:0]
        episode_ids = self.episode_indices[self.episode_starts]
        if len(np.unique(episode_ids)) != len(episode_ids):
            raise ValueError("Episode rows are not contiguous")
        self.meta = LoadedEpisodeMetadata(base.meta, episode_ids, self.episode_starts, self.episode_ends)
        schema = get_schema(base.meta.robot_type) if base.meta.robot_type in get_registry().list_available() else None
        if config.view_keys:
            self.view_keys = list(config.view_keys)
            absent = [key for key in self.view_keys if key and key not in self.meta.features]
            if absent:
                raise ValueError(f"Explicit RGB keys absent from schema: {absent}; use an empty slot for a missing view")
            if schema is not None and schema.image_mapping.get(self.view_keys[0]) != config.view_names[0]:
                raise ValueError(f"{self.repo_id}: WSA1.5 requires the schema's image0 camera")
        else:
            if schema is None:
                raise ValueError(f"Unknown robot_type {base.meta.robot_type!r}; specify ordered view_keys instead of a default mapping")
            self.view_keys = []
            for name in config.view_names:
                candidates = [source for source, target in schema.image_mapping.items()
                              if target == name and source in self.meta.features]
                if len(candidates) > 1:
                    raise ValueError(f"Ambiguous RGB slot {name}: {candidates}; specify view_keys")
                self.view_keys.append(candidates[0] if candidates else "")
        if not self.view_keys[0]:
            raise ValueError(f"{self.repo_id}: WSA1.5 requires the main image0 camera")
        if self.rgb_view_mode == "single_view":
            self.view_keys[1:] = ["", ""]
        for key in self.view_keys:
            if key and key in base.meta.features and base.meta.features[key]["dtype"] != "video":
                raise ValueError(f"WSA V3 adapter expects a video feature for {key}")
        sidecar_path = self.root / config.sidecar_file
        annotations = load_sidecar_annotations(sidecar_path)
        self.sidecar_digest = hashlib.sha256(sidecar_path.read_bytes() if sidecar_path.exists() else b"").hexdigest()
        self.segments = []
        self._build_segments(annotations)
        self.sample_indices = np.empty(len(self.timestamps), dtype=np.int64)
        self.segment_for_sample = np.empty(len(self.timestamps), dtype=np.int32)
        cursor = 0
        for sid, segment in enumerate(self.segments):
            length = segment.last - segment.first + 1
            self.sample_indices[cursor:cursor + length] = np.arange(segment.first, segment.last + 1)
            self.segment_for_sample[cursor:cursor + length] = sid
            cursor += length
        assert cursor == len(self.timestamps), "Segments must cover every loaded row exactly once"
        idle_bounds = (self.retarget_source.idle_bounds if self.retarget_source is not None else
                       retarget_idle_bounds(self.root, self.root / "meta/annotations/action.parquet",
                                            config.idle_motion_threshold,
                                            rotation_threshold=config.idle_rotation_threshold))
        self.idle_bounds = None
        if idle_bounds is not None:
            self.idle_bounds = {}
            kept = np.ones(len(self.timestamps), dtype=bool)
            for ep, start, stop in zip(episode_ids, self.episode_starts, self.episode_ends, strict=True):
                if int(ep) not in idle_bounds:
                    continue
                crop = idle_bounds[int(ep)]
                kept[start:stop] = False
                if crop is None:
                    continue
                lo, hi = crop
                if not 0 <= lo < hi <= stop - start:
                    raise ValueError(f"Idle crop for episode {ep} does not align with {self.root}")
                self.idle_bounds[int(ep)] = (int(start + lo), int(start + hi))
                kept[start + lo:start + hi] = True
            eligible = kept[self.sample_indices]
            self.sample_indices = self.sample_indices[eligible]
            self.segment_for_sample = self.segment_for_sample[eligible]
        if self.retarget_source is not None:
            self.annotation_rows = self.retarget_source.rows_for_base(base)
            rows = self.annotation_rows[self.sample_indices]
            eligible = rows >= 0
            eligible[eligible] = self.retarget_source.candidate_masks[rows[eligible]] != 0
            self.sample_indices = self.sample_indices[eligible]
            self.segment_for_sample = self.segment_for_sample[eligible]
        if self.idle_bounds is not None or self.retarget_source is not None:
            self.meta.total_episodes = len(np.unique(self.episode_indices[self.sample_indices]))
        self.text_embeddings = None
        if text_embedding_shape is not None:
            self.text_embeddings = TextEmbeddingCache(self.root / config.text_embedding_dir, *text_embedding_shape)
            suffixes = tuple(dict.fromkeys(self.robot_suffixes.values()))
            self.text_embeddings.require(
                self.segments[index].text + suffix
                for index in np.unique(self.segment_for_sample)
                for suffix in suffixes
            )
        self.delta_indices = {config.motion_key: [i * config.frame_stride for i in range(1, config.future_frames + 1)]}
        logging.info("[WSA data] repo=%s samples=%d views=%s sidecar_sha256=%s",
                     self.repo_id, len(self), self.view_keys, self.sidecar_digest)

    def _build_segments(self, annotations):
        for start, end in zip(self.episode_starts, self.episode_ends, strict=True):
            ep = int(self.episode_indices[start])
            frames = self.frame_indices[start:end]
            if not np.array_equal(frames, np.arange(len(frames))):
                raise ValueError(f"Episode {ep} must contain contiguous frame indices starting at zero")
            if np.any(np.diff(self.timestamps[start:end]) <= 0):
                raise ValueError(f"Episode {ep} has non-increasing timestamps")
            annotation = annotations.get(int(ep), {})
            occupied = np.zeros(len(frames), dtype=bool)
            ids = set()
            subtasks = annotation.get("subtasks") if self.config.use_subtask else None
            if subtasks is not None and not isinstance(subtasks, list):
                raise ValueError(f"Episode {ep} subtasks must be a list or null")
            for subtask in subtasks or []:
                required = {"start_frame", "end_frame", "subtask_id"}
                if not isinstance(subtask, dict) or not required.issubset(subtask):
                    logging.warning("[WSA sidecar] ep=%s missing subtask fields; masked", ep)
                    continue
                if any(subtask[k] is None for k in required):
                    logging.warning("[WSA sidecar] ep=%s null subtask bounds; masked", ep)
                    continue
                try:
                    first, last, sid = (int(subtask[k]) for k in ["start_frame", "end_frame", "subtask_id"])
                except (TypeError, ValueError):
                    raise ValueError(f"Episode {ep} has invalid non-null subtask indices") from None
                for key, value in zip(["start_frame", "end_frame", "subtask_id"], [first, last, sid], strict=True):
                    raw = subtask[key]
                    if isinstance(raw, bool) or isinstance(raw, float) and raw != value:
                        raise ValueError(f"Episode {ep} {key} must be integral, never rounded")
                if first < 0 or last < first or last >= len(frames) or sid < 0:
                    raise ValueError(f"Episode {ep} subtask {sid} bounds [{first},{last}] exceed length {len(frames)}")
                if sid in ids or occupied[first:last + 1].any():
                    raise ValueError(f"Episode {ep} has duplicate/overlapping subtasks")
                ids.add(sid)
                occupied[first:last + 1] = True
                text_annotation = resolve_subtask_annotation(annotation, self.meta.episodes[ep])
                self._add_segment(Segment(int(ep), int(start + first), int(start + last),
                                          sid, condition_text(text_annotation, subtask), True))
            # Uncovered frames retain the original task.
            missing = np.flatnonzero(~occupied)
            for run in np.split(missing, np.flatnonzero(np.diff(missing) > 1) + 1):
                if len(run):
                    self._add_task_segments(ep, start, run, annotation)

    def _add_task_segments(self, ep, start, run, annotation):
        tasks = episode_task_texts(annotation, self.meta.episodes[ep])
        if len(tasks) == 1:
            self._add_segment(Segment(ep, int(start + run[0]), int(start + run[-1]),
                                      -1, condition_text({"task_instruction": tasks[0]}), False))
            return
        # Multiple tasks in one episode must follow the frame's actual task_index.
        column = "task_index"
        if "galaxea" in self.repo_id and "coarse_task_index" in self.base.hf_dataset.column_names:
            column = "coarse_task_index"
        table = self.base.hf_dataset.select_columns([column]).with_format("arrow")[start + run[0]:start + run[-1] + 1]
        indices = table[column]
        if indices.null_count or not pa.types.is_integer(indices.type):
            raise ValueError(f"Episode {ep} has invalid {column}")
        indices = indices.to_numpy()
        names = self.base.meta.tasks.index
        if (indices < 0).any() or (indices >= len(names)).any():
            raise ValueError(f"Episode {ep} has out-of-range {column}")
        cuts = np.flatnonzero(indices[1:] != indices[:-1]) + 1
        for lo, hi in zip(np.r_[0, cuts], np.r_[cuts, len(indices)], strict=True):
            task = names[int(indices[lo])]
            if task not in tasks:
                raise ValueError(f"Episode {ep} frame task is absent from episode tasks")
            self._add_segment(Segment(ep, int(start + run[lo]), int(start + run[hi - 1]),
                                      -1, condition_text({"task_instruction": task}), False))

    def _add_segment(self, segment):
        self.segments.append(segment)

    @property
    def num_frames(self):
        return len(self.sample_indices)

    @property
    def num_episodes(self):
        return self.meta.total_episodes

    @property
    def checkpoint_stats(self):
        if self.retarget_source is not None:
            return self.retarget_source.stats
        return self.base.meta.stats.copy()

    def __len__(self):
        return self.num_frames

    def _decode(self, key, timestamps, ep):
        feature = self.meta.features.get(key)
        if not key or feature is None:
            return torch.zeros(len(timestamps), 3, 16, 16), torch.zeros(len(timestamps), dtype=torch.bool)
        shape = feature["shape"]
        names = tuple(feature.get("names") or ())
        if len(shape) != 3 or any(size <= 0 for size in shape):
            raise ValueError(f"Expected a positive 3D video shape for {key}, got {shape}")
        channel_names = {"channel", "channels", "rgb"}
        if len(names) == 3 and names[0] in channel_names and names[1:] == ("height", "width"):
            c, h, w = shape
        elif len(names) == 3 and names[:2] == ("height", "width") and names[2] in channel_names:
            h, w, c = shape
        elif shape[0] == 3 and shape[2] != 3:
            c, h, w = shape
        elif shape[2] == 3 and shape[0] != 3:
            h, w, c = shape
        else:
            raise ValueError(f"Cannot determine video channel axis for {key}: shape={shape}, names={names}")
        if c != 3:
            raise ValueError(f"Expected 3-channel video for {key}, got {c}: shape={shape}, names={names}")
        entry = self.meta.episodes[ep]
        query_ts = [float(t) + float(entry[f"videos/{key}/from_timestamp"]) for t in timestamps]
        path = self.root / self.meta.get_video_file_path(ep, key)
        try:
            frames = decode_video_frames(path, query_ts, 0.001, self.base.video_backend,
                                         self.config.video_decode_threads)
            expected_shape = (len(timestamps), 3, h, w)
            if (frames.shape != expected_shape or not torch.isfinite(frames).all()
                    or (frames < 0).any() or (frames > 1).any()):
                raise ValueError(f"Bad decoded shape/values for {key}: got {tuple(frames.shape)}, expected {expected_shape}")
            return frames, torch.ones(len(timestamps), dtype=torch.bool)
        except (OSError, RuntimeError, ValueError, AssertionError) as error:
            raise RuntimeError(f"WSA video decode failed: ep={ep} key={key} path={path}") from error

    def _future_window(self, idx, episode):
        # Use loaded-table episode offsets, including when the base dataset filters episodes.
        query_indices, padding = LeRobotDataset._get_query_indices(self, idx, episode)
        future_indices = query_indices[self.config.motion_key]
        valid_time = ~padding[f"{self.config.motion_key}_is_pad"]
        entry = self.meta.episodes[episode]
        first, stop = entry["dataset_from_index"], entry["dataset_to_index"]
        if self.idle_bounds is not None and episode in self.idle_bounds:
            first, stop = self.idle_bounds[episode]
            future_indices = np.asarray(future_indices)
            valid_time &= torch.from_numpy(future_indices < stop)
            future_indices = np.minimum(future_indices, stop - 1)
        return future_indices, valid_time, first

    def __getitem__(self, index):
        idx = int(self.sample_indices[index])
        segment = self.segments[self.segment_for_sample[index]]
        future_indices, valid_time, first = self._future_window(idx, segment.episode)
        future_ts = self.timestamps[future_indices]
        all_ts = np.concatenate(([self.timestamps[idx]], future_ts))
        goal_index = future_indices[-1]
        history_count = 0
        if self.action_config is not None:
            cfg = self.action_config
            history, history_valid = history_indices(idx - first, cfg.num_history_frame, cfg.history_frame_stride)
            history_count = cfg.num_history_frame
            all_ts = np.concatenate((all_ts, self.timestamps[first + history[:-1]]))
        window_length = 1 + self.config.future_frames
        views, view_valid = self._decode_rgb_window(all_ts, window_length, segment.episode)
        augment_params = None
        if self.augmentation_config is not None:
            shapes = {name: view.shape[-2:] for name, view, valid in
                      zip(CAMERA_WEIGHTS, views, view_valid, strict=True) if valid.any()}
            augment_params = sample_pixel_augmentation(self.augmentation_config, shapes)
            views = self._augment_views(views, view_valid, augment_params)
        canvas, pixels_valid = compose_rgb_views([view[:window_length] for view in views],
                                                 [mask[:window_length] for mask in view_valid],
                                                 self.config.rgb_height, self.config.rgb_width, view_mode=self.rgb_view_mode)
        normalized = canvas * 2 - 1
        motion, motion_valid = self._decode(self.config.motion_key, future_ts, segment.episode)
        motion = F.interpolate(motion, size=(self.config.motion_height, self.config.motion_width),
                               mode="bilinear", align_corners=False)
        motion_valid &= valid_time
        motion = motion.masked_fill(~motion_valid[:, None, None, None], 0)
        motion = motion * 2 - 1
        targets = {
            "future_rgb": normalized[1:1 + self.config.future_frames], "future_motion": motion,
            "rgb_valid": pixels_valid[1:1 + self.config.future_frames] & valid_time[:, None, None, None],
            "motion_valid": motion_valid,
        }
        if self.include_3d_targets:
            targets.update({
                "goal_rgb_views": [views[0][window_length - 1].clone()],
                "goal_view_valid": view_valid[0][window_length - 1:window_length] & valid_time[-1],
            })
        text = segment.text + self.robot_suffixes.get(None, "")
        condition = build_inference_condition(normalized[0], text, observed_valid=pixels_valid[0])
        if self.action_config is not None:
            if history_count:
                history_canvas, history_pixels = compose_rgb_views(
                    [view[window_length:window_length + history_count] for view in views],
                    [mask[window_length:window_length + history_count] for mask in view_valid],
                    self.config.rgb_height, self.config.rgb_width, view_mode=self.rgb_view_mode)
                condition["history_rgb"] = history_canvas * 2 - 1
                condition["history_valid"] = history_pixels & history_valid[:-1, None, None, None]
            condition.update(self._action_sample(idx, segment, targets))
        if self.text_embeddings is not None:
            condition["text_embedding"], condition["text_valid"] = self.text_embeddings.get(condition["condition_text"])
        return {
            **condition,
            "targets": targets, "sample_id": f"{self.repo_id}:{segment.episode}:{int(self.frame_indices[idx])}",
            "episode_index": segment.episode, "subtask_id": segment.subtask,
            "start_timestamp": float(self.timestamps[idx]), "goal_timestamp": float(self.timestamps[goal_index]),
            "frame_timestamps": torch.from_numpy(future_ts.copy()), "future_frame_valid": valid_time,
            "metadata_valid": segment.metadata_valid, "sidecar_digest": self.sidecar_digest,
            "prompt_version": PROMPT_VERSION,
        }

    def _decode_rgb_window(self, timestamps, window_length, episode):
        if self.rgb_view_mode != "multi_view_condition":
            return tuple(zip(*(self._decode(key, timestamps, episode) for key in self.view_keys), strict=True))
        main = self._decode(self.view_keys[0], timestamps, episode)
        observed_times = np.concatenate((timestamps[:1], timestamps[window_length:]))
        wrists = []
        for key in self.view_keys[1:]:
            frames, valid = self._decode(key, observed_times, episode)
            zeros = frames.new_zeros((window_length - 1, *frames.shape[1:]))
            wrists.append((torch.cat((frames[:1], zeros, frames[1:])),
                           torch.cat((valid[:1], valid.new_zeros(window_length - 1), valid[1:]))))
        return tuple(zip(main, *wrists, strict=True))

    @staticmethod
    def _augment_views(views, masks, params):
        return [apply_pixel_augmentation(frames, params, name).masked_fill(~mask[:, None, None, None], 0)
                if mask.any() else frames
                for name, frames, mask in zip(CAMERA_WEIGHTS, views, masks, strict=True)]

    def _action_sample(self, idx, segment, targets):
        cfg, codec = self.action_config, self.action_codec
        if self.retarget_source is not None:
            source = self.retarget_source
            row = self.annotation_rows[idx]
            candidates = source.candidates(row)
            body = candidates[torch.randint(len(candidates), ()).item()]
            codec = self.retarget_codecs[body]
            raw_state, raw_action = source.read_window(body, row)
            if source.head_spec is not None:
                head, head_valid = source.read_head_window(row)
                raw_state = np.concatenate((raw_state, head[0]))
                raw_action = np.concatenate((raw_action, head[1:]), axis=-1)
            encoded = codec.encode({"observation.state": raw_state}, {"action": raw_action})
            mask = codec.action_dims_valid[None].expand(cfg.action_chunk_size, -1).clone()
            action = encoded.pop("action")
            if source.head_spec is not None:
                head_slots = slice(-source.head_spec.dim, None)
                mask[:, head_slots] &= torch.from_numpy(head_valid[0] & head_valid[1:])[:, None]
                action.masked_fill_(~mask, 0)
                if not head_valid[0]:
                    encoded["state"][head_slots] = 0
            targets.update(action=action, action_valid_mask=mask)
            encoded["condition_text"] = segment.text + self.robot_suffixes[body]
            return encoded
        entry = self.meta.episodes[segment.episode]
        requested = idx + action_offsets(cfg.action_chunk_size, cfg.action_frame_stride)
        valid = torch.from_numpy(requested < entry["dataset_to_index"])
        indices = np.minimum(requested, entry["dataset_to_index"] - 1)
        action = torch.zeros(cfg.action_chunk_size, cfg.max_action_dim)
        mask = torch.zeros_like(action, dtype=torch.bool)
        state = {"state": torch.zeros(cfg.max_state_dim), "state_valid": torch.tensor(False)}
        if codec.has_state:
            keys = codec.state_keys + (codec.action_keys if codec.has_action else [])
            table = self.base.hf_dataset.select_columns(keys).with_format("arrow")[idx:int(indices[-1]) + 1]
            raw_state = {key: table[key][0].as_py() for key in codec.state_keys}
            raw_action = ({key: [table[key][int(i) - idx].as_py() for i in indices] for key in codec.action_keys}
                          if codec.has_action else None)
            if raw_action is not None:
                for step in range(cfg.action_chunk_size):
                    if any(raw_action[key][step] is None for key in codec.action_keys):
                        valid[step] = False
                raw_action = {key: [values[i] for i in valid.nonzero().flatten().tolist()]
                              for key, values in raw_action.items()} if valid.any() else None
            state = codec.encode(raw_state, raw_action)
            if raw_action is not None:
                action[valid] = state.pop("action")
                mask = valid[:, None] & codec.action_dims_valid[None]
        targets.update(action=action, action_valid_mask=mask)
        return state


    def _retarget_codec(self, body):
        source, cfg = self.retarget_source, self.action_config
        spec = source.specs[body]
        schema = source.schemas[body].for_action_space("unified72")
        dim, stats = spec.dim, source.stats[spec.name]
        keys = ("observation.state", "action")
        if source.head_spec is not None:
            head = source.head_spec
            end = dim + head.dim
            slot = [dim, end, cfg.max_action_dim - head.dim, cfg.max_action_dim]
            schema = replace(schema, state_dim=end, action_dim=end,
                             action_mask_spec=[*schema.action_mask_spec, *HEAD_EEF_MASK],
                             state_reorder=[*schema.state_reorder, slot],
                             action_reorder=[*schema.action_reorder, slot])
            dim = end
            head_stats = source.stats[head.name]
            stats = {key: {field: [*stats[key][field], *head_stats[key][field]] for field in ("mean", "std")}
                     for key in keys}
        meta = SimpleNamespace(robot_type=schema.robot_type, features={key: {"shape": [dim]} for key in keys}, stats=stats)
        return ActionCodec(meta, cfg, schema=schema)


def wsa1_5_collate(samples):
    """Keep the native main-view target sizes until Omega resizes them."""
    if not samples:
        raise ValueError("Cannot collate an empty WSA batch")
    target_keys = set(samples[0]["targets"])
    if any(set(sample["targets"]) != target_keys for sample in samples):
        raise ValueError("Cannot collate samples with different 3D supervision settings")
    out = default_collate([{k: v for k, v in sample.items() if k not in {"targets", "repo_id", "dataset_index"}}
                           for sample in samples])
    out["targets"] = default_collate([{k: v for k, v in sample["targets"].items() if k != "goal_rgb_views"}
                                      for sample in samples])
    if "goal_rgb_views" in target_keys:
        out["targets"]["goal_rgb_views"] = [sample["targets"]["goal_rgb_views"] for sample in samples]
    return out
