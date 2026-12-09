#!/usr/bin/env python

import argparse
import hashlib
import multiprocessing as mp
from pathlib import Path

import tqdm
import torch
import numpy as np

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.retarget_actions import action_offsets
from lerobot.dataset_schemas import get_schema
from lerobot.utils.constants import HF_LEROBOT_HOME
from lerobot.datasets.utils import write_json
from lerobot.policies.wsa1_5.action_geometry import action_stats_metadata, eef_to_xyzw, transform_action


def parse_args():
    p = argparse.ArgumentParser(
        description="Compute and aggregate WSA1.5 normalization statistics from LeRobot datasets"
    )

    p.add_argument(
        "--action_mode",
        type=str,
        choices=["abs", "delta"],
        required=True,
        help="Action mode used to compute statistics (abs or delta).",
    )
    p.add_argument(
        "--chunk_size",
        type=int,
        required=True,
        help="Training action chunk length; valid targets at episode boundaries are retained.",
    )
    p.add_argument(
        "--repo_ids",
        type=str,
        nargs="+",
        required=True,
        help="One or more LeRobotDataset repo ids (must share the same robot_type and feature schema).",
    )
    p.add_argument(
        "--num_workers",
        type=int,
        default=8,
        help="Number of worker processes (repo-level parallelism).",
    )
    p.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Optional output root directory. If not set, uses HF_LEROBOT_HOME/stats/...",
    )

    p.add_argument("--stride", type=int, default=1, help="Match policy.action_frame_stride (default: 1).")
    p.add_argument("--output_file", type=Path, default=None, help="Write the exact stats.json path used by training.")
    return p.parse_args()


class RunningStats:
    """Running stats for vectors: keeps count, mean, mean_sq, min, max."""

    def __init__(self):
        self._count = 0
        self._mean = None
        self._mean_of_squares = None
        self._min = None
        self._max = None

    def update(self, batch: torch.Tensor) -> None:
        batch = batch.to(torch.float64)
        if not torch.isfinite(batch).all():
            raise ValueError("Non-finite input to normalization statistics")

        if batch.ndim == 1:
            batch = batch[:, None]
        if batch.ndim > 1:
            batch = batch.reshape(-1, batch.shape[-1])

        count = batch.shape[0]
        mean = batch.mean(dim=0)
        mean_sq = (batch ** 2).mean(dim=0)
        min_ = batch.min(dim=0).values
        max_ = batch.max(dim=0).values

        if self._count == 0:
            self._count = count
            self._mean = mean
            self._mean_of_squares = mean_sq
            self._min = min_
            self._max = max_
            return

        total = self._count + count
        w_old = self._count / total
        w_new = count / total

        self._mean = w_old * self._mean + w_new * mean
        self._mean_of_squares = w_old * self._mean_of_squares + w_new * mean_sq
        self._min = torch.minimum(self._min, min_)
        self._max = torch.maximum(self._max, max_)
        self._count = total

    def merge(self, other: "RunningStats") -> None:
        """Merge another RunningStats (exact for mean/mean_sq/min/max)."""
        if other._count == 0:
            return
        if self._count == 0:
            self._count = other._count
            self._mean = other._mean.clone()
            self._mean_of_squares = other._mean_of_squares.clone()
            self._min = other._min.clone()
            self._max = other._max.clone()
            return

        total = self._count + other._count
        w_self = self._count / total
        w_other = other._count / total

        self._mean = w_self * self._mean + w_other * other._mean
        self._mean_of_squares = w_self * self._mean_of_squares + w_other * other._mean_of_squares
        self._min = torch.minimum(self._min, other._min)
        self._max = torch.maximum(self._max, other._max)
        self._count = total

    def to_payload(self) -> dict:
        """Serialize to a JSON-friendly dict."""
        if self._count == 0:
            # Keep empty stats explicit
            return {
                "count": 0,
                "mean": None,
                "mean_sq": None,
                "min": None,
                "max": None,
            }
        return {
            "count": int(self._count),
            "mean": self._mean.detach().cpu().tolist(),
            "mean_sq": self._mean_of_squares.detach().cpu().tolist(),
            "min": self._min.detach().cpu().tolist(),
            "max": self._max.detach().cpu().tolist(),
        }

    @staticmethod
    def from_payload(p: dict) -> "RunningStats":
        rs = RunningStats()
        if p["count"] == 0:
            return rs
        rs._count = int(p["count"])
        rs._mean = torch.tensor(p["mean"], dtype=torch.float64)
        rs._mean_of_squares = torch.tensor(p["mean_sq"], dtype=torch.float64)
        rs._min = torch.tensor(p["min"], dtype=torch.float64)
        rs._max = torch.tensor(p["max"], dtype=torch.float64)
        return rs

    def get_statistics(self) -> dict:
        """Return mean, std, min, max, count."""
        if self._count == 0:
            raise ValueError("No data has been added yet.")
        var = self._mean_of_squares - self._mean ** 2
        std = torch.sqrt(torch.clamp(var, min=0.0))
        return {
            "min": self._min.tolist(),
            "max": self._max.tolist(),
            "mean": self._mean.tolist(),
            "std": std.tolist(),
            "count": [int(self._count)],
        }


def _compute_one_repo(
    repo_id: str, action_mode: str, chunk_size: int, stride: int = 1, action_space: str = "unified72"
) -> dict:
    """Worker: compute stats for one repo, return serializable payload."""
    offsets = torch.from_numpy(action_offsets(chunk_size, stride))
    dataset = LeRobotDataset(repo_id)
    meta = dataset.meta
    robot_type = meta.robot_type

    schema = get_schema(robot_type).for_action_space(action_space)
    schema.validate_feature_shapes(meta.features)
    state_keys, action_keys = schema.get_state_keys(), schema.get_action_keys()

    if action_space == "unified72" or schema.eef_quaternion_order or robot_type == "three_piper_active_perception":
        keys = state_keys + action_keys
    else:
        image_keys = set(meta.video_keys + meta.image_keys)
        keys = [key for key in meta.features if key not in image_keys]
    extra_keys = set(keys) - set(state_keys) - set(action_keys)
    shapes = {key: meta.features[key]["shape"] for key in keys}

    stats = {k: RunningStats() for k in keys}
    total_frames = 0
    skipped_episodes = 0

    from_ids = np.asarray(meta.episodes["dataset_from_index"])
    to_ids = np.asarray(meta.episodes["dataset_to_index"])
    total_episodes = dataset.num_episodes

    for from_idx, to_idx in zip(from_ids, to_ids):
        ep_len = int(to_idx - from_idx)
        total_frames += ep_len

        if ep_len == 0:
            skipped_episodes += 1
            continue

        curr_episode = dataset.hf_dataset.select(np.arange(from_idx, to_idx))

        # Current states occur once per anchor; actions use precisely the masked WSA windows.
        state_data = [torch.stack(curr_episode[k][:]).reshape(ep_len, -1) for k in state_keys]
        state = eef_to_xyzw(torch.cat(state_data, dim=-1), schema.eef_quaternion_order, schema.eef_quaternion_starts)
        for key, value in zip(state_keys, state.split([part.shape[-1] for part in state_data], -1), strict=True):
            stats[key].update(value)
        for key in extra_keys:
            stats[key].update(torch.stack(curr_episode[key][:]))

        action_data = [torch.stack(curr_episode[k][:]).reshape(ep_len, -1) for k in action_keys]
        action = eef_to_xyzw(torch.cat(action_data, dim=-1), schema.eef_quaternion_order, schema.eef_quaternion_starts)
        requested = torch.arange(ep_len)[:, None] + offsets[None]
        valid = requested < ep_len
        action_chunk = action[requested.clamp_max(ep_len - 1)]
        targets = transform_action(action_chunk, state, schema, action_mode)[valid]
        for key, value in zip(action_keys, targets.split([part.shape[-1] for part in action_data], -1), strict=True):
            stats[key].update(value)

    payload = {k: stats[k].to_payload() for k in keys}

    return {
        "repo_id": repo_id,
        "robot_type": robot_type,
        "keys": keys,
        "shapes": shapes,
        "payload": payload,
        "total_frames": int(total_frames),
        "skipped_episodes": int(skipped_episodes),
        "total_episodes": int(total_episodes),
    }


def _make_group_name(repo_ids: list[str]) -> str:
    """Short stable name for a repo set."""
    joined = "|".join(repo_ids)
    h = hashlib.sha1(joined.encode("utf-8")).hexdigest()[:10]
    return f"agg_{len(repo_ids)}repos_{h}"


def compute_norm_stats_multi(cfg, *, action_space: str = "unified72"):
    repo_ids = cfg.repo_ids
    action_mode = cfg.action_mode
    chunk_size = cfg.chunk_size
    stride = getattr(cfg, "stride", 1)

    print(f"---------- aggregate stats for {len(repo_ids)} datasets ----------")
    for rid in repo_ids:
        print(f"  - {rid}")

    # Repo-level parallelism
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=cfg.num_workers) as pool:
        jobs = [(rid, action_mode, chunk_size, stride, action_space) for rid in repo_ids]
        repo_stats = pool.starmap(_compute_one_repo, jobs)
        results = list(tqdm.tqdm(repo_stats, total=len(repo_ids), desc="Computing per-repo stats"))

    # Consistency checks
    robot_types = {r["robot_type"] for r in results}
    if len(robot_types) != 1:
        raise ValueError(f"repo_ids must share the same robot_type, got: {sorted(robot_types)}")
    robot_type = results[0]["robot_type"]

    # Only combine columns shared by all repos with the same shape.
    first = results[0]
    common_keys = set(first["keys"])
    for r in results[1:]:
        common_keys.intersection_update(r["keys"])

    bad_shape_keys = set()
    for r in results[1:]:
        bad_shape_keys.update(key for key in common_keys if r["shapes"][key] != first["shapes"][key])
    common_keys -= bad_shape_keys

    merged_keys = [key for key in first["keys"] if key in common_keys]

    dropped_keys = {}
    for r in results:
        extra = [k for k in r["keys"] if k not in common_keys]
        if extra:
            dropped_keys[r["repo_id"]] = extra
    if dropped_keys:
        print("[WARN] Ignoring keys not common to all repos (or with shape mismatch):")
        for rid, ks in dropped_keys.items():
            print(f"  - {rid}: {ks}")
    if bad_shape_keys:
        print(f"[WARN] Dropped due to shape mismatch across repos: {sorted(bad_shape_keys)}")
    if not merged_keys:
        raise ValueError("No common feature keys across the provided repos.")

    # Merge numeric stats
    global_stats = {key: RunningStats() for key in merged_keys}
    total_frames = 0
    total_episodes = 0
    skipped_episodes = 0

    for r in results:
        total_frames += r["total_frames"]
        total_episodes += r["total_episodes"]
        skipped_episodes += r["skipped_episodes"]
        for key in merged_keys:
            global_stats[key].merge(RunningStats.from_payload(r["payload"][key]))

    output_dict = {key: stats.get_statistics() for key, stats in global_stats.items()}
    schema = get_schema(robot_type).for_action_space(action_space)
    metadata = action_stats_metadata(schema, action_mode)
    for key in schema.get_action_keys():
        output_dict[key].update(metadata)

    # Output path
    group_name = _make_group_name(repo_ids)
    if cfg.output_dir:
        output_dir = Path(cfg.output_dir) / group_name
    else:
        out_root = HF_LEROBOT_HOME / "stats" / robot_type
        if action_space == "unified72":
            out_root /= action_space
        output_dir = out_root / action_mode / group_name
    output_file = getattr(cfg, "output_file", None) or output_dir / "stats.json"
    output_file.parent.mkdir(parents=True, exist_ok=True)
    write_json(output_dict, output_file)

    print("---------- done ----------")
    print(f"robot_type: {robot_type}")
    print(f"action_mode: {action_mode}")
    print(f"chunk_size: {chunk_size}")
    print(f"group_name: {group_name}")
    print(f"stride: {stride}")
    print(f"output: {output_file}")
    print(f"total_frames (sum of episode lengths): {total_frames}")
    print(f"total_episodes: {total_episodes} (skipped: {skipped_episodes} empty episodes)")


if __name__ == "__main__":
    compute_norm_stats_multi(parse_args())
