#!/usr/bin/env python
"""Compute per-representation normalization statistics for synthetic actions."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
"""
cd /inspire/ssd/project/embodied-basic-model/zhangjianing-253108140206/InternVLA-A-series
export RETARGET_STATS_DIR="$PWD/stats/midtrain_delta_h32_s3_r1_active"
python /inspire/ssd/project/embodied-basic-model/zhangjianing-253108140206/InternVLA-A-series/util_scripts/compute_synthetic_embodiment_stats.py \
  --dataset-roots-file /inspire/ssd/project/embodied-basic-model/zhangjianing-253108140206/lerobot_annotation_engine/outputs/repo_dir/egosuite/sum.txt \
  --output-dir "$RETARGET_STATS_DIR" \
  --action-space unified72 \
  --action-mode delta \
  --chunk-size 32 \
  --stride 1 \
  --idle-motion-threshold 0.03 \
  --idle-rotation-threshold 0.1 \
  --num-workers 100 \
  --active-head
    
"""
from lerobot.datasets.synthetic_embodiment import DEFAULT_ANNOTATION_FILE, EmbodimentSpec
from lerobot.datasets.retarget_actions import DEFAULT_IDLE_ROTATION_THRESHOLD, HEAD_EEF_MASK, RetargetActionSource
from lerobot.utils.constants import ACTION, OBS_STATE


def load_dataset_roots(list_file: str | Path, annotation_file: str | Path) -> list[Path]:
    """Read one LeRobot root per line; relative paths use the list file's directory."""
    list_file = Path(list_file).resolve()
    annotation_file = Path(annotation_file)
    if annotation_file.is_absolute():
        raise ValueError("annotation_file must be relative to each dataset root")
    roots: list[Path] = []
    seen: set[Path] = set()
    for line_number, line in enumerate(list_file.read_text(encoding="utf-8-sig").splitlines(), 1):
        entry = line.strip()
        if not entry or entry.startswith("#"):
            continue
        root = Path(entry).expanduser()
        if not root.is_absolute():
            root = list_file.parent / root
        root = root.resolve()
        if root in seen:
            raise ValueError(f"Duplicate dataset root on line {line_number}: {root}")
        if not (root / "meta" / "info.json").is_file() or not (root / "data").is_dir():
            raise FileNotFoundError(f"Line {line_number} is not a LeRobot dataset root: {root}")
        if not (root / annotation_file).is_file():
            raise FileNotFoundError(f"Line {line_number} has no {annotation_file}: {root}")
        seen.add(root)
        roots.append(root)
    if not roots:
        raise ValueError(f"No dataset roots in {list_file}")
    return roots


class RunningVectorStats:
    """Streaming population statistics for fixed-size vectors."""

    def __init__(self, dim: int) -> None:
        self.count = 0
        self.mean = np.zeros(dim, dtype=np.float64)
        self.m2 = np.zeros(dim, dtype=np.float64)
        self.minimum = np.full(dim, np.inf, dtype=np.float64)
        self.maximum = np.full(dim, -np.inf, dtype=np.float64)

    def update(self, values: np.ndarray) -> None:
        if len(values) == 0:
            return
        values = np.asarray(values, dtype=np.float64)
        batch_count = len(values)
        batch_mean = values.mean(axis=0)
        batch_m2 = np.square(values - batch_mean).sum(axis=0)
        delta = batch_mean - self.mean
        total = self.count + batch_count
        self.mean += delta * batch_count / total
        self.m2 += batch_m2 + np.square(delta) * self.count * batch_count / total
        self.count = total
        self.minimum = np.minimum(self.minimum, values.min(axis=0))
        self.maximum = np.maximum(self.maximum, values.max(axis=0))

    def merge(self, other: RunningVectorStats) -> None:
        """Merge one worker's Welford accumulator without losing variance."""
        if other.count == 0:
            return
        if self.count == 0:
            self.count = other.count
            self.mean = other.mean.copy()
            self.m2 = other.m2.copy()
            self.minimum = other.minimum.copy()
            self.maximum = other.maximum.copy()
            return
        total = self.count + other.count
        delta = other.mean - self.mean
        self.m2 += other.m2 + np.square(delta) * self.count * other.count / total
        self.mean += delta * other.count / total
        self.count = total
        self.minimum = np.minimum(self.minimum, other.minimum)
        self.maximum = np.maximum(self.maximum, other.maximum)

    def as_dict(self) -> dict[str, Any]:
        if self.count == 0:
            raise ValueError("Cannot serialize empty statistics")
        return {
            "mean": self.mean.tolist(),
            "std": np.sqrt(self.m2 / self.count).tolist(),
            "min": self.minimum.tolist(),
            "max": self.maximum.tolist(),
            "count": self.count,
        }


def _compute_one_root(
    root: Path,
    annotation_file: str | Path,
    embodiments: Sequence[str] | None,
    chunk_size: int,
    batch_size: int,
    action_mode: str,
    stride: int = 1,
    action_space: str = "legacy",
    active_head: bool = False,
    idle_motion_threshold: float | None = None,
    idle_rotation_threshold: float = DEFAULT_IDLE_ROTATION_THRESHOLD,
):
    """Worker: accumulate each embodiment's trainable state/action vectors."""
    from lerobot.transforms.core import DeltaActionTransformFn

    source = RetargetActionSource(root, chunk_size, stride=stride, embodiments=embodiments,
                                  action_space=action_space, action_mode=action_mode, active_head=active_head,
                                  idle_motion_threshold=idle_motion_threshold,
                                  idle_rotation_threshold=idle_rotation_threshold, annotation_file=annotation_file)
    specs, schemas = source.specs, source.schemas
    accumulators = {
        spec.name: (RunningVectorStats(spec.dim), RunningVectorStats(spec.dim))
        for spec in specs
    }

    for body, (spec, schema) in enumerate(zip(specs, schemas, strict=True)):
        anchors = np.flatnonzero(source.candidate_masks & (np.uint64(1) << np.uint64(body)))
        state_stats, action_stats = accumulators[spec.name]
        delta_transform = (
            DeltaActionTransformFn(mask=schema.action_mask, mapping=schema.feature_mapping,
                                   robot_type=schema.robot_type) if action_mode == "delta" else None
        )

        for start in range(0, len(anchors), batch_size):
            batch_anchors = anchors[start : start + batch_size]
            windows = [source.read_window(body, int(anchor)) for anchor in batch_anchors]
            states = np.stack([state for state, _ in windows])
            state_stats.update(states)
            actions = np.empty((len(batch_anchors) * chunk_size, spec.dim), dtype=np.float32)
            for i, (_, future) in enumerate(windows):
                sample = {
                    OBS_STATE: torch.from_numpy(states[i]),
                    ACTION: torch.from_numpy(future),
                }
                if delta_transform is not None:
                    delta_transform(sample)
                actions[i * chunk_size : (i + 1) * chunk_size] = sample[ACTION].numpy()
            action_stats.update(actions)

    training = {spec.name: {**source.training_spec, "action_mask_spec": schema.action_mask_spec}
                for spec, schema in zip(specs, schemas, strict=True)}
    if source.head_spec is not None:
        head = source.head_spec
        state_stats, action_stats = RunningVectorStats(head.dim), RunningVectorStats(head.dim)
        anchors = np.flatnonzero(source.candidate_masks)
        for start in range(0, len(anchors), batch_size):
            windows = [source.read_head_window(int(row)) for row in anchors[start:start + batch_size]]
            poses, valid = (np.stack(items) for items in zip(*windows, strict=True))
            state, future = poses[:, 0], poses[:, 1:]
            state_stats.update(state[valid[:, 0]])
            if action_mode == "delta":
                xyz = slice(0, HEAD_EEF_MASK[0])
                future[..., xyz] -= state[:, None, xyz]
            action_stats.update(future[valid[:, :1] & valid[:, 1:]])
        specs = [*specs, head]
        accumulators[head.name] = state_stats, action_stats
        training[head.name] = {**source.training_spec, "action_mask_spec": list(HEAD_EEF_MASK)}
    return tuple(specs), accumulators, training


def compute_embodiment_stats(
    dataset_roots: Sequence[str | Path],
    *,
    annotation_file: str | Path = DEFAULT_ANNOTATION_FILE,
    embodiments: Sequence[str] | None = None,
    chunk_size: int = 50,
    batch_size: int = 1024,
    num_workers: int = 1,
    action_mode: str = "delta",
    stride: int = 1,
    action_space: str = "legacy",
    active_head: bool = False,
    idle_motion_threshold: float | None = None,
    idle_rotation_threshold: float = DEFAULT_IDLE_ROTATION_THRESHOLD,
) -> tuple[dict[str, dict[str, dict[str, Any]]], tuple[EmbodimentSpec, ...]]:
    """Aggregate worker-local statistics, parallelized across dataset roots."""
    if chunk_size < 1 or batch_size < 1 or num_workers < 1 or stride < 1:
        raise ValueError("chunk_size, stride, batch_size, and num_workers must be positive")
    if action_mode not in {"abs", "delta"}:
        raise ValueError("action_mode must be 'abs' or 'delta'")
    roots = [Path(root).resolve() for root in dataset_roots]
    if not roots:
        raise ValueError("dataset_roots is empty")
    jobs = [
        (root, annotation_file, embodiments, chunk_size, batch_size, action_mode, stride, action_space, active_head,
         idle_motion_threshold, idle_rotation_threshold)
        for root in roots
    ]
    if num_workers == 1:
        results = [_compute_one_root(*job) for job in jobs]
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=min(num_workers, len(roots))) as pool:
            results = pool.starmap(_compute_one_root, jobs)

    specs_by_name, accumulators, training = {}, {}, {}
    for root, (specs, worker_stats, worker_training) in zip(roots, results, strict=True):
        for spec in specs:
            if spec.name in specs_by_name and (specs_by_name[spec.name].dim != spec.dim
                                              or training[spec.name] != worker_training[spec.name]):
                raise ValueError(f"Embodiment schema differs in {root / annotation_file}: {spec.name}")
            if spec.name not in specs_by_name:
                specs_by_name[spec.name] = spec
                training[spec.name] = worker_training[spec.name]
                accumulators[spec.name] = (RunningVectorStats(spec.dim), RunningVectorStats(spec.dim))
            state_stats, action_stats = accumulators[spec.name]
            worker_state, worker_action = worker_stats[spec.name]
            state_stats.merge(worker_state)
            action_stats.merge(worker_action)

    reference_specs = tuple(spec for name, spec in sorted(specs_by_name.items()) if accumulators[name][1].count)
    if not reference_specs:
        raise ValueError("No valid state/action windows for the selected embodiments")
    stats = {
        spec.name: {
            OBS_STATE: accumulators[spec.name][0].as_dict(),
            ACTION: accumulators[spec.name][1].as_dict(),
        }
        for spec in reference_specs
    }
    if action_space == "unified72":
        for spec in reference_specs:
            stats[spec.name]["training"] = training[spec.name]
    return stats, reference_specs


def write_embodiment_stats(
    output_dir: str | Path,
    stats: dict[str, dict[str, dict[str, Any]]],
) -> None:
    """Write one normalization file per embodiment."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, body_stats in stats.items():
        body_dir = output_dir / name
        body_dir.mkdir(parents=True, exist_ok=True)
        _write_json(body_dir / "stats.json", body_stats)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-roots-file",
        type=Path,
        required=True,
        help="UTF-8 text file containing one LeRobot dataset root per line.",
    )
    parser.add_argument(
        "--output-dir",
        help="Directory for stats. Defaults to synthetic_embodiment_stats beside the roots file.",
    )
    parser.add_argument(
        "--annotation-file",
        default=DEFAULT_ANNOTATION_FILE,
        help="Annotation parquet path relative to each LeRobot root.",
    )
    parser.add_argument(
        "--embodiment",
        action="append",
        dest="embodiments",
        help="Annotation short name or full schema name. Repeat to select several; omit to include all.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=50,
        help=(
            "Training action chunk length. State/action statistics are computed over "
            "the same fully valid windows."
        ),
    )
    parser.add_argument(
        "--action-mode",
        choices=("abs", "delta"),
        default="delta",
        help="Action representation whose normalization statistics are computed.",
    )
    parser.add_argument("--action-space", choices=("legacy", "unified72"), default="legacy")
    parser.add_argument("--active-head", action="store_true", help="Also compute shared action.head_eef statistics.")
    parser.add_argument("--idle-motion-threshold", type=float,
                        help="Match dataset.idle_motion_threshold when training with wrist idle filtering.")
    parser.add_argument("--idle-rotation-threshold", type=float, default=DEFAULT_IDLE_ROTATION_THRESHOLD,
                        help="Wrist rotation threshold in rad/s; match dataset.idle_rotation_threshold (default: %(default)s).")
    parser.add_argument("--stride", type=int, default=1, help="Future pose stride; match policy.action_frame_stride.")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=100,
        help="Number of spawned processes computing dataset roots in parallel.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    roots = load_dataset_roots(args.dataset_roots_file, args.annotation_file)
    stats, _ = compute_embodiment_stats(
        roots,
        annotation_file=args.annotation_file,
        embodiments=args.embodiments,
        chunk_size=args.chunk_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        action_mode=args.action_mode,
        stride=args.stride,
        action_space=args.action_space,
        active_head=args.active_head,
        idle_motion_threshold=args.idle_motion_threshold,
        idle_rotation_threshold=args.idle_rotation_threshold,
    )
    output_dir = (
        Path(args.output_dir)
        if args.output_dir is not None
        else args.dataset_roots_file.resolve().parent / "synthetic_embodiment_stats"
    )
    write_embodiment_stats(
        output_dir,
        stats,
    )
    print(f"Wrote statistics for {len(stats)} embodiments from {len(roots)} datasets to {output_dir}")


if __name__ == "__main__":
    main()
