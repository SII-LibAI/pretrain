#!/usr/bin/env python
"""Compute WSA1.5 normalization statistics for valid human EEF windows."""

from __future__ import annotations

import argparse
import multiprocessing as mp
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from lerobot.datasets.retarget_actions import DEFAULT_IDLE_ROTATION_THRESHOLD, HumanEEFActionSource, WSA_HEAD_SCHEMA
from lerobot.datasets.synthetic_embodiment import DEFAULT_ANNOTATION_FILE, EmbodimentSpec
from lerobot.policies.wsa1_5.action_geometry import action_stats_metadata, eef_to_xyzw, transform_action
from lerobot.utils.constants import ACTION, OBS_STATE

if __package__:
    from .compute_synthetic_embodiment_stats import RunningVectorStats, load_dataset_roots, write_embodiment_stats
else:
    from compute_synthetic_embodiment_stats import RunningVectorStats, load_dataset_roots, write_embodiment_stats


def _compute_one_root(
    root, annotation_file, chunk_size, batch_size, action_mode, stride,
    idle_motion_threshold, idle_rotation_threshold,
):
    source = HumanEEFActionSource(root, chunk_size, stride=stride, action_mode=action_mode,
                                  idle_motion_threshold=idle_motion_threshold,
                                  idle_rotation_threshold=idle_rotation_threshold, annotation_file=annotation_file)
    state_stats, action_stats = (RunningVectorStats(source.spec.dim) for _ in range(2))
    if source.head_spec is not None:
        head_state, head_action = (RunningVectorStats(source.head_spec.dim) for _ in range(2))
    anchors = np.flatnonzero(source.valid_anchors)
    for start in range(0, len(anchors), batch_size):
        batch = anchors[start:start + batch_size]
        windows = [source.read_window(int(row)) for row in batch]
        states, actions = (torch.from_numpy(np.stack(values)) for values in zip(*windows, strict=True))
        order = source.schema.eef_quaternion_order
        states, actions = eef_to_xyzw(states, order), eef_to_xyzw(actions, order)
        actions = transform_action(actions, states, source.schema, action_mode)
        if not torch.isfinite(states).all() or not torch.isfinite(actions).all():
            raise ValueError(f"{root}: non-finite human EEF statistics input")
        state_stats.update(states.numpy())
        action_stats.update(actions.flatten(0, 1).numpy())
        if source.head_spec is not None:
            head_windows = [source.read_head_window(row) for row in batch]
            poses, valid = (np.stack(values) for values in zip(*head_windows, strict=True))
            if valid[:, 0].any():
                order = WSA_HEAD_SCHEMA.eef_quaternion_order
                current = eef_to_xyzw(torch.from_numpy(poses[valid[:, 0], 0]), order)
                head_state.update(current.numpy())
                future_valid = valid[valid[:, 0], 1:]
                rows = np.nonzero(future_valid)[0]
                future = eef_to_xyzw(torch.from_numpy(poses[valid[:, 0], 1:][future_valid]), order)
                targets = transform_action(future[:, None], current[rows], WSA_HEAD_SCHEMA, action_mode)
                head_action.update(targets[:, 0].numpy())
    metadata = action_stats_metadata(source.schema, action_mode)
    result = [(source.spec, state_stats, action_stats, source.training_spec, metadata)]
    if source.head_spec is not None:
        result.append((source.head_spec, head_state, head_action, source.head_training_spec,
                       action_stats_metadata(WSA_HEAD_SCHEMA, action_mode)))
    return result


def compute_human_eef_stats(
    dataset_roots: Sequence[str | Path],
    *,
    annotation_file: str | Path = DEFAULT_ANNOTATION_FILE,
    chunk_size: int = 32,
    batch_size: int = 1024,
    num_workers: int = 1,
    action_mode: str = "delta",
    stride: int = 1,
    idle_motion_threshold: float | None = None,
    idle_rotation_threshold: float = DEFAULT_IDLE_ROTATION_THRESHOLD,
) -> tuple[dict[str, dict[str, Any]], tuple[EmbodimentSpec, ...]]:
    """Aggregate aligned human EEF stats by source robot type."""
    if batch_size < 1 or num_workers < 1:
        raise ValueError("batch_size and num_workers must be positive")
    jobs = [(Path(root).resolve(), annotation_file, chunk_size, batch_size, action_mode, stride,
             idle_motion_threshold, idle_rotation_threshold) for root in dataset_roots]
    if not jobs:
        raise ValueError("dataset_roots is empty")
    if num_workers == 1:
        results = [_compute_one_root(*job) for job in jobs]
    else:
        with mp.get_context("spawn").Pool(processes=min(num_workers, len(jobs))) as pool:
            results = pool.starmap(_compute_one_root, jobs)

    merged = {}
    for spec, state, action, training, metadata in (entry for root in results for entry in root):
        if not action.count:
            continue
        if spec.name in merged:
            prior_spec, prior_state, prior_action, prior_training, prior_metadata = merged[spec.name]
            if (spec.dim, training, metadata) != (prior_spec.dim, prior_training, prior_metadata):
                raise ValueError(f"Conflicting human EEF statistics settings for {spec.name}")
            prior_state.merge(state)
            prior_action.merge(action)
        else:
            merged[spec.name] = spec, state, action, training, metadata
    if not merged:
        raise ValueError("No fully valid human EEF windows")
    stats = {name: {OBS_STATE: state.as_dict(), ACTION: {**action.as_dict(), **metadata}, "training": training}
             for name, (_, state, action, training, metadata) in merged.items()}
    return stats, tuple(merged[name][0] for name in sorted(merged))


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
        help="Directory for stats. Defaults to wsa1_5_human_eef_stats beside the roots file.",
    )
    parser.add_argument(
        "--annotation-file",
        default=DEFAULT_ANNOTATION_FILE,
        help="Annotation parquet path relative to each LeRobot root.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=32,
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
    parser.add_argument("--idle-motion-threshold", type=float,
                        help="Match dataset.idle_motion_threshold when training with wrist idle filtering.")
    parser.add_argument("--idle-rotation-threshold", type=float, default=DEFAULT_IDLE_ROTATION_THRESHOLD,
                        help="Wrist rotation threshold in rad/s; match dataset.idle_rotation_threshold (default: %(default)s).")
    parser.add_argument("--stride", type=int, default=1, help="Future pose stride; match policy.action_frame_stride.")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=8,
        help="Number of spawned processes computing dataset roots in parallel.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    roots = load_dataset_roots(args.dataset_roots_file, args.annotation_file)
    stats, _ = compute_human_eef_stats(
        roots,
        annotation_file=args.annotation_file,
        chunk_size=args.chunk_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        action_mode=args.action_mode,
        stride=args.stride,
        idle_motion_threshold=args.idle_motion_threshold,
        idle_rotation_threshold=args.idle_rotation_threshold,
    )
    output_dir = (
        Path(args.output_dir)
        if args.output_dir is not None
        else args.dataset_roots_file.resolve().parent / "wsa1_5_human_eef_stats"
    )
    write_embodiment_stats(
        output_dir,
        stats,
    )
    print(f"Wrote statistics for {len(stats)} embodiments from {len(roots)} datasets to {output_dir}")


if __name__ == "__main__":
    main()
