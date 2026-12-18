"""Human EEF windows, validity filtering and matching offline statistics."""
from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from lerobot.dataset_schemas import get_schema
from lerobot.datasets.retarget_actions import HumanEEFActionSource, RetargetActionSource, retarget_idle_bounds
from lerobot.policies.wsa1_5.dataset_wsa1_5 import WSA1_5Dataset
from test_wsa1_5_action import action_config, action_policy
from test_wsa1_5_dataset import FrameTable, make_data
from util_scripts.compute_wsa1_5_human_eef_stats import compute_human_eef_stats
from util_scripts.compute_synthetic_embodiment_stats import compute_embodiment_stats, write_embodiment_stats
from util_scripts.precompute_wsa1_5_text_embeddings import dataset_prompts


def write_retarget(root, *, robot_type="egodex_v", invalid=None, head=False, two_bodies=False):
    frames = np.arange(40)
    payload = {"index": frames, "episode_index": np.zeros(40, dtype=int), "frame_index": frames}
    payload["action.piper"] = (frames[:, None] * 2 + np.arange(16)).tolist()
    payload["action.piper_valid"] = [True] * 40
    if two_bodies:
        payload["action.ur7e"] = (frames[:, None] * 3 + np.arange(12)).tolist()
        payload["action.ur7e_valid"] = (frames != 5).tolist()
    if head:
        payload["action.head_eef"] = [[float(i), 0., 0., 0., 0., 0., 1.] for i in frames]
        payload["action.head_eef_valid"] = (frames != 2).tolist()
    for side, origin in (("right", 100), ("left", 200)):
        payload[f"human_eef.{side}.pos"] = (origin + frames[:, None] + np.arange(3)).tolist()
        payload[f"human_eef.{side}.rot"] = [[0., 0., 0., 1.]] * 40
        payload[f"human_eef.{side}.grasp"] = [.9 if side == "right" else .1] * 40
        payload[f"human_eef.{side}.valid"] = [(side, int(frame)) != invalid for frame in frames]
    directory = root / "meta/annotations"
    directory.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(payload), directory / "action.parquet", row_group_size=9)
    (root / "meta/info.json").write_text(json.dumps({"robot_type": robot_type, "fps": 30}), encoding="utf-8")


def mid_config(**kwargs):
    return action_config(load_text_encoder=True, **kwargs)


def retarget_dataset(root, monkeypatch, *, mode="delta", stride=1, robot_type="egodex_v", invalid=None, two_bodies=False):
    fixture, _ = make_data(root, monkeypatch, future_frames=4)
    fixture.base.hf_dataset["index"] = list(range(40))
    fixture.base.meta.robot_type = robot_type
    write_retarget(root, robot_type=robot_type, invalid=invalid, two_bodies=two_bodies)
    stats, _ = compute_embodiment_stats([root], chunk_size=4, stride=stride, action_mode=mode,
                                       action_space="unified72", active_head=True)
    write_embodiment_stats(root / "norm", stats)
    cfg = replace(fixture.config, use_subtask=False, action_mode=mode,
                  rgb_height=96, rgb_width=64, motion_height=32, motion_width=32,
                  retarget_stats_dir=str(root / "norm"))
    return WSA1_5Dataset(fixture.base, cfg, action_config=mid_config(action_mode=mode, action_frame_stride=stride))


@pytest.mark.parametrize("mode", ["abs", "delta"])
@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("robot_type", ["egodex_v", "egoverse_human_bimanual", "fastumi_single"])
def test_training_and_stats_share_retarget_windows(tmp_path, monkeypatch, mode, stride, robot_type):
    ds = retarget_dataset(tmp_path, monkeypatch, mode=mode, stride=stride, robot_type=robot_type, invalid=("left", 10))
    source = ds.retarget_source
    windows = [[idx + i * stride for i in range(5)] for idx in range(40 - 4 * stride)]
    expected = [window[0] for window in windows if 10 not in window]
    assert ds.sample_indices.tolist() == expected
    stats = source.stats[source.names[0]]
    assert stats["action"]["count"] == len(expected) * 4
    assert not (tmp_path / "norm" / source.names[0].replace("piper", "human_eef")).exists()
    first = ds[0]
    codec = ds.retarget_codecs[0]
    assert first["state"].shape == (79,)
    assert first["targets"]["action_valid_mask"][0].tolist() == codec.action_dims_valid.tolist()
    assert first["targets"]["action_valid_mask"][:, 58:64].all()
    assert first["condition_text"] in dataset_prompts(tmp_path, action_mode=mode)
    state, raw = source.read_window(0, 0)
    result = codec.decode(first["targets"]["action"], {"observation.state": state})
    torch.testing.assert_close(result, torch.from_numpy(raw))
    if mode == "delta":
        assert stats["action"]["mean"][0] == pytest.approx(5 * stride)


def test_selects_only_valid_embodiments_and_preserves_eef_slots(tmp_path, monkeypatch):
    ds = retarget_dataset(tmp_path, monkeypatch, two_bodies=True)
    assert ds.retarget_source.candidates(0) == [0, 1]
    assert ds.retarget_source.candidates(1) == [0]
    for choice, grippers in [(0, True), (1, False)]:
        monkeypatch.setattr(torch, "randint", lambda *args: torch.tensor(choice))
        mask = ds[0]["targets"]["action_valid_mask"]
        assert mask[:, :14].all()
        assert mask[:, 58:64].all() and mask[:, 65:71].all()
        assert mask[:, 14:18].all().item() is grippers


def test_default_unified_head_stats_and_masks(tmp_path, monkeypatch):
    fixture, _ = make_data(tmp_path, monkeypatch, future_frames=4)
    fixture.base.hf_dataset["index"] = list(range(40))
    write_retarget(tmp_path, head=True)
    stats, _ = compute_embodiment_stats([tmp_path], chunk_size=4, action_space="unified72", active_head=True)
    head_stats = stats["egodex_synthetic_head_eef"]
    assert head_stats["action"]["count"] == 36 * 4 - 4 - 2
    write_embodiment_stats(tmp_path / "norm", stats)
    cfg = replace(fixture.config, action_mode="delta", rgb_height=96, rgb_width=64, motion_height=32, motion_width=32,
                  retarget_stats_dir=str(tmp_path / "norm"))
    policy = action_config()
    dataset = WSA1_5Dataset(fixture.base, cfg, action_config=policy)
    sample = dataset[0]
    assert sample["state"].shape == (79,)
    mask = sample["targets"]["action_valid_mask"]
    assert mask[:, :14].all() and mask[:, 14].all() and mask[:, 16].all()
    assert not mask[:, 18:58].any() and mask[:, 58:64].all()
    assert mask[:, 72:].all(-1).tolist() == [True, False, True, True]
    assert not sample["targets"]["action"][1, 72:].any()
    assert not dataset[2]["targets"]["action_valid_mask"][:, 72:].any()


def test_idle_filter_crops_both_stages_and_matching_stats(tmp_path, monkeypatch):
    fixture, _ = make_data(tmp_path, monkeypatch, annotations=False, future_frames=4)
    write_retarget(tmp_path)
    lengths = [140, 260, 80, 20, 100, 60]
    frames = np.concatenate([np.arange(length) for length in lengths])
    episodes = np.repeat(np.arange(len(lengths)), lengths)
    positions = np.zeros((len(frames), 3))
    positions[:, 0] = (episodes < 2) & (frames >= 60)
    positions[episodes == 1, 0] += frames[episodes == 1] >= 200  # Separate bursts with an idle middle.
    # All motion is on one wrist. Valid but static and too-short episodes should be rejected.
    columns = {"index": np.arange(len(frames)), "episode_index": episodes, "frame_index": frames,
               "action.piper": np.zeros((len(frames), 16)).tolist(), "action.piper_valid": [True] * len(frames)}
    for side in ("right", "left"):
        columns[f"human_eef.{side}.pos"] = (positions if side == "left" else np.zeros_like(positions)).tolist()
        columns[f"human_eef.{side}.rot"] = [[0., 0., 0., 1.]] * len(frames)
        columns[f"human_eef.{side}.grasp"] = [0.] * len(frames)
        columns[f"human_eef.{side}.valid"] = [True] * len(frames)
    annotated = (episodes != 4) & ((episodes != 5) | (frames < 35) | (frames >= 40))
    pq.write_table(pa.table(columns).filter(pa.array(annotated)),
                   tmp_path / "meta/annotations/action.parquet", row_group_size=17)
    episode_edges = np.cumsum([0, *lengths])
    pq.write_table(pa.table({"episode_index": np.arange(len(lengths)), "dataset_from_index": episode_edges[:-1],
                             "dataset_to_index": episode_edges[1:]}),
                   tmp_path / "meta/episodes/chunk-000/file-000.parquet")
    fixture.base.hf_dataset = FrameTable(index=list(columns["index"]), timestamp=(frames / 30).tolist(),
                                         frame_index=frames.tolist(), episode_index=episodes.tolist())
    entry = fixture.base.meta.episodes[0]
    fixture.base.meta.episodes = {i: entry for i in range(len(lengths))}
    monkeypatch.setattr("lerobot.policies.wsa1_5.dataset_wsa1_5.decode_video_frames",
                        lambda path, times, *args: torch.zeros(len(times), 3, 16, 16))
    cfg = replace(fixture.config, idle_motion_threshold=0.05, idle_rotation_threshold=0.2,
                  use_subtask=False,
                  action_mode="delta",
                  retarget_stats_dir=str(tmp_path / "norm"))
    pretrain = WSA1_5Dataset(fixture.base, cfg, include_3d_targets=True)
    assert pretrain.sample_indices.tolist() == [*range(29, 91), *range(500, 660)]
    assert pretrain.num_episodes == 3
    tail = pretrain[60]
    assert tail["future_frame_valid"].tolist() == [True, False, False, False]
    assert tail["goal_timestamp"] == pytest.approx(90 / 30)
    torch.testing.assert_close(tail["frame_timestamps"], torch.full((4,), 90 / 30, dtype=torch.float64))

    stats, _ = compute_embodiment_stats([tmp_path], chunk_size=32, action_space="unified72", active_head=True,
                                       idle_motion_threshold=0.05, idle_rotation_threshold=0.2)
    body_stats = stats["egodex_synthetic_piper"]
    assert body_stats["observation.state"]["count"] == 33
    assert body_stats["action"]["count"] == 33 * 32
    write_embodiment_stats(tmp_path / "norm", stats)
    midtrain = WSA1_5Dataset(fixture.base, cfg, action_config=mid_config(action_chunk_size=32))
    assert midtrain.sample_indices.tolist() == [*range(29, 59), 600, 601, 602]
    assert (midtrain.annotation_rows[500:600] == -1).all()
    assert not midtrain[0]["history_valid"].any()
    with pytest.raises(ValueError, match="window/representation"):
        RetargetActionSource(tmp_path, 32, active_head=True, idle_motion_threshold=0.05, stats_dir=tmp_path / "norm")



def test_idle_filter_counts_rotation_and_excludes_invalid_windows(tmp_path):
    write_retarget(tmp_path)
    local_frames = np.arange(180)
    frames = np.tile(local_frames, 4)
    episodes = np.repeat(np.arange(4), 180)
    xyz = np.zeros((len(frames), 3))
    angles = np.zeros(len(frames))
    # Rotation-only motion separated by a real pause, with changing quaternion signs.
    rotating = ((local_frames > 50) & (local_frames <= 80)) | ((local_frames > 115) & (local_frames <= 130))
    angles[episodes == 0] = np.cumsum(rotating * (0.029 + 0.001 * (local_frames % 3)))
    # Fast motion contributes to the window without cutting the action sequence.
    xyz[(episodes == 1) & (frames == 70), 0] = 2
    for ep in (2, 3):
        xyz[episodes == ep, 0] = (local_frames >= 40) + (local_frames >= 140).astype(int)
    # The same pair of bursts should pass only when the middle windows lack measurements.
    valid = (episodes != 2) | (frames < 45) | (frames >= 136)
    quats = np.column_stack((np.zeros((len(frames), 2)), np.sin(angles / 2), np.cos(angles / 2)))
    quats[frames % 2 == 0] *= -1
    piper = np.zeros((len(frames), 16))
    piper[(episodes == 1) & (frames == 70)] = 1000
    columns = {"index": np.arange(len(frames)), "episode_index": episodes, "frame_index": frames,
               "action.piper": piper.tolist(), "action.piper_valid": np.ones(len(frames), dtype=bool),
               "human_eef.left.pos": xyz.tolist(), "human_eef.left.rot": quats.tolist(),
               "human_eef.right.pos": np.zeros_like(xyz).tolist(),
               "human_eef.right.rot": [[0., 0., 0., 1.]] * len(frames),
               "human_eef.left.grasp": np.zeros(len(frames)), "human_eef.right.grasp": np.zeros(len(frames)),
               "human_eef.left.valid": valid, "human_eef.right.valid": valid}
    annotation = tmp_path / "meta/annotations/action.parquet"
    pq.write_table(pa.table(columns), annotation)
    episode_dir = tmp_path / "meta/episodes"
    episode_dir.mkdir()
    pq.write_table(pa.table({"episode_index": np.arange(4), "dataset_from_index": np.arange(4) * 180,
                             "dataset_to_index": np.arange(1, 5) * 180}), episode_dir / "episodes.parquet")

    assert retarget_idle_bounds(tmp_path, annotation, 0.05) == {
        0: (23, 158), 1: (39, 102), 2: (9, 171), 3: None,
    }
    assert retarget_idle_bounds(tmp_path, annotation, 0.05, rotation_threshold=0.8)[0] == (47, 84)
    source = HumanEEFActionSource(tmp_path, 16, stride=2, idle_motion_threshold=0.05)
    assert source.frames[(source.episodes == 1) & (source.valid_anchors)].tolist() == list(range(39, 70))
    stats, _ = compute_human_eef_stats([tmp_path], chunk_size=16, stride=2,
                                       idle_motion_threshold=0.05)
    piper_stats = stats["egodex_synthetic_human_eef"]
    assert piper_stats["action"]["count"] == np.count_nonzero(source.valid_anchors) * 16
    assert max(piper_stats["action"]["max"]) < 1000



@pytest.mark.parametrize("mode", ["abs", "delta"])
@pytest.mark.parametrize("stride", [1, 2])
def test_native_statistics_match_masked_training_windows(monkeypatch, mode, stride):
    from util_scripts import compute_norm_stats_multi as script

    state = torch.arange(5 * 14).reshape(5, 14).float() / 100
    actions = state * 2 + 0.2
    class Columns(dict):
        def select(self, indices):
            return {key: list(value[indices]) for key, value in self.items()}
    base = SimpleNamespace(meta=SimpleNamespace(robot_type="aloha", video_keys=[], image_keys=[],
        features={key: {"shape": [14]} for key in ("observation.state", "action")},
        episodes={"dataset_from_index": [0, 2], "dataset_to_index": [2, 5]}), num_episodes=2,
        hf_dataset=Columns({"observation.state": state, "action": actions}))
    monkeypatch.setattr(script, "LeRobotDataset", lambda _: base)
    result = script._compute_one_repo("native", mode, 4, stride)
    expected = []
    for first, stop in ((0, 2), (2, 5)):
        for anchor in range(first, stop):
            for offset in range(0, 4 * stride, stride):
                if anchor + offset < stop:
                    target = actions[anchor + offset].clone()
                    if mode == "delta":
                        target -= state[anchor] * get_schema("aloha").action_mask
                    expected.append(target)
    payload = result["payload"]
    assert payload["action"]["count"] == len(expected)
    np.testing.assert_allclose(payload["action"]["mean"], torch.stack(expected).mean(0), atol=1e-6)
    np.testing.assert_allclose(payload["observation.state"]["mean"], state.mean(0), atol=1e-6)
    assert payload["observation.state"]["count"] == 5 and result["skipped_episodes"] == 0



@pytest.mark.parametrize("source_mode,target_mode", [("full", "full"), ("lora", "full"), ("full", "lora"), ("lora", "lora")])
def test_midtrain_to_cached_posttrain_preserves_trained_action(tmp_path, monkeypatch, source_mode, target_mode):
    from copy import deepcopy
    from lerobot.policies.wsa1_5.initialization import LoRALinear
    from lerobot.policies.wsa1_5.modeling_wsa1_5 import WSA1_5_Policy, WorldComponents

    source = action_policy(load_text_encoder=True, rgb_finetune_mode=source_mode, rgb_lora_rank=2)
    source.text_encoder = torch.nn.Linear(8, 8).requires_grad_(False)
    with torch.no_grad():
        source.action_expert.action_encoder.weight.fill_(0.123)
        for layer in source.flow.rgb.modules():
            if isinstance(layer, LoRALinear):
                layer.lora_b.fill_(0.025)
    source.eval().save_pretrained(tmp_path)
    template = action_policy(enable_action=False, lambda_rgb=1)
    monkeypatch.setattr(WSA1_5_Policy, "_build_components", lambda self, init: deepcopy(
        WorldComponents(template.flow, template.future_3d, template.vae)))
    monkeypatch.setattr("lerobot.policies.wsa1_5.modeling_wsa1_5.initialize_action_from_rgb",
                        lambda *args: pytest.fail("Trained Action must not be reinitialized"))
    config = replace(source.config, init_checkpoint_path=str(tmp_path), load_text_encoder=False,
                     rgb_finetune_mode=target_mode)
    target = WSA1_5_Policy(config).eval()
    assert target.text_encoder is None
    for key, value in source.state_dict().items():
        if key.startswith(("action_expert.", "proprio_encoder.")):
            torch.testing.assert_close(target.state_dict()[key], value, atol=0, rtol=0)
    probe = torch.randn(2, 16)
    torch.testing.assert_close(target.flow.rgb.blocks[0].self_attn.q(probe),
                               source.flow.rgb.blocks[0].self_attn.q(probe))
    with pytest.raises(ValueError, match="79D state/action"):
        WSA1_5_Policy(replace(config, max_state_dim=14, max_action_dim=14))



def test_factory_retarget_skips_native_stats_override(tmp_path, monkeypatch):
    from lerobot.datasets import factory

    dataset = retarget_dataset(tmp_path, monkeypatch)
    config = SimpleNamespace(dataset=dataset.config, policy=dataset.action_config)
    config.dataset = replace(config.dataset, root=str(tmp_path.parent))
    monkeypatch.setattr(factory, "LeRobotDataset", lambda *a, **kw: dataset.base)
    monkeypatch.setattr(factory, "_apply_dataset_stats_overrides",
                        lambda *a: pytest.fail("Native human skeleton statistics must not be used"))
    built, stats, robot = factory._build_single_dataset(config, tmp_path.name, None, 0)
    assert robot == "egodex_v" and set(stats) == {"egodex_synthetic_piper"}
    mask = built[0]["targets"]["action_valid_mask"]
    assert mask.equal(built.retarget_codecs[0].action_dims_valid[None].expand_as(mask))
