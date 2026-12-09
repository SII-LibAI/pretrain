"""RoboTwin WXYZ boundaries and the model's XYZW EEF targets."""
from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from evaluation.RoboTwin.wsa1_5.policy import WSA1_5Agent, load_codec, prepare_action
from lerobot.dataset_schemas import get_schema
from lerobot.policies.wsa1_5.action_geometry import action_stats_metadata
from lerobot.policies.wsa1_5.dataset_wsa1_5 import ActionCodec
from test_wsa1_5_action import action_config


class RecordingPolicy:
    def __init__(self, config, normalized):
        self.config, self.normalized = config, normalized

    def reset(self):
        pass

    def predict_action_chunk(self, batch, *, codec, raw_state, seed):
        assert batch["state"].shape == (1, 79)
        assert not batch["state"][:, 72:].any()
        return codec.decode(self.normalized[None], raw_state)


@pytest.fixture
def joint_and_eef_schema():
    reorder = [[0, 7, 0, 7], [8, 15, 7, 14], [22, 23, 14, 15], [29, 30, 16, 17],
               [16, 22, 58, 64], [23, 29, 65, 71]]
    return replace(
        get_schema("robotwin"),
        action_mode="joint_and_endpose_effector",
        action_mask_spec=[3, -5, 3, -5, 6, -1, 6, -1],
        feature_mapping={"observation.state": ["observation.state.endpose", "observation.state"],
                         "action": ["observation.action.endpose", "action"]},
        unified_action_reorder=reorder,
        unified_state_reorder=reorder,
    )


@pytest.mark.parametrize("mode", ["abs", "delta"])
def test_robotwin_endpose_statistics_and_control(tmp_path, monkeypatch, mode):
    from util_scripts import compute_norm_stats_multi as stats_script

    eef_key, eef_action_key = "observation.state.endpose", "observation.action.endpose"
    s = 2 ** -0.5
    # Left anchor is +90 degrees around x; relative rotation is +90 degrees around y.
    current_eef = torch.tensor([1., 2., 3., s, s, 0., 0., .2, 4., 5., 6., 1., 0., 0., 0., .8])
    future_eef = torch.tensor([1.5, 2., 3., .5, .5, .5, .5, .3, 3.5, 5., 6., 1., 0., 0., 0., .7])
    current_joint = torch.linspace(0, 1, 14)
    future_joint = torch.linspace(1, 0, 14)
    state = {eef_key: current_eef}
    actions = {eef_action_key: future_eef[None].expand(2, -1)}
    vectors = {key: value[None].expand(3, -1) for key, value in
               {eef_key: current_eef, eef_action_key: future_eef,
                "observation.state": current_joint, "action": future_joint}.items()}

    class Columns:
        def select(self, indices):
            return {key: list(value[indices]) for key, value in vectors.items()}

    meta = SimpleNamespace(robot_type="robotwin", video_keys=[], image_keys=[],
                           features={key: {"shape": [value.shape[-1]]} for key, value in vectors.items()},
                           episodes={"dataset_from_index": [0], "dataset_to_index": [3]})
    monkeypatch.setattr(stats_script, "LeRobotDataset",
                        lambda _: SimpleNamespace(meta=meta, hf_dataset=Columns(), num_episodes=1))
    stats = stats_script._compute_one_repo("clean", mode, 2)["payload"]
    assert set(stats) == {eef_key, eef_action_key}
    expected_rotation = torch.tensor([0, s, 0, s] if mode == "delta" else [.5, .5, .5, .5])
    torch.testing.assert_close(torch.tensor(stats[eef_action_key]["mean"][3:7]), expected_rotation)
    assert stats[eef_action_key]["mean"][0] == pytest.approx(.5 if mode == "delta" else 1.5)
    assert stats[eef_action_key]["mean"][7] == pytest.approx(.3)
    assert stats[eef_action_key]["count"] == 5
    stats = {key: {"mean": value["mean"], "std": [.3] * len(value["mean"])} for key, value in stats.items()}

    cfg = action_config(action_mode=mode, action_chunk_size=2, load_text_encoder=True)
    path = tmp_path / "stats.json"
    path.write_text(json.dumps({"robotwin": stats}), encoding="utf-8")
    with pytest.raises(ValueError, match="recompute"):
        load_codec(tmp_path, cfg, "robotwin")
    for key in actions:
        stats[key].update(action_stats_metadata(get_schema("robotwin"), mode))
    stats.update({key: {"mean": [0.] * 14, "std": [1.] * 14} for key in ("observation.state", "action")})
    path.write_text(json.dumps({"robotwin": stats}), encoding="utf-8")
    codec = load_codec(tmp_path, cfg, "robotwin")
    meta.stats = stats
    training_codec = ActionCodec(meta, cfg)
    assert training_codec.state_keys == [eef_key] and training_codec.action_keys == [eef_action_key]
    normalized = training_codec.encode(state, actions)["action"]
    torch.testing.assert_close(normalized, codec.encode(state, actions)["action"])
    assert normalized.shape == (2, 79) and not normalized[:, 17:].any()
    assert codec.action_dims_valid.nonzero().flatten().tolist() == [*range(15), 16]
    normalized[:, 17:] = 42
    obs = {"observation": {"head_camera": {"rgb": np.zeros((16, 16, 3), np.uint8)}},
           "endpose": {"left_endpose": current_eef[:7], "left_gripper": float(current_eef[7]),
                       "right_endpose": current_eef[8:15], "right_gripper": float(current_eef[15])}}
    agent = WSA1_5Agent(RecordingPolicy(cfg, normalized), codec, control="auto")
    assert agent.action_type == "ee"
    result, _ = agent.step(obs, "move")
    np.testing.assert_allclose(result, future_eef.numpy(), atol=1e-6)
    with pytest.raises(ValueError, match="unavailable"):
        WSA1_5Agent(RecordingPolicy(cfg, normalized), codec, control="joint")


@pytest.mark.parametrize("width", [None, 14])
def test_robotwin_validates_configured_eef_columns(width):
    features = {"observation.action.endpose": {"shape": [16]}}
    if width is not None:
        features["observation.state.endpose"] = {"shape": [width]}
    meta = SimpleNamespace(robot_type="robotwin", features=features)
    with pytest.raises(ValueError, match=r"robotwin: .*observation\.state\.endpose"):
        ActionCodec(meta, action_config())


def test_unified_robotwin_decodes_eef_and_joint_with_shared_grippers(tmp_path, monkeypatch, joint_and_eef_schema):
    monkeypatch.setattr("evaluation.RoboTwin.wsa1_5.policy.get_schema", lambda _: joint_and_eef_schema)
    schema = joint_and_eef_schema.for_action_space("unified72")
    state_keys, action_keys = schema.get_state_keys(), schema.get_action_keys()
    stats = {key: {"mean": [0.] * dim, "std": [1.] * dim} for keys in (state_keys, action_keys)
             for key, dim in zip(keys, (16, 14), strict=True)}
    for key in action_keys:
        stats[key].update(action_stats_metadata(schema, "delta"))
    (tmp_path / "stats.json").write_text(json.dumps(stats), encoding="utf-8")
    cfg = action_config()
    codec = load_codec(tmp_path, cfg, "robotwin")
    eef_state = torch.tensor([1., 2., 3., 1., 0., 0., 0., .1] * 2)
    eef_target = torch.tensor([2., 2., 3., .5, .5, .5, .5, .2] * 2)
    joint = torch.arange(14, dtype=torch.float32)
    joint[[6, 13]] = torch.tensor([.3, .8])
    state = dict(zip(state_keys, (eef_state, torch.zeros_like(joint)), strict=True))
    action = dict(zip(action_keys, (eef_target[None], joint[None]), strict=True))
    normalized = codec.encode(state, action)["action"]
    assert normalized.shape == (1, 79) and not codec.action_dims_valid[72:].any()
    decoded = codec.decode(normalized, state)[0].numpy()
    np.testing.assert_allclose(prepare_action(decoded, codec, "joint"), joint.numpy(), atol=1e-6)
    eef_target[[7, 15]] = joint[[6, 13]]
    np.testing.assert_allclose(prepare_action(decoded, codec, "eef"), eef_target.numpy(), atol=1e-6)


def test_robotwin_precomputes_prompt_from_schema(tmp_path, monkeypatch, joint_and_eef_schema):
    from datasets import Dataset
    from util_scripts import precompute_wsa1_5_text_embeddings as precompute

    (tmp_path / "meta").mkdir()
    (tmp_path / "meta/info.json").write_text('{"robot_type": "robotwin"}', encoding="utf-8")
    episodes = Dataset.from_dict({"episode_index": [0], "tasks": [["move"]]})
    monkeypatch.setattr(precompute, "load_episodes", lambda _: episodes)
    prompts = precompute.dataset_prompts(tmp_path, enable_action=True)
    assert len(prompts) == 1 and "Control Mode: endpose_effector" in prompts[0]
    monkeypatch.setattr("lerobot.dataset_schemas.get_schema", lambda _: joint_and_eef_schema)
    prompts = precompute.dataset_prompts(tmp_path, enable_action=True)
    assert len(prompts) == 1 and "Control Mode: joint_and_endpose_effector" in prompts[0]
