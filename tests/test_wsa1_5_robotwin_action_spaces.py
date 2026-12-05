"""RoboTwin EEF and joint data contracts without simulator dependencies."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from evaluation.RoboTwin.wsa1_5.policy import WSA1_5Agent, load_codec
from test_wsa1_5_action import action_config


class RecordingPolicy:
    def __init__(self, config):
        self.config, self.calls = config, []

    def reset(self):
        pass

    def predict_action_chunk(self, batch, *, codec, raw_state, seed):
        self.calls.append((batch, raw_state))
        return codec.decode(torch.zeros(1, self.config.action_chunk_size, self.config.action_dim), raw_state)


@pytest.mark.parametrize("action_space,dim", [("legacy", 16), ("unified72", 72)])
def test_robotwin_endpose_statistics_and_control(tmp_path, monkeypatch, action_space, dim):
    from util_scripts import compute_norm_stats_multi as stats_script

    eef_key, eef_action_key = "observation.state.endpose", "observation.action.endpose"
    current_eef = torch.tensor([1., 2., 3., 1., 0., 0., 0., .2, 4., 5., 6., 1., 0., 0., 0., .8])
    future_eef = current_eef.clone()
    future_eef[[0, 8]] += torch.tensor([.5, -.5])
    future_eef[[7, 15]] = torch.tensor([.3, .7])
    current_joint = torch.arange(14, dtype=torch.float32)
    current_joint[[6, 13]] = torch.tensor([.2, .8])
    obs = {"observation": {"head_camera": {"rgb": np.zeros((16, 16, 3), np.uint8)}},
           "joint_action": {"vector": current_joint.numpy()}}
    future_joint = current_joint.clone()
    future_joint[[0, 7]] += torch.tensor([1., -1.])
    future_joint[[6, 13]] = torch.tensor([.4, .6])
    state = {eef_key: current_eef, "observation.state": current_joint}
    actions = {eef_action_key: future_eef[None], "action": future_joint[None]}
    vectors = {**{key: value[None].repeat(3, 1) for key, value in state.items()},
               **{key: value.repeat(3, 1) for key, value in actions.items()}}

    class Columns:
        def select(self, indices):
            return {key: list(value[indices]) for key, value in vectors.items()}

    meta = SimpleNamespace(robot_type="robotwin", video_keys=[], image_keys=[],
                           features={key: {"shape": [value.shape[-1]]} for key, value in vectors.items()},
                           episodes={"dataset_from_index": [0], "dataset_to_index": [3]})
    monkeypatch.setattr(stats_script, "LeRobotDataset",
                        lambda _: SimpleNamespace(meta=meta, hf_dataset=Columns(), num_episodes=1))
    stats = stats_script._compute_one_repo("clean", "delta", 2, action_space=action_space)["payload"]
    assert stats[eef_action_key]["mean"][0] == pytest.approx(.5)
    assert stats[eef_action_key]["mean"][3] == 1
    assert stats[eef_action_key]["mean"][7] == pytest.approx(.3)
    assert stats[eef_action_key]["count"] == 5
    if action_space == "unified72":
        assert stats["action"]["mean"][0] == pytest.approx(1.)
        assert stats["action"]["mean"][6] == pytest.approx(.4)
    else:
        assert set(stats) == {eef_key, eef_action_key}
    stats = {key: {"mean": value["mean"], "std": [1.] * len(value["mean"])} for key, value in stats.items()}
    (tmp_path / "stats.json").write_text(json.dumps({"robotwin": stats}), encoding="utf-8")
    cfg = action_config(action_space=action_space, state_dim=dim, action_dim=dim, load_text_encoder=True)
    codec = load_codec(tmp_path, cfg, "robotwin")
    obs["endpose"] = {"left_endpose": current_eef[:7], "left_gripper": float(current_eef[7]),
                      "right_endpose": current_eef[8:15], "right_gripper": float(current_eef[15])}
    policy = RecordingPolicy(cfg)
    agent = WSA1_5Agent(policy, codec, control="eef")
    assert agent.action_type == "ee"
    result, _ = agent.step(obs, "move")
    expected = future_eef.numpy().copy()
    if action_space == "unified72":
        expected[[7, 15]] = future_joint[[6, 13]].numpy()
        joint_agent = WSA1_5Agent(policy, codec, control="joint")
        assert joint_agent.action_type == "qpos"
        joint, _ = joint_agent.step(obs, "move")
        np.testing.assert_allclose(joint, future_joint.numpy(), atol=1e-6)
        assert set(policy.calls[-1][1]) == set(state)
        assert "Control Mode: joint_and_endpose_effector" in policy.calls[-1][0]["condition_text"][0]
    else:
        with pytest.raises(ValueError, match="unavailable"):
            WSA1_5Agent(policy, codec, control="joint")
        assert set(policy.calls[-1][1]) == {eef_key}
    np.testing.assert_allclose(result, expected, atol=1e-6)
