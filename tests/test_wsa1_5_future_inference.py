"""独立未来帧脚本测试：真实 adapter、合成数据、假模型，不加载真实模型。"""
import json
import sys
from types import SimpleNamespace

from PIL import Image
import pytest
import torch
from safetensors.torch import save_file

from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets import lerobot_dataset
from lerobot.policies.wsa1_5.modeling_wsa1_5 import WSA1_5_Policy
from lerobot.policies.wsa1_5.dataset_wsa1_5 import condition_text, robot_prompt_suffix, robot_prompt_suffixes
from lerobot.policies.wsa1_5.text_embeddings import PROMPT_VERSION, text_embedding_path
from test_wsa1_5_action import action_config, make_action_data
from test_wsa1_5_dataset import make_data
from util_scripts import infer_wsa1_5_future as script


@pytest.mark.parametrize("count", [4, 8])
@pytest.mark.parametrize("selection", ["explicit", "random", "parent"])
def test_dataset_inference_uses_only_current_rgb_and_checkpoint_frame_count(tmp_path, monkeypatch, count, selection):
    root = tmp_path / "dataset"
    dataset, seen = make_data(root, monkeypatch, future_frames=count, frame_stride=4)
    (root / "meta/info.json").write_text("{}", encoding="utf-8")
    cfg = action_config(future_frames=count, enable_action=count == 8, lambda_rgb=1, enable_motion=False)
    data = dataset.config
    data.rgb_height, data.rgb_width = cfg.rgb_height, cfg.rgb_width
    data.motion_height, data.motion_width = cfg.motion_height, cfg.motion_width
    data.use_subtask = False
    if cfg.enable_action:
        data.use_external_stats = True
        data.external_stats_path = str(tmp_path / "missing_native_stats.json")
    omega = tmp_path / "omega.pt"
    omega.touch()
    checkpoint = tmp_path / "checkpoint"
    cfg.save_pretrained(checkpoint)
    TrainPipelineConfig(policy=cfg, dataset=data).save_pretrained(checkpoint)
    cache = root / data.text_embedding_dir
    cache.mkdir(parents=True)
    mode = cfg.action_mode if cfg.enable_action else "none"
    prompt = condition_text({"task_instruction": "knit"}) + robot_prompt_suffixes(
        root, dataset.base.meta.robot_type, mode)[0]
    save_file({"context": torch.ones(2, cfg.text_dim, dtype=torch.bfloat16),
               "valid": torch.ones(2, dtype=torch.bool)}, text_embedding_path(cache, prompt),
              metadata={"prompt_version": PROMPT_VERSION, "text": prompt,
                        "max_length": str(cfg.max_text_length), "text_dim": str(cfg.text_dim)})

    def load(repo_id, *, root, episodes, video_backend):
        assert episodes == [0]
        return dataset.base

    monkeypatch.setattr(lerobot_dataset, "LeRobotDataset", load)
    if selection == "parent":
        def discover(command, **kwargs):
            assert command[0] == "bash" and command[1].endswith("discover_wsa1_5_datasets.sh")
            assert command[2] == str(tmp_path.resolve())
            return "dataset\n"
        monkeypatch.setattr(script.subprocess, "check_output", discover)

    class Policy:
        def eval(self):
            return self

        def predict_future(self, observed, texts, *, seed, observed_valid, text_embedding, text_valid):
            assert texts == [prompt] and seed == 7
            assert observed.shape == (1, 3, cfg.rgb_height, cfg.rgb_width)
            assert text_valid.any() and text_embedding.shape == (1, cfg.max_text_length, cfg.text_dim)
            assert len(seen) == 1
            torch.testing.assert_close(observed[0, :, 0, 0], torch.full((3,), seen[0][1][0] / 4 * 2 - 1))
            assert not observed_valid[:, :, cfg.rgb_height * 2 // 3:].any()
            return {"future_rgb": torch.linspace(0, 1, count).reshape(1, count, 1, 1, 1).expand(
                1, count, 3, cfg.rgb_height, cfg.rgb_width)}

    monkeypatch.setattr(WSA1_5_Policy, "from_pretrained", lambda *args, **kwargs: Policy())
    def goal_gt(reference, source, *args):
        frame = source["frame_index"] + 4 * count
        assert source["goal_reference_frame_index"] == (frame if frame < 40 else None)
        assert reference[2].shape == (1, 1, 3, 256, 256)
        return (None, None, None) if frame < 40 else None

    monkeypatch.setattr(script, "load_goal_gt", goal_gt)
    monkeypatch.setattr(script, "load_depth_decoder", lambda *args: None)
    monkeypatch.setattr(script, "decode_goal_depth", lambda *args: (
        torch.ones(1, 256, 256), torch.ones(1, 256, 256), torch.tensor([True])))
    output = tmp_path / "prediction"
    command = ["infer_wsa1_5_future.py", "--checkpoint", str(checkpoint),
               "--dataset-root", str(tmp_path if selection == "parent" else root),
               "--output", str(output), "--device", "cpu", "--seed", "7", "--omega-checkpoint", str(omega)]
    if selection != "random":
        command += ["--episode-index", "0", "--frame-index", "8"]
    monkeypatch.setattr(sys, "argv", command)
    if count == 8 and selection == "explicit":
        cache_file = text_embedding_path(cache, prompt)
        hidden = cache_file.with_suffix(".bak")
        cache_file.rename(hidden)
        with pytest.raises(FileNotFoundError, match="--text-encoder-path") as exc_info:
            script.main()
        assert repr(prompt) in str(exc_info.value)
        hidden.rename(cache_file)
        seen.clear()
    script.main()
    assert len(seen) == 3 and seen[0][0].endswith("rgb")
    assert len(list(output.glob("future_*.png"))) == count
    metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["future_frames"] == count and metadata["prompt"] == prompt
    assert metadata["enable_action"] is cfg.enable_action and metadata["with_action"] is False
    assert metadata["episode_index"] == 0 and 0 <= metadata["frame_index"] < 40
    if selection != "random":
        assert metadata["frame_index"] == 8
    assert seen[0][1] == pytest.approx([2 + metadata["frame_index"] / 30])
    assert metadata["future_frame_offsets"] == list(range(4, 4 * count + 1, 4))
    with Image.open(output / "future_001.png") as first, Image.open(output / f"future_{count:03d}.png") as last:
        assert first.getpixel((cfg.rgb_width, 24)) == (0, 0, 0)
        assert last.getpixel((cfg.rgb_width, 24)) == (255, 255, 255)
    with pytest.raises(FileExistsError):
        script.main()


def test_action_checkpoint_future_does_not_require_target_stats(tmp_path, monkeypatch):
    dataset, seen = make_action_data(tmp_path, monkeypatch)
    config, data = dataset.action_config, dataset.config
    data.rgb_height, data.rgb_width = config.rgb_height, config.rgb_width
    data.motion_height, data.motion_width = config.motion_height, config.motion_width
    data.external_stats_path = str(tmp_path / "missing_aloha_stats.json")
    checkpoint = tmp_path / "checkpoint"
    config.save_pretrained(checkpoint)
    TrainPipelineConfig(policy=config, dataset=data).save_pretrained(checkpoint)
    monkeypatch.setattr(lerobot_dataset, "LeRobotDataset", lambda *args, **kwargs: dataset.base)
    (checkpoint / "stats.json").write_text('{"egoverse_human_bimanual": {}}', encoding="utf-8")
    args = SimpleNamespace(checkpoint=checkpoint, dataset_root=tmp_path, seed=7, episode_index=0, frame_index=8,
                           with_action=False, external_stats_path=None)
    observed, valid, prompt, source, cache, reference = script.load_observation(args, config)
    expected_prompt = condition_text({"task_instruction": "knit"}) + robot_prompt_suffix(
        dataset.action_codec.schema, config.action_mode)
    assert prompt == expected_prompt
    assert reference[0].action_codec is None
    assert observed.shape == (1, 3, config.rgb_height, config.rgb_width)
    assert source["frame_index"] == 8 and len(seen) == 1

    args.with_action = True
    with pytest.raises(ValueError, match="provide --external-stats-path"):
        script.load_observation(args, config)
    args.external_stats_path = tmp_path / "action_stats.json"
    _, _, prompt, _, _, reference = script.load_observation(args, config)
    assert prompt == expected_prompt
    assert script.load_action_condition(reference, config)["state"].shape == (1, 79)
