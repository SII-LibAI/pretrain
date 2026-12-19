"""Dataset discovery and launcher dry runs; no model construction or training."""
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from types import SimpleNamespace

import draccus
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets.factory import make_dataset, parse_repo_ids
from lerobot.policies.wsa1_5.configuration_wsa1_5 import WSA1_5Config, WSA1_5DatasetConfig


PROJECT = Path(__file__).resolve().parents[1]


def launch_arguments(stdout, bash):
    command = shlex.split(stdout.splitlines()[-1])
    arguments = command[command.index("src/lerobot/scripts/lerobot_train.py") + 1:]
    expanded = []
    for argument in arguments:
        if argument.startswith("--yaml_path="):
            path = argument.split("=", 1)[1]
            if sys.platform == "win32":
                path = subprocess.check_output([bash, "-c", 'cygpath -w "$1"', "bash", path], text=True).strip()
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
            expanded.append(f"--dataset.repo_id={payload['dataset']['repo_id']}")
        else:
            expanded.append(argument)
    return expanded


def add_dataset(root):
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "meta/info.json").write_text(json.dumps({"total_frames": 40, "total_episodes": 1}), encoding="utf-8")
    (root / "data").mkdir(exist_ok=True)
    (root / "videos").mkdir(exist_ok=True)
    episode_dir = root / "meta/episodes/chunk-000"
    episode_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"episode_index": [0], "tasks": [["knit"]],
                             "dataset_from_index": [0], "dataset_to_index": [40]}), episode_dir / "file-000.parquet")


@pytest.fixture
def bash():
    git_bash = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Git/bin/bash.exe"
    bash = str(git_bash) if sys.platform == "win32" and git_bash.is_file() else shutil.which("bash")
    if not bash:
        pytest.skip("Bash is unavailable")
    return bash


@pytest.fixture
def launch(monkeypatch, tmp_path, bash):
    for name in ["RESUME_CONFIG", "RGB_LR", "MOTION_LR", "GOAL_LR", "HEADS_LR", "LAMBDA_RGB",
                 "LAMBDA_MOTION", "LAMBDA_3D", "FEATURE_MSE_WEIGHT", "FEATURE_COSINE_WEIGHT",
                 "SCHEDULER_WARMUP_STEPS", "SCHEDULER_DECAY_STEPS",
                 "PROC_PER_NODE", "NODE_COUNT", "WEIGHT_RULES_PATH", "ENABLE_3D_QUERIES", "FUTURE_FRAMES",
                 "USE_SUBTASK", "FRAME_STRIDE", "LOAD_TEXT_ENCODER", "INIT_CHECKPOINT_PATH"]:
        monkeypatch.delenv(name, raising=False)

    default_root = tmp_path / "parent/fixture"
    add_dataset(default_root)

    def run(extra_args=(), **overrides):
        env = {**os.environ, "WSA_DRY_RUN": "1", "CONDA_PREFIX": "/tmp/wsa15-conda",
               "DATA_ROOT": default_root.parent.as_posix(), "TMPDIR": tmp_path.as_posix(),
               "PET_NNODES": "1", "PET_NODE_RANK": "0", "PET_NPROC_PER_NODE": "1",
               "PET_MASTER_ADDR": "127.0.0.1", "PET_MASTER_PORT": "29500", **overrides}
        result = subprocess.run([bash, "launch/wsa_1_5_pretrain.sh", *extra_args], cwd=PROJECT, env=env,
                                capture_output=True, text=True, check=True, encoding="utf-8")
        launcher = shlex.split(result.stdout.splitlines()[-1])
        command = launcher[2:launcher.index("src/lerobot/scripts/lerobot_train.py")] + launch_arguments(result.stdout, bash)
        return dict(arg[2:].split("=", 1) for arg in command if arg.startswith("--") and "=" in arg)

    return run


def parse_policy(arguments):
    return draccus.parse(WSA1_5Config, args=["--device=cpu", *[
        f"--{key.removeprefix('policy.')}={value}" for key, value in arguments.items()
        if key.startswith("policy.") and key != "policy.type"
    ]])


@pytest.mark.parametrize(("enable_action", "action_mode"), [(None, "delta"), ("true", "abs"), ("false", "delta")])
def test_robotwin_launcher_selects_action_or_video_adaptation(tmp_path, bash, enable_action, action_mode):
    root = tmp_path / "RoboTwin"
    clean = root / "task/aloha-agilex_clean_50"
    add_dataset(clean)
    add_dataset(root / "task/aloha-agilex_randomized_500")
    env = {**os.environ, "WSA_DRY_RUN": "1", "CONDA_PREFIX": "/tmp/wsa15-conda",
           "DATA_ROOT": root.as_posix(), "INIT_CHECKPOINT_PATH": (tmp_path / "stage1").as_posix(),
           "USE_SUBTASK": "false", "LOAD_TEXT_ENCODER": "false",
           "ACTION_MODE": action_mode, "ACTION_CHUNK_SIZE": "24",
           "OUTPUT_DIR": (tmp_path / "output").as_posix(),
           "PET_NNODES": "1", "PET_NPROC_PER_NODE": "1", "PET_NODE_RANK": "0"}
    for key in ("RESUME_CONFIG", "ENABLE_ACTION", "USE_EXTERNAL_STATS", "PACKED_WRIST_ENCODE_SEPARATELY",
                "TEXT_EMBEDDING_DIR", "EXTERNAL_STATS_PATH", "ACTION_INIT_CHECKPOINT_PATH"):
        env.pop(key, None)
    if enable_action is None:
        env.pop("INIT_CHECKPOINT_PATH")
    if enable_action is not None:
        env["ENABLE_ACTION"] = enable_action
    if enable_action == "true":
        env["PACKED_WRIST_ENCODE_SEPARATELY"] = "false"
        env["ACTION_INIT_CHECKPOINT_PATH"] = "/tmp/HumanWAM/midtrained/step_010000.pt"
    script = "launch/wsa_1_5_posttrain_robotwin_clean.sh"
    extra_args = ["--policy.attention_mask=video_enhance"] if enable_action == "true" else []
    result = subprocess.run([bash, script, *extra_args], cwd=PROJECT, env=env, capture_output=True,
                            text=True, encoding="utf-8", check=True)
    command = shlex.split(result.stdout.splitlines()[-1])
    arguments = command[command.index("src/lerobot/scripts/lerobot_train.py") + 1:]
    config = draccus.parse(TrainPipelineConfig, args=["--policy.device=cpu", *arguments])
    expected_action = enable_action != "false"
    assert config.policy.enable_action == expected_action
    assert config.policy.rgb_view_mode == "multi_view_condition"
    assert config.policy.packed_wrist_encode_separately == (enable_action != "true")
    assert config.policy.num_history_frame == 0
    assert config.policy.rgb_width == config.dataset.rgb_width == 352
    assert config.policy.attention_mask == ("video_enhance" if extra_args else "causual")
    assert config.dataset.use_external_stats == expected_action
    assert not config.dataset.use_subtask
    assert config.policy.max_action_dim == config.policy.max_state_dim == 79
    if enable_action is None:
        assert config.policy.init_checkpoint_path.endswith("/midtrain-fromhumanwam/2w")
    else:
        assert config.policy.init_checkpoint_path == env["INIT_CHECKPOINT_PATH"]
    assert config.policy.action_mode == action_mode
    assert config.policy.action_init_checkpoint_path == env.get("ACTION_INIT_CHECKPOINT_PATH")
    assert config.dataset.text_embedding_dir == f"meta/wsa15-eef72-{action_mode}"
    assert config.dataset.external_stats_path.endswith(f"/clean-h24-{action_mode}/stats.json")
    assert config.dataset.repo_id == clean.as_posix() and not config.resume
    assert config.policy.future_frames == config.dataset.future_frames
    assert config.policy.use_3d_supervision and config.policy.lambda_rgb > 0
    if not expected_action:
        assert "action" not in config.policy.get_scheduler_preset().group_schedules
    env["RESUME_CONFIG"] = "/tmp/saved/train_config.json"
    result = subprocess.run([bash, script], cwd=PROJECT, env=env, capture_output=True,
                            text=True, encoding="utf-8", check=True)
    command = shlex.split(result.stdout.splitlines()[-1])
    assert "--resume=true" in command and not any(arg.startswith("--policy.") for arg in command)


@pytest.mark.parametrize("video_checkpoint, view_override, view_mode, rgb_size", [
    (None, None, "multi_view_predict", (384, 320)),
    ("/tmp/midtrained/step_010000.pt", None, "multi_view_condition", (384, 352)),
    ("/tmp/pretrained/step_040000.pt", "single_view", "single_view", (256, 352)),
])
def test_midtrain_launcher_online_human_eef_settings_and_resume(
    tmp_path, bash, video_checkpoint, view_override, view_mode, rgb_size,
):
    env = {**os.environ, "WSA_DRY_RUN": "1", "CONDA_PREFIX": "/tmp/wsa15-conda",
           "INIT_CHECKPOINT_PATH": "/tmp/stage1", "RETARGET_STATS_DIR": "/tmp/stats",
           "EMBODIMENTS": '["piper"]',
           "DATASET_REPO_ID": "/tmp/native /tmp/human /tmp/umi",
           "ACTION_MODE": "delta", "ACTION_CHUNK_SIZE": "16", "ACTION_FRAME_STRIDE": "2",
           "SCHEDULER_WARMUP_STEPS": "2000", "SCHEDULER_DECAY_STEPS": "200000",
           "SCHEDULER_DECAY_LR_RATIO": "0.1", "ACTION_SCHEDULER_WARMUP_STEPS": "0",
           "ACTION_SCHEDULER_DECAY_STEPS": "100000", "ACTION_SCHEDULER_DECAY_LR_RATIO": "0.01",
           "OUTPUT_DIR": (tmp_path / "midtrain").as_posix(),
           "TMPDIR": tmp_path.as_posix(),
           "PET_NNODES": "1", "PET_NPROC_PER_NODE": "1", "PET_NODE_RANK": "0"}
    env.pop("RESUME_CONFIG", None)
    for key in ("INIT_VIDEO_CHECKPOINT", "ACTION_INIT_CHECKPOINT_PATH", "RGB_VIEW_MODE",
                "RGB_HEIGHT", "RGB_WIDTH", "NUM_HISTORY_FRAME", "FRAME_STRIDE", "USE_SUBTASK",
                "PACKED_WRIST_ENCODE_SEPARATELY"):
        env.pop(key, None)
    if video_checkpoint:
        env.update(INIT_CHECKPOINT_PATH="null", INIT_VIDEO_CHECKPOINT=video_checkpoint,
                   ACTION_INIT_CHECKPOINT_PATH="/tmp/trained-action")
    if view_override:
        env["RGB_VIEW_MODE"] = view_override
    def run():
        result = subprocess.run([bash, "launch/wsa_1_5_midtrain.sh"], cwd=PROJECT, env=env,
                                capture_output=True, text=True, encoding="utf-8", check=True)
        return launch_arguments(result.stdout, bash)
    arguments = run()
    config = draccus.parse(TrainPipelineConfig, args=["--policy.device=cpu", *arguments])
    assert config.policy.enable_action
    assert config.policy.max_action_dim == config.policy.max_state_dim == 79
    assert config.policy.load_text_encoder and config.dataset.retarget_stats_dir == "/tmp/stats"
    assert config.dataset.embodiments == ["piper"]
    assert config.policy.action_mode == "delta"
    assert not any(arg.startswith("--dataset.action_mode") for arg in arguments)
    assert config.policy.openhuman_video_checkpoint == video_checkpoint
    assert config.policy.rgb_view_mode == view_mode
    assert not config.policy.packed_wrist_encode_separately
    assert config.policy.max_text_length == 128
    assert config.dataset.use_subtask == (video_checkpoint is None)
    assert (config.policy.rgb_height, config.policy.rgb_width) == rgb_size
    assert (config.dataset.rgb_height, config.dataset.rgb_width) == rgb_size
    if video_checkpoint:
        assert config.policy.action_init_checkpoint_path == "/tmp/trained-action"
        assert config.dataset.frame_stride == 4 and config.policy.num_history_frame == 0
        env.pop("INIT_VIDEO_CHECKPOINT")
        env.pop("ACTION_INIT_CHECKPOINT_PATH")
        defaults = draccus.parse(TrainPipelineConfig, args=["--policy.device=cpu", *run()])
        assert defaults.policy.openhuman_video_checkpoint.endswith("/human-wam/pretrained/step_040000.pt")
        assert defaults.policy.action_init_checkpoint_path.endswith("/2026_11_30_08_55_33/checkpoints/030000/pretrained_model")
    assert config.policy.action_chunk_size == 16 and config.policy.action_frame_stride == 2
    assert config.policy.future_frames == config.dataset.future_frames
    schedules = config.policy.get_scheduler_preset().group_schedules
    assert schedules["action"]["num_warmup_steps"] == 0
    assert schedules["action"]["num_decay_steps"] == 100000
    assert schedules["action"]["decay_lr"] == pytest.approx(config.policy.action_lr * 0.01)
    assert schedules["rgb"]["num_warmup_steps"] == 2000
    assert schedules["rgb"]["num_decay_steps"] == 200000
    assert schedules["rgb"]["decay_lr"] == pytest.approx(config.policy.rgb_lr * 0.1)
    env["RESUME_CONFIG"] = "/tmp/train_config.json"
    assert run() == ["--config_path=/tmp/train_config.json", "--resume=true"]


@pytest.mark.parametrize("image_augment,object_paste", [("false", "false"), ("true", "false"),
                                                       ("false", "true"), ("true", "true")])
def test_launcher_passes_independent_rgb_augmentation_switches(launch, image_augment, object_paste):
    args = launch(IMAGE_AUGMENT=image_augment, OBJECT_PASTE=object_paste,
                  IMAGE_AUGMENTATION_CONFIG="custom recipe.yaml", PET_NNODES="1", PET_NODE_RANK="0",
                  PET_NPROC_PER_NODE="1", PET_MASTER_ADDR="127.0.0.1", PET_MASTER_PORT="29500")
    assert args["dataset.image_augment"] == image_augment
    assert args["dataset.object_paste"] == object_paste
    assert args["dataset.image_augmentation_config"] == "custom recipe.yaml"
    config = draccus.parse(WSA1_5DatasetConfig, args=["--repo_id=fixture", *[
        f"--{name}={args['dataset.' + name]}"
        for name in ["image_augment", "object_paste", "image_augmentation_config"]
    ]])
    assert config.image_augment == (image_augment == "true")
    assert config.object_paste == (object_paste == "true")


@pytest.mark.parametrize("use_subtask", [None, "false", "true"])
def test_launcher_subtask_prompt_switch_matches_precompute(launch, use_subtask):
    overrides = {} if use_subtask is None else {"USE_SUBTASK": use_subtask}
    args = launch(PET_NNODES="1", PET_NODE_RANK="0", PET_NPROC_PER_NODE="1",
                  PET_MASTER_ADDR="127.0.0.1", PET_MASTER_PORT="29500", **overrides)
    assert args["dataset.use_subtask"] == (use_subtask or "true")


def test_launcher_stage1_weight_initialization_and_resume_are_separate(launch):
    env = dict(PET_NNODES="1", PET_NODE_RANK="0", PET_NPROC_PER_NODE="1",
               PET_MASTER_ADDR="127.0.0.1", PET_MASTER_PORT="29500",
               INIT_CHECKPOINT_PATH="/tmp/stage2/pretrained_model")
    args = launch(STEPS="100000", extra_args=["--policy.future_frames=32", "--dataset.future_frames=32"], **env)
    config = parse_policy(args)
    assert not config.enable_action and config.init_checkpoint_path == env["INIT_CHECKPOINT_PATH"]
    assert args["steps"] == "100000" and args.get("resume", "false") == "false"
    assert config.future_frames == int(args["dataset.future_frames"]) == 32
    args = launch(RESUME_CONFIG="/tmp/run/train_config.json", **env)
    assert args["resume"] == "true" and "policy.init_checkpoint_path" not in args


def test_launcher_preserves_assigned_defaults_and_removes_supervision_switch(launch):
    args = launch()
    config = parse_policy(args)
    assert args["num_processes"] == "1"
    assert config.lambda_3d == config.lambda_motion == 0.5
    assert config.lambda_rgb == 1
    assert [config.rgb_lr, config.motion_lr, config.goal_lr, config.heads_lr] == [1e-4] * 4
    assert (config.feature_mse_weight, config.feature_cosine_weight) == (1, 1)
    assert not config.trainable_weights_fp32 and config.load_text_encoder
    assert config.scheduler_warmup_steps == 5000
    assert config.scheduler_decay_steps == 300000
    assert config.future_frames == int(args["dataset.future_frames"]) == 8
    assert int(args["dataset.frame_stride"]) == 4
    assert config.scheduler_decay_lr_ratio == 0.1
    assert config.use_3d_supervision
    assert "policy.enable_3d_supervision" not in args
    assert not hasattr(config, "enable_3d_supervision")


def test_launcher_loss_and_decay_overrides_reach_policy(launch):
    args = launch(LAMBDA_RGB="0.7", LAMBDA_MOTION="0.3", LAMBDA_3D="0",
                  FEATURE_MSE_WEIGHT="0.4", FEATURE_COSINE_WEIGHT="0.6",
                  SCHEDULER_WARMUP_STEPS="10", SCHEDULER_DECAY_STEPS="100",
                  extra_args=["--policy.scheduler_decay_lr_ratio=0.02"])
    config = parse_policy(args)
    assert (config.lambda_rgb, config.lambda_motion, config.lambda_3d) == (0.7, 0.3, 0)
    assert (config.feature_mse_weight, config.feature_cosine_weight) == (0.4, 0.6)
    assert config.enable_3d_queries and not config.use_3d_supervision
    for schedule in config.get_scheduler_preset().group_schedules.values():
        assert schedule["num_warmup_steps"] == 10
        assert schedule["num_decay_steps"] == 100
        assert schedule["decay_lr"] == pytest.approx(schedule["peak_lr"] * 0.02)


@pytest.mark.parametrize("frames", [4, 12, 16, 32, 48])
def test_launcher_passes_same_future_frames_to_dataset_and_policy(launch, frames):
    args = launch(FUTURE_FRAMES=str(frames))
    assert int(args["dataset.future_frames"]) == frames
    assert parse_policy(args).future_frames == frames


@pytest.mark.parametrize("repos", [["."], ["one", "a/b/c"], [".", "nested/child"]])
def test_launcher_discovery_reaches_actual_metadata_paths(launch, tmp_path, monkeypatch, repos):
    root = tmp_path / "data collection"
    for repo in repos:
        add_dataset(root / repo)
    args = launch(DATA_ROOT=root.as_posix(), DATASET_REPO_ID="['.']", DATASET_REPO_IDS='["ignored"]')
    cfg = draccus.parse(TrainPipelineConfig, args=["--policy.device=cpu", *[
        f"--{key}={value}" for key, value in args.items() if key.startswith(("policy.", "dataset."))
    ]])
    assert set(parse_repo_ids(cfg.dataset.repo_id)) == set(repos)
    assert Path(cfg.dataset.root) == root
    built = []

    class FixtureDataset(SimpleNamespace):
        def __len__(self):
            return 40

    def build(config, repo_id, transforms, rank):
        path = Path(config.dataset.root) / repo_id
        assert (path / "meta/info.json").is_file()
        built.append(path.resolve())
        return FixtureDataset(repo_id=repo_id), {}, "fixture"

    monkeypatch.setattr("lerobot.datasets.factory._build_single_dataset", build)
    monkeypatch.setattr("lerobot.datasets.factory.MultiLeRobotDataset", lambda datasets, **kwargs: datasets)
    # Real metadata reads execute before the stub; no video decoding or model construction.
    make_dataset(cfg)
    assert set(built) == {(root / repo).resolve() for repo in repos}


@pytest.mark.parametrize("kind", ["missing", "empty", "incomplete", "whitespace"])
def test_discovery_errors_stop_before_launch(launch, tmp_path, kind):
    root = tmp_path / "scan"
    if kind == "empty":
        root.mkdir()
    elif kind == "incomplete":
        (root / "child/meta").mkdir(parents=True)
        (root / "child/data").mkdir()
    elif kind == "whitespace":
        add_dataset(root / "bad child")
    with pytest.raises(subprocess.CalledProcessError) as failure:
        launch(DATA_ROOT=root.as_posix())
    assert failure.value.returncode != 0
    assert not failure.value.stdout.strip()


def test_launcher_resume_uses_saved_hyperparameters(launch):
    args = launch(RESUME_CONFIG="/tmp/run/train_config.json", LAMBDA_RGB="0.7",
                  SCHEDULER_DECAY_STEPS="100")
    assert args["config_path"] == "/tmp/run/train_config.json"
    assert args["resume"] == "true"
    assert not any(key.startswith("policy.") for key in args)


def test_streaming_is_explicitly_unsupported():
    assert not WSA1_5DatasetConfig(repo_id="fixture").streaming
    with pytest.raises(ValueError, match="map-style"):
        WSA1_5DatasetConfig(repo_id="fixture", streaming=True)


@pytest.mark.parametrize("ratio", [-0.1, 1.1, float("nan"), float("inf")])
def test_decay_ratio_rejects_invalid_values(ratio):
    with pytest.raises(ValueError, match="scheduler_decay_lr_ratio"):
        WSA1_5Config(device="cpu", scheduler_decay_lr_ratio=ratio)
