"""Synthetic checkpoint tensors and tiny modules only; no pretrained model loading."""
from copy import deepcopy
import json
from pathlib import Path

import pytest
import torch
from torch import nn

from lerobot.policies.wsa1_5.initialization import (
    LoRALinear, initialize_action_from_rgb, interpolate_wan_state, load_world_policy, read_openhuman_video_weights,
)
from lerobot.policies.wsa1_5.modeling_wsa1_5 import WSA1_5_Policy, WorldComponents, construction_dtype
from test_wsa1_5_experts import small_flow
from test_wsa1_5_policy_contract import small_config


def test_independent_openhuman_video_and_wsa_action_initialization(tmp_path, monkeypatch, caplog):
    from test_wsa1_5_action import action_config, action_policy

    module = "lerobot.policies.wsa1_5.modeling_wsa1_5"
    donor = action_policy(lambda_rgb=1.0)
    with torch.no_grad():
        for parameter in donor.action_expert.parameters():
            parameter.fill_(0.2)
        for parameter in donor.proprio_encoder.parameters():
            parameter.fill_(0.3)
    donor_dir = tmp_path / "action"
    donor.save_pretrained(donor_dir)
    wanted_wan = {name: torch.full_like(tensor, 0.5) for name, tensor in donor.flow.rgb.state_dict().items()}
    video_path, vae_path = tmp_path / "midtrained/step_010000.pt", tmp_path / "vae.pth"
    video_path.parent.mkdir()
    torch.save({"step": 10000, "mot": {**{f"mixtures.video.{name}": tensor for name, tensor in wanted_wan.items()},
                                       "mixtures.action.extra.weight": torch.ones(1)}}, video_path)
    torch.save({"model.weight": torch.ones(2, 2), "model.bias": torch.zeros(2)}, vae_path)
    monkeypatch.setattr(f"{module}.wan_video_dit_state_dict_converter",
                        lambda *args: pytest.fail("OpenHuman-WAM supplies native Wan names"))
    monkeypatch.setattr(f"{module}.initialize_action_from_rgb",
                        lambda *args: pytest.fail("Explicit Action donor must take precedence"))
    monkeypatch.setattr("lerobot.policies.wsa1_5.vendor.wan_video_vae.WanVideoVAE38",
                        lambda: nn.ModuleDict({"model": nn.Linear(2, 2)}))
    config = action_config(openhuman_video_checkpoint=str(video_path), vae_path=str(vae_path),
                           rgb_view_mode="multi_view_condition", num_history_frame=0,
                           action_init_checkpoint_path=str(donor_dir))
    caplog.set_level("INFO")
    policy = WSA1_5_Policy(config)
    assert f"OpenHuman-WAM RGB Wan DiT ({video_path}) missing=[] unexpected=[]" in caplog.text
    torch.testing.assert_close(policy.flow.rgb.state_dict(), wanted_wan)
    torch.testing.assert_close(policy.action_expert.state_dict(), donor.action_expert.state_dict())
    torch.testing.assert_close(policy.proprio_encoder.state_dict(), donor.proprio_encoder.state_dict())


def test_openhuman_checkpoint_rejects_missing_video(tmp_path):
    path = tmp_path / "video.pt"
    torch.save({"mot": {"mixtures.action.weight": torch.ones(1)}}, path)
    with pytest.raises(ValueError, match="has no mot/mixtures.video"):
        read_openhuman_video_weights(path)


def test_wsa_action_directory_overrides_full_checkpoint(tmp_path):
    from dataclasses import replace
    from test_wsa1_5_action import action_policy

    base = action_policy(lambda_rgb=1.0)
    donor = deepcopy(base)
    with torch.no_grad():
        donor.action_expert.head.weight.fill_(0.5)
        donor.proprio_encoder.weight.fill_(0.7)
        donor.flow.rgb.patch_embedding.weight.fill_(0.9)
    base.save_pretrained(tmp_path / "base")
    donor.save_pretrained(tmp_path / "action")
    config = replace(base.config, init_checkpoint_path=str(tmp_path / "base"),
                     action_init_checkpoint_path=str(tmp_path / "action"))
    components = deepcopy(WorldComponents(base.flow, base.future_3d, base.vae))
    policy = WSA1_5_Policy(config, components=components)
    torch.testing.assert_close(policy.action_expert.state_dict(), donor.action_expert.state_dict())
    torch.testing.assert_close(policy.proprio_encoder.state_dict(), donor.proprio_encoder.state_dict())
    torch.testing.assert_close(policy.flow.rgb.state_dict(), base.flow.rgb.state_dict())


@pytest.mark.parametrize("damage", [None, "missing", "shape"])
def test_openhuman_action_replaces_only_wsa_action_backbone(tmp_path, damage):
    from dataclasses import replace
    from test_wsa1_5_action import action_policy

    base = action_policy(lambda_rgb=1.0)
    with torch.no_grad():
        for parameter in base.parameters():
            parameter.fill_(0.2)
    base.save_pretrained(tmp_path / "wsa")
    action_state = base.action_expert.state_dict()
    action = {f"mixtures.action.{key}": torch.full_like(value, 0.5) for key, value in action_state.items()
              if not key.startswith(("action_encoder.", "head."))}
    action["mixtures.action.action_encoder.weight"] = torch.ones(base.config.action_hidden_dim, 16)
    action["mixtures.action.head.weight"] = torch.ones(16, base.config.action_hidden_dim)
    key = "mixtures.action.blocks.0.ffn.0.weight"
    if damage == "missing":
        del action[key]
    elif damage == "shape":
        action[key] = action[key][:1]
    path = tmp_path / "step_010000.pt"
    torch.save({"mot": {**action, "mixtures.video.extra.weight": torch.ones(1)},
                "proprio_encoder": {"weight": torch.ones(base.config.text_dim, 16)}}, path)
    config = replace(base.config, init_checkpoint_path=str(tmp_path / "wsa"),
                     action_init_checkpoint_path=str(path))
    components = WorldComponents(base.flow, base.future_3d, base.vae)
    if damage:
        with pytest.raises(RuntimeError, match="OpenHuman-WAM Action backbone"):
            WSA1_5_Policy(config, components=deepcopy(components))
        return

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20)
        fresh = WSA1_5_Policy(config, components=deepcopy(components), initialize_pretrained=False)
        torch.manual_seed(20)
        adapted = WSA1_5_Policy(config, components=deepcopy(components))
    for key, tensor in adapted.state_dict().items():
        if key.startswith(("action_expert.action_encoder.", "action_expert.head.", "proprio_encoder.")):
            expected = fresh.state_dict()[key]
        elif key.startswith("action_expert."):
            expected = action["mixtures.action." + key.removeprefix("action_expert.")]
        else:
            expected = base.state_dict()[key]
        torch.testing.assert_close(tensor, expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_action_wan_backbone_transfers_all_keys_and_keeps_new_io(dtype):
    from lerobot.policies.wsa1_5.experts import ActionExpert
    from test_wsa1_5_action import action_config, action_policy

    with construction_dtype(dtype):
        action = ActionExpert(action_config())
    before = {key: value.clone() for key, value in action.state_dict().items()}
    source = action_policy(enable_action=False, lambda_rgb=1).flow.rgb.state_dict()
    source = {key: torch.linspace(-1, 1, value.numel()).reshape(value.shape).to(dtype)
              for key, value in source.items()}
    initialize_action_from_rgb(action, source)
    backbone = {key: value for key, value in before.items() if not key.startswith(("action_encoder.", "head."))}
    expected, _ = interpolate_wan_state(source, backbone, apply_alpha_scaling=True)
    for key, value in action.state_dict().items():
        torch.testing.assert_close(value, expected.get(key, before[key]), atol=0, rtol=0)

    # Independently check both width axes and the WSA-L last-axis Alpha Scaling.
    key = "blocks.0.ffn.0.weight"
    reference = source[key].float()
    reference = torch.nn.functional.interpolate(reference.T[:, None], size=24, mode="linear", align_corners=True)[:, 0].T
    reference = torch.nn.functional.interpolate(reference[:, None], size=12, mode="linear", align_corners=True)[:, 0]
    reference = (reference.to(dtype).float() * (16 / 12) ** 0.5).to(dtype)
    torch.testing.assert_close(action.state_dict()[key], reference, atol=0, rtol=0)


@pytest.mark.parametrize("damage", ["missing", "nonfinite", "head_geometry"])
def test_action_wan_backbone_rejects_incomplete_source(damage):
    from lerobot.policies.wsa1_5.experts import ActionExpert
    from test_wsa1_5_action import action_config, action_policy

    action = ActionExpert(action_config())
    source = action_policy(enable_action=False, lambda_rgb=1).flow.rgb.state_dict()
    key = "blocks.0.self_attn.q.weight"
    if damage == "missing":
        del source[key]
    elif damage == "nonfinite":
        source[key] = torch.full_like(source[key], float("nan"))
    else:
        source[key] = source[key][:1]
    before = {key: value.clone() for key, value in action.state_dict().items()}
    with pytest.raises((ValueError, RuntimeError), match="Incomplete Action|non-finite|geometry mismatch"):
        initialize_action_from_rgb(action, source)
    for key, value in action.state_dict().items():
        torch.testing.assert_close(value, before[key], atol=0, rtol=0)


@pytest.mark.parametrize("from_stage1", [False, True])
@pytest.mark.parametrize("mode", ["full", "frozen", "lora"])
def test_action_constructor_uses_loaded_rgb_and_preserves_checkpoint_on_reload(tmp_path, monkeypatch, from_stage1, mode):
    from test_wsa1_5_action import action_config, action_policy

    stage1 = action_policy(enable_action=False, lambda_rgb=1)
    wan_state = {key: torch.full_like(value, 0.25) for key, value in stage1.flow.rgb.state_dict().items()}
    with torch.no_grad():
        for parameter in stage1.flow.rgb.parameters():
            parameter.fill_(2.0)
    stage1.save_pretrained(tmp_path / "stage1")
    building = True

    def components(self, initialize):
        assert initialize == (building and not from_stage1)
        result = deepcopy(WorldComponents(stage1.flow, stage1.future_3d, stage1.vae))
        if initialize:
            result.flow.rgb.load_state_dict(wan_state, strict=True)
        else:
            with torch.no_grad():
                for parameter in result.flow.rgb.parameters():
                    parameter.fill_(-0.75)
        return result

    monkeypatch.setattr(WSA1_5_Policy, "_build_components", components)
    monkeypatch.setattr("lerobot.policies.wsa1_5.modeling_wsa1_5.read_checkpoint",
                        lambda path: pytest.fail("Stage-1 transfer and full reload must not read original Wan assets"))
    config = action_config(init_checkpoint_path=str(tmp_path / "stage1") if from_stage1 else None,
                           wan_model_path="", rgb_finetune_mode=mode, rgb_lora_rank=2)
    policy = WSA1_5_Policy(config)
    action_state = policy.action_expert.state_dict()
    backbone = {key: value for key, value in action_state.items() if not key.startswith(("action_encoder.", "head."))}
    source = stage1.flow.rgb.state_dict() if from_stage1 else wan_state
    expected, _ = interpolate_wan_state(source, backbone, apply_alpha_scaling=True)
    for key, value in expected.items():
        torch.testing.assert_close(action_state[key], value, atol=0, rtol=0)
    torch.testing.assert_close(policy.flow.rgb.patch_embedding.weight,
                               torch.full_like(policy.flow.rgb.patch_embedding.weight, 2.0 if from_stage1 else 0.25))

    # A trained Action must be restored verbatim, without original Wan or Stage-1 assets.
    with torch.no_grad():
        policy.action_expert.blocks[0].ffn[0].weight.fill_(3.0)
    policy.save_pretrained(tmp_path / "stage2")
    building = False
    monkeypatch.setattr("lerobot.policies.wsa1_5.modeling_wsa1_5.read_checkpoint",
                        lambda path: pytest.fail("Full checkpoint loading must not read Wan assets"))
    restored = WSA1_5_Policy.from_pretrained(tmp_path / "stage2")
    for key, value in policy.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[key], value, atol=0, rtol=0)


def test_action_rejects_invalid_stage1_before_initializing_action(tmp_path, monkeypatch):
    from safetensors.torch import save_file
    from test_wsa1_5_action import action_config, action_policy

    (tmp_path / "config.json").write_text(json.dumps({"enable_action": False}), encoding="utf-8")
    save_file({}, tmp_path / "model.safetensors")
    monkeypatch.setattr("lerobot.policies.wsa1_5.modeling_wsa1_5.initialize_action_from_rgb",
                        lambda *args: pytest.fail("Validate Stage-1 before transferring its weights"))
    template = action_policy(enable_action=False, lambda_rgb=1)
    with pytest.raises(ValueError, match="Stage-1 initialization mismatch"):
        WSA1_5_Policy(action_config(init_checkpoint_path=str(tmp_path)),
                      components=WorldComponents(template.flow, template.future_3d, template.vae))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("key,source_shape,target_shape,alpha", [
    ("blocks.0.self_attn.q.weight", (8, 16), (8, 4), 2.0),
    ("blocks.0.self_attn.k.weight", (8, 16), (8, 4), 2.0),
    ("blocks.0.self_attn.v.weight", (8, 16), (8, 4), 2.0),
    ("blocks.0.self_attn.q.weight", (8, 4), (8, 16), 0.5),
    ("blocks.0.self_attn.o.weight", (16, 8), (4, 8), 1.0),
    ("blocks.0.ffn.0.weight", (32, 16), (12, 4), 2.0),
    ("blocks.0.ffn.2.weight", (16, 32), (4, 12), (32 / 12) ** 0.5),
    ("time_embedding.0.weight", (16, 8), (4, 8), 1.0),
    ("time_embedding.2.weight", (16, 16), (4, 4), 2.0),
    ("time_projection.1.weight", (96, 16), (24, 4), 2.0),
    ("blocks.0.modulation", (1, 6, 16), (1, 6, 4), 2.0),
    ("blocks.0.ffn.0.bias", (32,), (12,), 1.0),
    ("blocks.0.self_attn.norm_q.weight", (8,), (8,), 1.0),
    ("blocks.0.self_attn.q.weight", (8, 16), (8, 16), 1.0),
])
def test_wsa_alpha_scaling_uses_last_axis_only(dtype, key, source_shape, target_shape, alpha):
    source = {key: torch.full(source_shape, 1.25, dtype=dtype)}
    target = {key: torch.zeros(target_shape, dtype=dtype)}
    converted, rules = interpolate_wan_state(source, target, apply_alpha_scaling=True)
    expected = (torch.full(target_shape, 1.25) * alpha).to(dtype)
    torch.testing.assert_close(converted[key], expected, atol=0, rtol=0)
    assert ("alpha scaling" in rules[key]) == (alpha != 1)
    assert torch.equal(source[key], torch.full(source_shape, 1.25, dtype=dtype))


def test_alpha_scaling_preserves_six_modulation_groups_and_target_dtype():
    groups = torch.arange(1, 7, dtype=torch.float32)
    source = {"time_projection.1.weight": groups[:, None, None].expand(6, 16, 16).reshape(96, 16),
              "time_projection.1.bias": groups.repeat_interleave(16),
              "blocks.0.modulation": groups[None, :, None].expand(1, 6, 16)}
    target = {"time_projection.1.weight": torch.zeros(24, 4, dtype=torch.bfloat16),
              "time_projection.1.bias": torch.zeros(24, dtype=torch.bfloat16),
              "blocks.0.modulation": torch.zeros(1, 6, 4, dtype=torch.bfloat16)}
    converted, _ = interpolate_wan_state(source, target, apply_alpha_scaling=True)
    torch.testing.assert_close(converted["time_projection.1.weight"].float().reshape(6, 4, 4),
                               (groups * 2)[:, None, None].expand(6, 4, 4), atol=0, rtol=0)
    torch.testing.assert_close(converted["blocks.0.modulation"].float(),
                               (groups * 2)[None, :, None].expand(1, 6, 4), atol=0, rtol=0)
    torch.testing.assert_close(converted["time_projection.1.bias"].reshape(6, 4),
                               groups[:, None].expand(6, 4), check_dtype=False, atol=0, rtol=0)
    assert converted["time_projection.1.weight"].dtype == torch.bfloat16
    assert converted["blocks.0.modulation"].dtype == torch.bfloat16


@pytest.mark.parametrize("initialization", ["wan_width_interpolation", "random"])
def test_policy_enables_alpha_for_3d_wan_transfer_only(tmp_path, monkeypatch, initialization):
    module = "lerobot.policies.wsa1_5.modeling_wsa1_5"
    source = small_flow().rgb.state_dict()
    wan_path, vae_path = tmp_path / "synthetic_wan", tmp_path / "synthetic_vae"
    wan_path.touch()
    vae_path.touch()

    def read_synthetic(path):
        if Path(path) == wan_path:
            return source
        assert Path(path) == vae_path
        return {"model.weight": torch.ones(2, 2), "model.bias": torch.zeros(2)}

    calls = []

    def interpolate(source_state, target, *, apply_alpha_scaling=False):
        calls.append((apply_alpha_scaling, set(target)))
        return interpolate_wan_state(source_state, target, apply_alpha_scaling=apply_alpha_scaling)

    monkeypatch.setattr(f"{module}.read_checkpoint", read_synthetic)
    monkeypatch.setattr(f"{module}.wan_video_dit_state_dict_converter", lambda state: state)
    monkeypatch.setattr(f"{module}.interpolate_wan_state", interpolate)
    monkeypatch.setattr("lerobot.policies.wsa1_5.vendor.wan_video_vae.WanVideoVAE38",
                        lambda: nn.ModuleDict({"model": nn.Linear(2, 2)}))
    config = small_config(wan_model_path=str(wan_path), vae_path=str(vae_path), goal_initialization=initialization)
    policy = WSA1_5_Policy(config)
    assert [enabled for enabled, _ in calls] == ([False, True] if initialization == "wan_width_interpolation" else [False])
    if initialization == "wan_width_interpolation":
        assert not any(key.startswith("feature_heads.") for key in calls[1][1])
        key = "blocks.0.self_attn.q.weight"
        shape = policy.future_3d.state_dict()[key].shape
        expected = torch.nn.functional.interpolate(source[key][:, None], size=shape[-1],
                                                     mode="linear", align_corners=True)[:, 0]
        expected *= (config.rgb_hidden_dim / config.goal_hidden_dim) ** 0.5
        torch.testing.assert_close(policy.future_3d.state_dict()[key], expected, atol=0, rtol=0)

    # The full-checkpoint construction path must never transfer/scale weights again.
    monkeypatch.setattr(f"{module}.read_checkpoint", lambda path: pytest.fail("Resume must not read Wan assets"))
    restored = WSA1_5_Policy(config, initialize_pretrained=False)
    restored.load_state_dict(policy.state_dict(), strict=True)
    assert len(calls) == (2 if initialization == "wan_width_interpolation" else 1)
    for key, value in policy.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[key], value, atol=0, rtol=0)


@pytest.mark.parametrize("mode", ["full", "frozen", "lora"])
def test_stage2_to_stage1_constructor_transfers_world_and_merges_lora(tmp_path, monkeypatch, caplog, mode):
    from dataclasses import replace
    from test_wsa1_5_action import action_policy

    source = action_policy(enable_motion=True, rgb_finetune_mode=mode, rgb_lora_rank=2, lambda_rgb=1)
    source.vae.register_buffer("checkpoint_marker", torch.tensor([3.0]))
    with torch.no_grad():
        for layer in source.flow.rgb.modules():
            if isinstance(layer, LoRALinear):
                layer.lora_b.fill_(0.025)
    source.eval().save_pretrained(tmp_path)
    template = action_policy(enable_action=False, enable_motion=True, lambda_rgb=1)
    template.vae.register_buffer("checkpoint_marker", torch.zeros(1))

    def components(self, initialize):
        assert not initialize, "Weight initialization must not reload the original Wan/VAE assets"
        return deepcopy(WorldComponents(template.flow, template.future_3d, template.vae))

    monkeypatch.setattr(WSA1_5_Policy, "_build_components", components)
    caplog.set_level("INFO")
    config = replace(template.config, init_checkpoint_path=str(tmp_path))
    restored = WSA1_5_Policy(config)
    assert restored.action_expert is None
    assert not any("lora_" in key or key.startswith("action_expert.") for key in restored.state_dict())
    for key, value in source.state_dict().items():
        if key.startswith(("action_expert.", "proprio_encoder.")) or ".lora_" in key:
            continue
        if key.endswith(".weight"):
            layer = source.get_submodule(key.removesuffix(".weight"))
            if isinstance(layer, LoRALinear):
                value = value + (layer.lora_b @ layer.lora_a) * layer.scale
        torch.testing.assert_close(restored.state_dict()[key], value, atol=0, rtol=0)
    probe = torch.randn(2, 16)
    torch.testing.assert_close(restored.flow.rgb.blocks[0].self_attn.q(probe),
                               source.flow.rgb.blocks[0].self_attn.q(probe))
    assert restored.flow.rgb.patch_embedding.weight.requires_grad
    assert "omitted_action=" in caplog.text and "optimizer/scheduler/RNG/step start fresh" in caplog.text

    # A full reload must remain independent of the initialization checkpoint.
    config.init_checkpoint_path = "unavailable/stage2"
    restored.save_pretrained(tmp_path / "recovered")
    reloaded = WSA1_5_Policy.from_pretrained(tmp_path / "recovered")
    for key, value in restored.state_dict().items():
        torch.testing.assert_close(reloaded.state_dict()[key], value, atol=0, rtol=0)


@pytest.mark.parametrize("source_online,target_online", [(False, True), (True, False), (True, True), (False, False)])
def test_stage2_to_stage1_frozen_text_encoder(tmp_path, source_online, target_online):
    from test_wsa1_5_action import action_policy

    source = action_policy(load_text_encoder=source_online)
    original_text = nn.Linear(8, 8).eval().requires_grad_(False)
    if source_online:
        source.text_encoder = original_text
    source.save_pretrained(tmp_path)
    original_path = tmp_path / "original_umt5.pth"
    torch.save(original_text.state_dict(), original_path)
    target = action_policy(enable_action=False, lambda_rgb=1, load_text_encoder=target_online,
                           text_encoder_path=str(original_path))
    if target_online:
        target.text_encoder = nn.Linear(8, 8).eval().requires_grad_(False)
    report = load_world_policy(target, tmp_path)
    assert not report.missing_keys and not report.unexpected_keys
    if target_online:
        for key, value in original_text.state_dict().items():
            torch.testing.assert_close(target.text_encoder.state_dict()[key], value, atol=0, rtol=0)


@pytest.mark.parametrize("damage", ["missing_world", "extra_world", "shape", "nonfinite",
                                   "missing_lora", "extra_lora", "lora_shape", "lora_nonfinite",
                                   "missing_all_lora", "undeclared_text", "missing_declared_text"])
def test_stage2_to_stage1_rejects_incomplete_or_invalid_world(tmp_path, damage):
    from safetensors.torch import save_file
    from test_wsa1_5_action import action_policy

    source = action_policy(rgb_finetune_mode="lora", rgb_lora_rank=2,
                           load_text_encoder=damage == "missing_declared_text")
    if source.config.load_text_encoder:
        source.text_encoder = nn.Linear(8, 8)
    source.save_pretrained(tmp_path)
    state = dict(source.state_dict())
    world_key = "flow.rgb.patch_embedding.weight"
    lora_key = "flow.rgb.blocks.0.self_attn.q.lora_a"
    if damage == "missing_world":
        del state[world_key]
    elif damage == "extra_world":
        state["flow.rgb.stray.weight"] = torch.zeros(1)
    elif damage in {"shape", "lora_shape"}:
        key = lora_key if damage == "lora_shape" else world_key
        state[key] = state[key][:1]
    elif damage in {"nonfinite", "lora_nonfinite"}:
        state[lora_key if damage == "lora_nonfinite" else world_key].flatten()[0] = float("nan")
    elif damage == "missing_lora":
        del state[lora_key]
    elif damage == "extra_lora":
        state["flow.rgb.stray.lora_a"] = torch.zeros(1)
    elif damage == "missing_all_lora":
        state = {key: value for key, value in state.items() if ".lora_" not in key}
    elif damage == "undeclared_text":
        state["text_encoder.weight"] = torch.zeros(8, 8)
    else:
        del state["text_encoder.weight"]
    save_file(state, tmp_path / "model.safetensors")
    target = action_policy(enable_action=False, lambda_rgb=1, load_text_encoder=source.config.load_text_encoder)
    if target.config.load_text_encoder:
        target.text_encoder = nn.Linear(8, 8)
    before = target.flow.rgb.patch_embedding.weight.detach().clone()
    with pytest.raises((ValueError, RuntimeError), match="mismatch|Incomplete|finite|undeclared"):
        load_world_policy(target, tmp_path)
    torch.testing.assert_close(target.flow.rgb.patch_embedding.weight, before, atol=0, rtol=0)


def test_stage2_to_stage1_offline_source_requires_original_umt5(tmp_path):
    from test_wsa1_5_action import action_policy

    action_policy().save_pretrained(tmp_path)
    target = action_policy(enable_action=False, lambda_rgb=1, load_text_encoder=True)
    target.text_encoder = nn.Linear(8, 8)
    with pytest.raises(ValueError, match="text_encoder_path"):
        load_world_policy(target, tmp_path)
