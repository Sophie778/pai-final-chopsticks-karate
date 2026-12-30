"""Shared SmolVLA input contract and trainable-only checkpoint format."""
import hashlib
from pathlib import Path

import numpy as np

from action4 import H

VISION_LAYERS = 2
PEAK_LR = 8e-5
VISION_RATIO = 0.1

CAMS = ("observation.images.overview", "observation.images.wrist")
STATE = "observation.state"
INPUTS = (*CAMS, STATE, "task")
BASE_SHA = "7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb"


def check_obs(obs):
    assert "observation.teacher_state" not in obs and set(obs) == set(INPUTS)
    assert obs[STATE].shape == (32,) and np.isfinite(obs[STATE]).all()
    assert isinstance(obs["task"], str)
    assert all(obs[k].shape == (224, 224, 3) and obs[k].dtype == np.uint8 for k in CAMS)


def model_config(root, device):
    from lerobot.configs import FeatureType, PolicyFeature
    from lerobot.policies.smolvla import SmolVLAConfig

    base = Path(root) / "base"
    cfg = SmolVLAConfig.from_pretrained(base)
    cfg.device = str(device)
    cfg.push_to_hub = cfg.load_vlm_weights = False
    cfg.vlm_model_name = str((Path(root)/"processor").resolve())
    cfg.input_features = {k: PolicyFeature(FeatureType.VISUAL, (3, 224, 224)) for k in CAMS}
    cfg.input_features[STATE] = PolicyFeature(FeatureType.STATE, (32,))
    cfg.output_features = {"action": PolicyFeature(FeatureType.ACTION, (26,))}
    cfg.chunk_size = cfg.n_action_steps = H
    cfg.optimizer_lr = PEAK_LR
    cfg.scheduler_decay_lr = PEAK_LR / 40
    assert cfg.n_obs_steps == 1
    assert cfg.freeze_vision_encoder and cfg.train_expert_only and cfg.train_state_proj
    return cfg


def load_cpu(root, ck):
    """Construct one model without an initial full FP32 copy or optimizer."""
    import torch
    from accelerate import init_empty_weights
    from lerobot.policies.smolvla import SmolVLAPolicy
    from safetensors import safe_open

    path = Path(root)/"base/model.safetensors"
    with path.open("rb") as f:
        if ck["base_sha"] != BASE_SHA or hashlib.file_digest(f, "sha256").hexdigest() != BASE_SHA:
            raise ValueError("unexpected SmolVLA base weights")
    cfg = model_config(root, "cpu")
    with init_empty_weights():
        model = SmolVLAPolicy(cfg)
    configure_vision(model, checkpointing=False)
    assert trainable(model).keys() == ck["weights"].keys()
    # The frozen base is stored in BF16. Widen large frozen matrices on
    # access to keep FP32 arithmetic without a second full resident model.
    class AsFloat(torch.nn.Module):
        def forward(self, x):
            return x.float()

    modules = dict(model.named_modules())
    lazy = []
    state = {}
    with safe_open(path, framework="pt", device="cpu") as base:
        assert set(base.keys()) == set(model.state_dict())
        for name in model.state_dict():
            if name in ck["weights"]:
                value = ck["weights"][name]  # mmap, no optimizer or copy
                assert value.dtype == torch.float32
            else:
                value = base.get_tensor(name)
                module = modules[name.rsplit(".", 1)[0]]
                if name.endswith(".weight") and isinstance(module, (torch.nn.Linear, torch.nn.Embedding)):
                    lazy.append(module)
                else:
                    value = value.float()
            state[name] = value
    model.load_state_dict(state, strict=True, assign=True)
    for module in lazy:
        torch.nn.utils.parametrize.register_parametrization(module, "weight", AsFloat(), unsafe=True)
    assert not any(b.is_meta for b in model.buffers())
    return model


def vision(model):
    return model.model.vlm_with_expert.get_vlm_model().vision_model


def configure_vision(model, checkpointing=True):
    assert not any(p.requires_grad for p in model.model.vlm_with_expert.vlm.parameters())
    encoder = vision(model)
    assert len(encoder.encoder.layers) >= VISION_LAYERS
    encoder.encoder.layers[-VISION_LAYERS:].requires_grad_(True)
    encoder.post_layernorm.requires_grad_(True)
    if checkpointing:
        # The input to the first unfrozen block has no gradient.
        # Prevent the Transformers text embedding hook from tracking the frozen prefix.
        encoder.main_input_name = "pixel_values"
        encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def training_mode(model):
    model.train()
    # LeRobot's train_expert_only forces the entire VLM back to eval().
    vision(model).train()
    vision(model).encoder.layers[:-VISION_LAYERS].eval()
    assert vision(model).encoder.layers[-1].gradient_checkpointing


def optimizer(model):
    groups = [[], []]
    for name, p in trainable(model).items():
        groups[int(".vision_model." in name)].append(p)
    assert all(groups)
    return model.config.get_optimizer_preset().build([
        dict(params=groups[0]), dict(params=groups[1], lr=model.config.optimizer_lr * VISION_RATIO)
    ])


def load_model(root, device):
    from lerobot.policies.smolvla import SmolVLAPolicy

    base = Path(root) / "base"
    with (base / "model.safetensors").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != BASE_SHA:
            raise ValueError("unexpected SmolVLA base weights")
    cfg = model_config(root, device)
    model = SmolVLAPolicy.from_pretrained(base, config=cfg, strict=True).float().to(device)
    return configure_vision(model)


def normalization(stats, device):
    import torch

    assert set(stats) == {STATE, "action"}
    norm = {}
    for k, d in ((STATE, 32), ("action", 26)):
        mean, std = [torch.tensor(stats[k][name], device=device, dtype=torch.float32) for name in ("mean", "std")]
        assert mean.shape == std.shape == (d,) and torch.isfinite(mean+std).all() and (std >= 0).all()
        norm[k] = mean, std.clamp_min(1e-8)
    return norm


def prepare(model, norm, rows):
    import torch
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    for row in rows:
        check_obs(row)
    assert set(model.config.input_features) == {*CAMS, STATE}
    mean, std = norm[STATE]
    tokenizer = model.model.vlm_with_expert.processor.tokenizer
    tokens = tokenizer([r["task"].rstrip()+"\n" for r in rows], padding="max_length",
                       truncation=True, max_length=model.config.tokenizer_max_length, return_tensors="pt")

    def stack(key):
        return torch.from_numpy(np.stack([r[key] for r in rows])).to(mean.device)

    x = {k: stack(k).permute(0, 3, 1, 2) for k in CAMS}
    x[STATE] = (stack(STATE)-mean)/std
    x[OBS_LANGUAGE_TOKENS] = tokens.input_ids.to(mean.device)
    x[OBS_LANGUAGE_ATTENTION_MASK] = tokens.attention_mask.bool().to(mean.device)
    assert set(x) == {*CAMS, STATE, OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK}
    return x


def trainable(model):
    return {name: p for name, p in model.named_parameters() if p.requires_grad}


def restore(model, checkpoint):
    import torch

    assert checkpoint["base_sha"] == BASE_SHA
    params = trainable(model)
    assert params.keys() == checkpoint["weights"].keys()
    with torch.no_grad():
        for name, p in params.items():
            value = checkpoint["weights"][name]
            assert value.shape == p.shape and value.dtype == p.dtype == torch.float32
            p.copy_(value)
