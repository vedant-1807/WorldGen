"""Configuration objects shared by the pipeline, trainer, evaluator and benchmark."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any

import torch

MODEL_IDS = {
    "base": "stable-diffusion-v1-5/stable-diffusion-v1-5",
    "controlnet_canny": "lllyasviel/control_v11p_sd15_canny",
    "controlnet_depth": "lllyasviel/control_v11f1p_sd15_depth",
    "depth": "LiheYoung/depth-anything-small-hf",
    "clip": "openai/clip-vit-base-patch32",
}

CONTROL_MODES = ("none", "canny", "depth", "canny+depth")


def pick_device(preference: str = "auto") -> torch.device:
    """Return the requested device, or the best one available (cuda > mps > cpu)."""
    if preference != "auto":
        return torch.device(preference)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def pick_dtype(device: torch.device, preference: str = "auto") -> torch.dtype:
    """fp16 on accelerators, fp32 on CPU, unless overridden."""
    if preference == "float16":
        return torch.float16
    if preference == "float32":
        return torch.float32
    if preference == "bfloat16":
        return torch.bfloat16
    return torch.float32 if device.type == "cpu" else torch.float16


@dataclass
class GenerationConfig:
    """One point in the generation-configuration space the benchmark sweeps."""

    scheduler: str = "dpmpp_2m"
    num_inference_steps: int = 25
    guidance_scale: float = 7.0
    width: int = 512
    height: int = 512
    controlnet_conditioning_scale: float = 0.4  # chosen by the conditioning pilot (artifacts/benchmark/control_pilot)
    control_guidance_end: float = 1.0
    canny_scale: float | None = None  # weight of the edge ControlNet when it differs from the depth one
    lora_scale: float = 0.0  # 0 disables the adapter
    seed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LoRAConfig:
    rank: int = 8
    alpha: int = 16
    dropout: float = 0.0
    preset: str = "attention"  # "attention" or "attention+ff"

    @property
    def target_modules(self) -> list[str]:
        attention = ["to_q", "to_k", "to_v", "to_out.0"]
        if self.preset == "attention":
            return attention
        if self.preset == "attention+ff":
            return attention + ["ff.net.0.proj", "ff.net.2", "proj_in", "proj_out"]
        raise ValueError(f"unknown LoRA preset {self.preset!r}")


@dataclass
class TrainConfig:
    data_dir: str = "data/train"
    output_dir: str = "artifacts/lora"
    resolution: int = 512
    batch_size: int = 1
    gradient_accumulation: int = 4
    max_steps: int = 1000
    learning_rate: float = 1e-4
    weight_decay: float = 1e-2
    lr_warmup_steps: int = 50
    max_grad_norm: float = 1.0
    snr_gamma: float | None = 5.0  # min-SNR loss weighting; None for plain MSE
    gradient_checkpointing: bool = True
    seed: int = 0
    log_every: int = 10
    save_every: int = 250
    mlflow_experiment: str = "worldgen-lora"
    lora: LoRAConfig = field(default_factory=LoRAConfig)

    def to_flat_dict(self) -> dict[str, Any]:
        flat = asdict(self)
        lora = flat.pop("lora")
        flat.update({f"lora_{k}": v for k, v in lora.items()})
        return flat
