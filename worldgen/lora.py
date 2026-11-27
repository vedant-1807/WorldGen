"""LoRA adapters for the Stable Diffusion UNet via PEFT: injection, parameter accounting, save/load."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from peft import LoraConfig as PeftLoraConfig
from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict

from .config import LoRAConfig


@dataclass(frozen=True)
class ParameterReport:
    total: int
    trainable: int

    @property
    def trainable_fraction(self) -> float:
        return self.trainable / self.total if self.total else 0.0

    @property
    def reduction_vs_full_finetune(self) -> float:
        """Share of parameters that no longer need gradients compared with training everything."""
        return 1.0 - self.trainable_fraction

    def as_dict(self) -> dict[str, float]:
        return {
            "params_total": self.total,
            "params_trainable": self.trainable,
            "trainable_fraction": self.trainable_fraction,
            "reduction_vs_full_finetune": self.reduction_vs_full_finetune,
        }


def count_parameters(model: torch.nn.Module) -> ParameterReport:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return ParameterReport(total=total, trainable=trainable)


def add_lora(unet: torch.nn.Module, cfg: LoRAConfig, adapter_name: str = "default") -> torch.nn.Module:
    """Freeze the UNet and inject trainable LoRA matrices into the configured attention (and optionally FF) layers."""
    unet.requires_grad_(False)
    peft_cfg = PeftLoraConfig(
        r=cfg.rank,
        lora_alpha=cfg.alpha,
        lora_dropout=cfg.dropout,
        init_lora_weights="gaussian",
        target_modules=cfg.target_modules,
    )
    unet.add_adapter(peft_cfg, adapter_name=adapter_name)
    # PEFT marks the adapter weights trainable; make sure the base stays frozen and the adapter is fp32.
    for name, p in unet.named_parameters():
        if "lora_" in name:
            p.requires_grad_(True)
            if p.dtype != torch.float32:
                p.data = p.data.float()
        else:
            p.requires_grad_(False)
    return unet


def lora_state_dict(unet: torch.nn.Module) -> dict[str, torch.Tensor]:
    """The adapter weights only, in the key format `pipeline.load_lora_weights` understands."""
    from diffusers.utils import convert_state_dict_to_diffusers

    return convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))


def save_lora(unet: torch.nn.Module, directory: str | Path) -> Path:
    """Write `pytorch_lora_weights.safetensors` (the diffusers layout) into `directory`."""
    from diffusers import StableDiffusionPipeline

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    StableDiffusionPipeline.save_lora_weights(
        save_directory=str(directory),
        unet_lora_layers=lora_state_dict(unet),
        safe_serialization=True,
    )
    return directory / "pytorch_lora_weights.safetensors"


def load_lora_into_unet(unet: torch.nn.Module, state_dict: dict[str, torch.Tensor], adapter_name: str = "default") -> None:
    """Load adapter weights back into a UNet that already has the adapter injected (used in tests and resume)."""
    set_peft_model_state_dict(unet, state_dict, adapter_name=adapter_name)
