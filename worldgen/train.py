"""LoRA fine-tuning of the Stable Diffusion UNet on captioned game-environment images.

The loop is the standard latent-diffusion objective: encode images with the frozen VAE, add
noise at a random timestep, predict the noise with the UNet (only the LoRA weights receive
gradients) and minimise the (min-SNR weighted) MSE. Everything the loop needs is passed in
explicitly so the tests can run it on tiny randomly initialised components in a second.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import MODEL_IDS, TrainConfig, pick_device
from .data import ImageCaptionDataset, collate
from .lora import add_lora, count_parameters, save_lora


@dataclass
class Components:
    unet: torch.nn.Module
    vae: torch.nn.Module
    text_encoder: torch.nn.Module | None
    tokenizer: object | None
    noise_scheduler: object


def load_components(base_model: str = MODEL_IDS["base"], device: torch.device | None = None, local_files_only: bool = False) -> Components:
    """Load the SD 1.5 UNet, VAE, text encoder, tokenizer and DDPM noise scheduler for training (fp32 UNet)."""
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer

    device = device or pick_device()
    kw = dict(local_files_only=local_files_only)
    # fp16 weights on disk; up-cast to fp32 so the LoRA optimisation is numerically sound.
    unet = UNet2DConditionModel.from_pretrained(base_model, subfolder="unet", variant="fp16", torch_dtype=torch.float16, **kw).float()
    vae = AutoencoderKL.from_pretrained(base_model, subfolder="vae", variant="fp16", torch_dtype=torch.float16, **kw).float()
    text_encoder = CLIPTextModel.from_pretrained(base_model, subfolder="text_encoder", variant="fp16", torch_dtype=torch.float16, **kw).float()
    tokenizer = CLIPTokenizer.from_pretrained(base_model, subfolder="tokenizer", **kw)
    noise_scheduler = DDPMScheduler.from_pretrained(base_model, subfolder="scheduler", **kw)
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    return Components(unet.to(device), vae.to(device), text_encoder.to(device), tokenizer, noise_scheduler)


@torch.no_grad()
def encode_prompts(tokenizer, text_encoder, captions: Sequence[str], device: torch.device) -> torch.Tensor:
    ids = tokenizer(list(captions), padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt").input_ids
    return text_encoder(ids.to(device))[0]


def min_snr_weights(noise_scheduler, timesteps: torch.Tensor, gamma: float) -> torch.Tensor:
    """Min-SNR-gamma loss weights (Hang et al., 2023) for an epsilon-prediction model."""
    alphas_cumprod = noise_scheduler.alphas_cumprod.to(timesteps.device)[timesteps]
    snr = alphas_cumprod / (1.0 - alphas_cumprod)
    return torch.clamp(snr, max=gamma) / snr


def train_step(
    unet: torch.nn.Module,
    vae: torch.nn.Module,
    noise_scheduler,
    pixel_values: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    snr_gamma: float | None = 5.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """One forward pass of the LoRA training objective; returns the scalar loss (not yet backpropagated)."""
    device = pixel_values.device
    with torch.no_grad():
        latents = vae.encode(pixel_values).latent_dist.sample(generator=generator) * vae.config.scaling_factor
    noise = torch.randn(latents.shape, generator=generator, device="cpu").to(device)
    bsz = latents.shape[0]
    timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), generator=generator, device="cpu").to(device)
    noisy = noise_scheduler.add_noise(latents, noise, timesteps)
    pred = unet(noisy, timesteps, encoder_hidden_states=encoder_hidden_states).sample
    if noise_scheduler.config.prediction_type == "v_prediction":
        target = noise_scheduler.get_velocity(latents, noise, timesteps)
    else:
        target = noise
    per_sample = F.mse_loss(pred.float(), target.float(), reduction="none").mean(dim=(1, 2, 3))
    if snr_gamma is not None:
        per_sample = per_sample * min_snr_weights(noise_scheduler, timesteps, snr_gamma)
    return per_sample.mean()


def lr_at(step: int, cfg: TrainConfig) -> float:
    """Linear warm-up then cosine decay to zero."""
    if step < cfg.lr_warmup_steps:
        return cfg.learning_rate * (step + 1) / cfg.lr_warmup_steps
    progress = (step - cfg.lr_warmup_steps) / max(1, cfg.max_steps - cfg.lr_warmup_steps)
    return cfg.learning_rate * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def train_lora(
    cfg: TrainConfig,
    components: Components | None = None,
    device: torch.device | None = None,
    log_mlflow: bool = True,
    precomputed_hidden_states: torch.Tensor | None = None,
) -> dict:
    """Run the LoRA fine-tuning loop and save the adapter to `cfg.output_dir`.

    `components` lets callers pass tiny models (tests) or already-loaded ones. When
    `precomputed_hidden_states` is given the text encoder is skipped and that tensor is
    used as the conditioning for every batch (only sensible for tests).
    """
    device = device or pick_device()
    torch.manual_seed(cfg.seed)
    comps = components or load_components(device=device)
    unet, vae, noise_scheduler = comps.unet, comps.vae, comps.noise_scheduler
    unet.to(device)
    vae.to(device)
    if comps.text_encoder is not None:
        comps.text_encoder.to(device)

    add_lora(unet, cfg.lora)
    if cfg.gradient_checkpointing and hasattr(unet, "enable_gradient_checkpointing"):
        unet.enable_gradient_checkpointing()
    report = count_parameters(unet)
    params = [p for p in unet.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay, betas=(0.9, 0.999))

    dataset = ImageCaptionDataset(cfg.data_dir, resolution=cfg.resolution)
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate, drop_last=False)

    mlflow = None
    if log_mlflow:
        import mlflow as _mlflow

        mlflow = _mlflow
        mlflow.set_experiment(cfg.mlflow_experiment)
        mlflow.start_run()
        mlflow.log_params(cfg.to_flat_dict())
        mlflow.log_params({"n_train_images": len(dataset), **{k: v for k, v in report.as_dict().items()}})

    out_dir = Path(cfg.output_dir)
    history: list[dict] = []
    step, micro, t0 = 0, 0, time.perf_counter()
    running = 0.0
    unet.train()
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed)
    done = False
    while not done:
        for batch in loader:
            pixels = batch["pixel_values"].to(device)
            if precomputed_hidden_states is not None:
                hidden = precomputed_hidden_states[: pixels.shape[0]].to(device)
            else:
                hidden = encode_prompts(comps.tokenizer, comps.text_encoder, batch["captions"], device)
            loss = train_step(unet, vae, noise_scheduler, pixels, hidden, snr_gamma=cfg.snr_gamma, generator=gen)
            (loss / cfg.gradient_accumulation).backward()
            running += float(loss.detach()) / cfg.gradient_accumulation
            micro += 1
            if micro % cfg.gradient_accumulation:
                continue
            torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
            for g in optimizer.param_groups:
                g["lr"] = lr_at(step, cfg)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step % cfg.log_every == 0 or step == cfg.max_steps:
                elapsed = time.perf_counter() - t0
                row = {"step": step, "loss": running, "lr": lr_at(step - 1, cfg), "sec_per_step": elapsed / step}
                history.append(row)
                print(f"step {step:5d}  loss {running:.4f}  lr {row['lr']:.2e}  {row['sec_per_step']:.2f}s/step", flush=True)
                if mlflow:
                    mlflow.log_metrics({"loss": running, "lr": row["lr"], "sec_per_step": row["sec_per_step"]}, step=step)
            running = 0.0
            if cfg.save_every and step % cfg.save_every == 0 and step < cfg.max_steps:
                save_lora(unet, out_dir / f"step-{step}")
            if step >= cfg.max_steps:
                done = True
                break
    unet.eval()
    weights_path = save_lora(unet, out_dir)
    summary = {
        "steps": step,
        "final_loss": history[-1]["loss"] if history else None,
        "weights": str(weights_path),
        "train_seconds": time.perf_counter() - t0,
        **report.as_dict(),
    }
    if mlflow:
        mlflow.log_artifact(str(weights_path))
        mlflow.log_metrics({"train_seconds": summary["train_seconds"]})
        mlflow.end_run()
    return {"summary": summary, "history": history}
