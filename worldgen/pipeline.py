"""The generation pipeline: Stable Diffusion 1.5 with optional ControlNet(s) and a LoRA adapter."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import torch
from PIL import Image

from .config import CONTROL_MODES, MODEL_IDS, GenerationConfig, pick_device, pick_dtype

SCHEDULERS: dict[str, tuple[str, dict]] = {
    "ddim": ("DDIMScheduler", {}),
    "pndm": ("PNDMScheduler", {}),
    "lms": ("LMSDiscreteScheduler", {}),
    "euler": ("EulerDiscreteScheduler", {}),
    "euler_a": ("EulerAncestralDiscreteScheduler", {}),
    "dpmpp_2m": ("DPMSolverMultistepScheduler", {"algorithm_type": "dpmsolver++", "solver_order": 2}),
    "dpmpp_2m_karras": ("DPMSolverMultistepScheduler", {"algorithm_type": "dpmsolver++", "solver_order": 2, "use_karras_sigmas": True}),
    "dpmpp_sde_karras": ("DPMSolverSDEScheduler", {"use_karras_sigmas": True}),
    "unipc": ("UniPCMultistepScheduler", {}),
}


def make_scheduler(name: str, config):
    """Instantiate a named scheduler from an existing scheduler config."""
    import diffusers

    if name not in SCHEDULERS:
        raise KeyError(f"unknown scheduler {name!r}; choose from {sorted(SCHEDULERS)}")
    cls_name, kwargs = SCHEDULERS[name]
    return getattr(diffusers, cls_name).from_config(config, **kwargs)


@dataclass
class GenerationResult:
    images: list[Image.Image]
    latency_s: float
    config: GenerationConfig
    prompt: str
    control_mode: str
    seconds_per_image: float = field(init=False)

    def __post_init__(self):
        self.seconds_per_image = self.latency_s / max(1, len(self.images))


class WorldGenPipeline:
    """Loads the models once and generates game-environment images from text plus edge/depth control images.

    `control_mode` chooses which ControlNets are active: "none" (plain txt2img), "canny",
    "depth" or "canny+depth" (MultiControlNet). The LoRA adapter, when loaded, is toggled per
    call through `GenerationConfig.lora_scale`.
    """

    def __init__(
        self,
        base_model: str = MODEL_IDS["base"],
        controlnets: dict[str, str] | None = None,
        device: str = "auto",
        dtype: str = "auto",
        local_files_only: bool = False,
    ):
        from diffusers import ControlNetModel, StableDiffusionControlNetPipeline, StableDiffusionPipeline

        self.device = pick_device(device)
        self.dtype = pick_dtype(self.device, dtype)
        variant = "fp16" if self.dtype == torch.float16 else None
        common = dict(torch_dtype=self.dtype, local_files_only=local_files_only)
        controlnets = controlnets if controlnets is not None else {
            "canny": MODEL_IDS["controlnet_canny"],
            "depth": MODEL_IDS["controlnet_depth"],
        }
        self.controlnets = {
            name: ControlNetModel.from_pretrained(repo, variant=variant, **common) for name, repo in controlnets.items()
        }
        self.txt2img = StableDiffusionPipeline.from_pretrained(
            base_model, variant=variant, safety_checker=None, requires_safety_checker=False, **common
        )
        # One ControlNet pipeline sharing the base components; the active controlnet is swapped per call.
        first = next(iter(self.controlnets.values())) if self.controlnets else None
        self.control_pipe = (
            StableDiffusionControlNetPipeline(
                vae=self.txt2img.vae,
                text_encoder=self.txt2img.text_encoder,
                tokenizer=self.txt2img.tokenizer,
                unet=self.txt2img.unet,
                controlnet=first,
                scheduler=self.txt2img.scheduler,
                safety_checker=None,
                feature_extractor=self.txt2img.feature_extractor,
                requires_safety_checker=False,
            )
            if first is not None
            else None
        )
        for pipe in self._pipes():
            pipe.to(self.device)
            pipe.set_progress_bar_config(disable=True)
            if self.device.type == "mps":
                pipe.enable_attention_slicing()
        for cn in self.controlnets.values():
            cn.to(self.device)
        self._scheduler_name = None
        self._lora_loaded = False

    def _pipes(self):
        return [p for p in (self.txt2img, self.control_pipe) if p is not None]

    # -- configuration ---------------------------------------------------------------

    def set_scheduler(self, name: str) -> None:
        if name == self._scheduler_name:
            return
        sched = make_scheduler(name, self.txt2img.scheduler.config)
        for pipe in self._pipes():
            pipe.scheduler = sched
        self._scheduler_name = name

    def load_lora(self, path: str | Path, adapter_name: str = "worldgen") -> None:
        """Load a `pytorch_lora_weights.safetensors` adapter into the shared UNet."""
        self.txt2img.load_lora_weights(str(path), adapter_name=adapter_name)
        self._lora_name = adapter_name
        self._lora_loaded = True

    def _apply_lora_scale(self, scale: float) -> None:
        if not self._lora_loaded:
            return
        if scale <= 0:
            self.txt2img.disable_lora()
        else:
            self.txt2img.enable_lora()
            self.txt2img.set_adapters([self._lora_name], adapter_weights=[scale])

    # -- generation ------------------------------------------------------------------

    def _controlnet_for(self, mode: str):
        from diffusers import MultiControlNetModel

        names = [m for m in ("canny", "depth") if m in mode]
        missing = [n for n in names if n not in self.controlnets]
        if missing:
            raise KeyError(f"controlnet(s) {missing} not loaded")
        if len(names) == 1:
            return self.controlnets[names[0]]
        return MultiControlNetModel([self.controlnets[n] for n in names])

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        cfg: GenerationConfig | None = None,
        negative_prompt: str = "",
        control_images: Sequence[Image.Image] | None = None,
        control_mode: str = "none",
        num_images: int = 1,
    ) -> GenerationResult:
        cfg = cfg or GenerationConfig()
        if control_mode not in CONTROL_MODES:
            raise ValueError(f"control_mode must be one of {CONTROL_MODES}")
        self.set_scheduler(cfg.scheduler)
        self._apply_lora_scale(cfg.lora_scale)
        generator = torch.Generator(device="cpu").manual_seed(cfg.seed)
        kwargs = dict(
            prompt=prompt,
            negative_prompt=negative_prompt or None,
            num_inference_steps=cfg.num_inference_steps,
            guidance_scale=cfg.guidance_scale,
            width=cfg.width,
            height=cfg.height,
            num_images_per_prompt=num_images,
            generator=generator,
        )
        if self.device.type == "mps":
            torch.mps.synchronize()
        t0 = time.perf_counter()
        if control_mode == "none" or not control_images:
            out = self.txt2img(**kwargs)
        else:
            if self.control_pipe is None:
                raise RuntimeError("no ControlNet loaded")
            n_expected = control_mode.count("+") + 1
            if len(control_images) != n_expected:
                raise ValueError(f"{control_mode} needs {n_expected} control image(s), got {len(control_images)}")
            self.control_pipe.controlnet = self._controlnet_for(control_mode)
            imgs = list(control_images) if n_expected > 1 else control_images[0]
            canny_scale = cfg.controlnet_conditioning_scale if cfg.canny_scale is None else cfg.canny_scale
            per_mode = {"canny": canny_scale, "depth": cfg.controlnet_conditioning_scale}
            names = [m for m in ("canny", "depth") if m in control_mode]
            scales = [per_mode[m] for m in names] if n_expected > 1 else per_mode[names[0]]
            out = self.control_pipe(
                image=imgs,
                controlnet_conditioning_scale=scales,
                control_guidance_end=cfg.control_guidance_end,
                **kwargs,
            )
        if self.device.type == "mps":
            torch.mps.synchronize()
        latency = time.perf_counter() - t0
        return GenerationResult(images=list(out.images), latency_s=latency, config=cfg, prompt=prompt, control_mode=control_mode)
