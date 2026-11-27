"""Fetch the model weights WorldGen uses (fp16 safetensors and configs only, about 4 GB)."""
from __future__ import annotations

from .config import MODEL_IDS

PATTERNS: dict[str, list[str]] = {
    "base": [
        "model_index.json", "scheduler/*", "tokenizer/*", "feature_extractor/*",
        "text_encoder/config.json", "text_encoder/model.fp16.safetensors",
        "unet/config.json", "unet/diffusion_pytorch_model.fp16.safetensors",
        "vae/config.json", "vae/diffusion_pytorch_model.fp16.safetensors",
    ],
    "controlnet_canny": ["config.json", "diffusion_pytorch_model.fp16.safetensors"],
    "controlnet_depth": ["config.json", "diffusion_pytorch_model.fp16.safetensors"],
    "depth": ["*.json", "model.safetensors"],
    "clip": ["*.json", "*.txt", "model.safetensors"],
}


def download(names: list[str] | None = None) -> dict[str, str]:
    from huggingface_hub import snapshot_download

    out = {}
    for name in names or list(PATTERNS):
        repo = MODEL_IDS[name]
        print(f"[{name}] {repo}", flush=True)
        out[name] = snapshot_download(repo, allow_patterns=PATTERNS[name])
        print(f"  -> {out[name]}", flush=True)
    return out
