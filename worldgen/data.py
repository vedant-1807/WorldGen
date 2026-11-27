"""Image/caption datasets for LoRA fine-tuning, plus procedural layout sketches for conditioning demos."""
from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .prompts import SCENE_CATEGORIES, caption_for

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


def read_captions(directory: Path) -> dict[str, str]:
    """Captions come from `captions.jsonl` ({"file": ..., "text": ...} per line) or sidecar `<stem>.txt` files."""
    captions: dict[str, str] = {}
    jsonl = directory / "captions.jsonl"
    if jsonl.exists():
        for line in jsonl.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                captions[row["file"]] = row["text"]
    for txt in directory.glob("*.txt"):
        for suffix in IMAGE_SUFFIXES:
            if (directory / (txt.stem + suffix)).exists():
                captions.setdefault(txt.stem + suffix, txt.read_text().strip())
    return captions


def write_captions(directory: Path, captions: dict[str, str]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "captions.jsonl"
    with path.open("w") as f:
        for file, text in captions.items():
            f.write(json.dumps({"file": file, "text": text}) + "\n")
    return path


class ImageCaptionDataset(Dataset):
    """Square-cropped, resized, [-1, 1]-normalised images with their captions."""

    def __init__(self, directory: str | Path, resolution: int = 512, random_flip: bool = True):
        self.directory = Path(directory)
        self.resolution = resolution
        self.random_flip = random_flip
        captions = read_captions(self.directory)
        self.items = sorted(
            (p, captions[p.name]) for p in self.directory.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES and p.name in captions
        )
        if not self.items:
            raise FileNotFoundError(f"no captioned images in {self.directory}")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        path, caption = self.items[idx]
        img = Image.open(path).convert("RGB")
        w, h = img.size
        side = min(w, h)
        left, top = (w - side) // 2, (h - side) // 2
        img = img.crop((left, top, left + side, top + side)).resize((self.resolution, self.resolution), Image.BICUBIC)
        arr = np.asarray(img, dtype=np.float32) / 127.5 - 1.0
        if self.random_flip and random.random() < 0.5:
            arr = arr[:, ::-1]
        pixels = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1)
        return {"pixel_values": pixels, "caption": caption, "file": path.name}


def collate(batch: list[dict]) -> dict:
    return {
        "pixel_values": torch.stack([b["pixel_values"] for b in batch]),
        "captions": [b["caption"] for b in batch],
        "files": [b["file"] for b in batch],
    }


# --------------------------------------------------------------------------------------
# Procedural layouts: coarse scene sketches whose edges and depth drive ControlNet.
# They give the conditioning demo and the tests a source that needs no downloads.
# --------------------------------------------------------------------------------------

def _gradient(size: int, top: tuple[int, int, int], bottom: tuple[int, int, int]) -> np.ndarray:
    t = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None, None]
    col = (1 - t) * np.array(top, np.float32) + t * np.array(bottom, np.float32)
    return np.repeat(col, size, axis=1).astype(np.uint8)


def procedural_layout(category: str, size: int = 512, seed: int = 0) -> Image.Image:
    """A blocky sketch of the scene's large-scale structure: horizon, ground plane and a few silhouettes.

    The sketch is deliberately crude. ControlNet reads its edges and depth as layout
    constraints and Stable Diffusion fills in everything else.
    """
    rng = np.random.default_rng(seed)
    sky, ground = {
        "medieval_castle": ((150, 180, 220), (90, 110, 70)),
        "enchanted_forest": ((40, 70, 60), (20, 40, 25)),
        "desert_ruins": ((235, 200, 140), (210, 170, 100)),
        "snowy_mountain_village": ((200, 215, 235), (235, 240, 245)),
        "cyberpunk_street": ((20, 15, 40), (30, 25, 45)),
        "sci_fi_space_station": ((25, 30, 45), (40, 45, 60)),
        "underwater_city": ((20, 80, 140), (10, 40, 80)),
        "volcanic_wasteland": ((60, 30, 30), (40, 30, 30)),
        "floating_sky_islands": ((140, 190, 240), (200, 220, 245)),
        "haunted_graveyard": ((70, 70, 90), (40, 50, 40)),
        "tropical_beach_cove": ((120, 190, 240), (230, 215, 170)),
        "dwarven_mine": ((30, 20, 15), (50, 35, 25)),
    }.get(category, ((128, 128, 128), (90, 90, 90)))
    img = _gradient(size, sky, ground)
    horizon = int(size * rng.uniform(0.45, 0.65))
    img[horizon:] = (np.array(ground, np.float32) * 0.9).astype(np.uint8)
    cv2.line(img, (0, horizon), (size, horizon), (0, 0, 0), 2)

    def rect(x0, y0, x1, y1, color):
        cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), color, -1)
        cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), (0, 0, 0), 2)

    def tri(cx, base_y, half_w, height, color):
        pts = np.array([[cx - half_w, base_y], [cx + half_w, base_y], [cx, base_y - height]], np.int32)
        cv2.fillPoly(img, [pts], color)
        cv2.polylines(img, [pts], True, (0, 0, 0), 2)

    n = int(rng.integers(3, 7))
    for i in range(n):
        cx = int((i + 0.5) / n * size + rng.uniform(-0.05, 0.05) * size)
        w = rng.uniform(0.05, 0.14) * size
        h = rng.uniform(0.15, 0.45) * size
        depth_t = rng.uniform(0.0, 1.0)  # fake depth: farther objects sit nearer the horizon and are smaller
        base_y = horizon + int(depth_t * (size - horizon) * 0.8)
        scale = 0.5 + 0.5 * depth_t
        shade = int(60 + 120 * depth_t)
        color = (shade, shade, shade)
        kind = rng.choice(["rect", "tri", "tower"])
        if kind == "rect":
            rect(cx - w * scale, base_y - h * scale, cx + w * scale, base_y, color)
        elif kind == "tri":
            tri(cx, base_y, int(w * 1.5 * scale), int(h * scale), color)
        else:
            rect(cx - w * 0.5 * scale, base_y - h * 1.3 * scale, cx + w * 0.5 * scale, base_y, color)
            tri(cx, int(base_y - h * 1.3 * scale), int(w * 0.7 * scale), int(h * 0.4 * scale), color)
    # a soft, unoutlined path converging toward the horizon: a perspective cue that stays ground, not an object
    vanish_x = int(size * rng.uniform(0.35, 0.65))
    road = np.array([[int(size * 0.3), size], [int(size * 0.7), size], [vanish_x + 4, horizon], [vanish_x - 4, horizon]], np.int32)
    overlay = img.copy()
    cv2.fillPoly(overlay, [road], tuple(int(c * 0.8) for c in ground))
    img = cv2.addWeighted(overlay, 0.5, img, 0.5, 0)
    return Image.fromarray(img)


def make_layouts(directory: str | Path, per_category: int = 1, size: int = 512, seed: int = 0) -> list[Path]:
    """Write `<category>_<k>.png` layout sketches for every scene category."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for ci, category in enumerate(SCENE_CATEGORIES):
        for k in range(per_category):
            img = procedural_layout(category, size=size, seed=seed * 1000 + ci * 10 + k)
            p = directory / f"{category}_{k:02d}.png"
            img.save(p)
            paths.append(p)
    return paths


def make_synthetic_dataset(directory: str | Path, per_category: int = 2, size: int = 64, seed: int = 0) -> Path:
    """A tiny captioned dataset of procedural layouts (for tests and dry runs of the trainer)."""
    directory = Path(directory)
    paths = make_layouts(directory, per_category=per_category, size=size, seed=seed)
    captions = {p.name: caption_for(p.name.rsplit("_", 1)[0]) for p in paths}
    return write_captions(directory, captions)
