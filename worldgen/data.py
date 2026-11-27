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


SILHOUETTES: dict[str, list[str]] = {
    "medieval_castle": ["tower", "wall", "gate", "tower"],
    "enchanted_forest": ["tree", "tree", "rock", "tree"],
    "desert_ruins": ["column", "arch", "rock", "column"],
    "snowy_mountain_village": ["cabin", "pine", "cabin", "pine"],
    "cyberpunk_street": ["highrise", "highrise", "sign", "highrise"],
    "sci_fi_space_station": ["panel", "doorway", "column", "panel"],
    "underwater_city": ["dome", "column", "rock", "dome"],
    "volcanic_wasteland": ["volcano", "rock", "spire", "rock"],
    "floating_sky_islands": ["island", "island", "tower", "island"],
    "haunted_graveyard": ["tombstone", "deadtree", "gate", "tombstone"],
    "tropical_beach_cove": ["palm", "rock", "hut", "palm"],
    "dwarven_mine": ["support", "rock", "tunnel", "support"],
}

_PALETTES = {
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
}


class _Sketcher:
    """Draws silhouettes with black outlines on a uint8 RGB canvas; shade encodes distance."""

    def __init__(self, img: np.ndarray, rng: np.random.Generator):
        self.img, self.rng = img, rng

    def rect(self, x0, y0, x1, y1, color, outline=True):
        cv2.rectangle(self.img, (int(x0), int(y0)), (int(x1), int(y1)), color, -1)
        if outline:
            cv2.rectangle(self.img, (int(x0), int(y0)), (int(x1), int(y1)), (0, 0, 0), 2)

    def poly(self, pts, color, outline=True):
        pts = np.asarray(pts, np.int32)
        cv2.fillPoly(self.img, [pts], color)
        if outline:
            cv2.polylines(self.img, [pts], True, (0, 0, 0), 2)

    def ellipse(self, cx, cy, rx, ry, color, outline=True):
        cv2.ellipse(self.img, (int(cx), int(cy)), (int(rx), int(ry)), 0, 0, 360, color, -1)
        if outline:
            cv2.ellipse(self.img, (int(cx), int(cy)), (int(rx), int(ry)), 0, 0, 360, (0, 0, 0), 2)

    def draw(self, kind, cx, base, w, h, color):
        dark = tuple(int(c * 0.6) for c in color)
        r = self.rng
        if kind in ("tower", "spire"):
            self.rect(cx - w / 2, base - h, cx + w / 2, base, color)
            if kind == "tower":
                for k in range(4):  # battlements
                    x = cx - w / 2 + k * w / 4
                    self.rect(x, base - h - h * 0.08, x + w / 8, base - h, color)
            else:
                self.poly([(cx - w / 2, base - h), (cx + w / 2, base - h), (cx, base - h * 1.5)], color)
            self.rect(cx - w * 0.12, base - h * 0.75, cx + w * 0.12, base - h * 0.6, dark)
        elif kind == "wall":
            self.rect(cx - w, base - h * 0.5, cx + w, base, color)
            for k in range(6):
                x = cx - w + k * w / 3
                self.rect(x, base - h * 0.5 - h * 0.06, x + w / 6, base - h * 0.5, color)
        elif kind in ("gate", "arch", "doorway", "tunnel"):
            self.rect(cx - w, base - h * 0.7, cx + w, base, color)
            self.ellipse(cx, base, w * 0.45, h * 0.45, dark)
            self.rect(cx - w * 0.45, base - h * 0.02, cx + w * 0.45, base + 2, dark, outline=False)
        elif kind in ("tree", "deadtree"):
            self.rect(cx - w * 0.12, base - h * 0.55, cx + w * 0.12, base, dark)
            if kind == "tree":
                self.ellipse(cx, base - h * 0.75, w * 0.8, h * 0.4, color)
            else:
                for ang in (-0.6, 0.0, 0.7):
                    x1 = cx + np.sin(ang) * w * 0.9
                    cv2.line(self.img, (int(cx), int(base - h * 0.55)), (int(x1), int(base - h)), (0, 0, 0), 3)
        elif kind == "pine":
            self.rect(cx - w * 0.1, base - h * 0.25, cx + w * 0.1, base, dark)
            for k, frac in enumerate((0.25, 0.5, 0.75)):
                y = base - h * frac
                self.poly([(cx - w * (0.9 - k * 0.2), y), (cx + w * (0.9 - k * 0.2), y), (cx, y - h * 0.4)], color)
        elif kind == "palm":
            pts = [(cx + np.sin(t) * w * 0.5, base - t / np.pi * h) for t in np.linspace(0, np.pi * 0.6, 8)]
            for (xa, ya), (xb, yb) in zip(pts[:-1], pts[1:]):
                cv2.line(self.img, (int(xa), int(ya)), (int(xb), int(yb)), dark, 6)
            top = pts[-1]
            for ang in np.linspace(-2.6, -0.4, 6):
                cv2.line(self.img, (int(top[0]), int(top[1])), (int(top[0] + np.cos(ang) * w), int(top[1] - np.sin(ang) * h * 0.35)), (0, 0, 0), 3)
        elif kind == "rock":
            n = 7
            angs = np.sort(r.uniform(0, 2 * np.pi, n))
            pts = [(cx + np.cos(a) * w * r.uniform(0.6, 1.0), base - h * 0.35 + np.sin(a) * h * 0.35 * r.uniform(0.6, 1.0)) for a in angs]
            pts = [(x, min(y, base)) for x, y in pts]
            self.poly(pts, color)
        elif kind == "column":
            self.rect(cx - w * 0.2, base - h, cx + w * 0.2, base, color)
            self.rect(cx - w * 0.35, base - h - h * 0.06, cx + w * 0.35, base - h, color)
            self.rect(cx - w * 0.35, base - h * 0.06, cx + w * 0.35, base, color)
        elif kind in ("cabin", "hut"):
            self.rect(cx - w, base - h * 0.5, cx + w, base, color)
            self.poly([(cx - w * 1.15, base - h * 0.5), (cx + w * 1.15, base - h * 0.5), (cx, base - h)], dark)
            self.rect(cx - w * 0.2, base - h * 0.3, cx + w * 0.2, base, dark)
        elif kind == "highrise":
            self.rect(cx - w / 2, base - h, cx + w / 2, base, color)
            for yy in np.arange(base - h + h * 0.08, base - h * 0.08, h * 0.12):
                for xx in np.arange(cx - w / 2 + w * 0.12, cx + w / 2 - w * 0.1, w * 0.3):
                    self.rect(xx, yy, xx + w * 0.15, yy + h * 0.05, dark, outline=False)
        elif kind == "sign":
            self.rect(cx - w * 0.08, base - h, cx + w * 0.08, base, dark)
            self.rect(cx - w * 0.9, base - h, cx + w * 0.9, base - h * 0.6, color)
        elif kind == "panel":
            self.rect(cx - w, base - h * 0.8, cx + w, base, color)
            for k in range(3):
                self.rect(cx - w + w * 0.15 + k * w * 0.6, base - h * 0.65, cx - w + w * 0.55 + k * w * 0.6, base - h * 0.15, dark)
        elif kind == "dome":
            self.rect(cx - w, base - h * 0.4, cx + w, base, color)
            self.ellipse(cx, base - h * 0.4, w, h * 0.5, color)
            self.rect(cx - w - 2, base - h * 0.4, cx + w + 2, base - h * 0.4 + 2, (0, 0, 0), outline=False)
        elif kind == "volcano":
            self.poly([(cx - w * 2, base), (cx + w * 2, base), (cx + w * 0.4, base - h), (cx - w * 0.4, base - h)], color)
        elif kind == "island":
            top = base - h * 0.8
            self.poly([(cx - w, top), (cx + w, top), (cx + w * 0.5, top + h * 0.35), (cx, top + h * 0.55), (cx - w * 0.5, top + h * 0.35)], color)
            self.rect(cx - w * 0.15, top - h * 0.25, cx + w * 0.15, top, dark)
        elif kind == "tombstone":
            self.rect(cx - w * 0.4, base - h * 0.35, cx + w * 0.4, base, color)
            self.ellipse(cx, base - h * 0.35, w * 0.4, h * 0.15, color)
        elif kind == "support":
            self.rect(cx - w * 0.6, base - h, cx - w * 0.4, base, dark)
            self.rect(cx + w * 0.4, base - h, cx + w * 0.6, base, dark)
            self.rect(cx - w * 0.7, base - h - h * 0.1, cx + w * 0.7, base - h, dark)
        else:
            self.rect(cx - w / 2, base - h, cx + w / 2, base, color)


def procedural_layout(category: str, size: int = 512, seed: int = 0) -> Image.Image:
    """A blocky sketch of the scene's large-scale structure: horizon, ground plane and a few silhouettes.

    The silhouettes are chosen per category (towers and walls for a castle, trunks and canopies
    for a forest, domes for the underwater city) so that the edges and depth that ControlNet reads
    describe the right kind of object. They remain crude; Stable Diffusion fills in everything else.
    """
    rng = np.random.default_rng(seed)
    sky, ground = _PALETTES.get(category, ((128, 128, 128), (90, 90, 90)))
    img = _gradient(size, sky, ground)
    horizon = int(size * rng.uniform(0.45, 0.6))
    img[horizon:] = (np.array(ground, np.float32) * 0.9).astype(np.uint8)
    cv2.line(img, (0, horizon), (size, horizon), (0, 0, 0), 2)
    sk = _Sketcher(img, rng)
    kinds = list(SILHOUETTES.get(category, ["tower", "rock", "tower"]))
    rng.shuffle(kinds)
    n = len(kinds)
    # far objects first so near ones overlap them
    slots = sorted(range(n), key=lambda i: -rng.uniform())
    depth_ts = sorted(rng.uniform(0.05, 0.95, n), reverse=True)
    for depth_t, i in zip(depth_ts, slots):
        kind = kinds[i]
        cx = int((i + 0.5) / n * size + rng.uniform(-0.06, 0.06) * size)
        scale = 0.45 + 0.55 * depth_t  # near = large
        w = rng.uniform(0.07, 0.12) * size * scale
        h = rng.uniform(0.22, 0.42) * size * scale
        if kind == "island":
            base = horizon - int(rng.uniform(0.05, 0.3) * size)  # floating above the horizon
        else:
            base = horizon + int(depth_t * (size - horizon) * 0.85)
        shade = int(70 + 110 * (1 - depth_t))  # far = lighter (atmospheric)
        sk.draw(kind, cx, base, w, h, (shade, shade, shade))
    # a soft, unoutlined path converging toward the horizon: a perspective cue that stays ground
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
