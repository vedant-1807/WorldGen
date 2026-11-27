"""Control signals for ControlNet: Canny edge maps (OpenCV) and depth maps (Depth Anything)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from PIL import Image

from .config import MODEL_IDS


def to_rgb_array(image: Image.Image | np.ndarray) -> np.ndarray:
    """PIL or array -> HxWx3 uint8 RGB array."""
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"), dtype=np.uint8)
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def resize_square(image: Image.Image, size: int) -> Image.Image:
    """Center-crop to a square, then resize (bicubic). Keeps ControlNet inputs aligned."""
    w, h = image.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    return image.crop((left, top, left + side, top + side)).resize((size, size), Image.BICUBIC)


def canny_edges(
    image: Image.Image | np.ndarray,
    low_threshold: int = 100,
    high_threshold: int = 200,
    blur_kernel: int = 3,
) -> Image.Image:
    """Canny edge map as a 3-channel PIL image (white edges on black), the format the canny ControlNet expects."""
    rgb = to_rgb_array(image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if blur_kernel and blur_kernel > 1:
        gray = cv2.GaussianBlur(gray, (blur_kernel, blur_kernel), 0)
    edges = cv2.Canny(gray, low_threshold, high_threshold)
    return Image.fromarray(np.repeat(edges[..., None], 3, axis=-1))


def auto_canny(image: Image.Image | np.ndarray, sigma: float = 0.33) -> Image.Image:
    """Canny with thresholds set from the median intensity (Rosebrock's rule), robust across scenes."""
    rgb = to_rgb_array(image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    v = float(np.median(gray))
    low = int(max(0, (1.0 - sigma) * v))
    high = int(min(255, (1.0 + sigma) * v))
    return canny_edges(rgb, low, high)


def edge_density(edge_map: Image.Image | np.ndarray) -> float:
    """Fraction of pixels that are edges; used to filter degenerate (blank or saturated) control images."""
    arr = to_rgb_array(edge_map)[..., 0]
    return float((arr > 127).mean())


def normalize_depth(depth: np.ndarray) -> np.ndarray:
    """Scale a depth/disparity array to uint8 0..255 (near = bright, the convention of the depth ControlNet)."""
    depth = depth.astype(np.float32)
    lo, hi = float(depth.min()), float(depth.max())
    if hi - lo < 1e-8:
        return np.zeros_like(depth, dtype=np.uint8)
    return ((depth - lo) / (hi - lo) * 255.0).round().astype(np.uint8)


def depth_to_image(depth: np.ndarray) -> Image.Image:
    return Image.fromarray(np.repeat(normalize_depth(depth)[..., None], 3, axis=-1))


class DepthEstimator:
    """Monocular depth with Depth Anything (relative inverse depth). Lazily loads the model on first call."""

    def __init__(self, model_id: str = MODEL_IDS["depth"], device: str | None = None):
        self.model_id = model_id
        self.device = device
        self._pipe = None

    def _load(self):
        if self._pipe is None:
            import torch
            from transformers import pipeline

            device = self.device
            if device is None:
                device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
            self._pipe = pipeline("depth-estimation", model=self.model_id, device=device)
        return self._pipe

    def predict(self, image: Image.Image) -> np.ndarray:
        """Return the raw predicted (inverse) depth as a float32 HxW array at the input resolution."""
        pipe = self._load()
        out = pipe(image.convert("RGB"))
        pred = out["predicted_depth"]
        pred = pred.squeeze().float().cpu().numpy()
        if pred.shape != (image.height, image.width):
            pred = cv2.resize(pred, (image.width, image.height), interpolation=cv2.INTER_CUBIC)
        return pred

    def __call__(self, image: Image.Image) -> Image.Image:
        return depth_to_image(self.predict(image))


@lru_cache(maxsize=1)
def default_depth_estimator() -> DepthEstimator:
    return DepthEstimator()


def control_images(
    image: Image.Image,
    mode: str,
    size: int = 512,
    depth_estimator: DepthEstimator | None = None,
    canny_thresholds: tuple[int, int] = (100, 200),
) -> list[Image.Image]:
    """Build the list of control images for a mode: [] for none, [canny], [depth] or [canny, depth]."""
    image = resize_square(image, size)
    out: list[Image.Image] = []
    if "canny" in mode:
        out.append(canny_edges(image, *canny_thresholds))
    if "depth" in mode:
        est = depth_estimator or default_depth_estimator()
        out.append(est(image))
    return out


def save_images(images: Iterable[Image.Image], directory: str | Path, stem: str) -> list[Path]:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, img in enumerate(images):
        p = directory / f"{stem}_{i:02d}.png"
        img.save(p)
        paths.append(p)
    return paths
