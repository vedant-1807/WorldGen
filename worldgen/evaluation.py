"""Evaluation: CLIPScore text-image alignment, embedding diversity and structural consistency.

* **CLIPScore** (Hessel et al., 2021): `w * max(cos(E_text, E_image), 0)`. We report the
  torchmetrics convention `w = 100`; pass `scale=2.5` for the paper's.
* **Diversity**: mean pairwise cosine *distance* between CLIP image embeddings of a set;
  0 means every image is identical in CLIP space, higher means a more varied set.
* **Structural consistency** measures how well a generation respects its control signal:
  edge F1 (with a pixel tolerance) between the conditioning edge map and the Canny edges
  of the output, and Pearson correlation between the conditioning depth map and the depth
  re-estimated from the output.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import cv2
import numpy as np
import torch
from PIL import Image

from .config import MODEL_IDS
from .conditioning import canny_edges, to_rgb_array

ImageEmbedder = Callable[[Sequence[Image.Image]], torch.Tensor]
TextEmbedder = Callable[[Sequence[str]], torch.Tensor]


def _l2norm(x: torch.Tensor) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _features(out) -> torch.Tensor:
    """`get_image_features` / `get_text_features` return a tensor in older transformers and an output object in newer ones."""
    if isinstance(out, torch.Tensor):
        return out
    for attr in ("pooler_output", "image_embeds", "text_embeds"):
        v = getattr(out, attr, None)
        if isinstance(v, torch.Tensor):
            return v
    return out[0]


class CLIPScorer:
    """Wraps a CLIP model (transformers) and exposes normalised image/text embeddings and CLIPScore."""

    def __init__(self, model_id: str = MODEL_IDS["clip"], device: str | None = None, batch_size: int = 16):
        self.model_id = model_id
        self.batch_size = batch_size
        if device is None:
            device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        self.device = torch.device(device)
        self._model = None
        self._processor = None

    def _load(self):
        if self._model is None:
            from transformers import CLIPModel, CLIPProcessor

            self._model = CLIPModel.from_pretrained(self.model_id).to(self.device).eval()
            self._processor = CLIPProcessor.from_pretrained(self.model_id)
        return self._model, self._processor

    @torch.no_grad()
    def image_embeds(self, images: Sequence[Image.Image]) -> torch.Tensor:
        model, proc = self._load()
        out = []
        for i in range(0, len(images), self.batch_size):
            batch = [im.convert("RGB") for im in images[i : i + self.batch_size]]
            inputs = proc(images=batch, return_tensors="pt").to(self.device)
            out.append(_l2norm(_features(model.get_image_features(**inputs)).float()).cpu())
        return torch.cat(out)

    @torch.no_grad()
    def text_embeds(self, texts: Sequence[str]) -> torch.Tensor:
        model, proc = self._load()
        out = []
        for i in range(0, len(texts), self.batch_size):
            inputs = proc(text=list(texts[i : i + self.batch_size]), return_tensors="pt", padding=True, truncation=True).to(self.device)
            out.append(_l2norm(_features(model.get_text_features(**inputs)).float()).cpu())
        return torch.cat(out)

    def clip_score(self, images: Sequence[Image.Image], texts: Sequence[str], scale: float = 100.0) -> torch.Tensor:
        return clip_score_from_embeds(self.image_embeds(images), self.text_embeds(texts), scale=scale)


def clip_score_from_embeds(image_embeds: torch.Tensor, text_embeds: torch.Tensor, scale: float = 100.0) -> torch.Tensor:
    """Per-pair CLIPScore from already-normalised embeddings (shape [N, D] each)."""
    if image_embeds.shape != text_embeds.shape:
        raise ValueError(f"shape mismatch {tuple(image_embeds.shape)} vs {tuple(text_embeds.shape)}")
    cos = (_l2norm(image_embeds) * _l2norm(text_embeds)).sum(-1)
    return scale * cos.clamp_min(0.0)


def diversity(image_embeds: torch.Tensor) -> float:
    """Mean pairwise cosine distance (1 - cos) over all distinct pairs; 0.0 for a single image."""
    n = image_embeds.shape[0]
    if n < 2:
        return 0.0
    e = _l2norm(image_embeds.float())
    sim = e @ e.T
    iu = torch.triu_indices(n, n, offset=1)
    return float((1.0 - sim[iu[0], iu[1]]).mean())


def _binary_edges(edge_map: Image.Image | np.ndarray) -> np.ndarray:
    return to_rgb_array(edge_map)[..., 0] > 127


def edge_f1(condition_edges: Image.Image | np.ndarray, output_edges: Image.Image | np.ndarray, tolerance_px: int = 2) -> dict[str, float]:
    """Precision/recall/F1 of output edges against conditioning edges, each matched within `tolerance_px`."""
    gt = _binary_edges(condition_edges)
    pred = _binary_edges(output_edges)
    if gt.shape != pred.shape:
        pred = cv2.resize(pred.astype(np.uint8), (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    if tolerance_px > 0:
        k = np.ones((2 * tolerance_px + 1, 2 * tolerance_px + 1), np.uint8)
        gt_d = cv2.dilate(gt.astype(np.uint8), k) > 0
        pred_d = cv2.dilate(pred.astype(np.uint8), k) > 0
    else:
        gt_d, pred_d = gt, pred
    n_pred, n_gt = int(pred.sum()), int(gt.sum())
    precision = float((pred & gt_d).sum() / n_pred) if n_pred else 0.0
    recall = float((gt & pred_d).sum() / n_gt) if n_gt else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"edge_precision": precision, "edge_recall": recall, "edge_f1": f1}


def edge_consistency(condition_edges: Image.Image, generated: Image.Image, canny_thresholds: tuple[int, int] = (100, 200), tolerance_px: int = 2) -> dict[str, float]:
    """Structural consistency for canny conditioning: re-extract edges from the output and score them."""
    out_edges = canny_edges(generated, *canny_thresholds)
    return edge_f1(condition_edges, out_edges, tolerance_px=tolerance_px)


def depth_correlation(condition_depth: Image.Image | np.ndarray, output_depth: Image.Image | np.ndarray) -> float:
    """Pearson correlation between two depth maps (scale/shift invariant, which suits relative depth)."""
    a = to_rgb_array(condition_depth)[..., 0].astype(np.float32).ravel()
    b_img = to_rgb_array(output_depth)[..., 0]
    if b_img.shape != to_rgb_array(condition_depth)[..., 0].shape:
        b_img = cv2.resize(b_img, (to_rgb_array(condition_depth).shape[1], to_rgb_array(condition_depth).shape[0]))
    b = b_img.astype(np.float32).ravel()
    if a.std() < 1e-6 or b.std() < 1e-6:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def depth_consistency(condition_depth: Image.Image, generated: Image.Image, depth_estimator: Callable[[Image.Image], Image.Image]) -> dict[str, float]:
    """Structural consistency for depth conditioning: re-estimate depth on the output and correlate."""
    return {"depth_corr": depth_correlation(condition_depth, depth_estimator(generated))}


@dataclass
class EvaluationSummary:
    clip_score_mean: float
    clip_score_std: float
    diversity: float
    n_images: int
    structural: dict[str, float]
    clip_score_prompt_mean: float | None = None
    clip_score_prompt_std: float | None = None

    def as_dict(self) -> dict[str, float]:
        d = {
            "clip_score_mean": self.clip_score_mean,
            "clip_score_std": self.clip_score_std,
            "diversity": self.diversity,
            "n_images": self.n_images,
        }
        if self.clip_score_prompt_mean is not None:
            d["clip_score_prompt_mean"] = self.clip_score_prompt_mean
            d["clip_score_prompt_std"] = self.clip_score_prompt_std
        d.update(self.structural)
        return d


def evaluate_set(
    images: Sequence[Image.Image],
    prompts: Sequence[str],
    image_embedder: ImageEmbedder,
    text_embedder: TextEmbedder,
    condition_edges: Sequence[Image.Image] | None = None,
    condition_depths: Sequence[Image.Image] | None = None,
    depth_estimator: Callable[[Image.Image], Image.Image] | None = None,
    scale: float = 100.0,
    reference_texts: Sequence[str] | None = None,
) -> EvaluationSummary:
    """Score a set of generations against their prompts and (optionally) their control images.

    `clip_score_mean` is computed against `reference_texts` when given (the plain scene
    description, identical across prompt styles, so that prompt engineering is judged on
    whether the image shows the intended scene rather than on how well it echoes its own
    decorated prompt), with the score against the literal prompt kept as
    `clip_score_prompt_mean`. Without references, the prompts are the references.
    """
    if len(images) != len(prompts):
        raise ValueError("images and prompts must align")
    if reference_texts is not None and len(reference_texts) != len(images):
        raise ValueError("reference_texts must align with images")
    img_e = image_embedder(images)
    prompt_scores = clip_score_from_embeds(img_e, text_embedder(prompts), scale=scale)
    if reference_texts is not None:
        scores = clip_score_from_embeds(img_e, text_embedder(reference_texts), scale=scale)
        prompt_mean = float(prompt_scores.mean())
        prompt_std = float(prompt_scores.std(unbiased=False)) if len(prompt_scores) > 1 else 0.0
    else:
        scores, prompt_mean, prompt_std = prompt_scores, None, None
    structural: dict[str, float] = {}
    if condition_edges is not None:
        rows = [edge_consistency(c, g) for c, g in zip(condition_edges, images)]
        for key in rows[0]:
            structural[key] = float(np.mean([r[key] for r in rows]))
    if condition_depths is not None and depth_estimator is not None:
        corrs = [depth_consistency(c, g, depth_estimator)["depth_corr"] for c, g in zip(condition_depths, images)]
        structural["depth_corr"] = float(np.mean(corrs))
    return EvaluationSummary(
        clip_score_mean=float(scores.mean()),
        clip_score_std=float(scores.std(unbiased=False)) if len(scores) > 1 else 0.0,
        diversity=diversity(img_e),
        n_images=len(images),
        structural=structural,
        clip_score_prompt_mean=prompt_mean,
        clip_score_prompt_std=prompt_std,
    )
