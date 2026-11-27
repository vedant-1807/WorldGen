import numpy as np
import torch
from PIL import Image

from worldgen.conditioning import canny_edges
from worldgen.evaluation import clip_score_from_embeds, depth_correlation, diversity, edge_consistency, edge_f1, evaluate_set


def test_clip_score_scaled_cosine_clipped_at_zero():
    a = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    b = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [1.0, 1.0]])
    s = clip_score_from_embeds(a, b, scale=100.0)
    assert torch.allclose(s, torch.tensor([100.0, 0.0, 100 / np.sqrt(2)], dtype=torch.float32), atol=1e-4)
    assert torch.allclose(clip_score_from_embeds(a, b, scale=2.5)[0], torch.tensor(2.5))


def test_diversity_zero_for_identical_and_positive_otherwise():
    same = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    assert diversity(same) == 0.0
    diff = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    assert abs(diversity(diff) - 1.0) < 1e-6
    assert diversity(torch.randn(1, 8)) == 0.0


def test_edge_f1_identity_and_disjoint(rgb_image):
    edges = canny_edges(rgb_image)
    perfect = edge_f1(edges, edges, tolerance_px=0)
    assert perfect["edge_f1"] == 1.0
    blank = Image.new("RGB", edges.size)
    assert edge_f1(edges, blank)["edge_f1"] == 0.0
    # a one-pixel shift is forgiven with tolerance but not without
    shifted = Image.fromarray(np.roll(np.asarray(edges), 1, axis=1))
    assert edge_f1(edges, shifted, tolerance_px=1)["edge_f1"] > 0.9
    assert edge_f1(edges, shifted, tolerance_px=0)["edge_f1"] < 0.5


def test_edge_consistency_of_source_image_is_high(rgb_image):
    edges = canny_edges(rgb_image)
    assert edge_consistency(edges, rgb_image)["edge_f1"] > 0.95


def test_depth_correlation():
    d = np.tile(np.linspace(0, 255, 32, dtype=np.uint8), (32, 1))
    assert abs(depth_correlation(d, d) - 1.0) < 1e-6
    assert abs(depth_correlation(d, 255 - d) + 1.0) < 1e-6
    assert depth_correlation(d, np.zeros_like(d)) == 0.0


def test_evaluate_set_with_fake_embedders(fake_embedder, rgb_image):
    images = [rgb_image, rgb_image.rotate(90), rgb_image.transpose(Image.FLIP_LEFT_RIGHT)]
    prompts = ["a", "b", "c"]
    edges = [canny_edges(im) for im in images]
    s = evaluate_set(images, prompts, fake_embedder.images, fake_embedder.texts, condition_edges=edges,
                     condition_depths=edges, depth_estimator=lambda im: canny_edges(im))
    d = s.as_dict()
    assert d["n_images"] == 3 and 0 <= d["clip_score_mean"] <= 100 and d["diversity"] > 0
    assert d["edge_f1"] > 0.95 and abs(d["depth_corr"] - 1.0) < 1e-6


def test_evaluate_set_reference_texts(fake_embedder, rgb_image):
    images = [rgb_image, rgb_image.rotate(90)]
    s = evaluate_set(images, ["decorated prompt a", "decorated prompt b"], fake_embedder.images, fake_embedder.texts,
                     reference_texts=["scene a", "scene b"])
    d = s.as_dict()
    assert "clip_score_prompt_mean" in d and d["clip_score_prompt_mean"] != d["clip_score_mean"]
    import pytest
    with pytest.raises(ValueError):
        evaluate_set(images, ["a", "b"], fake_embedder.images, fake_embedder.texts, reference_texts=["only one"])
