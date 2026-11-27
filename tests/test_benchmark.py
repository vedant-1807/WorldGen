import numpy as np
import pandas as pd
import pytest
from PIL import Image

from worldgen.benchmark import BenchmarkCase, config_grid, prompt_style_gain, run_benchmark, run_name, summarize
from worldgen.conditioning import canny_edges
from worldgen.config import GenerationConfig
from worldgen.pipeline import GenerationResult


class FakePipe:
    """Returns the layout itself (so edge F1 is high) and a latency proportional to the step count."""

    def __init__(self):
        self.calls = []

    def generate(self, prompt, cfg, negative_prompt="", control_images=None, control_mode="none", num_images=1):
        self.calls.append((prompt, cfg, control_mode))
        rng = np.random.default_rng(cfg.seed)
        imgs = []
        for _ in range(num_images):
            base = np.asarray(control_images[0]) if control_images else rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)
            noise = rng.integers(0, 10, base.shape, dtype=np.uint8)
            imgs.append(Image.fromarray(np.clip(base.astype(int) + noise, 0, 255).astype(np.uint8)))
        return GenerationResult(images=imgs, latency_s=0.01 * cfg.num_inference_steps * num_images, config=cfg, prompt=prompt, control_mode=control_mode)


def _cases(n=3):
    out = []
    for i, cat in enumerate(["medieval_castle", "desert_ruins", "dwarven_mine"][:n]):
        arr = np.zeros((32, 32, 3), np.uint8)
        arr[4 + i : 20 + i, 6 : 26 - i] = 200
        img = Image.fromarray(arr)
        out.append(BenchmarkCase(category=cat, layout=img, canny=canny_edges(img), depth=img))
    return out


def test_config_grid_and_run_name():
    grid = config_grid(schedulers=["ddim", "dpmpp_2m"], steps=[20, 50], guidance=[7.0])
    assert len(grid) == 4 and {g.scheduler for g in grid} == {"ddim", "dpmpp_2m"}
    assert run_name(GenerationConfig(scheduler="ddim", num_inference_steps=50, controlnet_conditioning_scale=0.8, control_guidance_end=1.0, lora_scale=0.7), "base", "canny") == "canny-base-ddim-s50-g7-c0.8-lora0.7"
    assert run_name(GenerationConfig(controlnet_conditioning_scale=0.5, control_guidance_end=0.6), "base", "depth").endswith("-c0.5-e0.6")
    assert len(config_grid(control_scales=[0.4, 0.8], control_ends=[0.5, 1.0])) == 4
    assert len(config_grid(canny_scales=[0.2, None])) == 2
    assert run_name(GenerationConfig(controlnet_conditioning_scale=0.4, canny_scale=0.2), "base", "canny+depth").endswith("-c0.4-k0.2")


def test_run_benchmark_logs_to_mlflow_and_csv(tmp_path, fake_embedder):
    mlflow = pytest.importorskip("mlflow")
    pipe = FakePipe()
    configs = config_grid(schedulers=["ddim", "dpmpp_2m"], steps=[50, 20])
    df = run_benchmark(
        pipe, _cases(), configs, fake_embedder.images, fake_embedder.texts, styles=["base", "optimized"], control_modes=["canny"],
        images_per_case=2, tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}", experiment="test-bench", out_dir=tmp_path / "bench",
        progress=lambda s: None,
    )
    assert len(df) == 8 and len(pipe.calls) == 8 * 3
    assert {"sec_per_image", "clip_score_mean", "clip_score_prompt_mean", "diversity", "edge_f1", "prompt_style", "scheduler"} <= set(df.columns)
    assert (df["edge_f1"] > 0.5).all()
    assert (tmp_path / "bench" / "benchmark.csv").exists()
    assert (tmp_path / "bench" / df["run_name"].iloc[0] / "medieval_castle_01.png").exists()
    runs = mlflow.search_runs(experiment_names=["test-bench"])
    assert len(runs) == 8 and "metrics.clip_score_mean" in runs.columns and "params.scheduler" in runs.columns


def test_summarize_picks_fastest_within_quality_tolerance():
    df = pd.DataFrame(
        [
            {"run_name": "slow", "sec_per_image": 10.0, "clip_score_mean": 30.0},
            {"run_name": "fast", "sec_per_image": 5.0, "clip_score_mean": 29.8},
            {"run_name": "fastest_bad", "sec_per_image": 2.0, "clip_score_mean": 20.0},
        ]
    )
    s = summarize(df, "slow", quality_tolerance=0.5)
    assert s["best_run"] == "fast" and abs(s["latency_reduction"] - 0.5) < 1e-9
    with pytest.raises(KeyError):
        summarize(df, "nope")


def test_prompt_style_gain():
    df = pd.DataFrame({"prompt_style": ["base", "base", "optimized", "optimized"], "clip_score_mean": [20.0, 22.0, 24.0, 24.0]})
    g = prompt_style_gain(df)
    assert abs(g["optimized_gain_vs_base"] - (24 / 21 - 1)) < 1e-9
