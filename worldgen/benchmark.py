"""MLflow benchmarking: sweep generation configurations and prompt styles, log quality and latency.

Every (configuration, prompt style, control mode) combination is one MLflow run with its
parameters, CLIPScore, diversity, structural consistency and seconds per image. The
functions take the pipeline and scorer as plain objects so the harness is testable with
fakes and reusable with any model that exposes the same `generate` signature.
"""
from __future__ import annotations

import itertools
import json
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Iterable, Sequence

import pandas as pd
from PIL import Image

from .config import GenerationConfig
from .evaluation import evaluate_set
from .prompts import build_prompt, caption_for


@dataclass
class BenchmarkCase:
    """One scene to render: its category, the layout image and the precomputed control images."""

    category: str
    layout: Image.Image
    canny: Image.Image | None = None
    depth: Image.Image | None = None

    def control_images(self, mode: str) -> list[Image.Image]:
        out = []
        if "canny" in mode:
            if self.canny is None:
                raise ValueError(f"case {self.category} has no canny map")
            out.append(self.canny)
        if "depth" in mode:
            if self.depth is None:
                raise ValueError(f"case {self.category} has no depth map")
            out.append(self.depth)
        return out


def config_grid(
    schedulers: Sequence[str] = ("dpmpp_2m",),
    steps: Sequence[int] = (25,),
    guidance: Sequence[float] = (7.0,),
    control_scales: Sequence[float] | None = None,
    lora_scales: Sequence[float] = (0.0,),
    base: GenerationConfig | None = None,
    control_ends: Sequence[float] | None = None,
    canny_scales: Sequence[float | None] | None = None,
) -> list[GenerationConfig]:
    """Cartesian product of the swept dimensions, each applied on top of `base`."""
    base = base or GenerationConfig()
    control_ends = control_ends or (base.control_guidance_end,)
    canny_scales = canny_scales or (base.canny_scale,)
    control_scales = control_scales or (base.controlnet_conditioning_scale,)
    grid = []
    for sch, st, g, cs, ce, ks, ls in itertools.product(schedulers, steps, guidance, control_scales, control_ends, canny_scales, lora_scales):
        grid.append(replace(base, scheduler=sch, num_inference_steps=st, guidance_scale=g, controlnet_conditioning_scale=cs,
                            control_guidance_end=ce, canny_scale=ks, lora_scale=ls))
    return grid


def run_name(cfg: GenerationConfig, style: str, mode: str) -> str:
    lora = f"-lora{cfg.lora_scale:g}" if cfg.lora_scale else ""
    end = f"-e{cfg.control_guidance_end:g}" if cfg.control_guidance_end < 1.0 else ""
    canny = f"-k{cfg.canny_scale:g}" if cfg.canny_scale is not None else ""
    return f"{mode}-{style}-{cfg.scheduler}-s{cfg.num_inference_steps}-g{cfg.guidance_scale:g}-c{cfg.controlnet_conditioning_scale:g}{canny}{end}{lora}"


def run_benchmark(
    pipe,
    cases: Sequence[BenchmarkCase],
    configs: Sequence[GenerationConfig],
    image_embedder: Callable,
    text_embedder: Callable,
    styles: Sequence[str] = ("optimized",),
    control_modes: Sequence[str] = ("canny",),
    images_per_case: int = 1,
    depth_estimator: Callable | None = None,
    tracking_uri: str | None = None,
    experiment: str = "worldgen-benchmark",
    out_dir: str | Path = "artifacts/benchmark",
    save_samples: bool = True,
    log_mlflow: bool = True,
    progress: Callable[[str], None] = print,
) -> pd.DataFrame:
    """Generate every case under every configuration, score the sets and log one MLflow run per combination."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mlflow = None
    if log_mlflow:
        import mlflow as _mlflow

        mlflow = _mlflow
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment)

    rows: list[dict] = []
    for mode in control_modes:
        for style in styles:
            for cfg in configs:
                name = run_name(cfg, style, mode)
                progress(f"[benchmark] {name}")
                images, prompts, references, edges, depths, latencies = [], [], [], [], [], []
                for k, case in enumerate(cases):
                    prompt = build_prompt(case.category, style)
                    res = pipe.generate(
                        prompt.text,
                        cfg=replace(cfg, seed=cfg.seed + k),
                        negative_prompt=prompt.negative,
                        control_images=case.control_images(mode) if mode != "none" else None,
                        control_mode=mode,
                        num_images=images_per_case,
                    )
                    images.extend(res.images)
                    prompts.extend([prompt.text] * len(res.images))
                    references.extend([caption_for(case.category)] * len(res.images))
                    latencies.append(res.seconds_per_image)
                    if "canny" in mode:
                        edges.extend([case.canny] * len(res.images))
                    if "depth" in mode:
                        depths.extend([case.depth] * len(res.images))
                if save_samples:
                    run_dir = out_dir / name
                    run_dir.mkdir(parents=True, exist_ok=True)
                    for i, img in enumerate(images):
                        case = cases[i // images_per_case]
                        img.save(run_dir / f"{case.category}_{i % images_per_case:02d}.png")
                summary = evaluate_set(
                    images,
                    prompts,
                    image_embedder,
                    text_embedder,
                    condition_edges=edges or None,
                    condition_depths=depths or None,
                    depth_estimator=depth_estimator,
                    reference_texts=references,
                )
                metrics = {**summary.as_dict(), "sec_per_image": sum(latencies) / len(latencies)}
                params = {**cfg.to_dict(), "prompt_style": style, "control_mode": mode, "images_per_case": images_per_case, "n_cases": len(cases)}
                row = {"run_name": name, **params, **metrics}
                rows.append(row)
                if mlflow:
                    with mlflow.start_run(run_name=name):
                        mlflow.log_params(params)
                        mlflow.log_metrics(metrics)
                        if save_samples:
                            mlflow.log_artifacts(str(out_dir / name), artifact_path="samples")
                pd.DataFrame(rows).to_csv(out_dir / "benchmark.csv", index=False)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "benchmark.csv", index=False)
    return df


def relative_change(new: float, old: float) -> float:
    return (new - old) / old if old else 0.0


def summarize(df: pd.DataFrame, baseline_run: str, quality_tolerance: float = 0.5) -> dict:
    """Compare every run with a baseline and pick the fastest run whose CLIPScore is within `quality_tolerance` of the baseline's."""
    base = df.loc[df["run_name"] == baseline_run]
    if base.empty:
        raise KeyError(f"baseline run {baseline_run!r} not in results")
    base = base.iloc[0]
    out = df.copy()
    out["latency_change"] = out["sec_per_image"].apply(lambda v: relative_change(v, base["sec_per_image"]))
    out["clip_change"] = out["clip_score_mean"].apply(lambda v: relative_change(v, base["clip_score_mean"]))
    ok = out[out["clip_score_mean"] >= base["clip_score_mean"] - quality_tolerance]
    best = ok.sort_values("sec_per_image").iloc[0]
    return {
        "baseline": baseline_run,
        "baseline_sec_per_image": float(base["sec_per_image"]),
        "baseline_clip_score": float(base["clip_score_mean"]),
        "best_run": str(best["run_name"]),
        "best_sec_per_image": float(best["sec_per_image"]),
        "best_clip_score": float(best["clip_score_mean"]),
        "latency_reduction": float(-best["latency_change"]),
        "clip_change": float(best["clip_change"]),
        "n_runs": int(len(df)),
        "table": out.sort_values("sec_per_image").to_dict(orient="records"),
    }


def prompt_style_gain(df: pd.DataFrame, metric: str = "clip_score_mean") -> dict[str, float]:
    """Mean metric per prompt style, and the relative gain of each style over `base`."""
    means = df.groupby("prompt_style")[metric].mean().to_dict()
    base = means.get("base")
    return {
        **{f"{k}_{metric}": float(v) for k, v in means.items()},
        **({f"{k}_gain_vs_base": float(relative_change(v, base)) for k, v in means.items() if k != "base"} if base else {}),
    }


def write_json(obj: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))
    return path
