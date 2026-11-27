"""Recompute the CLIP metrics of every benchmark run from its saved samples and rewrite the tables.

    python scripts/rescore.py                 # all phases under artifacts/benchmark
    python scripts/rescore.py prompt_styles   # one phase

Samples are saved before scoring, so any change to the CLIP metric definition (for example
scoring against the plain scene caption instead of the decorated prompt) can be applied to
finished runs without regenerating images. Structural metrics and latency are left as logged.
The matching MLflow runs (by run name within the phase's experiment) get the new metrics too.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
import pandas as pd
from PIL import Image

from worldgen.evaluation import CLIPScorer, clip_score_from_embeds, diversity
from worldgen.prompts import SCENE_CATEGORIES, build_prompt, caption_for

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "artifacts" / "benchmark"
EXPERIMENTS = {"prompt_styles": "wg-prompt-styles", "modes": "wg-conditioning", "guidance": "wg-guidance",
               "control_scale": "wg-control-scale", "lora": "wg-lora-eval", "samplers": "wg-samplers"}


def rescore_phase(phase: Path, scorer: CLIPScorer, mlflow=None) -> None:
    csv = phase / "benchmark.csv"
    if not csv.exists():
        return
    df = pd.read_csv(csv)
    for i, row in df.iterrows():
        run_dir = phase / row["run_name"]
        files = sorted(run_dir.glob("*.png"))
        if not files:
            continue
        cats = [f.stem.rsplit("_", 1)[0] for f in files]
        if any(c not in SCENE_CATEGORIES for c in cats):
            continue
        images = [Image.open(f).convert("RGB") for f in files]
        img_e = scorer.image_embeds(images)
        ref = clip_score_from_embeds(img_e, scorer.text_embeds([caption_for(c) for c in cats]))
        prm = clip_score_from_embeds(img_e, scorer.text_embeds([build_prompt(c, row["prompt_style"]).text for c in cats]))
        new = {
            "clip_score_mean": float(ref.mean()), "clip_score_std": float(ref.std(unbiased=False)),
            "clip_score_prompt_mean": float(prm.mean()), "clip_score_prompt_std": float(prm.std(unbiased=False)),
            "diversity": diversity(img_e), "n_images": len(images),
        }
        for k, v in new.items():
            df.loc[i, k] = v
        if mlflow is not None:
            exp = mlflow.get_experiment_by_name(EXPERIMENTS.get(phase.name, ""))
            if exp is not None:
                runs = mlflow.search_runs([exp.experiment_id], filter_string=f"tags.mlflow.runName = '{row['run_name']}'")
                for run_id in runs["run_id"]:
                    with mlflow.start_run(run_id=run_id):
                        mlflow.log_metrics(new)
        print(f"{phase.name}/{row['run_name']}: clip vs scene {new['clip_score_mean']:.2f}  vs prompt {new['clip_score_prompt_mean']:.2f}")
    df.to_csv(csv, index=False)


if __name__ == "__main__":
    phases = [BENCH / a for a in sys.argv[1:]] or sorted(p for p in BENCH.iterdir() if p.is_dir())
    try:
        import mlflow
    except ImportError:
        mlflow = None
    scorer = CLIPScorer(device="cpu")
    for ph in phases:
        rescore_phase(ph, scorer, mlflow)
