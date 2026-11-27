"""Build notebooks/WorldGen.ipynb from source cells, then execute it with:

    python scripts/build_notebook.py && jupyter nbconvert --to notebook --execute --inplace notebooks/WorldGen.ipynb

The notebook renders one scene end to end (sketch -> edges + depth -> ControlNet generation -> metrics)
and then reads the benchmark tables produced by scripts/run_experiments.sh.
"""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))  # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))  # noqa: E731

md(r"""
# WorldGen: generative AI for game environments

**Goal.** Turn a crude layout sketch and a one-line description into a finished game-environment concept image whose large-scale structure follows the sketch, then measure how well it does so.

**Pipeline.** Stable Diffusion 1.5 generates the image. Two ControlNets constrain it: one reads the sketch's **Canny edges** (OpenCV), the other its **depth map** (Depth Anything). A **LoRA** adapter fine-tunes the UNet on game-environment images while training 0.2% of its weights. **CLIP** scores text-image alignment; edge F1 and depth correlation score structural consistency; **MLflow** records every configuration tried.

This notebook renders one scene end to end and then reads the tables that `scripts/run_experiments.sh` produced.
""")

code(r"""
import os, json, warnings, time
from pathlib import Path
warnings.filterwarnings("ignore")
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
if Path.cwd().name == "notebooks":
    os.chdir(Path.cwd().parent)

import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
from PIL import Image

from worldgen.config import GenerationConfig
from worldgen.conditioning import canny_edges, DepthEstimator
from worldgen.data import procedural_layout
from worldgen.prompts import build_prompt, SCENE_CATEGORIES
from worldgen.evaluation import CLIPScorer, edge_consistency, depth_consistency
print(torch.__version__, "device:", "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
""")

md(r"""
## 1. From a sketch to control signals

The layout is deliberately crude: a horizon, a ground plane, a few silhouettes. ControlNet does not need more than that; it reads the sketch's edges and depth as *where things are*, and the diffusion model decides *what they look like*.
""")

code(r"""
category = "floating_sky_islands"
layout = procedural_layout(category, size=512, seed=8)
edges = canny_edges(layout)
depth = DepthEstimator()(layout)
fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
for ax, im, t in zip(axes, [layout, edges, depth], ["layout sketch", "Canny edges (OpenCV)", "depth (Depth Anything)"]):
    ax.imshow(im); ax.set_title(t); ax.axis("off")
plt.tight_layout()
""")

md(r"""
## 2. Generation with two ControlNets

The prompt comes from the category's template. The optimized template adds quality, camera and lighting tokens and a negative prompt; the benchmark below measures what that is worth.
""")

code(r"""
from worldgen.pipeline import WorldGenPipeline
pipe = WorldGenPipeline(local_files_only=True)
prompt = build_prompt(category, "optimized")
print(prompt.text)
cfg = GenerationConfig(scheduler="dpmpp_2m", num_inference_steps=25, guidance_scale=7.0, controlnet_conditioning_scale=0.8, seed=3)
result = pipe.generate(prompt.text, cfg, negative_prompt=prompt.negative, control_images=[edges, depth], control_mode="canny+depth")
image = result.images[0]
print(f"{result.latency_s:.1f} s on {pipe.device} ({pipe.dtype})")
image
""")

md(r"""
## 3. Scoring one image

* **CLIPScore**: 100 x cosine similarity between CLIP's embedding of the prompt and of the image (clipped at 0).
* **Edge F1**: Canny edges of the output matched against the conditioning edges within 2 px.
* **Depth correlation**: Pearson correlation between the conditioning depth and the depth re-estimated from the output.
""")

code(r"""
scorer = CLIPScorer()
est = DepthEstimator()
print("CLIPScore     ", float(scorer.clip_score([image], [prompt.text])[0]))
print("edge metrics  ", edge_consistency(edges, image))
print("depth corr    ", depth_consistency(depth, image, est))
""")

md(r"""
## 4. What the experiments found

Everything below is read from `artifacts/benchmark/*/benchmark.csv`, written by `scripts/run_experiments.sh` (one MLflow run per row).
""")

code(r"""
def load(name):
    p = Path("artifacts/benchmark") / name / "benchmark.csv"
    return pd.read_csv(p) if p.exists() else None

cols = ["run_name", "clip_score_mean", "diversity", "edge_f1", "depth_corr", "sec_per_image"]
styles = load("prompt_styles")
display(styles[cols].round(3)) if styles is not None else print("run scripts/run_experiments.sh first")
""")

code(r"""
modes = load("modes")
if modes is not None:
    display(modes[["control_mode"] + cols[1:]].round(3))
""")

code(r"""
lora = load("lora")
if lora is not None:
    display(lora[["lora_scale"] + cols[1:]].round(3))
summary = Path("artifacts/lora/train_summary.json")
if summary.exists():
    s = json.loads(summary.read_text())["summary"]
    print({k: s[k] for k in ("steps", "params_total", "params_trainable", "reduction_vs_full_finetune", "train_seconds")})
""")

code(r"""
samplers = load("samplers")
if samplers is not None:
    display(samplers[["scheduler", "num_inference_steps"] + cols[1:]].sort_values("sec_per_image").round(3))
    rep = json.loads((Path("artifacts/benchmark/samplers/report.json")).read_text()).get("latency", {})
    print({k: v for k, v in rep.items() if k != "table"})
""")

md(r"""
## 5. Reading the MLflow store

Every run's parameters and metrics are in the local MLflow store; `mlflow ui` from the repository root browses them. `artifacts/mlflow_runs.csv` is the same table exported for the repository.
""")

code(r"""
runs = Path("artifacts/mlflow_runs.csv")
if runs.exists():
    df = pd.read_csv(runs)
    print(len(df), "runs")
    display(df.groupby("experiment").size().rename("runs").to_frame())
""")

nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"}}
Path("notebooks").mkdir(exist_ok=True)
nbf.write(nb, "notebooks/WorldGen.ipynb")
print("wrote notebooks/WorldGen.ipynb")
