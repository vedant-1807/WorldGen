# WorldGen

**Generative AI for game environments: Stable Diffusion 1.5 with edge- and depth-conditioned ControlNets, LoRA fine-tuning through PEFT, CLIP-based alignment evaluation and an MLflow benchmarking harness.** Give it a crude layout sketch and a one-line scene description; it returns a finished environment concept image whose large-scale structure follows the sketch, and a number for how closely it did so.

Game environment art starts from layout: where the horizon sits, where the towers stand, how the path recedes. A text-to-image model on its own ignores all of that and gives a different composition every time. WorldGen conditions the diffusion model on the sketch's **Canny edges** (OpenCV) and **depth map** (Depth Anything) through two ControlNets, so the structure is pinned while the style, materials and lighting come from the prompt. A **LoRA** adapter specialises the UNet to the domain while training 0.2% of its weights. Every generation is scored for **text-image alignment** (CLIPScore), **set diversity** and **structural consistency** against its control signal, and every configuration tried is an **MLflow** run.

The notebook **[`notebooks/WorldGen.ipynb`](notebooks/WorldGen.ipynb)** renders one scene end to end and reads the experiment tables.

<!-- RESULTS -->

## How it works

```
layout sketch (or any reference image)
   -> OpenCV Canny edges ------------------------\
   -> Depth Anything depth map -----------------  ControlNet(canny) + ControlNet(depth)
prompt template (12 scene categories x 2 styles)   -> Stable Diffusion 1.5 UNet (+ LoRA adapter)
                                                   -> image
image + prompt + control maps
   -> CLIPScore | pairwise CLIP diversity | edge F1 | depth correlation | seconds per image
   -> MLflow run (params + metrics + samples)  ->  artifacts/benchmark/<phase>/benchmark.csv
```

1. **Conditioning.** `worldgen/conditioning.py` turns an image into control maps: Canny edges with fixed or median-adaptive thresholds, and relative depth from `depth-anything-small` normalised to the near-is-bright convention the depth ControlNet was trained on. The procedural layouts in `worldgen/data.py` are blocky sketches (horizon, ground plane, a few silhouettes, a receding path) that stand in for an artist's blockout.
2. **Generation.** `worldgen/pipeline.py` wraps diffusers: one Stable Diffusion 1.5 pipeline and one ControlNet pipeline sharing the same VAE, text encoder and UNet, with the active ControlNet (canny, depth or both as a MultiControlNet) swapped per call. Nine schedulers are selectable by name; guidance, step count, resolution, ControlNet conditioning scale, LoRA scale and seed are one `GenerationConfig`. Latency is timed around the call with device synchronisation.
3. **LoRA fine-tuning.** `worldgen/lora.py` freezes the UNet and injects rank-r adapters into the attention projections (`to_q`, `to_k`, `to_v`, `to_out`) through PEFT; a second preset also covers the feed-forward and projection layers. `worldgen/train.py` runs the latent-diffusion objective (frozen VAE encode, random timestep, noise prediction, MSE) with min-SNR-gamma weighting, gradient accumulation, gradient checkpointing, warm-up plus cosine decay, gradient clipping, periodic adapter checkpoints and MLflow logging. The adapter is saved in the diffusers layout and loads back with `pipeline.load_lora_weights`.
4. **Evaluation.** `worldgen/evaluation.py` computes CLIPScore (`100 x max(cos, 0)` between CLIP ViT-B/32 text and image embeddings), diversity (mean pairwise cosine distance between image embeddings), edge F1 (Canny edges of the output matched against the conditioning edges within a 2 px tolerance) and depth correlation (Pearson correlation between the conditioning depth and the depth re-estimated from the output).
5. **Benchmarking.** `worldgen/benchmark.py` sweeps the Cartesian product of schedulers, step counts, guidance scales, ControlNet scales, LoRA scales, prompt styles and control modes; each combination renders every scene, is scored as a set and becomes one MLflow run with its parameters, metrics and sample images. `summarize` finds the fastest configuration whose CLIPScore stays within a tolerance of a baseline; `prompt_style_gain` compares templates.

## Repository layout

```
worldgen/
  config.py        GenerationConfig, LoRAConfig, TrainConfig, model ids, device/dtype selection
  prompts.py       12 scene categories, base and optimized prompt templates, negative prompts
  conditioning.py  Canny edges (OpenCV), Depth Anything depth maps, control-image assembly
  pipeline.py      WorldGenPipeline: SD 1.5 + ControlNet(s) + LoRA, schedulers, timed generate()
  lora.py          PEFT adapter injection, parameter accounting, save/load in diffusers format
  data.py          captioned image dataset, procedural layout sketches, synthetic test sets
  train.py         LoRA training loop (min-SNR, accumulation, checkpointing, MLflow)
  evaluation.py    CLIPScorer, CLIPScore, diversity, edge F1, depth correlation, evaluate_set
  benchmark.py     configuration grid, MLflow sweep, latency/quality summary, prompt-style gain
  cli.py           worldgen download | layouts | generate | evaluate | train | benchmark
scripts/
  run_experiments.sh   every experiment behind the numbers above, in order
  build_train_set.py   collects benchmark samples into a captioned LoRA training folder
  make_figures.py      renders docs/figures from the benchmark tables and samples
  export_mlflow.py     dumps all MLflow runs to artifacts/mlflow_runs.csv
  build_notebook.py    regenerates the notebook source
  download_models.py   fetches the fp16 weights (about 4 GB)
artifacts/         benchmark tables, report.json per phase, LoRA training log, MLflow export, summary.json
data/layouts/      the 12 procedural layout sketches (generated images and training data are not committed)
docs/figures/      figures used above
tests/             pytest suite on tiny randomly initialised UNet/VAE and fake embedders; runs on CPU in seconds
notebooks/         WorldGen.ipynb, executed
```

## Quickstart

```bash
uv venv .venv && source .venv/bin/activate
uv pip install -e ".[dev]"
```

Fetch the weights once (Stable Diffusion 1.5, the canny and depth ControlNets, Depth Anything small and CLIP ViT-B/32; fp16 safetensors only):

```bash
worldgen download
```

Render the twelve scenes from their layout sketches with both ControlNets:

```bash
worldgen layouts --out data/layouts
```

```bash
worldgen generate --layouts data/layouts --out data/generated --mode canny+depth --style optimized --steps 25
```

Score what was generated, fine-tune a LoRA on a captioned folder, and run a sweep (each MLflow run shows up in `mlflow ui`):

```bash
worldgen evaluate --generated data/generated
```

```bash
worldgen train --data data/train --out artifacts/lora --steps 1000 --rank 8
```

```bash
worldgen benchmark --modes canny+depth --schedulers ddim dpmpp_2m unipc --steps 50 25 15 --baseline "canny+depth-optimized-ddim-s50-g7-c0.8"
```

Reproduce everything in this README, rebuild the figures and the notebook, and run the tests:

```bash
bash scripts/run_experiments.sh && python scripts/make_figures.py
```

```bash
python scripts/build_notebook.py && jupyter nbconvert --to notebook --execute --inplace notebooks/WorldGen.ipynb
```

```bash
pytest
```

The tests build a 1.6M-parameter UNet, a one-block VAE and a hashing stand-in for CLIP, so they cover LoRA injection and parameter accounting, the training step and loop, the metrics, the conditioning code and the MLflow benchmark harness without downloading anything.

## Training on your own images

`worldgen train` reads a folder of images with captions in `captions.jsonl` (`{"file": ..., "text": ...}` per line) or sidecar `.txt` files. Images are centre-cropped and resized to `--resolution`; `--rank`, `--alpha`, `--preset attention+ff`, `--grad-accum` and `--snr-gamma` are the knobs that matter. The adapter saved in `--out` loads into generation and benchmarking with `--lora <dir> --lora-scale 0.8`.

<!-- LIMITATIONS -->

## Acknowledgements

Models: [Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) (CreativeML Open RAIL-M), [ControlNet 1.1](https://huggingface.co/lllyasviel) canny and depth by Lvmin Zhang, [Depth Anything](https://huggingface.co/LiheYoung/depth-anything-small-hf), [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32). Libraries: diffusers, transformers, PEFT, OpenCV, MLflow. CLIPScore follows Hessel et al. (2021); min-SNR weighting follows Hang et al. (2023). Code is MIT licensed; the model weights keep their own licences.
