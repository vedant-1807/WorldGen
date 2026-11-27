#!/usr/bin/env bash
# Reproduce every number in the README on one machine. Each phase is one or more MLflow experiments.
# On an Apple M4 Pro (MPS, fp16) the whole series takes about two hours.
set -euo pipefail
cd "$(dirname "$0")/.."
export MLFLOW_DISABLE_AGENT_HINT=1 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
W="python -m worldgen"

$W layouts --out data/layouts --per-category 1
# run name of the default configuration, e.g. canny+depth-optimized-dpmpp_2m-s25-g7-c0.5-e0.6
DEFAULT_RUN=$(python -c "from worldgen.benchmark import run_name; from worldgen.config import GenerationConfig; print(run_name(GenerationConfig(), 'optimized', 'canny+depth'))")
BASELINE_RUN=$(python -c "from worldgen.benchmark import run_name; from worldgen.config import GenerationConfig; print(run_name(GenerationConfig(scheduler='ddim', num_inference_steps=50), 'optimized', 'canny+depth'))")

# 0. Conditioning strength pilot on three scenes: how much ControlNet, and for how many of the steps.
$W benchmark --out artifacts/benchmark/control_pilot --experiment wg-control-pilot \
   --modes canny+depth --categories medieval_castle cyberpunk_street tropical_beach_cove \
   --control-scales 0.4 0.6 0.8 --control-ends 0.5 0.75 1.0 --n 1

# 1. Prompt optimization: base vs optimized prompt template, both ControlNets, two seeds per scene.
$W benchmark --out artifacts/benchmark/prompt_styles --experiment wg-prompt-styles \
   --modes canny+depth --styles base optimized --n 2

# 2. Conditioning: plain txt2img vs edge, depth and both.
$W benchmark --out artifacts/benchmark/modes --experiment wg-conditioning \
   --modes none canny depth canny+depth --styles optimized --n 2

# 3. Guidance scale and ControlNet conditioning scale around the default.
$W benchmark --out artifacts/benchmark/guidance --experiment wg-guidance \
   --modes canny+depth --guidance 5 7 9
$W benchmark --out artifacts/benchmark/control_scale --experiment wg-control-scale \
   --modes canny+depth --control-scales 0.3 0.8 1.0

# 4. LoRA fine-tuning on the optimized-style generations, then the adapter at three strengths.
python scripts/build_train_set.py --from artifacts/benchmark/prompt_styles artifacts/benchmark/modes \
   artifacts/benchmark/guidance artifacts/benchmark/control_scale --style optimized --out data/train
$W train --data data/train --out artifacts/lora --steps 200 --grad-accum 4 --rank 8 --alpha 16 --log-every 5 --save-every 100 \
   --experiment wg-lora
$W benchmark --out artifacts/benchmark/lora --experiment wg-lora-eval \
   --modes canny+depth --lora artifacts/lora --lora-scales 0.0 0.5 1.0 --n 1

# 5. Sampler / step-count sweep for latency against the DDIM-50 baseline (six scenes, 18 configurations).
$W benchmark --out artifacts/benchmark/samplers --experiment wg-samplers \
   --modes canny+depth --categories medieval_castle enchanted_forest cyberpunk_street underwater_city floating_sky_islands tropical_beach_cove \
   --schedulers ddim pndm euler_a dpmpp_2m dpmpp_2m_karras unipc --steps 50 25 15 \
   --baseline "$BASELINE_RUN" --quality-tolerance 0.5

python scripts/export_mlflow.py
echo "default run: $DEFAULT_RUN"
echo "all experiments done"
