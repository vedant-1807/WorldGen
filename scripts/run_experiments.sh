#!/usr/bin/env bash
# Reproduce every number in the README on one machine. Each phase is one or more MLflow experiments.
# On an Apple M4 Pro (MPS, fp16) the whole series takes about two hours.
set -euo pipefail
cd "$(dirname "$0")/.."
export MLFLOW_DISABLE_AGENT_HINT=1 PYTHONWARNINGS=ignore PYTHONUNBUFFERED=1
W="python -m worldgen"

$W layouts --out data/layouts --per-category 1

# 1. Prompt optimization: base vs optimized prompt template, both ControlNets, two seeds per scene.
$W benchmark --out artifacts/benchmark/prompt_styles --experiment wg-prompt-styles \
   --modes canny+depth --styles base optimized --n 2

# 2. Conditioning: plain txt2img vs edge, depth and both.
$W benchmark --out artifacts/benchmark/modes --experiment wg-conditioning \
   --modes none canny depth canny+depth --styles optimized --n 2

# 3. Guidance scale and ControlNet conditioning scale around the default.
$W benchmark --out artifacts/benchmark/guidance --experiment wg-guidance \
   --modes canny+depth --guidance 5 7 9 --control-scales 0.8
$W benchmark --out artifacts/benchmark/control_scale --experiment wg-control-scale \
   --modes canny+depth --guidance 7 --control-scales 0.5 1.0

# 4. LoRA fine-tuning on the optimized-style generations, then the adapter at three strengths.
python scripts/build_train_set.py --from artifacts/benchmark/prompt_styles artifacts/benchmark/modes \
   artifacts/benchmark/guidance artifacts/benchmark/control_scale --style optimized --out data/train
$W train --data data/train --out artifacts/lora --steps 200 --grad-accum 4 --rank 8 --alpha 16 --log-every 5 --save-every 100 \
   --experiment wg-lora
$W benchmark --out artifacts/benchmark/lora --experiment wg-lora-eval \
   --modes canny+depth --lora artifacts/lora --lora-scales 0.0 0.5 1.0 --n 2

# 5. Sampler / step-count sweep for latency against the DDIM-50 baseline.
$W benchmark --out artifacts/benchmark/samplers --experiment wg-samplers \
   --modes canny+depth --schedulers ddim pndm euler_a dpmpp_2m dpmpp_2m_karras unipc --steps 50 25 15 \
   --baseline "canny+depth-optimized-ddim-s50-g7-c0.8" --quality-tolerance 0.5

python scripts/export_mlflow.py
echo "all experiments done"
