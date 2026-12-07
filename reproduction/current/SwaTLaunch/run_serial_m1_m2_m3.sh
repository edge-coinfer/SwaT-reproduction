#!/usr/bin/env bash
set -euo pipefail

REPO=/mnt/hd2/lewis/SwaTReproduction
PYTHON="$REPO/env3.10/bin/python"
BASE=/home/lewis/SwaTLaunch/base_training_config.json
RUN_ROOT="$REPO/outputs/subproblem4_original_recipe"

export MULTIKV_DATASETS_ROOT="$REPO/datasets"
export MULTIKV_MODELS_ROOT="$REPO/models"
export MULTIKV_SCRATCH_ROOT="$REPO/scratch"
export MULTIKV_PYTHON="$PYTHON"
export MULTIKV_VLLM_PYTHON="$PYTHON"
export MULTIKV_TEXMF_ROOT="$REPO/texmf"
export HF_HOME="$REPO/cache/huggingface"
export HF_DATASETS_CACHE="$REPO/datasets/hf_datasets"
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
export TMPDIR="$REPO/tmp"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy

mkdir -p "$RUN_ROOT" "$MULTIKV_SCRATCH_ROOT" "$TMPDIR"

run_pair() {
  local pair="$1"
  local sender="$2"
  local receiver="$3"
  local blocks="$4"
  local run="$RUN_ROOT/$pair"
  local input="$run/input_config.json"

  mkdir -p "$run"
  jq --arg sender "$sender" --arg receiver "$receiver" --argjson blocks "$blocks" \
    '.sender = $sender | .receiver = $receiver | .train_common.args["n-layers"] = $blocks' \
    "$BASE" > "$input"

  "$PYTHON" "$REPO/scripts/exp1/run.py" prepare --config "$input" --run "$run"
  if [[ "${SWAT_PREPARE_ONLY:-0}" == "1" ]]; then
    return
  fi
  "$PYTHON" -u "$REPO/multiagent/gpu_queue.py" \
    --commands "$run/queue.json" --gpus 1 --stop-on-failure --name "swat_${pair}"
}

run_pair \
  m1_qwen3_0.6b_to_qwen3_1.7b \
  "$REPO/models/qwen/Qwen3-0.6B" \
  "$REPO/models/qwen/Qwen3-1.7B" \
  7

run_pair \
  m2_qwen3_0.6b_to_qwen3_4b \
  "$REPO/models/qwen/Qwen3-0.6B" \
  "$REPO/models/qwen/Qwen3-4B" \
  9

run_pair \
  m3_qwen3_4b_to_qwen3_0.6b \
  "$REPO/models/qwen/Qwen3-4B" \
  "$REPO/models/qwen/Qwen3-0.6B" \
  7
