#!/usr/bin/env bash
set -euo pipefail
umask 027

readonly ROOT="/mnt/hd2/lewis/SwaT-MathQA-Code"
readonly SOURCE="/mnt/hd2/lewis/ReproductionGitRepositories/SwaT-Reproduction"
readonly ASSETS="/mnt/hd2/lewis/SwaTReproduction"
readonly PYTHON="${ASSETS}/env3.10/bin/python"

export MULTIKV_DATASETS_ROOT="${ASSETS}/datasets"
export MULTIKV_MODELS_ROOT="${ASSETS}/models"
export MULTIKV_SCRATCH_ROOT="${ROOT}/scratch"
export MULTIKV_PYTHON="${PYTHON}"
export MULTIKV_VLLM_PYTHON="${PYTHON}"
export MULTIKV_TEXMF_ROOT="${ASSETS}/texmf"
export HF_HOME="${ROOT}/cache/huggingface"
export HF_DATASETS_CACHE="${ASSETS}/datasets/hf_datasets"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TMPDIR="${ROOT}/tmp"
export PYTHONPATH="${SOURCE}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy

install -d -m 0750 \
  "${ROOT}/cache/huggingface" "${ROOT}/configs" "${ROOT}/logs" \
  "${ROOT}/outputs" "${ROOT}/scratch" "${ROOT}/status" "${ROOT}/tmp"

exec 9>"${ROOT}/status/queue.lock"
if ! flock -n 9; then
  echo "another SwaT-MathQA-Code queue already holds ${ROOT}/status/queue.lock" >&2
  exit 1
fi

printf '%s\n' "$$" >"${ROOT}/status/queue.pid"
trap 'rm -f "${ROOT}/status/queue.pid"' EXIT

for pair in M1 M2 M3; do
  printf '%s starting %s balanced Phase-2 training on physical GPU 0\n' \
    "$(date --iso-8601=seconds)" "${pair}"
  "${PYTHON}" -u "${ROOT}/scripts/run_pair.py" "${pair}" \
    2>&1 | tee -a "${ROOT}/logs/${pair}_balanced_mqc.log"
done

printf '%s completed M1 M2 M3 balanced Phase-2 training\n' "$(date --iso-8601=seconds)"

