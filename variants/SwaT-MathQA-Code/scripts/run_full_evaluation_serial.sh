#!/usr/bin/env bash
set -euo pipefail
umask 027

readonly ROOT="/mnt/hd2/lewis/SwaT-MathQA-Code"
readonly SWAT="/mnt/hd2/lewis/SwaTReproduction"
readonly PROJECT="/home/lewis/Subproblem4UnifiedReproduction"
readonly PYTHON="${SWAT}/env3.10/bin/python"
readonly EVALUATOR="${PROJECT}/scripts/evaluate_swat_unified_no_am.py"
readonly PROMPT_ZIP="/home/lewis/DenseLatentCommunication/提示词模板.zip"
readonly OUTPUT_ROOT="${ROOT}/evaluations/full_hotp3_gsm8k_humaneval_p4_v1"
readonly STATUS="${ROOT}/status/full_evaluation.status"
readonly PID_FILE="${ROOT}/status/full_evaluation.pid"
readonly GPU=0
readonly EXPECTED_EVALUATOR_SHA256="2bacc58cae69389f90822cfae9c6d39b117f5abce8606c6aa1c12acce60e12d6"
readonly EXPECTED_PROMPT_SHA256="830ea90cac0c4d415b0d883361cddce42cd8dfa3e11552a39bb9c9aac5d1ec17"

export MULTIKV_DATASETS_ROOT="${SWAT}/datasets"
export MULTIKV_MODELS_ROOT="${SWAT}/models"
export MULTIKV_SCRATCH_ROOT="${ROOT}/scratch"
export MULTIKV_PYTHON="${PYTHON}"
export MULTIKV_VLLM_PYTHON="${PYTHON}"
export MULTIKV_TEXMF_ROOT="${SWAT}/texmf"
export HF_HOME="${ROOT}/cache/huggingface"
export HF_DATASETS_CACHE="${SWAT}/datasets/hf_datasets"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TMPDIR="${ROOT}/tmp"
export PYTHONPATH="${SWAT}:${PROJECT}/scripts"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${GPU}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy

install -d -m 0750 "${OUTPUT_ROOT}/logs" "${ROOT}/status" "${ROOT}/tmp"

exec 9>"${ROOT}/status/full_evaluation.lock"
if ! flock -n 9; then
  echo "another SwaT-MathQA-Code evaluation already holds the queue lock" >&2
  exit 1
fi

write_status() {
  printf '%s\t%s\n' "$(date --iso-8601=seconds)" "$1" >"${STATUS}"
}

checkpoint_for() {
  case "$1" in
    M1) printf '%s\n' "${ROOT}/outputs/m1_qwen3_0.6b_to_qwen3_1.7b/stage2_balanced_mqc/exit-checkpoint-24000/renderer.pt" ;;
    M2) printf '%s\n' "${ROOT}/outputs/m2_qwen3_0.6b_to_qwen3_4b/stage2_balanced_mqc/exit-checkpoint-24000/renderer.pt" ;;
    M3) printf '%s\n' "${ROOT}/outputs/m3_qwen3_4b_to_qwen3_0.6b/stage2_balanced_mqc/exit-checkpoint-24000/renderer.pt" ;;
    *) return 2 ;;
  esac
}

cleanup() {
  rm -f "${PID_FILE}"
}

trap 'write_status "stopped signal_received"; cleanup; exit 143' INT TERM
trap cleanup EXIT
printf '%s\n' "$$" >"${PID_FILE}"

actual_evaluator_sha256="$(sha256sum "${EVALUATOR}" | awk '{print $1}')"
actual_prompt_sha256="$(sha256sum "${PROMPT_ZIP}" | awk '{print $1}')"
[[ "${actual_evaluator_sha256}" == "${EXPECTED_EVALUATOR_SHA256}" ]] || {
  write_status "failed evaluator_checksum_mismatch actual=${actual_evaluator_sha256}"
  exit 1
}
[[ "${actual_prompt_sha256}" == "${EXPECTED_PROMPT_SHA256}" ]] || {
  write_status "failed prompt_checksum_mismatch actual=${actual_prompt_sha256}"
  exit 1
}

gpu_name="$(nvidia-smi --id="${GPU}" --query-gpu=name --format=csv,noheader | tr -d '\r')"
[[ "${gpu_name}" == *"RTX 3090"* ]] || {
  write_status "failed wrong_gpu gpu=${GPU} name=${gpu_name}"
  exit 1
}

for pair in M1 M2 M3; do
  checkpoint="$(checkpoint_for "${pair}")"
  [[ -f "${checkpoint}" ]] || {
    write_status "failed missing_checkpoint pair=${pair} path=${checkpoint}"
    exit 1
  }
done

write_status "starting pairs=M1,M2,M3 gpu=${GPU} conditions=hotpotqa:P3,gsm8k:P4,humaneval:P4 expected_total=22203"
for pair in M1 M2 M3; do
  checkpoint="$(checkpoint_for "${pair}")"
  write_status "evaluating pair=${pair} gpu=${GPU} conditions=hotpotqa:P3,gsm8k:P4,humaneval:P4"
  "${PYTHON}" -u "${EVALUATOR}" \
    --pair "${pair}" \
    --checkpoint "${checkpoint}" \
    --output-root "${OUTPUT_ROOT}" \
    --prompt-zip "${PROMPT_ZIP}" \
    --only-condition hotpotqa:P3 \
    --only-condition gsm8k:P4 \
    --only-condition humaneval:P4 \
    --max-length 8192 \
    --device cuda:0 \
    >>"${OUTPUT_ROOT}/logs/${pair}.log" 2>&1
done

write_status "completed pairs=M1,M2,M3 conditions=hotpotqa:P3,gsm8k:P4,humaneval:P4 expected_total=22203"
