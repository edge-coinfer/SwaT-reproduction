#!/usr/bin/env bash
set -euo pipefail
umask 027

out="$(cd -- "$(dirname -- "$0")" && pwd)"
swat=/mnt/hd2/lewis/SwaTReproduction
project=/home/lewis/Subproblem4UnifiedReproduction
original="$swat/outputs/subproblem4_original_recipe"
evaluator="$project/scripts/evaluate_swat_unified_no_am.py"
python="$swat/env3.10/bin/python"
reserve=(/usr/bin/python3 /mnt/hd2/lewis/gpu-reserve.py)
booking="${1:?reservation ID required}"
gpu=GPU-df73fd69-fe53-fbe1-54eb-d824ebe66761

exec 9>"$out/queue.lock"
flock -n 9 || exit 1
mkdir -p "$out/logs"
status() {
  printf '%s %s\n' "$(date -Iseconds)" "$*" > "$out/queue.status.tmp"
  mv "$out/queue.status.tmp" "$out/queue.status"
  cat "$out/queue.status" >> "$out/logs/parallel.events"
}
phase=preflight
trap 'rc=$?; if (( rc != 0 )); then status "stopped phase=$phase exit=$rc reservation=$booking"; fi' EXIT
export MULTIKV_DATASETS_ROOT="$swat/datasets" MULTIKV_MODELS_ROOT="$swat/models"
export MULTIKV_SCRATCH_ROOT="$swat/scratch" MULTIKV_TEXMF_ROOT="$swat/texmf"
export MULTIKV_PYTHON="$python" MULTIKV_VLLM_PYTHON="$python"
export HF_HOME="$swat/datasets/hf_home" HF_DATASETS_CACHE="$swat/datasets/hf_datasets"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TMPDIR="$swat/tmp"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="$swat:$project/scripts"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy

"${reserve[@]}" show "$booking" > "$out/reservation.json"
jq -e '.reservation | .status == "active" and .resource_ids == [2] and .share_count == 1' "$out/reservation.json" >/dev/null
start=$(date -d "$(jq -r '.reservation.starts_at' "$out/reservation.json")" +%s)
end=$(date -d "$(jq -r '.reservation.ends_at' "$out/reservation.json")" +%s)
if (( $(date +%s) < start )); then
  "${reserve[@]}" resources | jq -e --arg gpu "$gpu" '
    any(.resources[]; .uuid == $gpu and .enabled and .fresh and (.current_reservations | length) == 0)
  ' >/dev/null
  live=$(nvidia-smi --id="$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)
  [[ -z "$live" ]] || { echo "GPU has live processes: $live"; exit 1; }
else
  "${reserve[@]}" check "$booking" --node 133 --linux-user "$(id -un)" |
    jq -e --arg gpu "$gpu" '.ready and .cuda_visible_devices == $gpu' >/dev/null
fi

declare -A names=([M1]=m1_qwen3_0.6b_to_qwen3_1.7b [M2]=m2_qwen3_0.6b_to_qwen3_4b [M3]=m3_qwen3_4b_to_qwen3_0.6b)
declare -A active=()
pending=(M1.gsm8k M2.hotpotqa M3.hotpotqa M1.hotpotqa M2.gsm8k M3.gsm8k)
limit=6
finished=0
failed=()
phase=parallel

run_condition() {
  local key="$1" pair="${1%.*}" dataset="${1#*.}" protocol=P4 expected=1319
  if [[ "$dataset" == hotpotqa ]]; then protocol=P3; expected=5918; fi
  local name="${names[$pair]}" seconds_left=$((end - $(date +%s) - 30))
  (( seconds_left > 0 )) || return 124
  local -a budget=(--am-head-budget-mode uniform)
  if [[ "$pair" == M2 ]]; then
    budget=(--am-head-budget-mode precomputed --am-head-budget-path "$swat/multiagent/model/head_budget_optimization/head_budgets/Qwen3-4B/optimized_agnostic.json")
  fi
  local -a args=("$python" -u "$evaluator" --pair "$pair" --output-root "$out"
    --checkpoint "$original/$name/stage2/exit-checkpoint-24000/renderer.pt"
    --am-query-transfer "$original/am_query_transfer_original_recipe_v1/$pair/exit-checkpoint-2000/query_transfer.pt"
    --only-condition "$dataset:$protocol" --am-target-ratio 0.25 --am-budget-label medium
    --am-query-samples 10000 --am-physical-gpu "$gpu" --am-required-gpu-substring 'RTX PRO 6000' "${budget[@]}")
  printf '%q ' "${args[@]}" > "$out/logs/$key.command"
  local log="$out/logs/$key.log" offset=0 rc
  if [[ -f "$log" ]]; then offset=$(stat -c %s "$log"); fi
  if timeout --kill-after=15s "$seconds_left" "${args[@]}" >> "$log" 2>&1; then
    jq -e --arg gpu "$gpu" --argjson n "$expected" '
      .completed_rows == $n and .expected_rows == $n and .measurement_environment.gpu_uuid == $gpu
      and .communication_representation.am_target_ratio == 0.25
    ' "$out/$name/$dataset/$protocol/summary.json" >/dev/null || return 1
  else
    rc=$?
    if tail -c "+$((offset + 1))" "$log" | tail -c 16384 | rg -i 'CUDA out of memory|torch.OutOfMemoryError|CUBLAS_STATUS_ALLOC_FAILED' >/dev/null; then return 75; fi
    return "$rc"
  fi
}

while (( ${#pending[@]} || ${#active[@]} )); do
  while (( ${#pending[@]} && ${#active[@]} < limit )); do
    key="${pending[0]}"
    pending=("${pending[@]:1}")
    run_condition "$key" & active[$!]="$key"
    status "launched=$key active=${active[*]} finished=$finished pending=${pending[*]} reservation=$booking"
    if (( ${#pending[@]} && ${#active[@]} < limit )); then sleep 2; fi
  done
  rc=0
  pid=
  for child in "${!active[@]}"; do
    if ! kill -0 "$child" 2>/dev/null; then
      pid=$child
      wait "$pid" || rc=$?
      break
    fi
  done
  if [[ -z "$pid" ]]; then
    wait -n -p pid "${!active[@]}" || rc=$?
    [[ -n "${pid:-}" ]] || continue
  fi
  key="${active[$pid]}"
  unset 'active[$pid]'
  if (( rc == 0 )); then
    finished=$((finished + 1))
  elif (( rc == 75 && limit > 1 )); then
    limit=$((limit - 1))
    pending+=("$key")
  else
    failed+=("$key:$rc")
  fi
  status "exit=$key:$rc active=${active[*]} finished=$finished pending=${pending[*]} concurrency_limit=$limit failed=${failed[*]} reservation=$booking"
done
if (( ${#failed[@]} )); then phase="failed:${failed[*]}"; exit 1; fi
(( finished == 6 ))
status "completed pairs=M1,M2,M3 conditions=6 rows=21711 reservation=$booking"
version=$(jq -r '.reservation.version' "$out/reservation.json")
"${reserve[@]}" cancel "$booking" --if-version "$version" --reason 'SwaT 中档 Q10000 测评完成，释放剩余预约时段' > "$out/release.json" || echo 'Inspect reservation release status.' >&2
