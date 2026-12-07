"""Decision contract for M3 HumanEval/P4. Safe to import in the CPU booking supervisor."""

import hashlib
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FIRST = ROOT/"evaluations/m3_t2t_prompts_kv_v1"
TRAINING = ROOT/"outputs/m3_t2t_prompt_continuation_v1"
RETEST = ROOT/"evaluations/m3_t2t_prompts_kv_retest_v1"
GROUPS = ("prefill_original", "decode_original", "decode_continued")
RETEST_GROUPS = ("prefill_prefill_trained", "decode_prefill_trained", "decode_decode_trained")
TOTAL = 164
BASELINE = 78


def read(path):
    return json.loads(path.read_text())


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n")
    tmp.replace(path)


def scores(summary, names):
    if summary["tasks"] != TOTAL or set(summary["groups"]) != set(names):
        raise ValueError("Three complete HumanEval conditions are required")
    result = {}
    for name in names:
        cell = summary["groups"][name]
        passed = cell["passed"]
        if (cell["tasks"] != TOTAL or type(passed) is not int or not 0 <= passed <= TOTAL
                or abs(passed/TOTAL - cell["pass_at_1"]) > 1e-10):
            raise ValueError(f"Invalid full-set pass@1 for {name}")
        result[name] = passed
    return result


def decision(first=FIRST):
    summary = read(first/"summary.json")
    if summary["manifest"] != digest(read(first/"manifest.json")):
        raise ValueError("First-round summary belongs to another experiment")
    counts = scores(summary, GROUPS)
    record = dict(first_summary=digest(summary), baseline_passed=BASELINE, tasks=TOTAL,
                  passed=counts, needs_training=max(counts.values()) < BASELINE)
    path = first/"queue/baseline_decision.json"
    if path.exists():
        if read(path) != record:
            raise ValueError("First-round results changed after the decision")
    else:
        actual = {g:0 for g in GROUPS}
        for i in range(TOTAL):
            row = read(first/"humaneval"/f"{i}.json")
            if row["task_id"] != f"HumanEval/{i}" or row["manifest"] != summary["manifest"] or set(row["groups"]) != set(GROUPS):
                raise ValueError(f"Invalid first-round row {i}")
            for group in GROUPS:
                passed = row["groups"][group]["execution"]["pass@1"]
                if passed not in (0, 1):
                    raise ValueError("Incomplete execution score")
                actual[group] += int(passed)
        if actual != counts:
            raise ValueError("Summary disagrees with per-task scores")
        write(path,record)
    return record


def require_trigger():
    if not decision()["needs_training"]:
        raise RuntimeError("At least one first-round condition reached the T2T baseline")
