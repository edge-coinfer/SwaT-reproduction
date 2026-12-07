"""Check the archived predictions, per-question metrics and published condition totals."""
import csv
import gzip
import json
import math
from itertools import zip_longest
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
MEASURES = ["sender_input_tokens", "receiver_input_tokens", "receiver_output_tokens",
            "total_tokens", "inference_wall_ms", "logical_transmission_bytes"]
QUALITY = ["exact_match", "f1", "pass_at_1"]


def verify_condition(condition):
    root = RESULTS / condition["directory"]
    summary = json.loads((root / "summary.json").read_text())
    ids = set()
    sums = {key: 0 for key in MEASURES + QUALITY}
    score_file = root / "humaneval_scores.jsonl.gz"
    scores = {}
    if score_file.exists():
        with gzip.open(score_file, "rt") as stream:
            for line in stream:
                entry = json.loads(line)
                if entry["record_id"] in scores:
                    raise ValueError(f"Duplicate execution score in {score_file}")
                scores[entry["record_id"]] = entry["passed"]
    with gzip.open(root / "predictions.jsonl.gz", "rt") as raw, (root / "per_question.csv").open() as table:
        for line, row in zip_longest(raw, csv.DictReader(table)):
            if row is None or line is None:
                raise ValueError(f"Different record counts in {root}")
            prediction = json.loads(line)
            key = prediction["record_id"]
            if key != row["record_id"] or key in ids:
                raise ValueError(f"Record ID mismatch in {root}: {key}")
            ids.add(key)
            if "token_counts" in prediction:
                tokens = prediction["token_counts"]
                if "sender_prefill_tokens" in tokens:
                    sender, receiver = tokens["sender_prefill_tokens"], tokens["receiver_prompt_tokens"]
                else:
                    sender, receiver = tokens["sender_transferred_prefix_tokens"], tokens["receiver_suffix_prompt_tokens"]
                output = tokens["receiver_output_tokens"]
                elapsed = prediction["timing_ms"]["end_to_end_inference_wall_ms"]
                size = prediction["communication_bytes"]["logical_transmission_bytes"]
            else:
                sender, receiver = prediction["source_prompt_tokens"], prediction["receiver_prefill_tokens"]
                output = prediction["output_tokens"]
                elapsed, size = prediction["timing"]["total_compute_ms"], prediction["logical_transmission_bytes"]
            for name, value in zip(MEASURES, [sender, receiver, output, sender + receiver + output, elapsed, size]):
                if float(row[name]) != value:
                    raise ValueError(f"{root}: {key}: {name}")
                sums[name] += value
            for name in QUALITY:
                value = scores[key] if name == "pass_at_1" and scores else prediction["metrics"].get(name)
                if (None if not row[name] else float(row[name])) != value:
                    raise ValueError(f"{root}: {key}: {name}")
                if value is not None:
                    sums[name] += value
    n = len(ids)
    if n != int(condition["n"]) or n != summary["completed_rows"] or (score_file.exists() and ids != scores.keys()):
        raise ValueError(f"Condition size mismatch in {root}")
    for name in MEASURES:
        column = name if name == "total_tokens" else "total_" + name
        stored = condition[column]
        correct = math.isclose(float(stored), sums[name], rel_tol=1e-12) if name == "inference_wall_ms" else int(stored) == sums[name]
        if not correct:
            raise ValueError(f"Condition total mismatch in {root}: {name}")
    quality = summary.get("quality_statistics", summary.get("quality_means"))
    for name, value in quality.items():
        reported = value["mean"] if isinstance(value, dict) else value
        mean = sums[name] / n
        if not all(math.isclose(mean, float(v), abs_tol=1e-10) for v in (reported, condition["mean_" + name])):
            raise ValueError(f"Quality mean mismatch in {root}: {name}")
    return n


if __name__ == "__main__":
    with (RESULTS / "totals.csv").open() as index:
        conditions = list(csv.DictReader(index))
    dirs = {row["directory"] for row in conditions}
    archives = {str(p.parent.relative_to(RESULTS)) for p in RESULTS.rglob("predictions.jsonl.gz")}
    if dirs != archives or len(dirs) != len(conditions):
        raise ValueError("Condition index differs from archived prediction sets")
    count = sum(verify_condition(row) for row in conditions)
    print(f"Verified {len(conditions)} conditions and {count:,} predictions.")
