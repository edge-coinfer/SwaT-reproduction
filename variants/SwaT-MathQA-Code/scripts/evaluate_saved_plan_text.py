"""Replay the exact saved M3 transcript with receiver-native KV for the paired text control."""

import argparse
import fcntl
import json
import os
from pathlib import Path

import numpy as np
import torch

import evaluate_plan_handoff as exp


OUT = exp.RESULTS / "native_text"


@torch.inference_mode()
def run(shard, shards):
    if "RTX PRO 6000" not in torch.cuda.get_device_name():
        raise RuntimeError("Unexpected GPU for the paired control")
    exp.isolation.RUNTIME = Path("/mnt/hd/lewis/conda-envs/c2c")
    os.environ["T2T_HUMANEVAL_HELPER"] = str(exp.T2T / "third_party/humaneval_execution.py")
    probe = exp.isolation.probe()
    if not probe.get("passed"):
        raise RuntimeError(probe)
    model_path = exp.SWAT / "models/qwen/Qwen3-0.6B"
    tokenizer = exp.load_tokenizer(model_path)
    receiver = exp.load_model(model_path, torch.bfloat16, "cuda")
    stop = exp.eos_ids(tokenizer)
    records = [json.loads(line) for line in exp.DATA.open()]
    for r in records[shard::shards]:
        number = r["task_id"].split("/")[-1]
        saved = json.loads((exp.RESULTS / "tasks" / f"{number}.json").read_text())
        path = OUT / f"{number}.json"
        if path.exists():
            existing = json.loads(path.read_text())
            if existing["task_id"] != r["task_id"] or set(existing["conditions"]) != {"empty", "plan"}:
                raise ValueError(f"Incomplete native result {path}")
            continue
        result = {"task_id": r["task_id"], "conditions": {}}
        for name in ("empty", "plan"):
            branch = saved["conditions"][name]
            prefix = saved["common_prefix_ids"] + branch["inserted_ids"] + saved["assistant_close_ids"]
            assert len(prefix) == branch["transferred_tokens"] and saved["task_id"] == r["task_id"]
            native = exp.forward(receiver, prefix, exp.full_sender_cache()).past_key_values
            first = exp.forward(receiver, saved["receiver_local_suffix_ids"], native)
            ids, _, finish = exp.greedy(receiver, first, stop, exp.ANSWER_LIMIT)
            answer = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            result["conditions"][name] = {
                "prediction": answer, "answer_ids": ids, "finish_reason": finish,
                "execution": exp.score(r, exp.source_prompt(r), answer, probe),
            }
        exp.atomic_json(path, result)
        print(r["task_id"], flush=True)


def summarize():
    pairs = []
    for n in range(164):
        cache = json.loads((exp.RESULTS / "tasks" / f"{n}.json").read_text())
        text = json.loads((OUT / f"{n}.json").read_text())
        assert cache["task_id"] == text["task_id"] == f"HumanEval/{n}"
        pairs.append([int(row["conditions"][name]["execution"]["pass@1"])
                      for row in (cache, text) for name in ("empty", "plan")])
    cache_empty, cache_plan, text_empty, text_plan = np.array(pairs).T
    summary = {"tasks": len(pairs), "native_empty_passed": int(text_empty.sum()),
               "native_plan_passed": int(text_plan.sum())}
    for name, delta in (("native_plan_minus_empty", text_plan - text_empty),
                        ("native_gain_minus_cache_gain", (text_plan - text_empty) - (cache_plan - cache_empty)),
                        ("native_plan_minus_converted_plan", text_plan - cache_plan)):
        boot = np.random.default_rng(42).choice(delta, (10000, len(delta))).mean(1)
        summary[name] = {"delta_pp": float(100 * delta.mean()), "ci95_pp": (100 * np.quantile(boot,[.025,.975])).tolist()}
    summary["native_plan_gains"] = int(((text_plan == 1) & (text_empty == 0)).sum())
    summary["native_plan_losses"] = int(((text_plan == 0) & (text_empty == 1)).sum())
    exp.atomic_json(exp.RESULTS / "native_text_summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("invalid shard index")
    OUT.mkdir(exist_ok=True)
    if args.summarize:
        summarize()
    else:
        with (OUT / f"worker_{args.shard}.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(args.shard, args.shards)
