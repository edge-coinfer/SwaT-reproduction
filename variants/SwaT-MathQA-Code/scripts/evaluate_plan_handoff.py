"""M3 HumanEval: hand off the live prompt and optional plan KV to the frozen renderer."""

import argparse
import fcntl
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent
SWAT = WORK / "SwaTReproduction"
T2T = WORK / "diagnostics/multi_method_20261121/sources/t2t-experiments"
sys.path[:0] = [str(SWAT), str(T2T), str(WORK / "Subproblem4UnifiedReproduction/scripts")]
os.environ.setdefault("MULTIKV_DATASETS_ROOT", str(SWAT / "datasets"))
os.environ.setdefault("MULTIKV_MODELS_ROOT", str(SWAT / "models"))

from multiagent.dataset.c2c import apply_chat_template
from multiagent.dataset.c2c_cross_family import cross_causal_limits, virtual_positions
from multiagent.evaluation.utils import eos_ids, load_model, load_tokenizer
from multiagent.model.cache_renderer import flatten_sender_cache, load_renderer_checkpoint, pred_to_cache
from multiagent.model.unaware_comm import cache_layer, full_sender_cache, tuple_to_dynamic_cache
from score_humaneval import source_prompt
from src import isolation
from src.receiver_only.formatting import normalize_code

CHECKPOINT = ROOT / "outputs/m3_qwen3_4b_to_qwen3_0.6b/stage2_balanced_mqc/exit-checkpoint-24000/renderer.pt"
DATA = WORK / "Subproblem4UnifiedReproduction/data/canonical/eval/humaneval_test.jsonl"
RESULTS = ROOT / "evaluations/humaneval_p4_m3_plan_handoff_v1"
PLAN_INSTRUCTION = (
    "Give the downstream solver a brief plan in at most two sentences. Describe the algorithm "
    "and one important edge case. Do not write Python code or a complete implementation."
)
NEUTRAL = "This is a neutral record. The entry has been received. The message is part of the record. "
PLAN_LIMIT = 128
ANSWER_LIMIT = 512
CONDITIONS = ("empty", "plan", "neutral")


def atomic_json(path, data):
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def input_ids(ids):
    return torch.tensor([ids], dtype=torch.long, device="cuda")


def forward(model, ids, cache):
    return model(input_ids=input_ids(ids), past_key_values=cache, use_cache=True, logits_to_keep=1)


def greedy(model, result, stop, limit):
    """Every non-EOS token, including the last, is forwarded before returning its cache."""
    generated = []
    for _ in range(limit):
        token = int(result.logits[0, -1].argmax())
        if token in stop:
            return generated, result.past_key_values, "eos"
        generated.append(token)
        result = forward(model, [token], result.past_key_values)
    return generated, result.past_key_values, "limit"


def transcript(tokenizer, question, task):
    messages = [
        {"role": "system", "content": task["receiver_system"]},
        {"role": "user", "content": f"<TASK>\n{question}\n</TASK>\n\n{PLAN_INSTRUCTION}"},
    ]
    prefix = apply_chat_template(tokenizer, messages, add_generation_prompt=True)
    user_turn = [{"role": "user", "content": task["receiver_task"]}]
    local_suffix = apply_chat_template(tokenizer, user_turn, add_generation_prompt=True)
    close = "<|im_end|>\n"
    # Verify the real chat template's assistant close and following local user turn.
    sentinel = "A short planning note."
    complete = apply_chat_template(
        tokenizer, messages + [{"role": "assistant", "content": sentinel}] + user_turn,
        add_generation_prompt=True
    )
    if not complete.endswith(sentinel + close + local_suffix):
        raise ValueError("The chat template does not support this turn boundary")
    encoded = tokenizer(prefix, add_special_tokens=False, return_offsets_mapping=True)
    offsets = encoded["offset_mapping"]
    endpoints = [0, len(prefix)]
    virtual = virtual_positions(offsets, offsets, endpoints, endpoints, "interp").tolist()
    causal = cross_causal_limits(offsets, offsets, endpoints, endpoints).tolist()
    return (encoded["input_ids"], virtual, causal, tokenizer.encode(close, add_special_tokens=False),
            tokenizer.encode(local_suffix, add_special_tokens=False))


def convert(sender, receiver, renderer, source_cache, ids, virtual, causal):
    length = len(ids)
    if source_cache.get_seq_length() != length:
        raise ValueError("Sender KV does not cover the full token sequence")
    pos = torch.arange(length, device="cuda")[None, :]
    memory = flatten_sender_cache(sender, source_cache, pos)
    # In M3 the tokenizers match byte for byte. Generated token IDs are used directly
    # on both sides, preserving non-canonical BPE sequences the model can emit.
    start = len(virtual)
    vpos = torch.tensor([virtual + list(range(start, length))], dtype=torch.float32, device="cuda")
    limits = input_ids(causal + list(range(start + 1, length + 1)))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        rendered = renderer(receiver.get_input_embeddings()(input_ids(ids)), pos, memory, vpos, None, limits)
    pairs = pred_to_cache(receiver, rendered, pos, receiver.dtype)
    if any(k.shape[-2] != length or v.shape[-2] != length for k, v in pairs):
        raise ValueError("A rendered receiver layer lost prefix positions")
    nbytes = sum(t.numel() * t.element_size() for pair in pairs for t in pair)
    return tuple_to_dynamic_cache(pairs, receiver.config), nbytes


def verify_native(receiver, tokenizer, prefix, suffix):
    continuation = tokenizer.encode("    result = []\n    for item in items:\n        result.append(item)\n", add_special_tokens=False)
    probe_tokens = suffix + (continuation * 3)[:32]
    combined = receiver(input_ids=input_ids(prefix + probe_tokens), use_cache=False).logits[0, len(prefix):].float()
    base = forward(receiver, prefix, full_sender_cache()).past_key_values
    pairs = [cache_layer(base, i) for i in range(receiver.config.num_hidden_layers)]
    imported = tuple_to_dynamic_cache(pairs, receiver.config)
    split = receiver(input_ids=input_ids(probe_tokens), past_key_values=imported, use_cache=True).logits[0].float()
    left, right = combined.log_softmax(-1), split.log_softmax(-1)
    kl = (left.exp() * (left - right)).sum(-1)
    info = {"positions": len(probe_tokens), "mean_kl": kl.mean().item(),
            "max_kl": kl.max().item(), "top1_agreement": (left.argmax(-1) == right.argmax(-1)).float().mean().item()}
    if not torch.isfinite(kl).all() or info["mean_kl"] > 0.01:
        raise ValueError(f"Native receiver KV handoff diverged: {info}")
    return info


def score(record, question, output, probe):
    problem = {"prompt": question, "entry_point": record["entry_point"], "test": record["test"]}
    result = isolation.evaluate(problem, normalize_code(output, question), probe)
    if result.get("pass@1") not in (0, 1) or result.get("status") == "sandbox_process_timeout":
        raise RuntimeError(f"HumanEval scorer infrastructure failure: {result}")
    return result


def summarize(records):
    rows = [json.loads((RESULTS / "tasks" / f"{r['task_id'].split('/')[-1]}.json").read_text()) for r in records]
    if len(rows) != 164 or [r["task_id"] for r in rows] != [r["task_id"] for r in records]:
        raise ValueError("Incomplete or misaligned HumanEval records")
    summary = {"tasks": len(rows), "conditions": {}, "paired": {}}
    scores = {}
    for name in CONDITIONS:
        group = [r["conditions"][name] for r in rows]
        scores[name] = np.array([int(a["execution"]["pass@1"]) for a in group])
        summary["conditions"][name] = {
            "passed": int(scores[name].sum()), "pass_at_1": float(scores[name].mean()),
            "mean_cache_bytes": float(np.mean([a["receiver_cache_bytes"] for a in group])),
            "answer_cutoffs": sum(a["finish_reason"] == "limit" for a in group),
        }
    summary["mean_plan_tokens"] = float(np.mean([len(r["plan_ids"]) for r in rows]))
    summary["plan_cutoffs"] = sum(r["plan_finish_reason"] == "limit" for r in rows)
    summary["mean_sender_decode_seconds"] = float(np.mean([r["sender_decode_seconds"] for r in rows]))
    for baseline in ("empty", "neutral"):
        delta = scores["plan"] - scores[baseline]
        trial = np.random.default_rng(42).choice(delta, (10000, len(rows))).mean(1)
        summary["paired"]["plan_minus_" + baseline] = {
            "gains": int((delta == 1).sum()), "losses": int((delta == -1).sum()),
            "delta_pp": float(100 * delta.mean()), "ci95_pp": (100 * np.quantile(trial, [.025,.975])).tolist(),
        }
    atomic_json(RESULTS / "summary.json", summary)
    print(json.dumps(summary), flush=True)


@torch.inference_mode()
def run(args, records):
    device_name = torch.cuda.get_device_name(0)
    if "RTX PRO 6000" not in device_name:
        raise RuntimeError(f"Unexpected evaluation GPU: {device_name}")
    isolation.RUNTIME = Path("/mnt/hd/lewis/conda-envs/c2c")
    os.environ["T2T_HUMANEVAL_HELPER"] = str(T2T / "third_party/humaneval_execution.py")
    probe = isolation.probe()
    if not probe.get("passed"):
        raise RuntimeError(probe)
    renderer, payload = load_renderer_checkpoint(CHECKPOINT, "cuda")
    if renderer.token_alignment != "native" or not payload["args"]["causal_cross_attention"]:
        raise ValueError("Unexpected M3 checkpoint alignment")
    sender_path, receiver_path = (Path(payload[f"{role}_model"]) for role in ("sender", "receiver"))
    for name in ("tokenizer.json", "tokenizer_config.json"):
        if (sender_path / name).read_bytes() != (receiver_path / name).read_bytes():
            raise ValueError("This evaluation requires the shared M3 tokenizer and chat template")
    del payload
    tokenizer = load_tokenizer(sender_path)
    sender = load_model(sender_path, torch.bfloat16, "cuda")
    receiver = load_model(receiver_path, torch.bfloat16, "cuda")
    stop = eos_ids(tokenizer)
    neutral = tokenizer.encode(NEUTRAL * 24, add_special_tokens=False)
    assert len(neutral) >= PLAN_LIMIT
    task = json.loads((T2T / "configs/prompts.json").read_text())["per_task"]["humaneval"]
    for record in records[args.shard::args.shards]:
        task_id = record["task_id"]
        number = int(task_id.split("/")[-1])
        target = RESULTS / "tasks" / f"{number}.json"
        if target.exists():
            saved = json.loads(target.read_text())
            if saved["task_id"] != task_id or set(saved["conditions"]) != set(CONDITIONS):
                raise ValueError(f"Incomplete record: {target}")
            continue
        question = source_prompt(record)
        prefix, virtual, causal, close, suffix = transcript(tokenizer, question, task)
        if number == 0:
            check = verify_native(receiver, tokenizer, prefix + close, suffix)
            atomic_json(RESULTS / "native_handoff_check.json", check)
            print("native_handoff", check, flush=True)
        initial = forward(sender, prefix, full_sender_cache())
        torch.cuda.synchronize()
        start = time.perf_counter()
        plan_ids, plan_cache, reason = greedy(sender, initial, stop, PLAN_LIMIT)
        torch.cuda.synchronize()
        result = {"task_id": task_id, "common_prefix_ids": prefix, "assistant_close_ids": close,
                  "receiver_local_suffix_ids": suffix, "plan_ids": plan_ids,
                  "plan": tokenizer.decode(plan_ids), "plan_finish_reason": reason,
                  "sender_decode_seconds": time.perf_counter() - start, "conditions": {}}
        for name, extra in (("plan", plan_ids), ("empty", []), ("neutral", neutral[:len(plan_ids)])):
            if name == "plan":
                live = forward(sender, close, plan_cache).past_key_values
            else:
                live = forward(sender, prefix, full_sender_cache()).past_key_values
                for token in extra:
                    live = forward(sender, [token], live).past_key_values
                live = forward(sender, close, live).past_key_values
            ids = prefix + extra + close
            cache, nbytes = convert(sender, receiver, renderer, live, ids, virtual, causal)
            first = forward(receiver, suffix, cache)
            answer_ids, _, finish = greedy(receiver, first, stop, ANSWER_LIMIT)
            answer = tokenizer.decode(answer_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            result["conditions"][name] = {
                "inserted_ids": extra, "transferred_tokens": len(ids), "receiver_cache_bytes": nbytes,
                "answer_ids": answer_ids, "prediction": answer, "finish_reason": finish,
                "execution": score(record, question, answer, probe),
            }
        atomic_json(target, result)
        print(task_id, {k: v["execution"]["pass@1"] for k,v in result["conditions"].items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.shard < args.shards:
        parser.error("invalid shard index")
    records = [json.loads(line) for line in DATA.open()]
    assert len(records) == len({r["task_id"] for r in records}) == 164
    if args.summarize:
        summarize(records)
        return
    (RESULTS / "tasks").mkdir(parents=True, exist_ok=True)
    with (RESULTS / "run.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        spec = {"script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "dataset_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
                "checkpoint": str(CHECKPOINT), "checkpoint_size": CHECKPOINT.stat().st_size,
                "checkpoint_mtime_ns": CHECKPOINT.stat().st_mtime_ns, "plan_limit": PLAN_LIMIT,
                "answer_limit": ANSWER_LIMIT, "shards": args.shards, "conditions": list(CONDITIONS)}
        manifest = RESULTS / "config.json"
        if manifest.exists() and json.loads(manifest.read_text()) != spec:
            raise RuntimeError("Configuration differs from this run")
        atomic_json(manifest, spec)
    with (RESULTS / f"worker_{args.shard}.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, records)


if __name__ == "__main__":
    main()
