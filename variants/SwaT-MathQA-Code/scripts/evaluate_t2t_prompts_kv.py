"""HumanEval M3/P4 with frozen T2T prompt text and three full-cache handoffs."""

import argparse
import fcntl
import hashlib
import json
import os
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

import evaluate_plan_handoff as h
from src import config as t2t_config, protocols, runtime


OUT = h.ROOT / "evaluations/m3_t2t_prompts_kv_v1"
CFG = h.T2T / "configs"
MODELS = h.SWAT / "models/qwen"
ARCHIVE = Path("/home/lewis/DenseLatentCommunication/提示词模板.zip")
SELECTION = h.ROOT / "outputs/m3_plan_continuation_v1/selected.json"
CONDITION = "M3__humaneval__P4__sender_restated_q"
GROUPS = ("prefill_original", "decode_original", "decode_continued")
N = 164


def read(path):
    return json.loads(path.read_text())


def sha(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024**2), b""):
            value.update(chunk)
    return value.hexdigest()


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def records():
    result = [json.loads(line) for line in h.DATA.read_text().splitlines()]
    if [v["task_id"] for v in result] != [f"HumanEval/{i}" for i in range(N)]:
        raise ValueError("Unexpected HumanEval task set or order")
    return result


def isolation_probe():
    h.isolation.RUNTIME = Path("/mnt/hd/lewis/conda-envs/c2c")
    os.environ["T2T_HUMANEVAL_HELPER"] = str(h.T2T/"third_party/humaneval_execution.py")
    result = h.isolation.probe()
    if not result.get("passed"):
        raise RuntimeError(result)
    return result


def prompt_rows():
    os.environ["T2T_EXPERIMENT_FILE"] = str(CFG/"experiment.json")
    bundle = read(CFG/"prompts.json")
    with zipfile.ZipFile(ARCHIVE) as archive:
        name, = (n for n in archive.namelist() if n.endswith("prompt_assembly_generated_only_v1.json"))
        archived = json.loads(archive.read(name))["per_task"]["humaneval"]
        fields = ("sender_system", "sender_task", "restatement_instruction", "receiver_system", "receiver_task", "p0")
        if any(archived[k] != bundle["per_task"]["humaneval"][k] for k in fields):
            raise ValueError("HumanEval template differs from the frozen prompt archive")
    condition, = (c for c in t2t_config.conditions() if c["condition_id"] == CONDITION)
    sender_tok = h.load_tokenizer(MODELS/"Qwen3-4B")
    receiver_tok = h.load_tokenizer(MODELS/"Qwen3-0.6B")
    for filename in ("tokenizer.json", "tokenizer_config.json"):
        if sha(MODELS/"Qwen3-4B"/filename) != sha(MODELS/"Qwen3-0.6B"/filename):
            raise ValueError("The M3 native token alignment requires matching tokenizers")
    rows = []
    for i, record in enumerate(records()):
        raw = dict(prompt=h.source_prompt(record), task_id=record["task_id"])
        sample, _ = protocols.adapt("humaneval", raw, i)
        req = protocols.inputs(sample, condition, bundle)
        sender = runtime.render(sender_tok, req["sender_messages"])
        # The transferred KV is the sole carrier of question and generated message.
        # Use the real P4 serializer with an empty *text* payload for the local suffix.
        wire, _ = protocols.pack(condition, raw["task_id"], "")
        receiver_msgs = protocols.receiver_messages(req, wire)
        receiver = runtime.render(receiver_tok, receiver_msgs, req["receiver_prefix_messages"])
        encoded = sender_tok(sender["rendered_prompt"], add_special_tokens=False, return_offsets_mapping=True)
        if encoded["input_ids"] != sender["input_token_ids"]:
            raise ValueError("Renderer inputs differ from T2T runtime tokens")
        offsets = encoded["offset_mapping"]
        bounds = [0, len(sender["rendered_prompt"])]
        rows.append(dict(task_id=raw["task_id"], sender_messages=req["sender_messages"],
                         receiver_messages=receiver_msgs, sender_ids=encoded["input_ids"],
                         receiver_ids=receiver["input_token_ids"], receiver_boundary=receiver["boundary"],
                         virtual=h.virtual_positions(offsets, offsets, bounds, bounds, "interp").tolist(),
                         causal=h.cross_causal_limits(offsets, offsets, bounds, bounds).tolist()))
    if len({tuple(p["receiver_ids"]) for p in rows}) != 1:
        raise ValueError("The local P4 receiver should have no task-specific text")
    return rows


def inputs_to_pin():
    return [Path(__file__), Path(h.__file__), Path(protocols.__file__), Path(runtime.__file__), Path(t2t_config.__file__),
            CFG/"prompts.json", CFG/"experiment.json", ARCHIVE, SELECTION, h.DATA,
            h.T2T/"src/receiver_only/formatting.py", h.T2T/"src/isolation.py",
            h.T2T/"third_party/humaneval_execution.py"]


def prepare():
    rows = prompt_rows()
    isolation_probe()
    selection = read(SELECTION)
    if selection["step"] != 1350 or read(SELECTION.parent/"status.json")["state"] != "completed":
        raise ValueError("Expected the previously selected 1,350-step matched plan renderer")
    paths = [h.CHECKPOINT, Path(selection["checkpoints"]["plan"])]
    checkpoint_info = []
    for p in paths:
        st = p.stat()
        checkpoint_info.append(dict(path=str(p), sha256=sha(p), size=st.st_size, mtime_ns=st.st_mtime_ns))
    manifest = dict(tasks=N, condition=CONDITION, groups=list(GROUPS), prompts_digest=digest(rows),
                    receiver_answer_limit=h.ANSWER_LIMIT, thinking=False, precision="bfloat16", greedy=True,
                    source_limit="EOS or model capacity with space reserved for native receiver suffix and answer",
                    source_terminal_token="forward every sampled token including EOS for decoded conditions",
                    communication="full converted sender KV, then frozen native receiver prompt with empty text field",
                    checkpoints=checkpoint_info, files={str(p):sha(p) for p in inputs_to_pin()})
    for p in (OUT/"humaneval", OUT/"partial", OUT/"queue"):
        p.mkdir(exist_ok=True, parents=True)
    if (OUT/"manifest.json").exists() and read(OUT/"manifest.json") != manifest:
        raise ValueError("An experiment with a different manifest already exists")
    h.atomic_json(OUT/"prompts.json", rows)
    h.atomic_json(OUT/"manifest.json", manifest)
    print(f"Prepared {len(rows)} task prompts; manifest {digest(manifest)}", flush=True)


def load_inputs():
    manifest = read(OUT/"manifest.json")
    prompts = read(OUT/"prompts.json")
    if digest(prompts) != manifest["prompts_digest"] or len(prompts) != N:
        raise ValueError("Saved prompts changed")
    for name, value in manifest["files"].items():
        if sha(Path(name)) != value:
            raise ValueError(f"Experiment source or input changed: {name}")
    for ckpt in manifest["checkpoints"]:
        st = Path(ckpt["path"]).stat()
        if (st.st_size, st.st_mtime_ns) != (ckpt["size"], ckpt["mtime_ns"]):
            raise ValueError(f"Checkpoint changed: {ckpt['path']}")
    return manifest, prompts, digest(manifest)


def stop_ids(model):
    eos = model.generation_config.eos_token_id
    return set(eos if isinstance(eos, list) else [eos])


def answer(renderer, sender, receiver, tok, source, source_ids, prompt, record, probe):
    copied, nbytes = h.convert(sender, receiver, renderer, source, source_ids, prompt["virtual"], prompt["causal"])
    first = h.forward(receiver, prompt["receiver_ids"], copied)
    ids, _, finish = h.greedy(receiver, first, stop_ids(receiver), h.ANSWER_LIMIT)
    prediction = tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return dict(answer_ids=ids, prediction=prediction, finish_reason=finish,
                receiver_cache_bytes=nbytes, transferred_tokens=len(source_ids),
                execution=h.score(record, h.source_prompt(record), prediction, probe))


def decode_source(sender, start, limit, progress, path, deadline):
    generated = progress["sender_generated_ids"]
    if len(generated) > limit:
        raise ValueError("Previous generation exceeds capacity")
    eos = stop_ids(sender)
    current = start
    # A partial task may have crossed a booking boundary. Replay its actual IDs
    # one by one at their original positions before extending the very same cache.
    for i, token in enumerate(generated):
        if i % 32 == 0 and time.time() >= deadline:
            raise TimeoutError("reservation ending")
        current = h.forward(sender, [token], current.past_key_values)
    while len(generated) < limit and not (generated and generated[-1] in eos):
        if len(generated) % 16 == 0 and time.time() >= deadline:
            h.atomic_json(path, progress)
            raise TimeoutError("reservation ending")
        token = int(current.logits[0,-1].argmax())
        current = h.forward(sender, [token], current.past_key_values)
        generated.append(token)
        if len(generated) % 128 == 0:
            h.atomic_json(path, progress)
    reason = "eos" if generated[-1] in eos else "context_capacity"
    return current.past_key_values, reason


def verify_row(row, prompt, signature):
    if (row["task_id"], row["manifest"]) != (prompt["task_id"], signature):
        raise ValueError("Foreign task output")
    if set(row["groups"]) != set(GROUPS):
        raise ValueError("Incomplete three-way result")
    generated = row["sender_generated_ids"]
    if not generated or row["sender_finish_reason"] not in {"eos","context_capacity"}:
        raise ValueError("Missing upstream decode")
    for group, result in row["groups"].items():
        expected = len(prompt["sender_ids"]) + (0 if group == GROUPS[0] else len(generated))
        if (result["transferred_tokens"] != expected or result["execution"]["pass@1"] not in (0,1)
                or len(result["answer_ids"]) > h.ANSWER_LIMIT):
            raise ValueError(f"Invalid score or incomplete cache for {group}")
    if row["groups"][GROUPS[1]]["receiver_cache_bytes"] != row["groups"][GROUPS[2]]["receiver_cache_bytes"]:
        raise ValueError("Decoded conditions must render the same cache dimensions")


def evaluate_one(index, prompt, record, signature, original, continued, sender, receiver, tok, probe, deadline):
    target = OUT/"humaneval"/f"{index}.json"
    partial = OUT/"partial"/f"{index}.json"
    row = (read(partial) if partial.exists() else
           dict(task_id=record["task_id"], manifest=signature, groups={}, sender_generated_ids=[]))
    if row["task_id"] != prompt["task_id"] or row["manifest"] != signature:
        raise ValueError("Mismatched partial result")
    prefix = prompt["sender_ids"]
    first = h.forward(sender, prefix, h.full_sender_cache())
    if GROUPS[0] not in row["groups"]:
        row["groups"][GROUPS[0]] = answer(original, sender, receiver, tok, first.past_key_values, prefix,
                                          prompt, record, probe)
        h.atomic_json(partial, row)
    limit = min(sender.config.max_position_embeddings,
                receiver.config.max_position_embeddings - len(prompt["receiver_ids"]) - h.ANSWER_LIMIT) - len(prefix)
    if limit <= 0:
        raise ValueError("No context capacity left for the upstream message")
    live, reason = decode_source(sender, first, limit, row, partial, deadline)
    extra = row["sender_generated_ids"]
    row["sender_finish_reason"] = reason
    row["sender_text"] = tok.decode(extra, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    h.atomic_json(partial, row)
    ids = prefix + extra
    for group, renderer in ((GROUPS[1], original), (GROUPS[2], continued)):
        if time.time() >= deadline:
            raise TimeoutError("reservation ending")
        if group not in row["groups"]:
            row["groups"][group] = answer(renderer, sender, receiver, tok, live, ids, prompt, record, probe)
            h.atomic_json(partial, row)
    verify_row(row, prompt, signature)
    h.atomic_json(target, row)
    partial.unlink(missing_ok=True)


@torch.inference_mode()
def worker(shard, shards, end):
    deadline = end - 180
    if time.time() >= deadline:
        return 75
    manifest, prompts, signature = load_inputs()
    if "RTX PRO 6000" not in torch.cuda.get_device_name():
        raise RuntimeError("Expected the reserved PRO 6000")
    probe = isolation_probe()
    renderers = []
    for ckpt in manifest["checkpoints"]:
        renderer, meta = h.load_renderer_checkpoint(Path(ckpt["path"]), "cuda:0")
        if (Path(meta["sender_model"]) != MODELS/"Qwen3-4B" or Path(meta["receiver_model"]) != MODELS/"Qwen3-0.6B"
                or renderer.token_alignment != "native" or not meta["args"]["causal_cross_attention"]):
            raise ValueError("Unexpected M3 renderer")
        renderers.append(renderer.eval().requires_grad_(False))
        del meta
    tok = h.load_tokenizer(MODELS/"Qwen3-0.6B")
    sender = h.load_model(MODELS/"Qwen3-4B", torch.bfloat16, "cuda:0")
    receiver = h.load_model(MODELS/"Qwen3-0.6B", torch.bfloat16, "cuda:0")
    for i, record in enumerate(records()):
        if i % shards != shard:
            continue
        target = OUT/"humaneval"/f"{i}.json"
        if target.exists():
            verify_row(read(target), prompts[i], signature)
            continue
        if time.time() >= deadline:
            return 75
        try:
            evaluate_one(i, prompts[i], record, signature, *renderers, sender, receiver, tok, probe, deadline)
        except TimeoutError:
            return 75
        print(f"Completed all three conditions for {record['task_id']}", flush=True)
    return 0


def summarize():
    _, prompts, signature = load_inputs()
    scores = {g:[] for g in GROUPS}
    for i, prompt in enumerate(prompts):
        row = read(OUT/"humaneval"/f"{i}.json")
        verify_row(row, prompt, signature)
        for g in GROUPS:
            scores[g].append(int(row["groups"][g]["execution"]["pass@1"]))
    results = {g:dict(passed=sum(v), tasks=N, pass_at_1=sum(v)/N) for g,v in scores.items()}
    pairs = {}
    for a,b in ((GROUPS[1],GROUPS[0]), (GROUPS[2],GROUPS[1]), (GROUPS[2],GROUPS[0])):
        delta = np.asarray(scores[a]) - np.asarray(scores[b])
        boots = np.random.default_rng(42).choice(delta, (10000,N)).mean(axis=1)
        pairs[f"{a}_minus_{b}"] = dict(gained=int((delta>0).sum()), lost=int((delta<0).sum()),
                                        delta_pp=100*float(delta.mean()), ci95_pp=(100*np.quantile(boots,[.025,.975])).tolist())
    h.atomic_json(OUT/"summary.json", dict(manifest=signature, tasks=N, groups=results, paired=pairs))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--summarize", action="store_true")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=3)
    p.add_argument("--end", type=float, default=0)
    args = p.parse_args()
    if args.prepare:
        prepare()
    elif args.summarize:
        summarize()
    else:
        if not 0 <= args.shard < args.shards:
            p.error("invalid shard")
        with (OUT/"queue"/f"shard_{args.shard}.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            raise SystemExit(worker(args.shard, args.shards, args.end))
