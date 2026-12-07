"""Paired M3 continuation with shared frozen base models and independent renderers."""

import argparse
import copy
import fcntl
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import ConcatDataset

import prepare_plan_continuations as data

ASSETS = data.ROOT.parent / "SwaTReproduction"
SOURCE = data.ROOT.parent / "ReproductionGitRepositories/SwaT-Reproduction"
os.environ.setdefault("MULTIKV_DATASETS_ROOT", str(ASSETS / "datasets"))
os.environ.setdefault("MULTIKV_MODELS_ROOT", str(ASSETS / "models"))
sys.path.insert(0, str(SOURCE))
from multiagent.train import train_cache_renderer as trainer
from multiagent.dataset.c2c_token_alignment import alignment_config
from multiagent.model.cache_renderer import save_renderer_checkpoint

import evaluate_plan_handoff as handoff

OUT = data.OUT
BRANCHES = ("empty", "plan")
STEPS = 2700
INTERVAL = 675
ARGS_FILE = handoff.CHECKPOINT.parents[1] / "args.json"


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def status(state, step, **extra):
    handoff.atomic_json(OUT / "status.json", dict(state=state, step=step, target=STEPS,
                        updated_at=datetime.now().astimezone().isoformat(), **extra))


class MatchedCollator(trainer.RendererNextTokenCollator):
    def encode(self, sample):
        if isinstance(sample, dict):
            return sample
        return super().encode(sample)


def prepare_batch(row, tok, task):
    prefix, virtual, limits, close, suffix = handoff.transcript(tok, row["prefix"], task)
    labels = tok.encode(row["answer"], add_special_tokens=False) + [tok.eos_token_id]
    return prefix, virtual, limits, close, suffix, labels


def code_row(parts, extra):
    prefix, virtual, limits, close, suffix, target = parts
    ids = prefix + extra + close
    length = len(ids)
    return dict(sender_ids=ids, receiver_ids=ids,
                virtual_positions=virtual + list(range(len(prefix), length)),
                cross_causal_limits=limits + list(range(len(prefix) + 1, length + 1)),
                decode_start=length, decode_ids=suffix + target[:-1],
                labels=[-100] * (len(suffix) - 1) + target, sample_weight=1.)


@torch.no_grad()
def get_plan(row, parts, sender, receiver, renderer, stop):
    prefix, virtual, limits, close, suffix, _ = parts
    path = OUT / "plans" / (row["id"].replace("/", "_") + ".json")
    marker = hashlib.sha256(json.dumps(prefix).encode()).hexdigest()
    check = OUT / "live_replay_check.json"
    if path.exists() and check.exists():
        saved = json.loads(path.read_text())
        if saved["prefix_digest"] != marker or saved["id"] != row["id"]:
            raise ValueError(f"Plan inputs changed for {row['id']}")
        return saved["ids"]
    first = handoff.forward(sender, prefix, handoff.full_sender_cache())
    extra, live, finish = handoff.greedy(sender, first, stop, handoff.PLAN_LIMIT)
    if not check.exists():
        ids = prefix + extra + close
        live = handoff.forward(sender, close, live).past_key_values
        replay = handoff.forward(sender, ids, handoff.full_sender_cache()).past_key_values
        logits = []
        for source in (live, replay):
            cache, _ = handoff.convert(sender, receiver, renderer, source, ids, virtual, limits)
            logits.append(handoff.forward(receiver, suffix, cache).logits[0,-1].float())
        a, b = [v.log_softmax(-1) for v in logits]
        kl = float((a.exp() * (a-b)).sum())
        info = dict(id=row["id"], num_tokens=len(ids), live_tokens=live.get_seq_length(),
                    replay_tokens=replay.get_seq_length(), receiver_first_token_kl=kl,
                    live_top1=int(a.argmax()), replay_top1=int(b.argmax()))
        if not math.isfinite(kl) or kl > .03 or not len(ids) == info["live_tokens"] == info["replay_tokens"]:
            raise RuntimeError(f"Live/replay handoff mismatch: {info}")
        handoff.atomic_json(check, info)
    handoff.atomic_json(path, dict(id=row["id"], prefix_digest=marker, ids=extra, finish=finish))
    return extra


@torch.no_grad()
def validate(valid, step, args, collator, sender, receiver, nets, tokenizer, task, stop):
    totals = {net: {k: 0. for k in BRANCHES} for net in BRANCHES}
    for model in nets.values():
        model.eval()
    for r in valid:
        parts = prepare_batch(r, tokenizer, task)
        ids = get_plan(r, parts, sender, receiver, nets["plan"], stop)
        for mode in BRANCHES:
            batch = collator([code_row(parts, ids if mode == "plan" else [])])
            for net in BRANCHES:
                val, _ = trainer.ce_step(args, nets[net], sender, receiver, batch)
                totals[net][mode] += float(val) / len(valid)
    for model in nets.values():
        model.train()
    mean = sum(v for branch in totals.values() for v in branch.values())/4
    if not math.isfinite(mean):
        raise RuntimeError("Non-finite validation loss")
    handoff.atomic_json(OUT / f"validation_{step}.json", dict(step=step, mean_example_nll=totals,
                                                           shared_selection_score=mean, questions=len(valid)))
    return mean


def save_pair(step, args, nets, opts, scheds):
    dest = OUT / f"checkpoint-{step}"
    if dest.exists():
        return
    tmp = Path(tempfile.mkdtemp(dir=OUT, prefix=f".checkpoint-{step}-"))
    for k in BRANCHES:
        (tmp/k).mkdir()
        save_renderer_checkpoint(tmp/k/"renderer.pt", nets[k], {
            "step": step, "phase": "plan_continuation", "branch": k, "sender_model": args.sender_model,
            "receiver_model": args.receiver_model, "args": vars(args), "position_mode": args.position_mode,
            "no_sender_memory": False, "token_alignment": alignment_config(args.token_alignment, args.sender_model, args.receiver_model),
            "optimizer_state_dict":opts[k].state_dict(), "scheduler_state_dict":scheds[k].state_dict()})
    tmp.rename(dest)
    handoff.atomic_json(OUT/"latest.json", dict(step=step, checkpoint=dest.name))


def select_checkpoint(step):
    vals = [json.loads(p.read_text()) for p in OUT.glob("validation_*.json")]
    best = min((v for v in vals if v["step"] <= step), key=lambda v: (v["shared_selection_score"], v["step"]))
    best_step = best["step"]
    paths = {k: str(OUT/f"checkpoint-{best_step}"/k/"renderer.pt") if best_step else str(handoff.CHECKPOINT) for k in BRANCHES}
    handoff.atomic_json(OUT/"selected.json", dict(validation_score=best["shared_selection_score"], step=best_step,
                       checkpoints=paths, criterion="minimum mean held-out NLL across both renderers and both inputs"))


def train(deadline):
    args = SimpleNamespace(**json.loads(ARGS_FILE.read_text()))
    args.max_steps = STEPS
    args.init_weights_from = str(handoff.CHECKPOINT.parent)
    args.output_dir = str(OUT)
    args.save_every = INTERVAL
    torch.manual_seed(args.seed)
    if "RTX PRO 6000" not in torch.cuda.get_device_name():
        raise RuntimeError("The booked PRO 6000 is required for this run")
    train_code = rows(OUT/"train_functions.jsonl")
    valid = rows(OUT/"validation_functions.jsonl")
    specs = args.datasets[:3]
    pools = [trainer.load_c2c_dataset_specs([spec], limit_per_dataset=args.limit_per_dataset) for spec in specs]
    corpus = ConcatDataset([*pools, train_code])
    lengths = [len(p) for p in pools] + [len(train_code)]
    sampler = trainer.BalancedCategorySampler(lengths, ["math","qa","qa","code"], num_samples=STEPS, seed=args.seed)
    schedule = list(sampler)
    code_start = sum(lengths[:3])
    cats = ["math"]*lengths[0] + ["qa"]*sum(lengths[1:3]) + ["code"]*lengths[3]
    counts = dict(Counter(cats[i] for i in schedule))
    assert counts == {"math":900,"qa":900,"code":900}
    chosen = [train_code[i-code_start]["id"] for i in schedule if i>=code_start]
    assert len(set(chosen)) == 900
    manifest = dict(initial=str(handoff.CHECKPOINT), initial_size=handoff.CHECKPOINT.stat().st_size,
                    initial_mtime=handoff.CHECKPOINT.stat().st_mtime_ns, steps=STEPS, updates_per_branch=counts,
                    learning_rate=args.learning_rate, seed=args.seed, validation_interval=INTERVAL,
                    plan_limit=handoff.PLAN_LIMIT, validation_questions=len(valid),
                    dataset_sizes=lengths, shared_sample_indices=schedule, sampled_code_ids=chosen,
                    train_functions_sha256=digest(OUT/"train_functions.jsonl"),
                    validation_sha256=digest(OUT/"validation_functions.jsonl"), template_sha256=digest(handoff.T2T/"configs/prompts.json"),
                    runner_sha256=digest(Path(__file__)), handoff_sha256=digest(Path(handoff.__file__)))
    config = OUT/"run_config.json"
    if config.exists() and json.loads(config.read_text()) != manifest:
        raise RuntimeError("Existing run configuration differs")
    handoff.atomic_json(config, manifest)
    task = json.loads((handoff.T2T/"configs/prompts.json").read_text())["per_task"]["humaneval"]
    for name in ("tokenizer.json","tokenizer_config.json"):
        assert digest(Path(args.sender_model)/name)==digest(Path(args.receiver_model)/name)
    tok = handoff.load_tokenizer(Path(args.sender_model))
    stop = handoff.eos_ids(tok)
    collator = MatchedCollator(tok,tok,args.max_length,args.max_trace_length,args.device,args.receiver_device,
                              token_alignment=args.token_alignment)
    sender = handoff.load_model(Path(args.sender_model), torch.bfloat16, args.device)
    receiver = handoff.load_model(Path(args.receiver_model), torch.bfloat16, args.receiver_device)
    assert not any(p.requires_grad for m in (sender,receiver) for p in m.parameters())
    latest = OUT/"latest.json"
    start = json.loads(latest.read_text())["step"] if latest.exists() else 0
    nets, opts, scheds = {}, {}, {}
    for k in BRANCHES:
        path = OUT/f"checkpoint-{start}"/k/"renderer.pt" if start else handoff.CHECKPOINT
        model, payload = handoff.load_renderer_checkpoint(path,args.renderer_device)
        assert model.token_alignment == "native" and payload["args"]["causal_cross_attention"]
        opt = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
        sched = trainer.build_lr_scheduler(opt,args.lr_scheduler,args.warmup_steps,STEPS)
        if start:
            opt.load_state_dict(payload["optimizer_state_dict"])
            sched.load_state_dict(payload["scheduler_state_dict"])
        nets[k], opts[k], scheds[k] = model.train(), opt, sched
        del payload
    if start==0 and not (OUT/"validation_0.json").exists():
        status("initial_validation",0)
        validate(valid,0,args,collator,sender,receiver,nets,tok,task,stop)
    if start and start%INTERVAL==0 and not (OUT/f"validation_{start}.json").exists():
        validate(valid,start,args,collator,sender,receiver,nets,tok,task,stop)
    metrics = OUT/"updates.jsonl"
    if metrics.exists():
        committed = [r for r in rows(metrics) if r["step"]<=start]
        tmp = metrics.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r)+"\n" for r in committed))
        tmp.replace(metrics)
    checked = set()
    with metrics.open("a",buffering=1) as log:
        for step,index in enumerate(schedule[start:],start+1):
            sample = corpus[index]
            category = cats[index]
            is_code = category=="code"
            if is_code:
                parts = prepare_batch(sample,tok,task)
                planned = get_plan(sample,parts,sender,receiver,nets["plan"],stop)
            else:
                common = collator([sample])
            row = dict(step=step,category=category,id=sample["id"] if is_code else sample.id,branches={})
            if is_code:
                row["plan_length"] = len(planned)
            check_update = category not in checked
            for k in BRANCHES:
                batch = collator([code_row(parts,planned if k=="plan" else [])]) if is_code else common
                loss, stats = trainer.ce_step(args,nets[k],sender,receiver,batch)
                loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(nets[k].parameters(),args.max_grad_norm,error_if_nonfinite=True)
                stats["grad_norm"] = float(grad)
                if not math.isfinite(stats["ce_loss"]):
                    raise RuntimeError(f"Non-finite loss at {step}/{k}")
                if check_update:
                    monitored = next(p for p in nets[k].parameters() if p.grad is not None and p.grad.abs().max().item()>0)
                    before = monitored.detach().clone()
                opts[k].step()
                scheds[k].step()
                if check_update:
                    stats["parameter_max_abs_update"] = (monitored.detach()-before).abs().max().item()
                    if stats["parameter_max_abs_update"]<=0:
                        raise RuntimeError(f"Renderer weights did not move at {step}/{k}")
                opts[k].zero_grad(set_to_none=True)
                row["branches"][k]=stats
            checked.add(category)
            row["timestamp"] = time.time()
            print(json.dumps(row),file=log)
            if step<=3 or step%15==0:
                status("training",step,latest_update=row)
            periodic = step%INTERVAL==0
            stop_soon = time.time()>=deadline-180
            if periodic or stop_soon or step==90:
                save_pair(step,args,nets,opts,scheds)
            if periodic:
                status("validation",step)
                validate(valid,step,args,collator,sender,receiver,nets,tok,task,stop)
                select_checkpoint(step)
            if stop_soon and step<STEPS:
                status("checkpointed_at_booking_end",step)
                return 75
    select_checkpoint(STEPS)
    status("completed",STEPS,selected=json.loads((OUT/"selected.json").read_text()))
    return 0


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--booking-end",required=True)
    args=p.parse_args()
    (OUT/"plans").mkdir(exist_ok=True)
    with (OUT/"train.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        status("loading",0)
        try:
            return train(datetime.fromisoformat(args.booking_end).timestamp())
        except Exception as error:
            prev=json.loads((OUT/"status.json").read_text())
            status("failed",prev["step"],error=repr(error))
            raise


if __name__=="__main__":
    sys.exit(main())
