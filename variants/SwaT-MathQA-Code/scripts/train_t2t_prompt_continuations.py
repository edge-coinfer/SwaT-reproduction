"""Matched continuation from 24k with the exact T2T P4 prompts used for code evaluation."""

import argparse
import fcntl
import math
import os
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import ConcatDataset

import train_plan_continuations as prev
import evaluate_t2t_prompts_kv as ev
import t2t_prompt_followup as flow


OUT = flow.TRAINING
BRANCHES = ("prefill", "decode")
RECIPE = prev.data.OUT/"run_config.json"
read, write = flow.read, flow.write


def prepare():
    recipe = read(RECIPE)
    first = read(flow.FIRST/"manifest.json")
    original = first["checkpoints"][0]
    if Path(original["path"]) != ev.h.CHECKPOINT or original["size"] != ev.h.CHECKPOINT.stat().st_size:
        raise ValueError("Expected the original M3 24k weights")
    rows = {}
    for split, filename, key in (("train","train_functions.jsonl","train_functions_sha256"),
                                 ("valid","validation_functions.jsonl","validation_sha256")):
        path = prev.data.OUT/filename
        if ev.sha(path) != recipe[key]:
            raise ValueError("Matched continuation pool changed")
        rows[split] = {r["id"]:r for r in prev.rows(path)}
    selected = recipe["sampled_code_ids"]
    if len(selected)!=len(set(selected)) or len(selected)!=900 or len(rows["valid"])!=32:
        raise ValueError("Unexpected training/validation selection")
    chosen = [rows["train"][key] for key in selected] + list(rows["valid"].values())
    blocked = {r["entry_point"] for r in ev.records()}
    if len({r["id"] for r in chosen}) != len(chosen) or any(r["name"] in blocked for r in chosen):
        raise ValueError("Invalid code split or HumanEval function overlap")

    tok = ev.h.load_tokenizer(ev.MODELS/"Qwen3-4B")
    os.environ["T2T_EXPERIMENT_FILE"] = str(ev.CFG/"experiment.json")
    cond, = (c for c in ev.t2t_config.conditions() if c["condition_id"] == ev.CONDITION)
    bundle = read(ev.CFG/"prompts.json")
    receiver_ids = read(flow.FIRST/"prompts.json")[0]["receiver_ids"]
    encoded = {}
    for row in chosen:
        public, _ = ev.protocols.adapt("humaneval", dict(task_id=row["id"],prompt=row["prefix"]),0)
        req = ev.protocols.inputs(public,cond,bundle)
        sr = ev.runtime.render(tok,req["sender_messages"])
        wire, _ = ev.protocols.pack(cond,row["id"],"")
        rx = ev.runtime.render(tok,ev.protocols.receiver_messages(req,wire),req["receiver_prefix_messages"])
        if rx["input_token_ids"] != receiver_ids:
            raise ValueError("Training suffix differs from the evaluated Receiver prompt")
        text = sr["rendered_prompt"]
        inp = tok(text,add_special_tokens=False,return_offsets_mapping=True)
        if sr["input_token_ids"] != inp["input_ids"]:
            raise ValueError("Training Sender prefix differs from T2T")
        offsets = inp["offset_mapping"]
        bounds = [0,len(text)]
        encoded[row["id"]] = dict(prefix=inp["input_ids"],
            virtual=ev.h.virtual_positions(offsets,offsets,bounds,bounds,"interp").tolist(),
            causal=ev.h.cross_causal_limits(offsets,offsets,bounds,bounds).tolist(),
            target=tok.encode(row["answer"],add_special_tokens=False)+[tok.eos_token_id])
    inputs = dict(receiver_ids=receiver_ids, rows=encoded, validation_ids=list(rows["valid"]))
    spec = dict(initial=original, branches=list(BRANCHES), total_steps=recipe["steps"],
                updates=recipe["updates_per_branch"], shared_schedule_sha=ev.sha(RECIPE),
                first_manifest=flow.digest(first), inputs_digest=flow.digest(inputs),
                validation="minimum four-cell mean NLL on 32 held-out MBPP tasks, common trained step",
                sources={str(p):ev.sha(p) for p in (Path(__file__), Path(prev.__file__), prev.ARGS_FILE,
                                                     Path(prev.trainer.__file__), Path(flow.__file__))})
    if (OUT/"manifest.json").exists() and read(OUT/"manifest.json") != spec:
        raise ValueError("A different aligned training run already exists")
    write(OUT/"inputs.json",inputs)
    write(OUT/"manifest.json",spec)
    print(f"Prepared {len(selected)} paired code tasks and {len(rows['valid'])} held-out functions.",flush=True)


class Training:
    def __init__(self, end):
        self.deadline=end-180
        self.spec=read(OUT/"manifest.json")
        self.inputs=read(OUT/"inputs.json")
        recipe=read(RECIPE)
        if flow.digest(self.inputs)!=self.spec["inputs_digest"] or ev.sha(RECIPE)!=self.spec["shared_schedule_sha"]:
            raise ValueError("Training inputs or schedule changed")
        if any(ev.sha(Path(p))!=v for p,v in self.spec["sources"].items()):
            raise ValueError("Training implementation changed")
        original=self.spec["initial"]
        st=Path(original["path"]).stat()
        if (st.st_size,st.st_mtime_ns)!=(original["size"],original["mtime_ns"]):
            raise ValueError("Original initializer changed")
        self.signature=flow.digest(self.spec)
        self.total=recipe["steps"]
        args=self.args=SimpleNamespace(**read(prev.ARGS_FILE))
        args.max_steps=self.total
        args.output_dir=str(OUT)
        args.init_weights_from=str(ev.h.CHECKPOINT.parent)
        torch.manual_seed(args.seed)
        self.tok=ev.h.load_tokenizer(Path(args.sender_model))
        self.sender=ev.h.load_model(Path(args.sender_model),torch.bfloat16,args.device)
        self.receiver=ev.h.load_model(Path(args.receiver_model),torch.bfloat16,args.receiver_device)
        if any(p.requires_grad for m in (self.sender,self.receiver) for p in m.parameters()):
            raise ValueError("Backbone must be frozen")
        self.collate=prev.MatchedCollator(self.tok,self.tok,args.max_length,args.max_trace_length,
                                         args.device,args.receiver_device,token_alignment=args.token_alignment)
        pools=[prev.trainer.load_c2c_dataset_specs([s],limit_per_dataset=args.limit_per_dataset) for s in args.datasets[:3]]
        all_code=prev.rows(prev.data.OUT/"train_functions.jsonl")
        if [len(x) for x in pools]+[len(all_code)]!=recipe["dataset_sizes"]:
            raise ValueError("Pool sizes changed")
        self.other=ConcatDataset(pools)
        self.schedule=recipe["shared_sample_indices"]
        self.code_ids=[r["id"] for r in all_code]
        if [self.code_ids[i-len(self.other)] for i in self.schedule if i>=len(self.other)]!=recipe["sampled_code_ids"]:
            raise ValueError("The code schedule differs from the earlier paired continuation")
        pairs=[int(p.name.split("-")[1]) for p in OUT.glob("checkpoint-[0-9]*") if p.is_dir()]
        self.step=max(pairs,default=0)
        self.nets,self.opts,self.schedulers={},{},{}
        for branch in BRANCHES:
            path=OUT/f"checkpoint-{self.step}"/branch/"renderer.pt" if self.step else ev.h.CHECKPOINT
            net,payload=ev.h.load_renderer_checkpoint(path,args.renderer_device)
            opt=torch.optim.AdamW(net.parameters(),lr=args.learning_rate,weight_decay=args.weight_decay)
            sched=prev.trainer.build_lr_scheduler(opt,args.lr_scheduler,args.warmup_steps,self.total)
            if self.step:
                if (payload["run_signature"],payload["branch"],payload["step"])!=(self.signature,branch,self.step):
                    raise ValueError("Foreign training checkpoint")
                opt.load_state_dict(payload["optimizer_state_dict"])
                sched.load_state_dict(payload["scheduler_state_dict"])
            self.nets[branch],self.opts[branch],self.schedulers[branch]=net.train(),opt,sched
            del payload

    def status(self,state,**extra):
        write(OUT/"status.json",dict(state=state,step=self.step,target=self.total,manifest=self.signature,**extra))

    def checkpoint(self):
        if not self.step:
            return
        target=OUT/f"checkpoint-{self.step}"
        if not target.exists():
            tmp=Path(tempfile.mkdtemp(dir=OUT,prefix=".pair-"))
            for b in BRANCHES:
                (tmp/b).mkdir()
                prev.save_renderer_checkpoint(tmp/b/"renderer.pt",self.nets[b],dict(
                    step=self.step,branch=b,run_signature=self.signature,phase="t2t_prompt_continuation",
                    sender_model=self.args.sender_model,receiver_model=self.args.receiver_model,
                    args=vars(self.args),position_mode=self.args.position_mode,no_sender_memory=False,
                    token_alignment=prev.alignment_config(self.args.token_alignment,self.args.sender_model,self.args.receiver_model),
                    optimizer_state_dict=self.opts[b].state_dict(),scheduler_state_dict=self.schedulers[b].state_dict()))
            tmp.rename(target)
        write(OUT/"latest.json",dict(step=self.step,checkpoint=target.name))

    @torch.no_grad()
    def analysis_ids(self,key,entry):
        path=OUT/"plans"/(key.replace("/","_")+".json")
        progress=read(path) if path.exists() else dict(id=key,manifest=self.signature,sender_generated_ids=[])
        if (progress["id"],progress["manifest"])!=(key,self.signature):
            raise ValueError("Foreign upstream generation")
        if "finish" not in progress:
            prefix=entry["prefix"]
            first=ev.h.forward(self.sender,prefix,ev.h.full_sender_cache())
            reserve=max(ev.h.ANSWER_LIMIT,len(entry["target"]))+len(self.inputs["receiver_ids"])
            limit=min(self.sender.config.max_position_embeddings,self.receiver.config.max_position_embeddings-reserve)-len(prefix)
            if limit<=0:
                raise ValueError("Insufficient context for training sequence")
            _,progress["finish"]=ev.decode_source(self.sender,first,limit,progress,path,self.deadline)
            write(path,progress)
        return progress["sender_generated_ids"]

    def batches(self,key):
        entry=self.inputs["rows"][key]
        extra=self.analysis_ids(key,entry)
        parts=(entry["prefix"],entry["virtual"],entry["causal"],[],self.inputs["receiver_ids"],entry["target"])
        return {b:self.collate([prev.code_row(parts,extra if b=="decode" else [])]) for b in BRANCHES}

    @torch.no_grad()
    def validate(self):
        path=OUT/f"validation_{self.step}.json"
        if path.exists():
            return
        self.status("validation")
        sums={b:{mode:0. for mode in BRANCHES} for b in BRANCHES}
        for net in self.nets.values():
            net.eval()
        keys=self.inputs["validation_ids"]
        for key in keys:
            self.check_time()
            inputs=self.batches(key)
            for b,net in self.nets.items():
                for mode in BRANCHES:
                    loss,_=prev.trainer.ce_step(self.args,net,self.sender,self.receiver,inputs[mode])
                    sums[b][mode]+=loss.item()/len(keys)
        mean=sum(sum(v.values()) for v in sums.values())/4
        if not math.isfinite(mean):
            raise ValueError("Non-finite held-out loss")
        write(path,dict(step=self.step,examples=len(keys),cells=sums,score=mean))
        for net in self.nets.values():
            net.train()

    def check_time(self):
        if time.time()>=self.deadline:
            raise TimeoutError("reservation ending")

    def run(self):
        try:
            if self.step%prev.INTERVAL==0:
                self.validate()
            while self.step<self.total:
                self.check_time()
                idx=self.schedule[self.step]
                if idx>=len(self.other):
                    key=self.code_ids[idx-len(self.other)]
                    batches=self.batches(key)
                else:
                    sample=self.other[idx]
                    key=sample.id
                    shared=self.collate([sample])
                    batches={b:shared for b in BRANCHES}
                metrics={}
                for b,net in self.nets.items():
                    self.opts[b].zero_grad(set_to_none=True)
                    loss,_=prev.trainer.ce_step(self.args,net,self.sender,self.receiver,batches[b])
                    if not torch.isfinite(loss):
                        raise ValueError(f"Non-finite training loss at {self.step+1}/{b}")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(),self.args.max_grad_norm,error_if_nonfinite=True)
                    self.opts[b].step()
                    self.schedulers[b].step()
                    metrics[b]=loss.item()
                self.step+=1
                if self.step==1 or self.step%15==0:
                    self.status("training",sample=key,loss=metrics)
                if self.step%prev.INTERVAL==0 or self.step==90:
                    self.checkpoint()
                if self.step%prev.INTERVAL==0:
                    self.validate()
        except TimeoutError:
            self.checkpoint()
            self.status("checkpointed_at_booking_end")
            return 75
        vals=[read(OUT/f"validation_{i}.json") for i in range(prev.INTERVAL,self.total+1,prev.INTERVAL)]
        best=min(vals,key=lambda v:(v["score"],v["step"]))
        selected=dict(step=best["step"],validation_score=best["score"],training_manifest=self.signature,
                      checkpoints={b:str(OUT/f"checkpoint-{best['step']}"/b/"renderer.pt") for b in BRANCHES})
        write(OUT/"selected.json",selected)
        self.status("completed",selected=selected)
        return 0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare",action="store_true")
    parser.add_argument("--end",type=float,default=0)
    args=parser.parse_args()
    if args.prepare:
        prepare()
        return 0
    flow.require_trigger()
    if time.time()>=args.end-180:
        return 75
    if "RTX PRO 6000" not in torch.cuda.get_device_name():
        raise RuntimeError("Wrong training GPU")
    (OUT/"plans").mkdir(exist_ok=True)
    with (OUT/"train.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return Training(args.end).run()


if __name__=="__main__":
    raise SystemExit(main())
