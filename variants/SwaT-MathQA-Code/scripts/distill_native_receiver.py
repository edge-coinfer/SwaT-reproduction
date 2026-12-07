"""Train only the M3 KV renderer against the frozen receiver's native behavior."""
import argparse
import copy
import json
import math
import os
import random
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

import evaluate_mixed_kv as mixed
from evaluate_mixed_kv import ev, flow, h

TRAIN = h.ROOT / "outputs/m3_native_kv_distill_v1"
EVAL = h.ROOT / "evaluations/m3_native_kv_distill_v1"
ALIGNED = flow.TRAINING
PREVIOUS = h.ROOT / "outputs/m3_plan_continuation_v1"
POINTS = (0, 120, 360, 720, 1350)
SEED = 20261202
ANSWER_LIMIT = 512
GPU = 'GPU-df73fd69-fe53-fbe1-54eb-d824ebe66761'
read, write = flow.read, flow.write


def atomic_torch(path, payload):
    tmp = path.with_suffix(f".{os.getpid()}.partial")
    torch.save(payload, tmp)
    tmp.replace(path)


def prepare():
    inp = read(ALIGNED/'inputs.json')
    spec = read(ALIGNED/'manifest.json')
    assert flow.digest(inp) == spec['inputs_digest']
    available = inp['rows']
    valid = inp['validation_ids']
    train = sorted(set(available) - set(valid))
    assert len(train) == 900 and len(valid) == 32 and len(set(valid)) == len(valid)
    defs = {}
    for line in (PREVIOUS/'validation_functions.jsonl').read_text().splitlines():
        row = json.loads(line)
        defs[row['id']] = row
    parquet, = (h.WORK/'SwaT-Code/cache/huggingface/hub').rglob('full/validation-*.parquet')
    test_rows = {f"mbpp/validation/{r['task_id']}":r for r in pq.read_table(parquet).to_pylist()}
    probe = ev.isolation_probe()
    valid_info = {}
    for key in valid:
        r, test = defs[key],test_rows[key]
        # MBPP assertions call the public function, with any setup in the grader namespace.
        suite = test['test_setup_code'] + '\n' + 'def check(candidate):\n' + '\n'.join('    '+s for s in test['test_list'])
        record = dict(test=suite,entry_point=r['name'])
        ref = h.score(record,r['prefix'],r['answer'],probe)
        valid_info[key] = dict(record=record,prefix=r['prefix'],reference_pass=ref['pass@1'])
    rows={}
    for key,entry in available.items():
        plan=read(ALIGNED/'plans'/(key.replace('/','_')+'.json'))
        assert plan['id']==key and plan['finish'] in ('eos','context_capacity')
        rows[key]=dict(entry,extra=plan['sender_generated_ids'])
    packet=dict(train=train,valid=valid,rows=rows,valid_info=valid_info,suffix=inp['receiver_ids'])
    initializer=Path(read(mixed.OUT/'manifest.json')['aligned_selection']['checkpoints']['prefill'])
    manifest=dict(seed=SEED,steps=list(POINTS),initializer=str(initializer),
                  initializer_sha=read(h.ROOT/'evaluations/m3_constraint_pairs_v1/protocol.json')['checkpoint_sha256'],
                  data_digest=flow.digest(packet),source_sha=ev.sha(Path(__file__)),
                  frozen_models=['Qwen3-4B','Qwen3-0.6B'],training='three native greedy paths per one reference-body path. Full-vocabulary native KL at answer decisions, suffix and hidden/KV matching.',
                  learning_rate=8e-6,kv_weight=.20,hidden_weight=.05,
                  validation='MBPP reference-runnable functions passed first, mean native trajectory KL second, earlier step third. HumanEval never used for gradient or checkpoint selection.',
                  evaluation='Historical M3 P4 upstream tokens, exact incremental replay, complete converted cache only, same 512-token greedy decoder and isolated scorer.')
    if (TRAIN/'protocol.json').exists() and read(TRAIN/'protocol.json')!=manifest:
        raise RuntimeError('Existing protocol differs')
    write(TRAIN/'data.json',packet);write(TRAIN/'protocol.json',manifest)
    print('Prepared train / valid / reference-runnable',len(train),len(valid),sum(v['reference_pass'] for v in valid_info.values()),flush=True)


class Models:
    def __init__(self):
        if os.environ.get('CUDA_VISIBLE_DEVICES')!=GPU or 'PRO 6000' not in torch.cuda.get_device_name():
            raise ValueError('Unexpected compute device')
        self.spec=read(TRAIN/'protocol.json')
        if self.spec['source_sha']!=ev.sha(Path(__file__)):
            raise ValueError('Runner differs from frozen protocol')
        self.signature=flow.digest(self.spec)
        self.tok=h.load_tokenizer(ev.MODELS/'Qwen3-0.6B')
        self.sender=h.load_model(ev.MODELS/'Qwen3-4B',torch.bfloat16,'cuda')
        self.receiver=h.load_model(ev.MODELS/'Qwen3-0.6B',torch.bfloat16,'cuda')
        self.net,payload=h.load_renderer_checkpoint(Path(self.spec['initializer']),'cuda')
        assert self.net.token_alignment=='native' and payload['args']['causal_cross_attention']
        self.net.bound_exact_grad = bool(payload['args'].get('bound_stats_exact_grad', False))
        del payload
        self.net.requires_grad_(True)
        self.frozen=tuple(p for model in (self.sender,self.receiver) for p in model.parameters())
        self.versions=tuple(p._version for p in self.frozen)
        assert all(not p.requires_grad for p in self.frozen)
        self.ends=ev.stop_ids(self.receiver)
        self.probe=ev.isolation_probe()

    def verify_frozen(self):
        assert self.versions==tuple(p._version for p in self.frozen)
        assert all(not p.requires_grad and p.grad is None for p in self.frozen)

    @torch.no_grad()
    def upstream(self,entry,incremental=False):
        cache=h.forward(self.sender,entry['prefix'],h.full_sender_cache()).past_key_values
        if incremental:
            for tok in entry['extra']:
                cache=h.forward(self.sender,[tok],cache).past_key_values
        elif entry['extra']:
            cache=h.forward(self.sender,entry['extra'],cache).past_key_values
        return cache

    def converted(self,entry,upstream):
        return h.convert(self.sender,self.receiver,self.net,upstream,entry['prefix']+entry['extra'],entry['virtual'],entry['causal'])[0]

    @torch.no_grad()
    def native(self,entry):
        return h.forward(self.receiver,entry['prefix']+entry['extra'],h.full_sender_cache()).past_key_values


@torch.no_grad()
def batched_teacher(receiver,rows,eos):
    """Left padding is masked. Each real sequence gets its original absolute positions."""
    lengths=torch.tensor([len(r) for r in rows],device='cuda')
    width=int(lengths.max())
    idx=torch.arange(width,device='cuda')[None,:]
    mask=idx >= (width-lengths[:,None])
    ids=torch.zeros((len(rows),width),dtype=torch.long,device='cuda')
    for i,row in enumerate(rows):
        ids[i,-len(row):]=h.input_ids(row)[0]
    pos=mask.long().cumsum(-1).sub(1).clamp_min(0)
    out=receiver(input_ids=ids,attention_mask=mask.long(),position_ids=pos,past_key_values=h.full_sender_cache(),use_cache=True,logits_to_keep=1)
    trajectories=[[] for row in rows]
    finished=[False]*len(rows)
    for step in range(ANSWER_LIMIT):
        nxt=out.logits[:,-1].argmax(-1)
        for i,t in enumerate(nxt.tolist()):
            if not finished[i]:
                trajectories[i].append(t)
                finished[i]=t in eos
        if all(finished) or step+1==ANSWER_LIMIT:break
        mask=F.pad(mask,(0,1),value=True)
        out=receiver(input_ids=nxt[:,None],attention_mask=mask.long(),position_ids=lengths[:,None]+step,
                     past_key_values=out.past_key_values,use_cache=True,logits_to_keep=1)
    return trajectories


def make_trajectories(m,data,until):
    path=TRAIN/'teacher_trajectories.json'
    old=read(path) if path.exists() else dict(protocol=m.signature,rows={})
    assert old['protocol']==m.signature
    items=old['rows']
    remaining=[key for key in data['valid']+data['train'] if key not in items]
    remaining.sort(key=lambda k:len(data['rows'][k]['prefix'])+len(data['rows'][k]['extra']))
    for start in range(0,len(remaining),24):
        if time.time()>until:raise TimeoutError('teacher rollout cutoff')
        keys=remaining[start:start+24]
        rows=[data['rows'][k] for k in keys]
        answers=batched_teacher(m.receiver,[r['prefix']+r['extra']+data['suffix'] for r in rows],m.ends)
        items.update(zip(keys,answers))
        write(path,old)
        if len(items)%120==0 or start+24>=len(remaining):
            print('Native training trajectories',len(items),flush=True)
    assert set(items)==set(data['rows']) and all(0<len(seq)<=ANSWER_LIMIT for seq in items.values())
    return items


def active_positions(n,suffix):
    # Include early format decisions and positions across the entire code body, without
    # overweighting long copied docstrings or discarding the final implementation.
    answer=sorted(set(range(min(10,n))) | set(torch.linspace(0,n-1,min(n,64)).round().long().tolist()))
    tail=sorted(set(torch.linspace(0,suffix-2,8).round().long().tolist()))
    positions=tail+[suffix-1+i for i in answer]
    weight=[.25]*len(tail)+[2. if i<8 else 1. for i in answer]
    return torch.tensor(positions,device='cuda'),torch.tensor(weight,device='cuda')


def kv_error(teacher,student,layers,length):
    pos=torch.linspace(0,length-1,min(48,length),device='cuda').round().long()
    errs=[]
    for i in range(layers):
        for t,s in zip(h.cache_layer(teacher,i),h.cache_layer(student,i)):
            # Only prefix positions are selected; teacher and student continuations are independent.
            target=t.index_select(2,pos).float()
            sample=s.index_select(2,pos).float()
            denom=target.square().mean((0,2,3)).clamp_min(1e-6)
            errs.append(((sample-target).square().mean((0,2,3))/denom).mean())
    return torch.stack(errs).mean()


def objective(m,entry,suffix,trajectory):
    source=m.upstream(entry)
    student=m.converted(entry,source)
    native=m.native(entry)
    length=len(entry['prefix'])+len(entry['extra'])
    kv=kv_error(native,student,m.receiver.config.num_hidden_layers,length)
    seq=suffix+trajectory[:-1]
    positions,weight=active_positions(len(trajectory),len(suffix))
    x=h.input_ids(seq)
    with torch.no_grad():
        y=m.receiver.model(input_ids=x,past_key_values=native,use_cache=True).last_hidden_state[0].index_select(0,positions)
        tlog=m.receiver.lm_head(y).float().log_softmax(-1)
    z=m.receiver.model(input_ids=x,past_key_values=student,use_cache=True).last_hidden_state[0].index_select(0,positions)
    slog=m.receiver.lm_head(z).float().log_softmax(-1)
    kl=((tlog.exp()*(tlog-slog)).sum(-1)*weight).sum()/weight.sum()
    hidden=(y.float()-z.float()).square().mean()/y.float().square().mean().clamp_min(1e-6)
    loss=kl+m.spec['kv_weight']*kv+m.spec['hidden_weight']*hidden
    return loss,dict(kl=kl.detach().item(),kv=kv.detach().item(),hidden=hidden.detach().item())


@torch.no_grad()
def answer(m,cache,suffix):
    first=h.forward(m.receiver,suffix,cache)
    ids,_,reason=h.greedy(m.receiver,first,m.ends,ANSWER_LIMIT)
    return dict(answer_ids=ids,prediction=m.tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False),finish_reason=reason)


@torch.no_grad()
def validate(m,data,labels,step):
    path=TRAIN/f'validation_{step}.json'
    if path.exists():
        val=read(path)
        assert val['protocol']==m.signature
        return val
    m.net.eval()
    cells={}
    for key in data['valid']:
        entry=data['rows'][key]
        cache=m.converted(entry,m.upstream(entry))
        candidate=answer(m,cache,data['suffix'])
        ref=data['valid_info'][key]
        candidate['execution']=h.score(ref['record'],ref['prefix'],candidate['prediction'],m.probe)
        native_ids=[t for t in labels[key] if t not in m.ends]
        native_txt=m.tok.decode(native_ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
        native=h.score(ref['record'],ref['prefix'],native_txt,m.probe)
        _,stats=objective(m,entry,data['suffix'],labels[key])
        cells[key]=dict(student=candidate,native_pass=native['pass@1'],eligible=ref['reference_pass'],**stats)
    eligible=[c for c in cells.values() if c['eligible']]
    val=dict(protocol=m.signature,step=step,eligible=len(eligible),
             passed=sum(int(c['student']['execution']['pass@1']) for c in eligible),
             native_pass=sum(int(c['native_pass']) for c in eligible),
             mean_kl=sum(c['kl'] for c in cells.values())/len(cells),rows=cells)
    write(path,val);print('Validation',step,val['passed'],val['eligible'],val['mean_kl'],flush=True)
    m.verify_frozen()
    return val


def train(deadline):
    m=Models()
    data=read(TRAIN/'data.json')
    assert flow.digest(data)==m.spec['data_digest']
    trajectories=make_trajectories(m,data,deadline-120)
    rng=random.Random(SEED)
    schedule=[]
    while len(schedule)<max(POINTS):
        ids=list(data['train']);rng.shuffle(ids);schedule.extend(ids)
    opt=torch.optim.AdamW(m.net.parameters(),lr=m.spec['learning_rate'],weight_decay=.001,fused=True)
    assert not (set(map(id,m.frozen)) & {id(p) for g in opt.param_groups for p in g['params']})
    resume=TRAIN/'resume.pt'
    last=0
    if resume.exists():
        pack=torch.load(resume,map_location='cpu',weights_only=False)
        assert pack['protocol']==m.signature
        m.net.load_state_dict(pack['net']);opt.load_state_dict(pack['opt']);last=pack['step'];del pack
    def checkpoint(step):
        atomic_torch(resume,dict(net=m.net.state_dict(),opt=opt.state_dict(),step=step,protocol=m.signature))
    def evaluate_checkpoint(step):
        metrics=validate(m,data,trajectories,step)
        chosen=TRAIN/'selection.json'
        rank=(metrics['passed'],-metrics['mean_kl'],-step)
        if not chosen.exists() or rank>tuple(read(chosen)['rank']):
            if step:
                atomic_torch(TRAIN/f'selected_{step}.pt',dict(net=m.net.state_dict(),step=step,protocol=m.signature))
            write(chosen,dict(step=step,rank=rank,protocol=m.signature))
        m.net.train()
    if last in POINTS:evaluate_checkpoint(last)
    for step in range(last+1,max(POINTS)+1):
        if time.time()>deadline-150:
            checkpoint(step-1)
            raise TimeoutError('training cutoff')
        k=schedule[step-1]
        labels=data['rows'][k]['target'] if step%4==0 else trajectories[k]
        # The full history remains available to read even when only a subset of decisions is supervised.
        ramp=min(1.0,step/24.)
        opt.param_groups[0]['lr']=m.spec['learning_rate']*ramp*(.4+.6*(1+math.cos(math.pi*step/max(POINTS)))/2)
        opt.zero_grad(set_to_none=True)
        loss,stats=objective(m,data['rows'][k],data['suffix'],labels)
        if not torch.isfinite(loss):raise RuntimeError((step,stats))
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(m.net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if step==1 or step%25==0:
            m.verify_frozen()
            write(TRAIN/'status.json',dict(step=step,protocol=m.signature,loss=loss.item(),grad=grad.item(),**stats))
            print('Step',step,'KL',round(stats['kl'],4),flush=True)
        del loss
        if step in POINTS:
            checkpoint(step)
            evaluate_checkpoint(step)
    m.verify_frozen()
    write(TRAIN/'complete.json',dict(protocol=m.signature,steps=max(POINTS),selection=read(TRAIN/'selection.json'),unchanged_parameter_tensors=len(m.frozen)))


@torch.no_grad()
def test(shard,shards,deadline):
    sel=read(TRAIN/'complete.json')['selection']
    m=Models()
    assert sel['protocol']==m.signature
    original_net=copy.deepcopy(m.net).requires_grad_(False).eval()
    if sel['step']:
        pack=torch.load(TRAIN/f"selected_{sel['step']}.pt",map_location='cpu',weights_only=False)
        assert pack['protocol']==m.signature and pack['step']==sel['step']
        m.net.load_state_dict(pack['net']);del pack
    m.net.eval()
    historical=read(flow.FIRST/'prompts.json')
    records=ev.records()
    region_rows=read(mixed.OUT/'regions.json')['aligned']
    old_signature=flow.digest(read(mixed.OUT/'manifest.json'))
    for i in range(shard,len(records),shards):
        path=EVAL/'tasks'/f'{i}.json'
        if path.exists():
            old=read(path)
            assert old['protocol']==m.signature and old['step']==sel['step'] and old['task_id']==f'HumanEval/{i}'
            continue
        if time.time()>deadline-80: raise TimeoutError('evaluation cutoff')
        p=historical[i]
        saved=read(flow.FIRST/'humaneval'/f'{i}.json')
        entry=dict(prefix=p['sender_ids'],extra=saved['sender_generated_ids'],virtual=p['virtual'],causal=p['causal'])
        region=region_rows[str(i)]
        assert flow.digest(entry['prefix'])==region['prefix_digest'] and flow.digest(entry['extra'])==region['generation_digest']
        sender_cache=m.upstream(entry,incremental=True)
        cache=m.converted(entry,sender_cache)
        candidate=answer(m,cache,p['receiver_ids'])
        candidate['execution']=h.score(records[i],h.source_prompt(records[i]),candidate['prediction'],m.probe)
        reference=read(mixed.OUT/'humaneval'/f'{i}.json')
        assert reference['manifest']==old_signature
        old=reference['groups']
        control=None
        if i in (0,1,2,3,4,5,79):
            raw_cache=h.convert(m.sender,m.receiver,original_net,sender_cache,entry['prefix']+entry['extra'],entry['virtual'],entry['causal'])[0]
            before=answer(m,raw_cache,p['receiver_ids'])
            native=answer(m,m.native(entry),p['receiver_ids'])
            control=dict(original_ids_match=before['answer_ids']==old['converted']['answer_ids'],
                         native_ids_match=native['answer_ids']==old['native']['answer_ids'])
            if not all(control.values()):raise RuntimeError((i,'Endpoint replay disagreement',control))
        write(path,dict(protocol=m.signature,step=sel['step'],task_id=records[i]['task_id'],student=candidate,replay_control=control,
                        native_pass=old['native']['execution']['pass@1'],original_pass=old['converted']['execution']['pass@1']))
        if i//shards%8==0:print('Evaluated',i,flush=True)
    m.verify_frozen()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('prepare','train','test'))
    p.add_argument('--deadline',type=float)
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--shards',type=int,default=1)
    args=p.parse_args()
    if args.mode=='prepare':prepare();return
    if args.deadline is None:raise ValueError('Set the GPU booking end time')
    if args.mode=='train':train(args.deadline)
    else:test(args.shard,args.shards,args.deadline)


if __name__=='__main__':
    main()
