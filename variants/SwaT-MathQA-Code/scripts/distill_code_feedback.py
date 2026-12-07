"""Fine-tune only the 64-pass renderer using executable positive and negative programs from MBPP."""
import argparse
import ast
import copy
import csv
import math
import random
import time
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F

import collect_code_feedback as corpus
import distill_code_contracts as contracts
import distill_native_receiver as first
from distill_native_receiver import ev, flow, h, read, write
from distill_layer_state_renderer import output_states, pairs

OUT=corpus.OUT
POINTS=(0,160,460,850,1300)


def prepare():
    s=read(OUT/'feedback_protocol.json')
    counts=read(OUT/'feedback_summary.json')
    assert counts['protocol']==flow.digest(s) and counts['total']==len(s['suites'])
    records=read(contracts.OUT/'contracts.json')['rows']
    tok=h.load_tokenizer(ev.MODELS/'Qwen3-0.6B')
    probe=ev.isolation_probe()
    for key,suite in s['suites'].items():
        row=records[key]
        code=tok.decode(row['full'],skip_special_tokens=True,clean_up_tokenization_spaces=False)
        grade=h.score(dict(test=suite['test'],entry_point=row['name']),row['prefix'],code,probe)
        if not grade['pass@1']:
            raise ValueError((key,'Decoded positive reference failed its original training assertions',grade))
    spec=dict(source_sha=ev.sha(Path(__file__)), feedback=flow.digest(s), parent=s['parent'],
              data_summary=counts, verified_full_references=len(s['suites']), seed=202612025, steps=list(POINTS), lr=3e-6,
              preference_weight=.22, preference_strength=2.0, kv_weight=.10,
              selection='Execution count on 47 overlap-filtered MBPP validation tasks, then native trajectory KL, then earlier step. Also report all 48.',
              objective='Supervise a unit-test-passing program. Prefer it over a failing completion relative to the frozen parent on their differing suffixes. Preserve passing parent behaviors. No test-time reranking.')
    path=OUT/'protocol.json'
    if path.exists() and read(path)!=spec:
        raise ValueError('Conflicting training protocol')
    write(path,spec)


def code_start(tok,ids,name):
    text=tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
    lines=text.splitlines(keepends=True)
    for i,line in enumerate(lines):
        if not line.startswith('def '+name+'('):
            continue
        end=next((j for j in range(i+1,len(lines)) if lines[j].lstrip().startswith(chr(96)*3)),len(lines))
        try:
            fn=ast.parse(''.join(lines[i:end])).body[0]
            statements=fn.body[1:] if ast.get_docstring(fn,clean=False) is not None else fn.body
            line_start=i+statements[0].lineno-1
        except (SyntaxError,IndexError,AttributeError,TypeError):
            continue
        offset=sum(map(len,lines[:line_start]))
        lo,hi=0,len(ids)
        while lo<hi:
            mid=(lo+hi)//2
            if len(tok.decode(ids[:mid],skip_special_tokens=True,clean_up_tokenization_spaces=False))<offset:
                lo=mid+1
            else:hi=mid
        return min(lo,len(ids)-1)
    return 0


def training_rows(m, data, spec):
    records={}
    feedback=read(OUT/'feedback_protocol.json')
    assert spec['feedback']==flow.digest(feedback)
    for k in sorted(feedback['suites']):
        raw=read(OUT/'feedback'/(k.split('/')[-1]+'.json'))
        assert raw['protocol']==spec['feedback'] and raw['key']==k
        row=data['rows'][k]
        def sequence(label,ids):
            return dict(label=label,ids=ids,start=code_start(m.tok,ids,row['name']))
        student=sequence('student',raw['student']['ids'])
        native=sequence('native',raw['native']['ids'])
        spos=bool(raw['student']['grade']['pass@1'])
        npos=bool(raw['native']['grade']['pass@1'])
        good=[x for ok,x in ((spos,student),(npos,native)) if ok]
        bad=[x for ok,x in ((spos,student),(npos,native)) if not ok]
        for alt in raw['samples']:
            seq=sequence('sample',alt['ids'])
            (good if alt['grade']['pass@1'] else bad).append(seq)
        if not good:
            good=[sequence('reference',row['full'])]
        records[k]=dict(good=good,bad=bad,native_ok=npos,student_ok=spos)
    return records


def sample_indices(seq,branch):
    n=len(seq['ids'])
    body=seq['start']
    idx=set(range(min(6,n)))
    idx.update(torch.linspace(0,n-1,min(24,n)).round().long().tolist())
    idx.update(torch.linspace(body,n-1,min(72,n-body)).round().long().tolist())
    if branch<n:
        idx.update(range(branch,min(n,branch+12)))
        idx.update(torch.linspace(branch,n-1,min(24,n-branch)).round().long().tolist())
    idx=sorted(idx)
    coeff=[1.5 if body<=t<body+8 else 1. if t>=body else .16 for t in idx]
    return torch.tensor(idx,device='cuda'),torch.tensor(coeff,device='cuda')


def read_logits(m,kv,suffix,ids,idx):
    tokens=h.input_ids(suffix+ids[:-1])
    states=output_states(m,kv,tokens).index_select(0,idx+len(suffix)-1)
    return m.receiver.lm_head(states).float().log_softmax(-1)


def weighted(x,w):
    return (x*w).sum()/w.sum().clamp_min(1e-6)


def objective(m,anchor,spec,e,suffix,row,positive,negative):
    source=m.upstream(e)
    native=m.native(e)
    current=m.converted(e,source)
    with torch.no_grad():
        frozen=h.convert(m.sender,m.receiver,anchor,source,e['prefix']+e['extra'],e['virtual'],e['causal'])[0]
    kv=first.kv_error(native,current,m.receiver.config.num_hidden_layers,len(e['prefix'])+len(e['extra']))
    current,frozen,native=pairs(m,current),pairs(m,frozen),pairs(m,native)
    pids=positive['ids']
    branch=len(pids)
    if negative is not None:
        nids=negative['ids']
        branch=next((i for i,(a,b) in enumerate(zip(pids,nids)) if a!=b),min(len(pids),len(nids)))
        if branch==len(pids) or branch==len(nids):
            negative=None
    idx,w=sample_indices(positive,branch)
    logp=read_logits(m,current,suffix,pids,idx)
    with torch.no_grad():
        ref=read_logits(m,frozen,suffix,pids,idx)
        target=read_logits(m,native,suffix,pids,idx) if row['native_ok'] else ref
    labels=h.input_ids(pids)[0].index_select(0,idx)[:,None]
    chosen=logp.gather(1,labels).flatten()
    ce=-weighted(chosen,w)
    kl=weighted((target.exp()*(target-logp)).sum(-1),w)
    retention=1. if row['native_ok'] or row['student_ok'] else .30
    total=retention*kl+(.35 if row['student_ok'] else .65)*ce+spec['kv_weight']*kv
    preference=torch.zeros((),device='cuda')
    if negative is not None:
        pdelta=weighted(chosen-ref.gather(1,labels).flatten(),w*(idx>=branch))
        ni,nw=sample_indices(negative,branch)
        keep=ni>=branch
        ni,nw=ni[keep],nw[keep]
        nl=h.input_ids(nids)[0].index_select(0,ni)[:,None]
        bad=read_logits(m,current,suffix,nids,ni).gather(1,nl).flatten()
        with torch.no_grad():
            bad_ref=read_logits(m,frozen,suffix,nids,ni).gather(1,nl).flatten()
        ndelta=weighted(bad-bad_ref,nw)
        preference=F.softplus(-spec['preference_strength']*(pdelta-ndelta))
        total=total+spec['preference_weight']*preference
    return total,dict(ce=ce.item(),kl=kl.item(),preference=preference.item())


@torch.no_grad()
def validate(m,entries,teacher,data,eligible,sig,step):
    path=OUT/f'validation_{step}.json'
    if path.exists():
        result=read(path);assert result['protocol']==sig
        return result
    m.net.eval()
    original=read(contracts.OUT/'validation_1600.json')['rows'] if step==0 else {}
    rows={}
    for k in data['valid']:
        e,r=entries[k],data['rows'][k]
        suffix=data['suffix']
        kv=pairs(m,m.converted(e,m.upstream(e)))
        ans=first.answer(m,h.tuple_to_dynamic_cache(kv,m.receiver.config),suffix)
        grade=h.score(dict(test=r['tests'],entry_point=r['name']),r['prefix'],ans['prediction'],m.probe)
        if step==0:
            assert ans['answer_ids']==original[k]['student']['answer_ids'] and grade['pass@1']==original[k]['student']['execution']['pass@1']
        ids=teacher[k]
        pos=torch.linspace(0,len(ids)-1,min(72,len(ids)),device='cuda').round().long()
        native=read_logits(m,pairs(m,m.native(e)),suffix,ids,pos)
        tested=read_logits(m,kv,suffix,ids,pos)
        kl=(native.exp()*(native-tested)).sum(-1).mean().item()
        rows[k]=dict(answer_ids=ans['answer_ids'],passed=int(grade['pass@1']),kl=kl)
    counted=[rows[k] for k in eligible]
    result=dict(protocol=sig,step=step,rows=rows,passed=sum(r['passed'] for r in rows.values()),
                selection_passed=sum(r['passed'] for r in counted),eligible=len(counted),mean_kl=mean(r['kl'] for r in counted))
    write(path,result);m.verify_frozen()
    print('Validation',step,result['selection_passed'],'/ 47',result['passed'],'/ 48',result['mean_kl'],flush=True)
    return result


def train(deadline,yield_to=None):
    spec=read(OUT/'protocol.json')
    sig=flow.digest(spec)
    assert ev.sha(Path(__file__))==spec['source_sha'] and ev.sha(corpus.PARENT)==spec['parent']['sha256']
    m=corpus.models();m.spec=read(contracts.OUT/'protocol.json')
    initial=torch.load(corpus.PARENT,map_location='cpu',mmap=True,weights_only=False)
    m.net.bound_exact_grad=bool(initial['args'].get('bound_stats_exact_grad',False))
    del initial
    anchor=copy.deepcopy(m.net).eval().requires_grad_(False)
    m.net.requires_grad_(True)
    params=list(m.net.parameters())
    assert not set(map(id,params)) & set(map(id,m.frozen))
    entries,teacher,data=contracts.materialize()
    rows=training_rows(m,data,spec)
    eligible=read(OUT/'feedback_protocol.json')['valid']
    old=read(first.TRAIN/'data.json');old_teacher=read(first.TRAIN/'teacher_trajectories.json')['rows']
    with (first.EVAL/'body_overlap/matches.csv').open(encoding='utf-8-sig') as f:
        exclude={r['source'] for r in csv.DictReader(f)}
    rng=random.Random(spec['seed'])
    def ordered(seq):
        buf=sorted(seq)
        assert buf
        while True:
            rng.shuffle(buf);yield from buf
    all_keys=ordered(rows)
    fix=ordered([k for k,r in rows.items() if not r['student_ok']])
    protect=ordered([k for k,r in rows.items() if r['student_ok'] and not r['native_ok']])
    replay=ordered(set(old['train'])-exclude)
    schedule=[]
    for i in range(max(POINTS)):
        if i%10==9:
            schedule.append((next(replay),None,None))
            continue
        k=next(protect if i%10==8 else fix if i%10 in (0,3,6) else all_keys)
        row=rows[k]
        schedule.append((k,rng.choice(row['good']),rng.choice(row['bad']) if row['bad'] else None))
    opt=torch.optim.AdamW(params,lr=spec['lr'],weight_decay=.001,fused=True)
    resume=OUT/'resume.pt';last=0
    if resume.exists():
        saved=torch.load(resume,map_location='cpu',mmap=True,weights_only=False)
        assert saved['protocol']==sig
        last=saved['step'];m.net.load_state_dict(saved['net']);opt.load_state_dict(saved['opt'])
        del saved
    def save(step):
        first.atomic_torch(resume,dict(protocol=sig,step=step,net=m.net.state_dict(),opt=opt.state_dict()))
    def evaluate(step):
        status=validate(m,entries,teacher,data,eligible,sig,step)
        dest=OUT/'selection.json';rank=(status['selection_passed'],-status['mean_kl'],-step)
        if not dest.exists() or rank>tuple(read(dest)['rank']):
            first.atomic_torch(OUT/'best.pt',dict(protocol=sig,step=step,net=m.net.state_dict()))
            write(dest,dict(protocol=sig,step=step,rank=rank))
        m.net.train()
    if last in POINTS:evaluate(last)
    for i in range(last,max(POINTS)):
        if time.time()+180>deadline or (yield_to and i%10==0 and len(list(yield_to.glob('*.json')))>=64):
            save(i);write(OUT/'yielded.json',dict(step=i,protocol=sig))
            print('Saved before the shared lease ends',i,flush=True)
            return
        step=i+1;k,pos,neg=schedule[i]
        opt.param_groups[0]['lr']=spec['lr']*min(1.,step/25)*(.35+.65*(1+math.cos(math.pi*step/max(POINTS)))/2)
        opt.zero_grad(set_to_none=True)
        if pos is None:
            loss,stats=contracts.loss_fn(m,old['rows'][k],data['suffix'],old_teacher[k])
        else:
            loss,stats=objective(m,anchor,spec,entries[k],data['suffix'],rows[k],pos,neg)
        if not torch.isfinite(loss):raise ValueError((step,k,stats))
        loss.backward();torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step()
        del loss
        if step==1 or step%25==0:
            m.verify_frozen();write(OUT/'status.json',dict(step=step,**stats))
            print('Step',step,k,round(stats['kl'],4),flush=True)
        if step in POINTS:save(step);evaluate(step)
    selected=read(OUT/'selection.json')
    pack=torch.load(OUT/'best.pt',map_location='cpu',mmap=True,weights_only=False)
    assert pack['protocol']==sig and pack['step']==selected['step']
    parent=torch.load(corpus.PARENT,map_location='cpu',mmap=True,weights_only=False)
    package={k:parent[k] for k in ('args','sender_model','receiver_model','position_mode','no_sender_memory','token_alignment','renderer_config')}
    package.update(renderer_state_dict=pack['net'],run_signature=sig,step=selected['step'],phase='execution_feedback')
    dest=OUT/'selected/renderer.pt';dest.parent.mkdir(exist_ok=True)
    first.atomic_torch(dest,package)
    m.net,meta=h.load_renderer_checkpoint(dest,'cuda')
    assert meta['run_signature']==sig and all(torch.equal(p.cpu(),pack['net'][k]) for k,p in m.net.state_dict().items())
    chosen=read(OUT/f"validation_{selected['step']}.json")['rows']
    with torch.no_grad():
        for k in data['valid']:
            e=entries[k];ans=first.answer(m,m.converted(e,m.upstream(e)),data['suffix'])
            assert ans['answer_ids']==chosen[k]['answer_ids']
    m.verify_frozen()
    write(OUT/'complete.json',dict(protocol=sig,selection=selected,selected_sha=ev.sha(dest),controls=len(chosen),
                                   unchanged_parameter_tensors=len(m.frozen),steps=max(POINTS),feedback=spec['data_summary']))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('prepare','train'))
    p.add_argument('--deadline',type=float,default=0.);p.add_argument('--yield-to',type=Path)
    a=p.parse_args()
    if a.mode=='prepare':prepare()
    else:train(a.deadline,a.yield_to)
