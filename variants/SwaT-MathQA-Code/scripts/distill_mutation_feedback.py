"""Distill the frozen reader at code tokens where a single edit breaks the training program."""
import argparse
import copy
import csv
import math
import random
import time
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F

import collect_code_feedback as feedback
import distill_code_contracts as contracts
import distill_code_feedback as grader
import distill_native_receiver as first
import prepare_mutation_sources as cached
from distill_native_receiver import ev, flow, h, read, write
from distill_layer_state_renderer import pairs
from prepare_mutation_feedback import OUT

PARENT=contracts.OUT/'selected/renderer.pt'
POINTS=(0,260,650,1200,1900)


def prepare():
    summary=read(OUT/'mutation_summary.json')
    extra=read(cached.EXTRA/'contracts.json')
    spec=dict(source_sha=ev.sha(Path(__file__)),cache_source_sha=ev.sha(Path(cached.__file__)),
              mutation_protocol=summary['protocol'],mutation_counts=summary,parent_sha=ev.sha(PARENT),
              parent_run=contracts.OUT.name,extra_validation=flow.digest(extra),steps=list(POINTS),seed=202612028,
              lr=2.7e-6,selection='Single-sample execution passes on 70 held-out MBPP with sequential sender replay. Break ties by the 23 previously unused tasks, then native-trajectory KL and earlier step.',
              objective='Rank the verified token over one-token edits that trigger an actual training assertion. Penalize the largest code-token distillation errors on verified native or parent programs. Retain attention and KV distillation on ordinary program histories.')
    path=OUT/'protocol.json'
    if path.exists() and read(path)!=spec:raise ValueError('Mutation training protocol changed')
    write(path,spec)


def read_caches(m,anchor,entry,prefer_native):
    sender=m.upstream(entry)
    native=m.native(entry)
    student=m.converted(entry,sender)
    kv=first.kv_error(native,student,m.receiver.config.num_hidden_layers,len(entry['prefix'])+len(entry['extra']))
    with torch.no_grad():
        if prefer_native:
            target=native
        else:
            target=h.convert(m.sender,m.receiver,anchor,sender,entry['prefix']+entry['extra'],entry['virtual'],entry['causal'])[0]
    return pairs(m,student),pairs(m,target),kv


def difficult_mean(values):
    return .55*values.mean()+.45*values.topk(max(1,math.ceil(len(values)*.12))).values.mean()


def choice_loss(m,anchor,e,suffix,row,edits,prefer_native):
    student,target,kv=read_caches(m,anchor,e,prefer_native)
    ids=e['target']
    indices=sorted(set(t['position'] for t in edits))
    code_positions=torch.linspace(row['start'],len(ids)-1,min(54,len(ids)-row['start']),device='cuda').round().long()
    pos=torch.unique(torch.cat([code_positions,torch.tensor(indices,device='cuda')]),sorted=True)
    tested=grader.read_logits(m,student,suffix,ids,pos)
    with torch.no_grad():
        desired=grader.read_logits(m,target,suffix,ids,pos)
    lookup={orig:j for j,orig in enumerate(pos.tolist())}
    where=torch.tensor([lookup[t['position']] for t in edits],device='cuda')
    correct=torch.tensor([t['positive'] for t in edits],device='cuda')
    wrong=torch.tensor([t['negative'] for t in edits],device='cuda')
    gap=tested[where,correct]-tested[where,wrong]
    ranking=difficult_mean(F.softplus(1.0-gap))
    labels=h.input_ids(ids)[0].index_select(0,pos)
    ce=-tested.gather(1,labels[:,None]).mean()
    kl=(desired.exp()*(desired-tested)).sum(-1).clamp_min(0)
    loss=.48*ranking+.24*ce+.64*difficult_mean(kl)+.13*kv
    return loss,dict(ranking=ranking.item(),kl=kl.mean().item())


def trajectory_loss(m,anchor,e,suffix,row,seq):
    student,target,kv=read_caches(m,anchor,e,row['native_ok'] or not row['student_ok'])
    ids,body=seq['ids'],seq['start']
    pos=torch.linspace(body,len(ids)-1,min(80,len(ids)-body),device='cuda').round().long()
    tested=grader.read_logits(m,student,suffix,ids,pos)
    with torch.no_grad():desired=grader.read_logits(m,target,suffix,ids,pos)
    kl=(desired.exp()*(desired-tested)).sum(-1).clamp_min(0)
    ce=F.nll_loss(tested,h.input_ids(ids)[0].index_select(0,pos))
    loss=difficult_mean(kl)+(.10 if row['student_ok'] or row['native_ok'] else .22)*ce+.15*kv
    return loss,dict(kl=kl.mean().item(),ce=ce.item())


@torch.no_grad()
def validate(m,spec,validation,step):
    sig=flow.digest(spec)
    output=OUT/f'validation_{step}.json'
    if output.exists():
        data=read(output);assert data['protocol']==sig
        return data
    m.net.eval()
    keys,entries,teachers,rows,suffix=validation
    new=set(read(cached.EXTRA/'contracts.json')['valid'])
    results={}
    for k in keys:
        e,r=entries[k],rows[k]
        kv=pairs(m,m.converted(e,cached.load(m,k,e)))
        pred=first.answer(m,h.tuple_to_dynamic_cache(kv,m.receiver.config),suffix)
        grade=h.score(dict(entry_point=r['name'],test=r['tests']),r['prefix'],pred['prediction'],m.probe)
        if step==0 and k not in new:
            previous=read(h.ROOT/'evaluations/m3_execution_feedback_v5/sender_replay/tasks'/(k.split('/')[-1]+'.json'))
            ref=previous['models'][contracts.OUT.name]['outputs']['incremental']
            assert pred['answer_ids']==ref['ids'] and int(grade['pass@1'])==ref['passed'],k
        ids=teachers[k]
        pos=torch.linspace(0,len(ids)-1,min(72,len(ids)),device='cuda').round().long()
        native=grader.read_logits(m,pairs(m,m.native(e)),suffix,ids,pos)
        tested=grader.read_logits(m,kv,suffix,ids,pos)
        kl=(native.exp()*(native-tested)).sum(-1).mean().item()
        results[k]=dict(answer_ids=pred['answer_ids'],passed=int(grade['pass@1']),kl=kl)
    result=dict(protocol=sig,step=step,rows=results,passed=sum(v['passed'] for v in results.values()),
                extra_passed=sum(results[k]['passed'] for k in new),mean_kl=mean(v['kl'] for v in results.values()))
    write(output,result);m.verify_frozen()
    print('Validation',step,'all 70',result['passed'],'previously unused 23',result['extra_passed'],flush=True)
    return result


def train(deadline,yield_to=None):
    spec=read(OUT/'protocol.json');sig=flow.digest(spec)
    assert spec['source_sha']==ev.sha(Path(__file__)) and spec['cache_source_sha']==ev.sha(Path(cached.__file__))
    assert spec['extra_validation']==flow.digest(read(cached.EXTRA/'contracts.json')) and spec['parent_sha']==ev.sha(PARENT)
    validation=cached.validation()
    assert all(cached.cache_path(k).is_file() for k in validation[0])
    m=feedback.models()
    parent=torch.load(PARENT,map_location='cpu',weights_only=False,mmap=True)
    m.net.bound_exact_grad=bool(parent['args'].get('bound_stats_exact_grad',False));del parent
    anchor=copy.deepcopy(m.net).eval().requires_grad_(False)
    m.net.requires_grad_(True)
    params=list(m.net.parameters())
    assert not set(map(id,params)).intersection(map(id,m.frozen))
    m.spec=read(contracts.OUT/'protocol.json')
    entries,teachers,data=contracts.materialize()
    grades=grader.training_rows(m,data,read(feedback.OUT/'protocol.json'))
    edits={};gold={}
    for k,row in grades.items():
        x=read(OUT/'mutations'/(k.split('/')[-1]+'.json'))
        assert x['protocol']==spec['mutation_protocol'] and x['key']==k
        if x['edits']:
            edits[k]=x['edits']
        gold[k]=dict(start=grader.code_start(m.tok,data['rows'][k]['full'],data['rows'][k]['name']))
    old=read(first.TRAIN/'data.json');old_ids=read(first.TRAIN/'teacher_trajectories.json')['rows']
    with (first.EVAL/'body_overlap/matches.csv').open(encoding='utf-8-sig') as f:
        excluded={r['source'] for r in csv.DictReader(f)}
    rng=random.Random(spec['seed'])
    def stream(keys):
        items=sorted(keys)
        while True:
            rng.shuffle(items)
            yield from items
    mutants,ordinary,earlier=stream(edits),stream(grades),stream(set(old['train'])-excluded)
    schedule=[]
    for i in range(max(POINTS)):
        mode=i%10
        if mode in (0,3,5,8):schedule.append(('edit',next(mutants),None))
        elif mode==9:schedule.append(('old',next(earlier),None))
        elif mode in (2,6):schedule.append(('attention',next(ordinary),None))
        else:
            k=next(ordinary);row=grades[k]
            preferred=next((s for s in row['good'] if s['label']==('native' if row['native_ok'] else 'student')),None)
            schedule.append(('tail',k,preferred or rng.choice(row['good'])))
    opt=torch.optim.AdamW(params,lr=spec['lr'],weight_decay=.001,fused=True)
    resume=OUT/'resume.pt';last=0
    if resume.exists():
        packet=torch.load(resume,map_location='cpu',mmap=True,weights_only=False)
        assert packet['protocol']==sig
        last=packet['step'];m.net.load_state_dict(packet['net']);opt.load_state_dict(packet['opt']);del packet
    def save(step):
        first.atomic_torch(resume,dict(protocol=sig,step=step,net=m.net.state_dict(),opt=opt.state_dict()))
    def evaluate(step):
        info=validate(m,spec,validation,step)
        rank=(info['passed'],info['extra_passed'],-info['mean_kl'],-step);path=OUT/'selection.json'
        if not path.exists() or rank>tuple(read(path)['rank']):
            first.atomic_torch(OUT/'best.pt',dict(protocol=sig,step=step,net=m.net.state_dict()))
            write(path,dict(protocol=sig,step=step,rank=rank))
        m.net.train()
    if last in POINTS:evaluate(last)
    for i in range(last,max(POINTS)):
        if time.time()>deadline-210 or (yield_to and i%5==0 and len(list(yield_to.glob('*.json')))>=64):
            save(i);write(OUT/'yielded.json',dict(step=i,protocol=sig));return
        mode,k,seq=schedule[i];step=i+1
        opt.param_groups[0]['lr']=spec['lr']*min(1.,step/30)*(.3+.7*(1+math.cos(math.pi*step/max(POINTS)))/2)
        opt.zero_grad(set_to_none=True)
        if mode=='edit':
            row=grades[k]
            loss,stats=choice_loss(m,anchor,entries[k],data['suffix'],gold[k],edits[k],row['native_ok'] or not row['student_ok'])
        elif mode=='tail':
            loss,stats=trajectory_loss(m,anchor,entries[k],data['suffix'],grades[k],seq)
        elif mode=='attention':
            loss,stats=contracts.loss_fn(m,entries[k],data['suffix'],teachers[k])
        else:
            loss,stats=contracts.loss_fn(m,old['rows'][k],data['suffix'],old_ids[k])
        if not torch.isfinite(loss):raise ValueError((k,step,stats))
        loss.backward();torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step();del loss
        if step==1 or step%25==0:
            m.verify_frozen();write(OUT/'status.json',dict(step=step,mode=mode,**stats))
        if step in POINTS:save(step);evaluate(step)
    selected=read(OUT/'selection.json')
    pack=torch.load(OUT/'best.pt',map_location='cpu',mmap=True,weights_only=False)
    parent=torch.load(PARENT,map_location='cpu',mmap=True,weights_only=False)
    assert sig==selected['protocol']==pack['protocol'] and selected['step']==pack['step']
    package={k:parent[k] for k in ('args','sender_model','receiver_model','position_mode','no_sender_memory','token_alignment','renderer_config')}
    package.update(renderer_state_dict=pack['net'],step=selected['step'],run_signature=sig,phase='single_edit_execution_feedback')
    dest=OUT/'selected/renderer.pt';dest.parent.mkdir(exist_ok=True);first.atomic_torch(dest,package)
    m.net,meta=h.load_renderer_checkpoint(dest,'cuda')
    assert meta['run_signature']==sig and all(torch.equal(p.cpu(),pack['net'][k]) for k,p in m.net.state_dict().items())
    chosen=read(OUT/f"validation_{selected['step']}.json")['rows'];keys,es,_,_,suffix=validation
    with torch.no_grad():
        for k in keys:
            assert first.answer(m,m.converted(es[k],cached.load(m,k,es[k])),suffix)['answer_ids']==chosen[k]['answer_ids']
    m.verify_frozen()
    write(OUT/'complete.json',dict(protocol=sig,selection=selected,parent_run=spec['parent_run'],selected_sha=ev.sha(dest),
                                   mutations=spec['mutation_counts'],steps=max(POINTS),controls=len(keys),
                                   unchanged_parameter_tensors=len(m.frozen)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('prepare','train'));p.add_argument('--deadline',type=float,default=0.)
    p.add_argument('--yield-to',type=Path)
    a=p.parse_args()
    if a.mode=='prepare':prepare()
    else:train(a.deadline,a.yield_to)
