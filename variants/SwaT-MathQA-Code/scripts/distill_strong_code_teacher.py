"""Distill executable answer programs from a frozen 4B teacher through the KV converter alone."""
import argparse
import copy
import math
from pathlib import Path
import random
from statistics import mean
import time

import torch
import torch.nn.functional as F

import collect_code_feedback as feedback
import collect_strong_code_teacher as strong
import distill_code_contracts as contracts
import distill_code_feedback as grader
import distill_native_receiver as first
import prepare_mutation_sources as cached
from distill_native_receiver import ev, flow, h, read, write
from distill_layer_state_renderer import pairs

OUT=strong.OUT
PARENT=contracts.OUT/'selected/renderer.pt'
POINTS=(0,240,600,1100,1800)


def prepare():
    labels=read(OUT/'teacher_summary.json')
    spec=dict(source_sha=ev.sha(Path(__file__)),parent_run=contracts.OUT.name,parent_sha=ev.sha(PARENT),
              strong_labels=labels,steps=list(POINTS),seed=202612030,lr=3.3e-6,temperature=1.5,topk=48,
              extra_validation=flow.digest(read(cached.EXTRA/'contracts.json')),
              selection='Single-sample execution passes on 70 independent MBPP with deployment-style sender replay, then 23 additional held-out passes, native-trajectory KL, earlier step.',
              objective='On training programs that pass the original tests, transfer the frozen 4B answer distribution and the verified implementation to the 0.6B through the converter. Protect passing parent solutions and interleave native-attention rehearsal.')
    path=OUT/'protocol.json'
    if path.exists() and read(path)!=spec:raise ValueError('Strong teacher protocol changed')
    write(path,spec)


def strong_data(m,records,summary):
    rows={}
    for k in sorted(read(feedback.OUT/'feedback_protocol.json')['suites']):
        p=read(OUT/'teacher'/(k.split('/')[-1]+'.json'))
        assert p['key']==k and p['protocol']==summary['protocol']
        seq=p['ids']
        rows[k]=dict(ids=seq,passed=bool(p['grade']['pass@1']),start=grader.code_start(m.tok,seq,records['rows'][k]['name']))
    assert sum(r['passed'] for r in rows.values())==summary['strong']
    return rows


def sparse_teacher_kl(teacher,student,temperature,topk):
    # Preserve the total probability assigned outside the named teacher candidates.
    t=(teacher/temperature).log_softmax(-1)
    s=(student/temperature).log_softmax(-1)
    high,idx=t.topk(topk)
    matching=s.gather(1,idx)
    remain_t=(1-high.exp().sum(-1)).clamp(1e-7,1.)
    remain_s=(1-matching.exp().sum(-1)).clamp(1e-7,1.)
    return ((high.exp()*(high-matching)).sum(-1)+remain_t*(remain_t.log()-remain_s.log()))*temperature**2


def objective(m,anchor,spec,entry,suffix,seq,strong_ok,parent_ok,native_ok):
    source=m.upstream(entry)
    student=m.converted(entry,source)
    native=m.native(entry)
    kv=first.kv_error(native,student,m.receiver.config.num_hidden_layers,len(entry['prefix'])+len(entry['extra']))
    ids=seq['ids']
    body=seq['start']
    pos=torch.unique(torch.cat((torch.arange(min(8,len(ids)),device='cuda'),
                        torch.linspace(body,len(ids)-1,min(76,len(ids)-body),device='cuda').round().long())),sorted=True)
    weights=torch.where(pos>=body,1.,.15)
    def average(v):
        return (v*weights).sum()/weights.sum()
    tested=grader.read_logits(m,pairs(m,student),suffix,ids,pos)
    with torch.no_grad():
        protected=h.convert(m.sender,m.receiver,anchor,source,entry['prefix']+entry['extra'],entry['virtual'],entry['causal'])[0] if parent_ok or not native_ok else native
        reference=grader.read_logits(m,pairs(m,protected),suffix,ids,pos)
        if strong_ok:
            sender_layers=[h.cache_layer(source,i) for i in range(m.sender.config.num_hidden_layers)]
            cache=h.tuple_to_dynamic_cache(sender_layers,m.sender.config)
            x=h.input_ids(suffix+ids[:-1])
            hidden=m.sender.model(input_ids=x,past_key_values=cache,use_cache=True).last_hidden_state[0].index_select(0,pos+len(suffix)-1)
            teacher=m.sender.lm_head(hidden).float()
            assert teacher.shape==tested.shape
    keep=average((reference.exp()*(reference-tested)).sum(-1))
    chosen=h.input_ids(ids)[0].index_select(0,pos)
    ce=average(-tested.gather(1,chosen[:,None]).flatten())
    if strong_ok:
        distill=average(sparse_teacher_kl(teacher,tested,spec['temperature'],spec['topk']))
        weight=.36 if parent_ok else .70
        loss=weight*distill+(.18 if parent_ok else .46)*ce+(.82 if parent_ok else .28)*keep+.14*kv
    else:
        distill=torch.zeros((),device='cuda')
        loss=keep+(.14 if parent_ok else .32)*ce+.18*kv
    return loss,dict(kl=keep.item(),ce=ce.item(),strong_kl=distill.item())


@torch.no_grad()
def validate(m,sig,validation,step):
    path=OUT/f'validation_{step}.json'
    if path.exists():
        result=read(path);assert result['protocol']==sig
        return result
    m.net.eval()
    keys,entries,teacher,records,suffix=validation
    extra=set(read(cached.EXTRA/'contracts.json')['valid'])
    parent=read(cached.OUT/'validation_0.json')['rows'] if step==0 else {}
    rows={}
    for k in keys:
        e=entries[k];r=records[k]
        kv=pairs(m,m.converted(e,cached.load(m,k,e)))
        ans=first.answer(m,h.tuple_to_dynamic_cache(kv,m.receiver.config),suffix)
        score=h.score(dict(test=r['tests'],entry_point=r['name']),r['prefix'],ans['prediction'],m.probe)
        if step==0:
            assert ans['answer_ids']==parent[k]['answer_ids'] and int(score['pass@1'])==parent[k]['passed']
        ids=teacher[k]
        pos=torch.linspace(0,len(ids)-1,min(72,len(ids)),device='cuda').round().long()
        target=grader.read_logits(m,pairs(m,m.native(e)),suffix,ids,pos)
        readout=grader.read_logits(m,kv,suffix,ids,pos)
        rows[k]=dict(answer_ids=ans['answer_ids'],passed=int(score['pass@1']),kl=(target.exp()*(target-readout)).sum(-1).mean().item())
    result=dict(protocol=sig,step=step,rows=rows,passed=sum(r['passed'] for r in rows.values()),
                extra_passed=sum(rows[k]['passed'] for k in extra),mean_kl=mean(r['kl'] for r in rows.values()))
    write(path,result);m.verify_frozen()
    print('Validation',step,result['passed'],'/70',result['extra_passed'],'/23',flush=True)
    return result


def train(deadline,yield_to):
    spec=read(OUT/'protocol.json');sig=flow.digest(spec)
    assert ev.sha(Path(__file__))==spec['source_sha'] and ev.sha(PARENT)==spec['parent_sha']
    m=feedback.models()
    payload=torch.load(PARENT,map_location='cpu',weights_only=False,mmap=True)
    m.net.bound_exact_grad=bool(payload['args'].get('bound_stats_exact_grad',False));del payload
    m.spec=read(contracts.OUT/'protocol.json')
    anchor=copy.deepcopy(m.net).eval().requires_grad_(False)
    m.net.requires_grad_(True)
    params=list(m.net.parameters())
    assert not set(map(id,params)).intersection(map(id,m.frozen))
    entries,teachers,original=contracts.materialize();validation=cached.validation()
    assert flow.digest(read(cached.EXTRA/'contracts.json'))==spec['extra_validation']
    strong_rows=strong_data(m,original,spec['strong_labels'])
    grades=grader.training_rows(m,original,read(feedback.OUT/'protocol.json'))
    rng=random.Random(spec['seed'])
    def stream(keys):
        seq=sorted(keys);assert seq
        while True:
            rng.shuffle(seq);yield from seq
    all_keys=stream(grades)
    fix=stream([k for k,r in strong_rows.items() if r['passed'] and not grades[k]['student_ok']])
    protect=stream([k for k,r in grades.items() if r['student_ok']])
    schedule=[]
    for i in range(max(POINTS)):
        mode=i%10
        key=next(fix if mode in (0,4,7) else protect if mode in (1,5) else all_keys)
        row=grades[key];big=strong_rows[key]
        if mode in (3,8):
            schedule.append(('attention',key,None))
        elif mode not in (1,5) and big['passed']:
            schedule.append(('strong',key,big))
        else:
            pos=next((s for s in row['good'] if s['label']=='student'),None) or rng.choice(row['good'])
            schedule.append(('protect',key,pos))
    opt=torch.optim.AdamW(params,lr=spec['lr'],weight_decay=.001,fused=True)
    resume=OUT/'resume.pt';last=0
    if resume.exists():
        packet=torch.load(resume,map_location='cpu',mmap=True,weights_only=False)
        assert packet['protocol']==sig
        last=packet['step'];m.net.load_state_dict(packet['net']);opt.load_state_dict(packet['opt']);del packet
    def save(step):
        first.atomic_torch(resume,dict(protocol=sig,step=step,net=m.net.state_dict(),opt=opt.state_dict()))
    def evaluate(step):
        result=validate(m,sig,validation,step)
        rank=(result['passed'],result['extra_passed'],-result['mean_kl'],-step);path=OUT/'selection.json'
        if not path.exists() or rank>tuple(read(path)['rank']):
            first.atomic_torch(OUT/'best.pt',dict(net=m.net.state_dict(),protocol=sig,step=step))
            write(path,dict(rank=rank,step=step,protocol=sig))
        m.net.train()
    if last in POINTS:evaluate(last)
    for i in range(last,max(POINTS)):
        if time.time()>deadline-200 or (yield_to and i%5==0 and len(list(yield_to.glob('*.json')))>=112):
            save(i);write(OUT/'yielded.json',dict(step=i,protocol=sig));return
        mode,key,seq=schedule[i];step=i+1
        opt.param_groups[0]['lr']=spec['lr']*min(1.,step/30)*(.30+.70*(1+math.cos(math.pi*step/max(POINTS)))/2)
        opt.zero_grad(set_to_none=True)
        if mode=='attention':
            loss,stats=contracts.loss_fn(m,entries[key],original['suffix'],teachers[key])
        else:
            row=grades[key]
            loss,stats=objective(m,anchor,spec,entries[key],original['suffix'],seq,mode=='strong',row['student_ok'],row['native_ok'])
        if not torch.isfinite(loss):raise ValueError((key,step,stats))
        loss.backward();torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step();del loss
        if step==1 or step%25==0:
            m.verify_frozen();write(OUT/'status.json',dict(step=step,mode=mode,**stats))
        if step in POINTS:save(step);evaluate(step)
    selected=read(OUT/'selection.json')
    pack=torch.load(OUT/'best.pt',map_location='cpu',mmap=True,weights_only=False)
    par=torch.load(PARENT,map_location='cpu',mmap=True,weights_only=False)
    assert sig==selected['protocol']==pack['protocol'] and selected['step']==pack['step']
    payload={k:par[k] for k in ('args','sender_model','receiver_model','position_mode','no_sender_memory','token_alignment','renderer_config')}
    payload.update(renderer_state_dict=pack['net'],step=selected['step'],run_signature=sig,phase='verified_4b_answer_distillation')
    path=OUT/'selected/renderer.pt';path.parent.mkdir(exist_ok=True);first.atomic_torch(path,payload)
    m.net,meta=h.load_renderer_checkpoint(path,'cuda')
    assert meta['run_signature']==sig and all(torch.equal(v.cpu(),pack['net'][k]) for k,v in m.net.state_dict().items())
    chosen=read(OUT/f"validation_{selected['step']}.json")['rows'];keys,es,_,_,suffix=validation
    with torch.no_grad():
        for k in keys:
            assert first.answer(m,m.converted(es[k],cached.load(m,k,es[k])),suffix)['answer_ids']==chosen[k]['answer_ids']
    m.verify_frozen()
    write(OUT/'complete.json',dict(protocol=sig,selection=selected,parent_run=spec['parent_run'],selected_sha=ev.sha(path),
                                   strong_labels=spec['strong_labels'],controls=len(keys),steps=max(POINTS),unchanged_parameter_tensors=len(m.frozen)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('prepare','train'));p.add_argument('--deadline',type=float,default=0.);p.add_argument('--yield-to',type=Path)
    a=p.parse_args()
    if a.mode=='prepare':prepare()
    else:train(a.deadline,a.yield_to)
