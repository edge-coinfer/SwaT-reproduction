"""Generate 4B answer supervision on independent code training tasks and grade their verified programs."""
import argparse
import collections
import time
from pathlib import Path
import torch

import collect_code_feedback as feedback
import distill_code_contracts as contracts
import distill_native_receiver as first
from distill_native_receiver import ev, flow, h, read, write

OUT=h.ROOT/'outputs/m3_strong_code_teacher_v9'


def prepare():
    fb=read(feedback.OUT/'feedback_protocol.json')
    source=read(contracts.OUT/'contracts.json')
    spec=dict(source_sha=ev.sha(Path(__file__)),feedback=flow.digest(fb),contracts=flow.digest(source),
              upstream=flow.digest(read(contracts.OUT/'upstream.json')),keys=sorted(fb['suites']),
              frozen_model='Qwen3-4B',max_answer_tokens=first.ANSWER_LIMIT,procedure='Use the existing sender input and generated plan tokens plus the same local P4 receiver suffix as the native 0.6B teacher. Greedy answer generation on MBPP training tasks only. Grade every output on the original MBPP assertions.')
    path=OUT/'teacher_protocol.json'
    if path.exists() and read(path)!=spec:raise ValueError('Strong teacher data changed')
    write(path,spec)


@torch.no_grad()
def collect(deadline,yield_to=None):
    spec=read(OUT/'teacher_protocol.json')
    assert spec['source_sha']==ev.sha(Path(__file__))
    sig=flow.digest(spec)
    fb=read(feedback.OUT/'feedback_protocol.json')
    assert spec['feedback']==flow.digest(fb)
    entries,_,data=contracts.materialize()
    assert spec['contracts']==flow.digest(data) and spec['upstream']==flow.digest(read(contracts.OUT/'upstream.json'))
    model=h.load_model(ev.MODELS/'Qwen3-4B',torch.bfloat16,'cuda')
    tok=h.load_tokenizer(ev.MODELS/'Qwen3-4B')
    assert all(not p.requires_grad for p in model.parameters())
    probe=ev.isolation_probe()
    def target(k):
        return OUT/'teacher'/(k.split('/')[-1]+'.json')
    keys=sorted((k for k in spec['keys'] if not target(k).exists()),key=lambda k:(len(entries[k]['prefix'])+len(entries[k]['extra']),k))
    for start in range(0,len(keys),12):
        if time.time()>deadline-135 or (yield_to and len(list(yield_to.glob('*.json')))>=112):
            return
        group=keys[start:start+12]
        contexts=[entries[k]['prefix']+entries[k]['extra']+data['suffix'] for k in group]
        traces=first.batched_teacher(model,contexts,ev.stop_ids(model))
        for k,ids in zip(group,traces):
            r=data['rows'][k]
            code=tok.decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            grade=h.score(dict(test=fb['suites'][k]['test'],entry_point=r['name']),r['prefix'],code,probe)
            write(target(k),dict(protocol=sig,key=k,ids=ids,grade=grade))
        print('Graded 4B training answers',len(list((OUT/'teacher').glob('*.json'))),flush=True)


def report():
    spec=read(OUT/'teacher_protocol.json');sig=flow.digest(spec)
    joint=collections.Counter()
    for k in spec['keys']:
        id_=k.split('/')[-1]+'.json'
        strong=read(OUT/'teacher'/id_);old=read(feedback.OUT/'feedback'/id_)
        assert strong['key']==old['key']==k and strong['protocol']==sig
        joint[tuple(int(bool(x['pass@1'])) for x in (strong['grade'],old['native']['grade'],old['student']['grade']))]+=1
    summary=dict(protocol=sig,total=sum(joint.values()),strong=sum(n for (s,t,c),n in joint.items() if s),
                 native=sum(n for (s,t,c),n in joint.items() if t),parent=sum(n for (s,t,c),n in joint.items() if c),
                 distinct_teacher_successes=sum(n for (s,t,c),n in joint.items() if s and not t and not c),
                 patterns={f'strong{s}_native{t}_parent{c}':n for (s,t,c),n in joint.items()})
    write(OUT/'teacher_summary.json',summary);print(summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('prepare','collect','report'))
    p.add_argument('--deadline',type=float,default=0.);p.add_argument('--yield-to',type=Path)
    a=p.parse_args()
    if a.mode=='prepare':prepare()
    elif a.mode=='collect':collect(a.deadline,a.yield_to)
    else:report()
