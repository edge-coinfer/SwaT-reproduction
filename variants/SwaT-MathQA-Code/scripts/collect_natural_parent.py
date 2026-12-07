"""Grade the frozen 64-pass converter on the new training split before learning residuals."""
import argparse
from pathlib import Path
import time
import torch

import collect_code_feedback as feedback
from distill_native_receiver import ev,flow,h,read,write
import distill_native_receiver as first
from natural_code_trajectories import OUT,entry


@torch.no_grad()
def collect(deadline,shard,shards,yield_to):
    data=read(OUT/'contracts.json');ds=flow.digest(data)
    plans=read(OUT/'upstream.json')
    assert plans['contracts']==ds and set(data['rows'])==set(plans['rows'])
    parent_sha=ev.sha(feedback.PARENT)
    m=feedback.models()
    for k in data['train'][shard::shards]:
        path=OUT/'parent_train'/(k.split('/')[-1]+'.json')
        if path.exists():
            assert read(path)['parent_sha']==parent_sha;continue
        if time.time()>deadline-120 or (yield_to and len(list(yield_to.glob('*.json')))>=118):return
        r=data['rows'][k];e=entry(r,plans['rows'][k])
        ans=first.answer(m,m.converted(e,m.upstream(e)),data['suffix'])
        grade=h.score(dict(entry_point=r['name'],test=r['tests']),r['prefix'],ans['prediction'],m.probe)
        write(path,dict(key=k,contracts=ds,parent_sha=parent_sha,ids=ans['answer_ids'],grade=grade))
    m.verify_frozen()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--deadline',type=float,required=True)
    p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=1);p.add_argument('--yield-to',type=Path)
    a=p.parse_args();collect(a.deadline,a.shard,a.shards,a.yield_to)
