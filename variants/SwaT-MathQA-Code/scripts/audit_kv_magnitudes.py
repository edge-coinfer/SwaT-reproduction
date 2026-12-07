"""Replace only key/value magnitudes on held-out MBPP while preserving converted vector directions."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean
import time

import torch

import collect_code_feedback as feedback
import distill_code_contracts as contracts
import distill_code_feedback as grader
import distill_native_receiver as first
from distill_native_receiver import ev, flow, h, read, write
from distill_layer_state_renderer import pairs

OUT = contracts.EVAL / 'magnitude_diagnostic'
PARENT = contracts.OUT / 'selected/renderer.pt'


def rescale(source, native, mode):
    dims = (-1,) if mode == 'token' else (-2,-1)
    result, deviations = [], []
    for source_layer, native_layer in zip(source,native):
        scaled = []
        diffs = []
        for x,y in zip(source_layer,native_layer):
            x32 = x.float()
            ratio = y.float().square().mean(dims,keepdim=True).clamp_min(1e-12).sqrt() / x32.square().mean(dims,keepdim=True).clamp_min(1e-12).sqrt()
            scaled.append((x32 * ratio).to(x.dtype))
            diffs.append(ratio.log().abs().mean().item())
        result.append(tuple(scaled))
        deviations.append(diffs)
    return result, deviations


@torch.no_grad()
def collect(deadline, shard, shards):
    m = feedback.models()
    entries, teacher, data = contracts.materialize()
    keys = read(feedback.OUT/'feedback_protocol.json')['valid']
    sig = flow.digest(dict(source=ev.sha(Path(__file__)), selected_sha=ev.sha(PARENT), keys=keys))
    orig = read(contracts.OUT/'validation_1600.json')['rows']
    for key in keys[shard::shards]:
        path = OUT/'tasks'/(key.split('/')[-1]+'.json')
        if path.exists():
            assert read(path)['protocol']==sig
            continue
        if time.time() >= deadline-120:
            return
        e,r = entries[key],data['rows'][key]
        native = pairs(m,m.native(e))
        source = pairs(m,m.converted(e,m.upstream(e)))
        ids = teacher[key]
        pos = torch.linspace(0,len(ids)-1,min(64,len(ids)),device='cuda').round().long()
        target = grader.read_logits(m,native,data['suffix'],ids,pos)
        cells = {}
        for mode in ('parent','prefix','token'):
            kv,deviation = (source,[]) if mode=='parent' else rescale(source,native,mode)
            logits = grader.read_logits(m,kv,data['suffix'],ids,pos)
            ans = first.answer(m,h.tuple_to_dynamic_cache(kv,m.receiver.config),data['suffix'])
            grade = h.score(dict(test=r['tests'],entry_point=r['name']),r['prefix'],ans['prediction'],m.probe)
            if mode=='parent':
                assert ans['answer_ids']==orig[key]['student']['answer_ids']
            cells[mode]=dict(ids=ans['answer_ids'],pass1=int(grade['pass@1']),
                             kl=(target.exp()*(target-logits)).sum(-1).mean().item(),log_rms_deviation=deviation)
        write(path,dict(protocol=sig,key=key,results=cells))
    m.verify_frozen()


def report():
    keys = read(feedback.OUT/'feedback_protocol.json')['valid']
    rows=[read(OUT/'tasks'/(k.split('/')[-1]+'.json')) for k in keys]
    assert len(keys)==47 and len({r['protocol'] for r in rows})==1
    summary={}
    for mode in ('parent','prefix','token'):
        cells=[r['results'][mode] for r in rows]
        parents=[r['results']['parent'] for r in rows]
        summary[mode]=dict(passed=sum(c['pass1'] for c in cells),kl=mean(c['kl'] for c in cells),
                           gained=sum(c['pass1']>p['pass1'] for c,p in zip(cells,parents)),
                           lost=sum(c['pass1']<p['pass1'] for c,p in zip(cells,parents)),
                           kl_improves=sum(c['kl']<p['kl'] for c,p in zip(cells,parents)))
    write(OUT/'summary.json',dict(protocol=rows[0]['protocol'],questions=len(keys),results=summary,
                                  benchmark='Independent MBPP validation with block-replayed sender. Native per-task magnitudes are oracle-only diagnostic inputs.'))
    print(summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('collect','report'))
    p.add_argument('--deadline',type=float)
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--shards',type=int,default=1)
    a=p.parse_args()
    if a.mode=='collect':
        collect(a.deadline,a.shard,a.shards)
    else:
        report()
