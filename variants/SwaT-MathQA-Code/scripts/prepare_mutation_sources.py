"""Cache the deployment-style sender KV once for MBPP checkpoint selection."""
import argparse
from pathlib import Path
import time
import torch

import collect_code_feedback as feedback
import distill_code_contracts as contracts
import distill_native_receiver as first
import docstring_trajectories as trajectories
from distill_native_receiver import ev, flow, h, read, write
from prepare_mutation_feedback import OUT

EXTRA = OUT/'additional_validation'


def validation():
    entries, teachers, data = contracts.materialize()
    original = read(feedback.OUT/'feedback_protocol.json')['valid']
    extra = read(EXTRA/'contracts.json')
    up, target = read(EXTRA/'upstream.json'),read(EXTRA/'teacher.json')
    assert up['contracts_sha']==target['contracts_sha']==flow.digest(extra)
    assert extra['valid']==sorted(extra['rows']) and set(extra['rows']).isdisjoint(original)
    all_rows = {k:data['rows'][k] for k in original}
    for k,r in extra['rows'].items():
        entries[k] = dict(prefix=r['source'],extra=up['rows'][k],virtual=r['virtual'],causal=r['causal'],target=r['full'])
        teachers[k] = target['rows'][k]
        all_rows[k] = r
    keys=original+extra['valid']
    assert len(keys)==70 and len(set(keys))==len(keys) and data['suffix']==extra['suffix']
    return keys, entries, teachers, all_rows, data['suffix']


def signature(e):
    return flow.digest(dict(prefix=e['prefix'],extra=e['extra']))


def cache_path(key):
    return OUT/'validation_sender'/(key.split('/')[-1]+'.pt')


@torch.no_grad()
def collect(deadline,shard,shards):
    keys,entries,_,_,_ = validation()
    m = first.Models()
    for key in keys[shard::shards]:
        if time.time()>deadline-100:
            return
        dest=cache_path(key)
        if dest.exists():
            continue
        e=entries[key]
        cache=m.upstream(e,incremental=True)
        raw=[tuple(t.cpu() for t in h.cache_layer(cache,i)) for i in range(m.sender.config.num_hidden_layers)]
        assert all(t.shape[-2]==len(e['prefix'])+len(e['extra']) for layer in raw for t in layer)
        dest.parent.mkdir(parents=True,exist_ok=True)
        first.atomic_torch(dest,dict(key=key,digest=signature(e),layers=raw))
        del cache, raw
    m.verify_frozen()


def load(m,key,entry):
    pack=torch.load(cache_path(key),map_location='cpu',mmap=True,weights_only=True)
    assert pack['key']==key and pack['digest']==signature(entry)
    return h.tuple_to_dynamic_cache([tuple(t.cuda() for t in layer) for layer in pack['layers']],m.sender.config)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('extra','collect'))
    p.add_argument('--deadline',type=float,required=True)
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--shards',type=int,default=1)
    a=p.parse_args()
    if a.mode=='extra':
        trajectories.OUT=EXTRA
        trajectories.run(a.deadline)
    else:
        collect(a.deadline,a.shard,a.shards)
