"""Collect training-only teacher programs and deployment-style validation sender cache for a new code domain."""
import argparse
from pathlib import Path
import time
import torch

import docstring_trajectories as baseline
import distill_native_receiver as first
from distill_native_receiver import ev, flow, h, read, write
from prepare_natural_code_contracts import OUT


def entry(r,plan):
    return dict(prefix=r['source'],extra=plan,virtual=r['virtual'],causal=r['causal'],target=r['full'])


def finished(deadline,yield_to):
    return time.time()>deadline-150 or bool(yield_to and len(list(yield_to.glob('*.json')))>=110)


@torch.no_grad()
def collect(deadline,yield_to):
    data=read(OUT/'contracts.json')
    ds=flow.digest(data)
    assert len(set(data['train'])&set(data['valid']))==0
    rows=data['rows']
    for field,model_name in [('upstream','Qwen3-4B'),('strong','Qwen3-4B'),('native','Qwen3-0.6B')]:
        path=OUT/(field+'.json')
        packet=read(path) if path.exists() else dict(contracts=ds,source_sha=ev.sha(Path(__file__)),rows={})
        assert packet['contracts']==ds and packet['source_sha']==ev.sha(Path(__file__))
        if field=='upstream':
            contexts={k:r['source'] for k,r in rows.items()}
        else:
            plans=read(OUT/'upstream.json')['rows']
            contexts={k:r['source']+plans[k]+data['suffix'] for k,r in rows.items()}
        keys=sorted(set(contexts)-set(packet['rows']),key=lambda k:(len(contexts[k]),k))
        if not keys:continue
        model=h.load_model(ev.MODELS/model_name,torch.bfloat16,'cuda')
        eos=ev.stop_ids(model)
        pad=model.config.pad_token_id if model.config.pad_token_id is not None else min(eos)
        for i in range(0,len(keys),16):
            if finished(deadline,yield_to):return
            batch=keys[i:i+16];inputs=[contexts[k] for k in batch]
            traces=baseline.upstream_batch(model,inputs,pad,eos) if field=='upstream' else first.batched_teacher(model,inputs,eos)
            packet['rows'].update(zip(batch,traces));write(path,packet)
            print(field,len(packet['rows']),flush=True)
        del model
        torch.cuda.empty_cache()
    plans=read(OUT/'upstream.json')['rows']
    if not (OUT/'grade_summary.json').exists():
        tok=h.load_tokenizer(ev.MODELS/'Qwen3-0.6B')
        probe=ev.isolation_probe()
        summary={}
        details={k:{} for k in rows}
        for field in ('strong','native'):
            generated=read(OUT/(field+'.json'))['rows']
            for k,r in rows.items():
                code=tok.decode(generated[k],skip_special_tokens=True,clean_up_tokenization_spaces=False)
                grade=h.score(dict(entry_point=r['name'],test=r['tests']),r['prefix'],code,probe)
                details[k][field]=grade
            summary[field]={kind:sum(int(details[k][field]['pass@1']) for k in data[kind]) for kind in ('train','valid')}
        write(OUT/'grade_summary.json',dict(contracts=ds,summary=summary,rows=details))
    directory=OUT/'validation_sender';directory.mkdir(exist_ok=True)
    if finished(deadline,yield_to):return
    m=first.Models()
    for k in data['valid']:
        path=directory/(k.split('/')[-1]+'.pt')
        if path.exists():continue
        if finished(deadline,yield_to):return
        e=entry(rows[k],plans[k])
        cache=m.upstream(e,incremental=True)
        raw=[tuple(t.cpu() for t in h.cache_layer(cache,i)) for i in range(m.sender.config.num_hidden_layers)]
        assert all(t.shape[-2]==len(e['prefix'])+len(e['extra']) for layer in raw for t in layer)
        first.atomic_torch(path,dict(key=k,contracts=ds,layers=raw))
    m.verify_frozen()
    write(OUT/'trajectories_complete.json',dict(contracts=ds,runner_sha=ev.sha(Path(__file__)),validation_controls=len(data['valid']),
                                                 train=len(data['train']),grades=read(OUT/'grade_summary.json')['summary']))


def load(m,k,ds):
    pack=torch.load(OUT/'validation_sender'/(k.split('/')[-1]+'.pt'),map_location='cpu',mmap=True,weights_only=True)
    assert pack['key']==k and pack['contracts']==ds
    return h.tuple_to_dynamic_cache([tuple(t.cuda() for t in layer) for layer in pack['layers']],m.sender.config)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--deadline',type=float,required=True);p.add_argument('--yield-to',type=Path)
    a=p.parse_args();collect(a.deadline,a.yield_to)
