"""Create natural 4B analyses and native 0.6B answer trajectories for independent code contracts."""
import hashlib
import os
import time

import torch

import distill_native_receiver as first
from prepare_docstring_distill import OUT,SEED
from distill_native_receiver import h,ev,flow,write,read


@torch.no_grad()
def upstream_batch(model,rows,pad,eos):
    width=max(map(len,rows));ids=torch.full((len(rows),width),pad,dtype=torch.long,device='cuda')
    mask=torch.zeros_like(ids)
    for i,r in enumerate(rows):
        ids[i,-len(r):]=h.input_ids(r)[0];mask[i,-len(r):]=1
    result=model.generate(input_ids=ids,attention_mask=mask,max_new_tokens=1536,do_sample=False,
                          num_beams=1,use_cache=True,eos_token_id=sorted(eos),pad_token_id=pad)
    out=[]
    for r in result[:,width:].tolist():
        end=next((i+1 for i,x in enumerate(r) if x in eos),len(r))
        out.append(r[:end])
    return out


def run(deadline):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==first.GPU
    original=read(OUT/'contracts.json');digest=flow.digest(original)
    sender=h.load_model(ev.MODELS/'Qwen3-4B',torch.bfloat16,'cuda')
    receiver=h.load_model(ev.MODELS/'Qwen3-0.6B',torch.bfloat16,'cuda')
    assert all(not p.requires_grad for model in (sender,receiver) for p in model.parameters())
    eos=ev.stop_ids(sender);pad=receiver.config.pad_token_id
    if pad is None:pad=next(iter(eos))
    for path_name in ('upstream','teacher'):
        path=OUT/(path_name+'.json')
        d=read(path) if path.exists() else dict(contracts_sha=digest,rows={})
        assert d['contracts_sha']==digest
        seqs={k:r['source'] for k,r in original['rows'].items()}
        if path_name=='teacher':
            seqs={k:seqs[k]+extras[k]+original['suffix'] for k in seqs}
        remaining=sorted((k for k in seqs if k not in d['rows']),key=lambda k:len(seqs[k]))
        for start in range(0,len(remaining),16):
            if time.time()>deadline-130:raise TimeoutError('booking expires')
            keys=remaining[start:start+16];batch=[seqs[k] for k in keys]
            answers=upstream_batch(sender,batch,pad,eos) if path_name=='upstream' else first.batched_teacher(receiver,batch,ev.stop_ids(receiver))
            d['rows'].update(zip(keys,answers));write(path,d)
            if len(d['rows'])%80==0 or start+16>=len(remaining):print(path_name,len(d['rows']),flush=True)
        assert set(d['rows'])==set(seqs)
        if path_name=='upstream':extras=d['rows']


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--deadline',type=float,required=True)
    run(p.parse_args().deadline)
