"""Train the per-layer state estimates using native decisions and cross-source prefix interventions."""
import argparse
import csv
import math
import random
import time
from pathlib import Path
from statistics import mean

import torch

import distill_native_receiver as first
import fit_layer_state_renderer as layer
from distill_native_receiver import ev, flow, h, read, write

OUT=h.ROOT/'outputs/m3_layer_state_distill_v4'
POINTS=(0,160,480,900,1400)


def prepare():
    base=read(layer.TRAIN/'fit.json')
    audit=first.EVAL/'body_overlap/matches.csv'
    with audit.open(encoding='utf-8-sig',newline='') as f:
        matches=list(csv.DictReader(f))
    spec=dict(seed=202612023, steps=list(POINTS), source_sha=ev.sha(Path(__file__)), fit=base['protocol'],
              fit_sha=ev.sha(layer.TRAIN/'state_maps.pt'), lr=.00015, margin_weight=.35,
              kv_weight=.25, hybrid_weight=.25, gold_weight=.15,
              overlap_audit_sha=ev.sha(audit),
              excluded_updates=sorted({r['source'] for r in matches if r['group'] in ('round1_train','shaped_train')}),
              excluded_validation=sorted({r['source'] for r in matches if r['group']=='shaped_validation'}),
              optimizer='Only 27 effective state maps and their biases; fixed parent, frozen pointwise projections, frozen endpoints.',
              selection='Execution count and then native trajectory KL on the 47 MBPP validation tasks without a matching renamed HumanEval reference body. Report all 48 tasks as well.',
              objective='Native KL with extra observations at greedy disagreements and teacher top-1 margin. Alternate cross-source K/V and lower-block interventions in training.')
    if (OUT/'protocol.json').exists() and read(OUT/'protocol.json')!=spec:raise ValueError('Conflicting protocol')
    write(OUT/'protocol.json',spec)


def setup():
    spec=read(OUT/'protocol.json')
    assert spec['source_sha']==ev.sha(Path(__file__)) and spec['fit_sha']==ev.sha(layer.TRAIN/'state_maps.pt')
    with torch.no_grad():
        previous,m,net,entries,teacher,data=layer.setup()
        assert flow.digest(previous)==spec['fit']
        layer.load_fit(net,spec['fit'])
        net.blend.fill_(1.)
    net.requires_grad_(False)
    net.state_weight=torch.nn.Parameter(net.state_weight.detach().float())
    net.state_bias=torch.nn.Parameter(net.state_bias.detach().float())
    m.net=net
    return spec,m,entries,teacher,data


def output_states(m,pairs,x):
    cache=h.tuple_to_dynamic_cache(pairs,m.receiver.config)
    return m.receiver.model(input_ids=x,past_key_values=cache,use_cache=True).last_hidden_state[0]


def pairs(m, cache):
    return [h.cache_layer(cache,i) for i in range(m.receiver.config.num_hidden_layers)]


def disagreement_positions(m,native,converted):
    count=len(native)
    with torch.no_grad():
        differences=[]
        for offset in range(0,count,48):
            t=m.receiver.lm_head(native[offset:offset+48]).argmax(-1)
            s=m.receiver.lm_head(converted[offset:offset+48]).argmax(-1)
            differences.append(t!=s)
        wrong=torch.cat(differences).nonzero().flatten()
        uniform=torch.linspace(0,count-1,min(44,count),device='cuda').round().long()
        early=torch.arange(min(10,count),device='cuda')
        if len(wrong):
            subset=wrong[torch.linspace(0,len(wrong)-1,min(16,len(wrong)),device='cuda').round().long()]
            index=torch.unique(torch.cat((uniform,early,wrong[:4],subset)),sorted=True)
        else:index=torch.unique(torch.cat((uniform,early)),sorted=True)
        weight=torch.ones(len(index),device='cuda')
        weight[index<8]=1.5
        if len(wrong):
            weight[index==wrong[0]]=4.
    return index,weight


def loss(m,spec,e,suffix,trajectory,step,gold):
    n=len(trajectory)
    native=m.native(e)
    converted=m.converted(e,m.upstream(e))
    kv=first.kv_error(native,converted,m.receiver.config.num_hidden_layers,len(e['prefix'])+len(e['extra']))
    np,cp=pairs(m,native),pairs(m,converted)
    x=h.input_ids(suffix+trajectory[:-1])
    start=len(suffix)-1
    with torch.no_grad(): target=output_states(m,np,x)[start:start+n]
    actual=output_states(m,cp,x)[start:start+n]
    index,weight=disagreement_positions(m,target,actual)
    with torch.no_grad():
        logits=m.receiver.lm_head(target.index_select(0,index)).float()
        tlog=logits.log_softmax(-1)
        top,choices=logits.topk(2)
        native_gap=(top[:,0]-top[:,1]).clamp(.05,.5)
        labels=choices[:,0]
    logits=m.receiver.lm_head(actual.index_select(0,index)).float()
    slog=logits.log_softmax(-1)
    def weighted(values):return (values*weight).sum()/weight.sum()
    def divergence(logp):return weighted((tlog.exp()*(tlog-logp)).sum(-1))
    kl=divergence(slog)
    top,choice=logits.topk(2)
    rival=torch.where(choice[:,0]==labels,top[:,1],top[:,0])
    preferred=logits.gather(1,labels[:,None]).squeeze(1)
    margin=weighted(torch.relu(native_gap-preferred+rival))
    total=kl+spec['margin_weight']*margin+spec['kv_weight']*kv
    if gold:
        truth=h.input_ids(trajectory)[0].index_select(0,index)
        total=total-spec['gold_weight']*weighted(slog.gather(1,truth[:,None]).squeeze(1))
    if step%2==0:
        condition=(step//2)%3
        if condition==0:patched=[(a[0],b[1]) for a,b in zip(np,cp)]
        elif condition==1:patched=[(b[0],a[1]) for a,b in zip(np,cp)]
        else:patched=np[:4]+cp[4:]
        mixed_state=output_states(m,patched,x).index_select(0,index+start)
        total=total+spec['hybrid_weight']*divergence(m.receiver.lm_head(mixed_state).float().log_softmax(-1))
    return total,kl.item(),margin.item()


@torch.no_grad()
def validate(m, entries, teacher, data, sig, step, excluded):
    path=OUT/f'validation_{step}.json'
    if path.exists():
        packet=read(path)
        assert packet['protocol']==sig
        return packet
    rows={}
    for k in data['valid']:
        e=entries[k]
        prefix=pairs(m,m.converted(e,m.upstream(e)))
        suffix=data['suffix']
        ans=first.answer(m,h.tuple_to_dynamic_cache(prefix,m.receiver.config),suffix)
        r=data['rows'][k]
        grade=h.score(dict(test=r['tests'],entry_point=r['name']),r['prefix'],ans['prediction'],m.probe)
        t=teacher[k];x=h.input_ids(suffix+t[:-1])
        positions,weights=first.active_positions(len(t),len(suffix))
        def dist(kv):
            y=output_states(m,kv,x).index_select(0,positions)
            return m.receiver.lm_head(y).float().log_softmax(-1)
        native=dist(pairs(m,m.native(e)));student=dist(prefix)
        kl=((native.exp()*(native-student)).sum(-1)*weights).sum()/weights.sum()
        if step==0:
            ref=read(layer.TRAIN/'validation'/(k.split('/')[-1]+'.json'))['states']['1.0']
            assert ans['answer_ids']==ref['answer_ids'], k
        rows[k]=dict(answer_ids=ans['answer_ids'],passed=grade['pass@1'],execution=grade,kl=kl.item())
    eligible=[r for k,r in rows.items() if k not in excluded]
    packet=dict(protocol=sig,step=step,passed=sum(int(r['passed']) for r in rows.values()),
                eligible=len(eligible),selection_passed=sum(int(r['passed']) for r in eligible),
                mean_kl=mean(r['kl'] for r in eligible),rows=rows)
    write(path,packet);m.verify_frozen()
    print('Validation',step,packet['passed'],packet['mean_kl'],flush=True)
    return packet


def train(deadline):
    spec,m,entries,teacher,data=setup()
    sig=flow.digest(spec)
    net=m.net
    params=[net.state_weight,net.state_bias]
    assert {id(p) for p in net.parameters() if p.requires_grad}==set(map(id,params))
    opt=torch.optim.AdamW(params,lr=spec['lr'],weight_decay=.001,fused=True)
    old=read(first.TRAIN/'data.json')
    old_teacher=read(first.TRAIN/'teacher_trajectories.json')['rows']
    assert old['suffix']==data['suffix']
    rng=random.Random(spec['seed'])
    def slots(seq):
        keys=list(seq)
        while True:
            rng.shuffle(keys)
            yield from keys
    exclude=set(spec['excluded_updates'])
    new_keys=slots([k for k in data['train'] if k not in exclude])
    old_keys=slots([k for k in old['train'] if k not in exclude])
    schedule=[next(new_keys) if i%10<8 else next(old_keys) for i in range(max(POINTS))]
    resume=OUT/'resume.pt'
    last=0
    if resume.exists():
        saved=torch.load(resume,map_location='cpu',mmap=True,weights_only=False)
        assert saved['protocol']==sig
        last=saved['step']
        with torch.no_grad():
            for p,v in zip(params,saved['maps']):p.copy_(v)
        opt.load_state_dict(saved['opt'])
        del saved
    def save(step):
        first.atomic_torch(resume,dict(protocol=sig,step=step,maps=[p.detach() for p in params],opt=opt.state_dict()))
    def evaluate(step):
        v=validate(m,entries,teacher,data,sig,step,set(spec['excluded_validation']))
        best=OUT/'selection.json'
        rank=(v['selection_passed'],-v['mean_kl'],-step)
        if not best.exists() or rank>tuple(read(best)['rank']):
            first.atomic_torch(OUT/'selected_maps.pt',dict(protocol=sig,step=step,maps=[p.detach() for p in params]))
            write(best,dict(step=step,rank=rank,protocol=sig))
    if last in POINTS:evaluate(last)
    for i in range(last,max(POINTS)):
        if time.time()+170>deadline:save(i);raise TimeoutError('Reservation ending')
        k=schedule[i];mode=i%10
        e=entries[k] if mode<8 else old['rows'][k]
        trajectory=teacher[k] if mode<8 else old_teacher[k]
        if mode==5:trajectory=e['target']
        if mode in (6,7):
            with torch.no_grad():
                cache=m.converted(e,m.upstream(e))
                f=h.forward(m.receiver,data['suffix'],cache)
                ids,_,reason=h.greedy(m.receiver,f,m.ends,128)
                rollout=ids+([m.tok.eos_token_id] if reason=='eos' else [])
                if rollout:trajectory=rollout
        step=i+1
        opt.param_groups[0]['lr']=spec['lr']*min(1.,step/25)*(.3+.7*(1+math.cos(math.pi*step/max(POINTS)))/2)
        opt.zero_grad(set_to_none=True)
        objective,kl,margin=loss(m,spec,e,data['suffix'],trajectory,step,mode==5)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        del objective
        if step==1 or step%25==0:
            m.verify_frozen()
            write(OUT/'status.json',dict(step=step,kl=kl,margin=margin))
            print('Step',step,'KL',round(kl,4),flush=True)
        if step in POINTS:save(step);evaluate(step)
    chosen=read(OUT/'selection.json')
    best=torch.load(OUT/'selected_maps.pt',map_location='cpu',mmap=True,weights_only=False)
    assert best['step']==chosen['step'] and best['protocol']==sig
    # The deployed BF16 coefficients match the autocast linear maps used by validation.
    parent=torch.load(read(first.TRAIN/'selected/verification.json')['file'],map_location='cpu',mmap=True,weights_only=False)
    package={k:parent[k] for k in ('args','sender_model','receiver_model','position_mode','no_sender_memory','token_alignment')}
    state={k:x.detach().cpu() for k,x in net.state_dict().items()}
    for k,v in zip(('state_weight','state_bias'),best['maps']):
        state[k]=v.to(torch.bfloat16)
    package.update(renderer_config=net.config_dict(),renderer_state_dict=state,run_signature=sig,step=chosen['step'],phase='distilled_layer_states')
    dest=OUT/'selected/renderer.pt';dest.parent.mkdir(exist_ok=True)
    first.atomic_torch(dest,package)
    restored,metadata=h.load_renderer_checkpoint(dest,'cuda')
    assert metadata['run_signature']==sig
    # Verify BF16 deployment against all 48 selected greedy validation runs before benchmarking.
    m.net=restored
    selected_rows=read(OUT/f"validation_{chosen['step']}.json")['rows']
    with torch.no_grad():
        for k in data['valid']:
            e=entries[k]
            ans=first.answer(m,m.converted(e,m.upstream(e)),data['suffix'])
            assert ans['answer_ids']==selected_rows[k]['answer_ids'],k
    m.verify_frozen()
    write(OUT/'complete.json',dict(protocol=sig,selection=chosen,selected_sha=ev.sha(dest),controls=len(selected_rows),
                                   unchanged_parameter_tensors=len(m.frozen),steps=max(POINTS)))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('prepare','train'))
    p.add_argument('--deadline',type=float,default=0.)
    a=p.parse_args()
    if a.mode=='prepare':prepare()
    else:train(a.deadline)
