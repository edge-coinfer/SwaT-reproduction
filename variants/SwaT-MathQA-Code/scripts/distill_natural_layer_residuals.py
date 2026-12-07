"""Train bounded per-layer residuals on MBPP and a separate corpus of executable natural code questions."""
import argparse
import math
from pathlib import Path
import random
from statistics import mean
import time

import torch

import collect_code_feedback as feedback
import distill_code_contracts as contracts
import distill_code_feedback as grader
import distill_native_receiver as first
import distill_strong_code_teacher as strong
import natural_code_trajectories as natural
import prepare_mutation_sources as cached
from distill_native_receiver import ev,flow,h,read,write
from distill_layer_state_renderer import pairs
from multiagent.model import layer_residual_renderer as residual

OUT=natural.OUT
PARENT=contracts.OUT/'selected/renderer.pt'
POINTS=(0,320,800,1500,2300)
DOMAINS=('mbpp','glaive')


def prepare():
    trajectories=read(OUT/'trajectories_complete.json')
    data=read(OUT/'contracts.json')
    assert flow.digest(data)==trajectories['contracts']==read(OUT/'reference_audit.json')['contracts']
    assert all((OUT/'parent_train'/(k.split('/')[-1]+'.json')).is_file() for k in data['train'])
    spec=dict(source_sha=ev.sha(Path(__file__)),renderer_sha=ev.sha(Path(residual.__file__)),
              teacher_loss_sha=ev.sha(Path(strong.__file__)),parent_run=contracts.OUT.name,parent_sha=ev.sha(PARENT),
              natural=trajectories,mbpp_strong=read(strong.OUT/'teacher_summary.json')['protocol'],
              rank=48,stride=8,max_shift=.6,lr=1.8e-4,seed=202612032,steps=list(POINTS),
              domains='Equal update counts on original MBPP training and separate Glaive code questions. Freeze the entire parent renderer and both language models; train only the two per-layer factor matrices.',
              selection='Equal-weight mean of the two validation-domain execution rates, then the weaker domain rate, smaller mean native-trajectory KL, earlier checkpoint. Includes the unmodified parent at step 0.')
    path=OUT/'protocol.json'
    if path.exists() and read(path)!=spec:raise ValueError('Conflicting residual training protocol')
    write(path,spec)


def training_data(m,spec):
    entries,teachers,mbpp=contracts.materialize()
    old=grader.training_rows(m,mbpp,read(feedback.OUT/'protocol.json'))
    big=strong.strong_data(m,mbpp,read(strong.OUT/'teacher_summary.json'))
    examples={d:{} for d in DOMAINS}
    def seq(ids,name):
        return dict(ids=ids,start=grader.code_start(m.tok,ids,name))
    for k,grade in old.items():
        r=mbpp['rows'][k]
        parent=next((s for s in grade['good'] if s['label']=='student'),None)
        verified=parent or next((s for s in grade['good'] if s['label']=='native'),None) or grade['good'][0]
        examples['mbpp'][k]=dict(e=entries[k],strong=big[k],native=teachers[k],gold=seq(r['full'],r['name']),
                                 protected=verified,parent_ok=grade['student_ok'],native_ok=grade['native_ok'])
    raw=read(OUT/'contracts.json');ds=flow.digest(raw)
    assert spec['natural']['contracts']==ds and raw['suffix']==mbpp['suffix']
    plans=read(OUT/'upstream.json')['rows'];weak=read(OUT/'native.json')['rows'];large=read(OUT/'strong.json')['rows']
    grades=read(OUT/'grade_summary.json')['rows']
    for k in raw['train']:
        r=raw['rows'][k];p=read(OUT/'parent_train'/(k.split('/')[-1]+'.json'))
        assert p['parent_sha']==spec['parent_sha'] and p['key']==k and p['contracts']==ds
        pok=bool(p['grade']['pass@1']);nok=bool(grades[k]['native']['pass@1']);sok=bool(grades[k]['strong']['pass@1'])
        gold=seq(r['full'],r['name']);prot=seq(p['ids'],r['name']) if pok else seq(weak[k],r['name']) if nok else gold
        examples['glaive'][k]=dict(e=natural.entry(r,plans[k]),strong=dict(seq(large[k],r['name']),passed=sok),
                                   native=weak[k],gold=gold,protected=prot,parent_ok=pok,native_ok=nok)
    validation=cached.validation()
    new_records={k:raw['rows'][k] for k in raw['valid']}
    new_entries={k:natural.entry(r,plans[k]) for k,r in new_records.items()}
    panels=dict(mbpp=validation,glaive=(raw['valid'],new_entries,weak,new_records,raw['suffix']))
    return examples,panels,mbpp['suffix']


def source_at(m,domain,key,entry,ds):
    return cached.load(m,key,entry) if domain=='mbpp' else natural.load(m,key,ds)


@torch.no_grad()
def validate(m,panels,sig,ds,step):
    path=OUT/f'validation_{step}.json'
    if path.exists():
        result=read(path);assert result['protocol']==sig
        return result
    m.net.eval();report={}
    mbpp_parent=read(cached.OUT/'validation_0.json')['rows'] if step==0 else {}
    for domain,(keys,entries,teachers,records,suffix) in panels.items():
        results={}
        for k in keys:
            e,r=entries[k],records[k];src=source_at(m,domain,k,e,ds)
            kv=pairs(m,m.converted(e,src))
            if domain=='glaive' and step==0:
                direct=h.convert(m.sender,m.receiver,m.net.parent,src,e['prefix']+e['extra'],e['virtual'],e['causal'])[0]
                assert all(torch.equal(a,b) for aa,bb in zip(kv,pairs(m,direct)) for a,b in zip(aa,bb))
            ans=first.answer(m,h.tuple_to_dynamic_cache(kv,m.receiver.config),suffix)
            grade=h.score(dict(entry_point=r['name'],test=r['tests']),r['prefix'],ans['prediction'],m.probe)
            if domain=='mbpp' and step==0:
                assert ans['answer_ids']==mbpp_parent[k]['answer_ids']
            ids=teachers[k];pos=torch.linspace(0,len(ids)-1,min(64,len(ids)),device='cuda').round().long()
            target=grader.read_logits(m,pairs(m,m.native(e)),suffix,ids,pos)
            tested=grader.read_logits(m,kv,suffix,ids,pos)
            results[k]=dict(ids=ans['answer_ids'],passed=int(grade['pass@1']),kl=(target.exp()*(target-tested)).sum(-1).mean().item())
        report[domain]=dict(rows=results,n=len(keys),passed=sum(v['passed'] for v in results.values()),kl=mean(v['kl'] for v in results.values()))
    val=dict(protocol=sig,step=step,domains=report)
    write(path,val);m.verify_frozen()
    print('Validation',step,[(k,v['passed'],v['n']) for k,v in report.items()],flush=True)
    return val


def train(deadline,yield_to=None):
    spec=read(OUT/'protocol.json');sig=flow.digest(spec)
    assert ev.sha(Path(__file__))==spec['source_sha'] and ev.sha(Path(residual.__file__))==spec['renderer_sha']
    assert ev.sha(PARENT)==spec['parent_sha'] and ev.sha(Path(strong.__file__))==spec['teacher_loss_sha']
    m=feedback.models()
    parent=m.net
    metadata=torch.load(PARENT,map_location='cpu',mmap=True,weights_only=False)
    torch.manual_seed(spec['seed'])
    net=residual.LayerResidualRenderer(metadata['renderer_config'],spec['rank'],spec['stride'],spec['max_shift'])
    net.parent=parent.requires_grad_(False);net.token_alignment=parent.token_alignment
    parent.bound_exact_grad=bool(metadata['args'].get('bound_stats_exact_grad',False))
    m.net=net.to('cuda').eval();del metadata
    m.spec=read(contracts.OUT/'protocol.json')
    params=[m.net.up,m.net.down]
    assert set(map(id,params))=={id(p) for p in m.net.parameters() if p.requires_grad}
    assert not set(map(id,params)).intersection(map(id,m.frozen))
    parent_versions=[(p,p._version) for p in parent.parameters()]
    def verify():
        m.verify_frozen()
        assert all(p._version==v and p.grad is None and not p.requires_grad for p,v in parent_versions)
    examples,panels,suffix=training_data(m,spec)
    rng=random.Random(spec['seed'])
    def stream(keys):
        buf=sorted(keys);assert buf
        while True:
            rng.shuffle(buf);yield from buf
    buckets={}
    for d,records in examples.items():
        fix=[k for k,r in records.items() if r['strong']['passed'] and not r['parent_ok']]
        keep=[k for k,r in records.items() if r['parent_ok']]
        buckets[d]=dict(all=stream(records),fix=stream(fix or records),protect=stream(keep or records))
    schedule=[]
    for i in range(max(POINTS)):
        d=DOMAINS[i%2];slot=(i//2)%10
        k=next(buckets[d]['fix' if slot in (0,4) else 'protect' if slot in (1,5) else 'all'])
        schedule.append((d,k,slot))
    opt=torch.optim.AdamW(params,lr=spec['lr'],weight_decay=.001,fused=True)
    last=0;resume=OUT/'resume.pt'
    if resume.exists():
        packet=torch.load(resume,map_location='cpu',weights_only=False)
        assert packet['protocol']==sig;last=packet['step']
        with torch.no_grad():m.net.up.copy_(packet['up']);m.net.down.copy_(packet['down'])
        opt.load_state_dict(packet['opt']);del packet
    def save(path,step,optimizer):
        state=dict(protocol=sig,step=step,up=m.net.up.detach().cpu(),down=m.net.down.detach().cpu())
        if optimizer:state['opt']=opt.state_dict()
        first.atomic_torch(path,state)
    def evaluate(step):
        result=validate(m,panels,sig,spec['natural']['contracts'],step)
        a,b=[result['domains'][d] for d in DOMAINS]
        macro=a['passed']*b['n']+b['passed']*a['n']
        rank=(macro,min(a['passed']/a['n'],b['passed']/b['n']),-(a['kl']+b['kl'])/2,-step)
        path=OUT/'selection.json'
        if not path.exists() or rank>tuple(read(path)['rank']):
            save(OUT/'best.pt',step,False);write(path,dict(step=step,protocol=sig,rank=rank))
        m.net.train();verify()
    if last in POINTS:evaluate(last)
    distill_spec=dict(topk=48,temperature=1.5)
    for i in range(last,max(POINTS)):
        if time.time()>deadline-260 or (yield_to and i%5==0 and len(list(yield_to.glob('*.json')))>=90):
            save(resume,i,True);write(OUT/'yielded.json',dict(step=i,protocol=sig));return
        d,k,slot=schedule[i];r=examples[d][k];step=i+1
        opt.param_groups[0]['lr']=spec['lr']*min(1.,step/45)*(.25+.75*(1+math.cos(math.pi*step/max(POINTS)))/2)
        opt.zero_grad(set_to_none=True)
        if slot in (2,7):
            loss,stats=contracts.loss_fn(m,r['e'],suffix,r['native'])
        elif slot==8:
            loss,stats=contracts.loss_fn(m,r['e'],suffix,r['gold']['ids'],r['gold']['start'])
        else:
            use_strong=slot not in (1,5) and r['strong']['passed']
            seq=r['strong'] if use_strong else r['protected']
            loss,stats=strong.objective(m,parent,distill_spec,r['e'],suffix,seq,use_strong,r['parent_ok'],r['native_ok'])
        if not torch.isfinite(loss):raise ValueError((d,k,step,stats))
        loss.backward();torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step();del loss
        if step==1 or step%25==0:
            verify();write(OUT/'status.json',dict(step=step,domain=d,**stats))
        if step in POINTS:save(resume,step,True);evaluate(step)
    selected=read(OUT/'selection.json')
    best=torch.load(OUT/'best.pt',map_location='cpu',weights_only=True)
    assert selected['protocol']==best['protocol']==sig and selected['step']==best['step']
    with torch.no_grad():m.net.up.copy_(best['up']);m.net.down.copy_(best['down'])
    baseline=torch.load(PARENT,map_location='cpu',mmap=True,weights_only=False)
    assert all(torch.equal(t.cpu(),baseline['renderer_state_dict'][k]) for k,t in parent.state_dict().items())
    payload={k:baseline[k] for k in ('args','sender_model','receiver_model','position_mode','no_sender_memory','token_alignment')}
    payload.update(renderer_state_dict=m.net.state_dict(),renderer_config=m.net.config_dict(),run_signature=sig,step=selected['step'],phase='multi_domain_layer_residual')
    dest=OUT/'selected/renderer.pt';dest.parent.mkdir(exist_ok=True);first.atomic_torch(dest,payload)
    m.net,meta=h.load_renderer_checkpoint(dest,'cuda')
    assert meta['run_signature']==sig and torch.equal(m.net.up.cpu(),best['up']) and torch.equal(m.net.down.cpu(),best['down'])
    val=read(OUT/f"validation_{selected['step']}.json")['domains']
    with torch.no_grad():
        for d,(keys,entries,_,_,suffix) in panels.items():
            for k in keys:
                e=entries[k];pred=first.answer(m,m.converted(e,source_at(m,d,k,e,spec['natural']['contracts'])),suffix)
                assert pred['answer_ids']==val[d]['rows'][k]['ids']
    verify()
    write(OUT/'complete.json',dict(protocol=sig,selection=selected,selected_sha=ev.sha(dest),parent_run=spec['parent_run'],
                                   residual_parameters=sum(p.numel() for p in params),parent_tensors=len(baseline['renderer_state_dict']),
                                   controls=sum(x['n'] for x in val.values()),domain_scores={k:{m:v[m] for m in ('n','passed','kl')} for k,v in val.items()},
                                   unchanged_parameter_tensors=len(m.frozen),natural_training=spec['natural']['train']))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('prepare','train'));p.add_argument('--deadline',type=float,default=0.);p.add_argument('--yield-to',type=Path)
    a=p.parse_args()
    if a.mode=='prepare':prepare()
    else:train(a.deadline,a.yield_to)
