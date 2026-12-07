"""Fit per-prefix KV magnitudes from sender features, then choose the calibration on held-out MBPP."""
import argparse
import random
import time
from pathlib import Path
from statistics import mean
import torch

import collect_code_feedback as feedback
import distill_code_contracts as contracts
import distill_native_receiver as first
import distill_code_feedback as grader
import prepare_mutation_sources as cached
from distill_native_receiver import ev, flow, h, read, write
from distill_layer_state_renderer import pairs
from multiagent.model import prefix_scale_renderer as scale_module

OUT=h.ROOT/'outputs/m3_prefix_scale_v8'
PARENT=contracts.OUT/'selected/renderer.pt'
MODES={'parent':(0.,0.),'global':(1.,0.),'half_predicted':(.5,.5),'predicted':(1.,1.)}
RIDGES=(1.,10.,100.,1000.,10000.)


def prepare():
    training=read(feedback.OUT/'feedback_protocol.json')
    spec=dict(source_sha=ev.sha(Path(__file__)),renderer_sha=ev.sha(Path(scale_module.__file__)),
              parent_sha=ev.sha(PARENT),parent_run=contracts.OUT.name,training=sorted(training['suites']),
              training_protocol=flow.digest(training),validation_extra=flow.digest(read(cached.EXTRA/'contracts.json')),
              predictors='Pooled receiver input embeddings, sender key/value RMS statistics, log length. No target-prefix receiver forward at inference.',
              target='Native log RMS divided by parent fixed per-head RMS, separately for each layer, head and K/V.',
              modes={k:list(v) for k,v in MODES.items()},ridges=list(RIDGES),seed=202612029,
              selection='Five-fold out-of-fold RMS prediction error selects ridge on training tasks. Select global or conditional scaling on 70 MBPP deployment-prefix execution results, then 23 previously unused passes, native-trajectory KL, earlier listed mode.')
    path=OUT/'protocol.json'
    if path.exists() and read(path)!=spec:raise ValueError('Conflicting prefix-scale protocol')
    write(path,spec)


def model(spec):
    assert spec['source_sha']==ev.sha(Path(__file__)) and spec['renderer_sha']==ev.sha(Path(scale_module.__file__))
    assert spec['parent_sha']==ev.sha(PARENT)
    m=first.Models()
    saved=torch.load(PARENT,map_location='cpu',mmap=True,weights_only=False)
    config=dict(saved['renderer_config'])
    assert config.pop('arch')=='v2' and config['bound_stats']
    net=scale_module.PrefixScaleRenderer(sender_heads=m.sender.config.num_key_value_heads,**config)
    missing=net.load_state_dict(saved['renderer_state_dict'],strict=False)
    assert set(missing.missing_keys)=={'feature_center','feature_scale','scale_weights','scale_bias','scale_limits','global_strength','feature_strength'}
    assert not missing.unexpected_keys
    net.token_alignment='native'
    net.bound_exact_grad=bool(saved['args'].get('bound_stats_exact_grad',False))
    m.net=net.eval().to('cuda')
    return m


def ridge(x,y,penalty):
    mu=x.mean(0)
    sd=x.std(0,unbiased=False).clamp_min(1e-6)
    z=((x-mu)/sd).clamp(-5,5)
    bias=y.mean(0)
    weight=z.T@torch.linalg.solve(z@z.T+penalty*torch.eye(len(z),dtype=z.dtype),y-bias)
    return mu,sd,bias,weight


@torch.no_grad()
def fit(m,spec,deadline):
    signature=flow.digest(spec)
    dest=OUT/'scale_fit.pt'
    if dest.exists():
        params=torch.load(dest,mmap=True,weights_only=True)
        assert params['protocol']==signature
        return params
    entries,_,_=contracts.materialize()
    rows=spec['training']
    base=torch.stack((m.net.stat_key_rms,m.net.stat_value_rms),dim=1)
    folder=OUT/'fit_rows';folder.mkdir(parents=True,exist_ok=True)
    xs,ys=[],[]
    for k in rows:
        path=folder/(k.split('/')[-1]+'.pt')
        if not path.exists():
            if time.time()>deadline-110:raise TimeoutError('End of fit lease')
            e=entries[k]
            source=m.upstream(e)
            vocab=h.input_ids(e['prefix']+e['extra'])
            position=torch.arange(vocab.shape[1],device='cuda')[None,:]
            memory=h.flatten_sender_cache(m.sender,source,position)
            x=m.net.features(m.receiver.get_input_embeddings()(vocab),memory)[0]
            native=pairs(m,m.native(e))
            actual=torch.stack([torch.stack([t.float().square().mean((0,2,3)).clamp_min(1e-12).sqrt() for t in layer]) for layer in native])
            y=(actual/base).clamp_min(1e-8).log().flatten()
            first.atomic_torch(path,dict(protocol=signature,key=k,x=x.cpu(),y=y.cpu()))
            del native,source,memory,x,y
        data=torch.load(path,map_location='cpu',weights_only=True)
        assert data['protocol']==signature and data['key']==k
        xs.append(data['x']);ys.append(data['y'])
    x=torch.stack(xs).double();y=torch.stack(ys).double()
    order=list(range(len(x)));random.Random(spec['seed']).shuffle(order)
    errors={k:[] for k in RIDGES};constant=[]
    for f in range(5):
        valid=order[f::5];held=set(valid);train=[i for i in order if i not in held]
        constant.append((y[valid]-y[train].mean(0)).square().sum().item())
        for l2 in RIDGES:
            mu,sd,bias,weight=ridge(x[train],y[train],l2)
            pred=bias+((x[valid]-mu)/sd).clamp(-5,5)@weight
            errors[l2].append((y[valid]-pred).square().sum().item())
    best=min(RIDGES,key=lambda l2:sum(errors[l2]))
    mu,sd,bias,weight=ridge(x,y,best)
    normalizer=y.numel()
    stats=dict(penalty=best,training_tasks=len(x),global_cv_mse=sum(constant)/normalizer,parent_mse=y.square().mean().item(),
               prediction_cv_mse={str(l2):sum(s)/normalizer for l2,s in errors.items()})
    write(OUT/'fit.json',stats)
    params=dict(protocol=signature,feature_center=mu.float(),feature_scale=sd.float(),scale_bias=bias.float(),scale_weights=weight.float())
    first.atomic_torch(dest,params);m.verify_frozen()
    return params


def set_mode(m,mode):
    a,b=MODES[mode]
    m.net.global_strength.fill_(a);m.net.feature_strength.fill_(b)


@torch.no_grad()
def run(deadline,fit_only=False):
    spec=read(OUT/'protocol.json');sig=flow.digest(spec);m=model(spec)
    fitted=fit(m,spec,deadline)
    for key in ('feature_center','feature_scale','scale_bias','scale_weights'):
        getattr(m.net,key).copy_(fitted[key])
    if fit_only:return
    keys,entries,teachers,rows,suffix=cached.validation()
    new=set(read(cached.EXTRA/'contracts.json')['valid'])
    results={}
    for k in keys:
        path=OUT/'validation'/(k.split('/')[-1]+'.json')
        if path.exists():
            packet=read(path);assert packet['protocol']==sig and packet['key']==k
            results[k]=packet['results'];continue
        if time.time()>deadline-140:raise TimeoutError('End of validation lease')
        e=entries[k];r=rows[k];src=cached.load(m,k,e)
        ids=teachers[k]
        pos=torch.linspace(0,len(ids)-1,min(72,len(ids)),device='cuda').round().long()
        native=grader.read_logits(m,pairs(m,m.native(e)),suffix,ids,pos)
        cells={}
        for mode in MODES:
            set_mode(m,mode)
            kv=pairs(m,m.converted(e,src))
            logits=grader.read_logits(m,kv,suffix,ids,pos)
            ans=first.answer(m,h.tuple_to_dynamic_cache(kv,m.receiver.config),suffix)
            grade=h.score(dict(entry_point=r['name'],test=r['tests']),r['prefix'],ans['prediction'],m.probe)
            if mode=='parent' and k not in new:
                older=read(h.ROOT/'evaluations/m3_execution_feedback_v5/sender_replay/tasks'/(k.split('/')[-1]+'.json'))
                assert ans['answer_ids']==older['models'][contracts.OUT.name]['outputs']['incremental']['ids']
            cells[mode]=dict(ids=ans['answer_ids'],passed=int(grade['pass@1']),kl=(native.exp()*(native-logits)).sum(-1).mean().item())
        write(path,dict(protocol=sig,key=k,results=cells));results[k]=cells
        if len(results)%10==0:print('Validated',len(results),flush=True)
    scores={mode:dict(passed=sum(r[mode]['passed'] for r in results.values()),extra_passed=sum(results[k][mode]['passed'] for k in new),
                      kl=mean(r[mode]['kl'] for r in results.values())) for mode in MODES}
    best=max(MODES,key=lambda mode:(scores[mode]['passed'],scores[mode]['extra_passed'],-scores[mode]['kl'],-list(MODES).index(mode)))
    write(OUT/'selection.json',dict(protocol=sig,mode=best,scores=scores))
    set_mode(m,best)
    parent=torch.load(PARENT,map_location='cpu',mmap=True,weights_only=False)
    package={k:parent[k] for k in ('args','sender_model','receiver_model','position_mode','no_sender_memory','token_alignment')}
    package.update(renderer_state_dict=m.net.state_dict(),renderer_config=m.net.config_dict(),run_signature=sig,step=0,phase='estimated_prefix_scales')
    dest=OUT/'selected/renderer.pt';dest.parent.mkdir(parents=True,exist_ok=True)
    first.atomic_torch(dest,package)
    m.net,meta=h.load_renderer_checkpoint(dest,'cuda')
    assert meta['run_signature']==sig
    for k in keys:
        e=entries[k]
        ans=first.answer(m,m.converted(e,cached.load(m,k,e)),suffix)
        assert ans['answer_ids']==results[k][best]['ids'],k
    m.verify_frozen()
    write(OUT/'complete.json',dict(protocol=sig,parent_run=spec['parent_run'],selected_sha=ev.sha(dest),
                                   magnitude_fit=read(OUT/'fit.json'),mode=best,summary=scores,controls=len(keys),
                                   unchanged_parameter_tensors=len(m.frozen)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('prepare','fit','train'));p.add_argument('--deadline',type=float,default=0.)
    a=p.parse_args()
    if a.mode=='prepare':prepare()
    else:run(a.deadline,a.mode=='fit')
