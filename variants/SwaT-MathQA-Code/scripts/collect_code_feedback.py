"""Grade frozen teacher and renderer training trajectories on the original MBPP assertions."""
import argparse
import collections
import csv
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch

import distill_code_contracts as contracts
import distill_native_receiver as first
from distill_native_receiver import ev, flow, h, read, write

OUT = h.ROOT / 'outputs/m3_execution_feedback_v5'
PARENT = contracts.OUT / 'selected/renderer.pt'
SEED = 202612024


def prepare():
    record = read(contracts.OUT / 'contracts.json')
    with (first.EVAL/'body_overlap/matches.csv').open(encoding='utf-8-sig', newline='') as f:
        matches = list(csv.DictReader(f))
    excluded = {r['source'] for r in matches}
    parquet, = contracts.data_recipe.ROOT.rglob('full/train-*.parquet')
    raw = {r['task_id']: r for r in pq.read_table(parquet).to_pylist()}
    probe = ev.isolation_probe()
    suites, rejected = {}, {}
    for key in record['train']:
        if key in excluded:
            continue
        original = raw[int(key.split('/')[-1])]
        row = record['rows'][key]
        assertions = original['test_list'] + original['challenge_test_list']
        suite = original['test_setup_code'] + '\ndef check(candidate):\n' + '\n'.join('    '+s for s in assertions)
        grade = h.score(dict(entry_point=row['name'], test=suite), row['prefix'], row['answer'], probe)
        if grade['pass@1']:
            suites[key] = dict(test=suite, count=len(assertions))
        else:
            rejected[key] = grade
    valid = [key for key in record['valid'] if key not in excluded]
    assert len(valid)==47 and len(suites)>=330 and set(suites).isdisjoint(record['valid'])
    spec = dict(parent=read(contracts.OUT/'selected/verification.json'), contracts=flow.digest(record),
                source_sha=ev.sha(Path(__file__)), parquet_sha=ev.sha(parquet), seed=SEED,
                valid=valid, suites=suites, rejected=rejected, teacher=flow.digest(read(contracts.OUT/'teacher.json')),
                upstream=flow.digest(read(contracts.OUT/'upstream.json')),
                procedure='Grade both greedy programs on all original train assertions. If both fail, sample three up-to-384-token parent-renderer programs at temperature 0.7 and top-k 40. Reference verified on the same assertions.')
    path=OUT/'feedback_protocol.json'
    if path.exists() and read(path)!=spec:
        raise ValueError('Conflicting execution feedback corpus')
    write(path,spec)
    print('Verified training references',len(suites),'rejected',len(rejected),'held out',len(valid),flush=True)


def models():
    m=first.Models()
    m.net, metadata=h.load_renderer_checkpoint(PARENT,'cuda')
    assert m.net.token_alignment=='native' and metadata['step']==1600
    return m


@torch.no_grad()
def alternatives(m,prefix,suffix,seed):
    copies=3
    layers=[tuple(t.expand(copies,-1,-1,-1).contiguous() for t in h.cache_layer(prefix,i))
            for i in range(m.receiver.config.num_hidden_layers)]
    cache=h.tuple_to_dynamic_cache(layers,m.receiver.config)
    x=h.input_ids(suffix).expand(copies,-1)
    gen=torch.Generator(device='cuda').manual_seed(seed)
    done=[False]*copies
    ids=[[] for _ in range(copies)]
    for _ in range(384):
        out=m.receiver(input_ids=x,past_key_values=cache,use_cache=True,logits_to_keep=1)
        cache=out.past_key_values
        values, tokens=out.logits[:,-1].float().topk(40)
        choice=torch.multinomial((values/.7).softmax(-1),1,generator=gen)
        x=tokens.gather(1,choice)
        for i,token in enumerate(x.flatten().tolist()):
            if not done[i]:
                ids[i].append(token)
                done[i]=token in m.ends
        if all(done):
            break
    return ids


def token_grade(m,ids,row,suite):
    code=m.tok.decode([t for t in ids if t not in m.ends],skip_special_tokens=True,clean_up_tokenization_spaces=False)
    grade=h.score(dict(test=suite['test'],entry_point=row['name']),row['prefix'],code,m.probe)
    return dict(ids=ids,grade=grade)


@torch.no_grad()
def collect(shard,shards,deadline):
    spec=read(OUT/'feedback_protocol.json')
    assert spec['source_sha']==ev.sha(Path(__file__)) and ev.sha(PARENT)==spec['parent']['sha256']
    sig=flow.digest(spec)
    m=models()
    entries,teacher,data=contracts.materialize()
    assert spec['contracts']==flow.digest(data)
    assert spec['teacher']==flow.digest(read(contracts.OUT/'teacher.json'))
    assert spec['upstream']==flow.digest(read(contracts.OUT/'upstream.json'))
    for j,key in enumerate(sorted(spec['suites'])):
        if j%shards!=shard:
            continue
        path=OUT/'feedback'/(key.split('/')[-1]+'.json')
        if path.exists():
            assert read(path)['protocol']==sig and read(path)['key']==key
            continue
        if time.time()>deadline-80:
            raise TimeoutError('Lease ending')
        e,row,suite=entries[key],data['rows'][key],spec['suites'][key]
        source=m.upstream(e)
        prefix=m.converted(e,source)
        greedy=first.answer(m,prefix,data['suffix'])
        ids=greedy['answer_ids']
        if greedy['finish_reason']=='eos':
            ids=ids+[m.tok.eos_token_id]
        student=token_grade(m,ids,row,suite)
        native=token_grade(m,teacher[key],row,suite)
        samples=[]
        if not student['grade']['pass@1'] and not native['grade']['pass@1']:
            cache=m.converted(e,source)
            for alternate in alternatives(m,cache,data['suffix'],SEED+j):
                samples.append(token_grade(m,alternate,row,suite))
        write(path,dict(protocol=sig,key=key,student=student,native=native,samples=samples))
        if (j//shards)%20==0:
            print('Graded',j,key,flush=True)
    m.verify_frozen()


def summarize():
    spec=read(OUT/'feedback_protocol.json')
    sig=flow.digest(spec)
    cases=collections.Counter()
    repairs=0
    for key in spec['suites']:
        item=read(OUT/'feedback'/(key.split('/')[-1]+'.json'))
        assert (item['protocol'],item['key'])==(sig,key)
        n,s=(bool(item[k]['grade']['pass@1']) for k in ('native','student'))
        name='both' if n and s else 'native_only' if n else 'student_only' if s else 'neither'
        cases[name]+=1
        assert len(item['samples'])==(3 if name=='neither' else 0)
        repairs+=any(x['grade']['pass@1'] for x in item['samples'])
    write(OUT/'feedback_summary.json',dict(protocol=sig,cases=dict(cases),sampled_repairs=repairs,
                                          total=len(spec['suites']),held_out=len(spec['valid'])))
    print(dict(cases),'repairs',repairs,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=('prepare','collect','summarize'))
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--shards',type=int,default=1)
    p.add_argument('--deadline',type=float,default=0.)
    a=p.parse_args()
    if a.phase=='prepare':prepare()
    elif a.phase=='collect':collect(a.shard,a.shards,a.deadline)
    else:summarize()
