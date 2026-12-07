"""Build code-token contrasts on MBPP training tasks by executing one-edit alternatives."""
import argparse
import ast
import collections
import io
import random
import tokenize
from pathlib import Path

import collect_code_feedback as feedback
import distill_code_contracts as contracts
from distill_native_receiver import ev, flow, h, read, write

OUT = h.ROOT/'outputs/m3_mutation_distill_v7'
REPLACE = {
    '<':('<=','>'), '<=':('<','>='), '>':('>=','<'), '>=':('>','<='),
    '==':('!=',), '!=':('==',), '+':('-',), '-':('+',),
    '*':('+',), '//':('/',), '/':('//',), '%':('//',),
    'and':('or',), 'or':('and',), 'all':('any',), 'any':('all',),
    'min':('max',), 'max':('min',), 'True':('False',), 'False':('True',),
    '0':('1',), '1':('0','2'), '2':('1',),
}


def variants(answer,seed):
    tree=ast.parse('def wrapped():\n'+answer)
    protected=set()
    for node in ast.walk(tree):
        if isinstance(node,ast.While):
            protected.update(range(node.lineno-1,node.end_lineno))
    lines=answer.splitlines(keepends=True)
    variants=[]
    for token in tokenize.generate_tokens(io.StringIO(answer).readline):
        line,col=token.start
        if token.end[0]!=line or line in protected or token.string not in REPLACE:
            continue
        for new in REPLACE[token.string]:
            changed=lines.copy()
            changed[line-1]=lines[line-1][:col]+new+lines[line-1][token.end[1]:]
            variants.append((token.string,new,''.join(changed)))
    random.Random(seed).shuffle(variants)
    return variants


def prepare(shard,shards):
    corpus=read(contracts.OUT/'contracts.json')
    data=read(feedback.OUT/'feedback_protocol.json')
    sig=flow.digest(dict(source=ev.sha(Path(__file__)),feedback=flow.digest(data),contracts=flow.digest(corpus)))
    tok=h.load_tokenizer(ev.MODELS/'Qwen3-0.6B')
    probe=ev.isolation_probe()
    fence=chr(96)*3
    for key in sorted(data['suites'])[shard::shards]:
        suffix_id=key.split('/')[-1]
        path=OUT/'mutations'/(suffix_id+'.json')
        if path.exists():
            assert read(path)['protocol']==sig
            continue
        r=corpus['rows'][key]
        q=r['prefix']
        suite=dict(entry_point=r['name'],test=data['suites'][key]['test'])
        good_ids=r['full']
        first_line=fence+'python\n'
        good=first_line+q+r['answer']+fence
        assert tok.encode(good,add_special_tokens=False)+[tok.eos_token_id]==good_ids
        assert h.score(suite,q,good,probe)['pass@1']
        seen=set()
        edits=[]
        tries=0
        for old,new,answer in variants(r['answer'],202612027+int(suffix_id)):
            if len(edits)>=6 or tries>=20:
                break
            try:
                compile(q+answer,'<mutant>','exec')
            except (SyntaxError,ValueError):
                continue
            mutated=first_line+q+answer+fence
            ids=tok.encode(mutated,add_special_tokens=False)+[tok.eos_token_id]
            j=next(i for i,(a,b) in enumerate(zip(good_ids,ids)) if a!=b)
            label=ids[j]
            if (j,label) in seen:
                continue
            tries+=1
            result=h.score(suite,q,mutated,probe)
            if result['status']!='failed' or result.get('exception_type')!='AssertionError':
                continue
            seen.add((j,label))
            edits.append(dict(position=j,positive=good_ids[j],negative=label,old=old,new=new,
                              alternative=mutated,exception_type=result['exception_type']))
        write(path,dict(protocol=sig,key=key,attempts=tries,edits=edits))
    print('Completed mutation shard',shard,flush=True)


def report():
    data=read(feedback.OUT/'feedback_protocol.json')
    rows=[read(OUT/'mutations'/(key.split('/')[-1]+'.json')) for key in sorted(data['suites'])]
    assert len({r['protocol'] for r in rows})==1
    counts=collections.Counter((e['old'],e['new']) for r in rows for e in r['edits'])
    summary=dict(protocol=rows[0]['protocol'],tasks=len(rows),with_mutations=sum(bool(r['edits']) for r in rows),
                 edits=sum(counts.values()),attempts=sum(r['attempts'] for r in rows),
                 operations={f'{a} to {b}':n for (a,b),n in counts.items()})
    write(OUT/'mutation_summary.json',summary)
    print({k:v for k,v in summary.items() if k!='operations'},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('prepare','report'))
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--shards',type=int,default=1)
    a=p.parse_args()
    if a.mode=='prepare':prepare(a.shard,a.shards)
    else:report()
