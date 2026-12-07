"""Create paired MBPP-derived training problems with mutually exclusive executable requirements."""
import ast
import copy
import random
from pathlib import Path

import pyarrow.parquet as pq

import collect_code_feedback as corpus
import distill_code_contracts as contracts
from distill_native_receiver import ev, flow, h, read, write

OUT=h.ROOT/'outputs/m3_paired_rule_distill_v6'
SEED=202612026
# The name and signature stay identical across each pair, including in the gold programs.
RULES=(
    ('match', ('first','last')),
    ('transition', ('earlier','later')),
    ('occurrence', ('first','last')),
    ('runs', ('opening','closing')),
    ('majority', ('strictly more than','at least')),
    ('equal_neighbor', ('preceding','following')),
)


def contract(family,word):
    if family=='match':
        return f'Return the {word} zero-based index whose result equals target. If no result matches, return -1.'
    if family=='transition':
        return f'For every adjacent pair with unequal results, return the index of its {word} member. List these indices in increasing order.'
    if family=='occurrence':
        return f'For each distinct result, retain the index of its {word} occurrence. Return the retained indices in increasing order.'
    if family=='runs':
        return f'Split the results into consecutive runs of equal values. For each run return a tuple of its result and its {word} index, in run order.'
    if family=='majority':
        return f'Return the indices whose result occurs in {word} half of all cases. Keep input order. An empty input gives an empty list.'
    return f'Return the indices whose result equals that of the immediately {word} case. Skip positions where that neighbor does not exist. Keep input order.'


def implementation(family,side):
    if family=='match':
        order='range(len(values))' if not side else 'range(len(values)-1, -1, -1)'
        return f'for i in {order}:\n    if values[i] == target:\n        return i\nreturn -1'
    if family=='transition':
        pos='i-1' if not side else 'i'
        return f'return [{pos} for i in range(1,len(values)) if values[i-1] != values[i]]'
    if family=='occurrence':
        other='values[:i]' if not side else 'values[i+1:]'
        return f'return [i for i, v in enumerate(values) if v not in {other}]'
    if family=='runs':
        edge='i == 0 or v != values[i-1]' if not side else 'i+1 == len(values) or v != values[i+1]'
        return f'return [(v,i) for i,v in enumerate(values) if {edge}]'
    if family=='majority':
        sign='>' if not side else '>='
        return f'return [i for i,v in enumerate(values) if 2 * values.count(v) {sign} len(values)]'
    cycle='range(1,len(values))' if not side else 'range(len(values)-1)'
    neighbor='i-1' if not side else 'i+1'
    return f'return [i for i in {cycle} if values[i] == values[{neighbor}]]'


def expected(family,side,values,target):
    n=len(values)
    if family=='match':
        matches=[i for i,v in enumerate(values) if v==target]
        return matches[-1 if side else 0] if matches else -1
    if family=='transition':
        return [i+side for i in range(n-1) if values[i]!=values[i+1]]
    if family=='occurrence':
        accepted=[]
        for i in (reversed(range(n)) if side else range(n)):
            if all(values[i]!=values[j] for j in accepted):accepted.append(i)
        return sorted(accepted)
    if family=='runs':
        runs=[]
        for i,v in enumerate(values):
            if not runs or v!=runs[-1][0]:runs.append([v,i])
            elif side:runs[-1][1]=i
        return [tuple(pair) for pair in runs]
    if family=='majority':
        return [i for i,v in enumerate(values) if sum(u==v for u in values)*2>=n+(not side)]
    return [i+(not side) for i in range(n-1) if values[i]==values[i+1]]


def literal_examples(record,entry):
    examples=[]
    for test in record['test_list']:
        try:
            eq=ast.parse(test).body[0].test
            if not (isinstance(eq,ast.Compare) and len(eq.ops)==1 and isinstance(eq.ops[0],ast.Eq)):continue
            call=eq.left
            if not isinstance(call,ast.Call) or not isinstance(call.func,ast.Name) or call.func.id!=entry or call.keywords:continue
            args=tuple(ast.literal_eval(x) for x in call.args)
            value=ast.literal_eval(eq.comparators[0])
            if len(repr((args,value)))<240 and not isinstance(value,set):
                examples.append((args,value))
        except (AttributeError,SyntaxError,ValueError,TypeError):
            continue
    if not examples:return None
    second=next((item for item in examples[1:] if item[1]!=examples[0][1]),None)
    return (examples[0],second) if second is not None else None


def prepare():
    import textwrap
    source=read(contracts.OUT/'contracts.json')
    feedback=read(corpus.OUT/'feedback_protocol.json')
    parquet,=contracts.data_recipe.ROOT.rglob('full/train-*.parquet')
    raw={r['task_id']:r for r in pq.read_table(parquet).to_pylist()}
    tok=h.load_tokenizer(ev.MODELS/'Qwen3-4B')
    probe=ev.isolation_probe()
    template=read(flow.FIRST/'prompts.json')[30]
    original=h.source_prompt(ev.records()[30])
    rng=random.Random(SEED)
    ids=sorted(feedback['suites']);rng.shuffle(ids)
    families={name:0 for name,_ in RULES};rows={};rejected=0
    for key in ids:
        record=source['rows'][key]
        task=int(key.split('/')[-1])
        ex=literal_examples(raw[task],record['name'])
        if ex is None:continue
        family,words=min(RULES,key=lambda item:families[item[0]])
        if families[family]>=24:break
        name='inspect_'+record['name']
        sig='cases, target' if family=='match' else 'cases'
        inner=ast.parse(record['prefix']+record['answer'])
        fn=next(x for x in inner.body if isinstance(x,ast.FunctionDef) and x.name==record['name'])
        if ast.get_docstring(fn,clean=False) is not None:fn.body=fn.body[1:]
        source_fn=ast.unparse(fn)
        imports=''.join(ast.unparse(x)+'\n' for x in inner.body if isinstance(x,(ast.Import,ast.ImportFrom)))
        patterns=[[0,1,0,1],[1,1,0],[],[0],[0,0,1,0],[1,0,0,1],[1,1,1],[0,1,1,0,1,1]]
        pair=[]
        for side,word in enumerate(words):
            examples=[];assertions=[]
            for j,pattern in enumerate(patterns):
                args=[ex[i][0] for i in pattern]
                target=ex[j%2][1]
                output=expected(family,side,[ex[i][1] for i in pattern],target)
                argstr=repr(args)+(', '+repr(target) if family=='match' else '')
                if j<2:examples.append(f'    >>> {name}({argstr})\n    {output!r}')
                else:assertions.append(f'    assert candidate({argstr}) == {output!r}')
            instruction=(f'Each entry of cases is a tuple of positional arguments for this operation on '
                         f'({ast.unparse(fn.args)}): {record["description"]}\n'
                         f'    Compute its result for each case. {contract(family,word)}')
            prefix=imports+f'def {name}({sig}):\n    """'+instruction+'\n\n'+'\n'.join(examples)+'\n    """\n'
            answer=textwrap.indent(source_fn+'\nvalues = ['+record['name']+'(*args) for args in cases]\n'+implementation(family,side),'    ')+'\n'
            plain=imports+f'def {name}({sig}):\n'+answer
            suite='def check(candidate):\n'+'\n'.join(assertions)
            messages=copy.deepcopy(template['sender_messages'])
            assert messages[1]['content'].count(original)==1
            messages[1]['content']=messages[1]['content'].replace(original,prefix)
            rendered=ev.runtime.render(tok,messages)['rendered_prompt']
            enc=tok(rendered,add_special_tokens=False,return_offsets_mapping=True)
            offsets=enc['offset_mapping'];ends=[0,len(rendered)]
            gold=chr(96)*3+'python\n'+plain+chr(96)*3
            pair.append(dict(id=f'paired/{task}/{side}',parent=key,name=name,family=family,side=side,
                             prefix=prefix,answer=answer,tests=suite,gold=gold,source=enc['input_ids'],
                             virtual=h.virtual_positions(offsets,offsets,ends,ends,'interp').tolist(),
                             causal=h.cross_causal_limits(offsets,offsets,ends,ends).tolist(),
                             full=tok.encode(gold,add_special_tokens=False)+[tok.eos_token_id]))
        if max(len(x['source']) for x in pair)>700 or max(len(x['full']) for x in pair)>400:continue
        good=True
        for side,r in enumerate(pair):
            grader=dict(entry_point=name,test=r['tests'])
            correct=h.score(grader,r['prefix'],r['gold'],probe)
            wrong=h.score(grader,r['prefix'],pair[1-side]['gold'],probe)
            if not correct['pass@1'] or wrong['status']!='failed' or wrong.get('exception_type')!='AssertionError':
                good=False;break
        if not good:
            rejected+=1;continue
        families[family]+=1
        rows.update((r['id'],r) for r in pair)
    assert min(families.values())>=16 and len(rows)==2*sum(families.values())
    packet=dict(train=list(rows),valid=[],rows=rows,suffix=source['suffix'],seed=SEED,families=families,
                source_sha=ev.sha(Path(__file__)),source_feedback=flow.digest(feedback),rejected_pairs=rejected)
    path=OUT/'contracts.json'
    if path.exists() and flow.digest(read(path))!=flow.digest(packet):raise ValueError('Paired data changed')
    write(path,packet)
    print('Verified mutually exclusive pairs',families,'rejected',rejected,flush=True)


if __name__=='__main__':prepare()
