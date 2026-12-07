"""Build held-out-tested function contracts with public examples from independent MBPP splits."""
import ast
import json
from pathlib import Path
import random
import textwrap
import warnings

import pyarrow.parquet as pq
import distill_native_receiver as first
from distill_native_receiver import ev, flow, h, read, write

OUT=h.ROOT/'outputs/m3_docstring_distill_v2'
ROOT=h.WORK/'SwaT-Code/cache/huggingface/hub'
SEED=202612021
SCHEDULE=(0,180,500,950,1600)


def flat(text):
    return ' '.join(text.lower().split())


def adapt(row,split):
    tree=ast.parse(row['code'])
    functions=[n for n in tree.body if isinstance(n,ast.FunctionDef)]
    if len(functions)!=1:return None
    fn=functions[0]
    if fn.decorator_list or any(not isinstance(n,(ast.Import, ast.ImportFrom)) for n in tree.body if n is not fn):return None
    body=fn.body
    if ast.get_docstring(fn,clean=False) is not None:body=body[1:]
    if not body:return None
    tests=row['test_list']
    if len(tests)<3:return None
    # Hold back at least two assertions on validation, even when the question gives an example.
    n_examples=1 if split=='validation' else min(3,len(tests)-1)
    examples=[]
    for i,t in enumerate(tests[:n_examples]):
        statement=ast.parse(t).body[0]
        if not isinstance(statement,ast.Assert):return None
        check=statement.test
        if not (isinstance(check,ast.Compare) and len(check.ops)==1 and isinstance(check.ops[0],ast.Eq)
                and isinstance(check.left,ast.Call) and isinstance(check.left.func,ast.Name) and check.left.func.id==fn.name):
            return None
        examples.append('    >>> '+ast.unparse(check.left)+'\n    '+ast.unparse(check.comparators[0]))
    statement=row['text'].strip()
    if '"""' in statement or any('"""' in x for x in examples):return None
    imports=[ast.unparse(n) for n in tree.body if n is not fn]
    signature=f'def {fn.name}({ast.unparse(fn.args)})'
    if fn.returns is not None:signature+=' -> '+ast.unparse(fn.returns)
    question='\n'.join(imports+[signature+':','    """'+statement,'',*examples,'    """',''])
    answer=textwrap.indent(ast.unparse(ast.Module(body=body,type_ignores=[])),'    ')+'\n'
    compile(question+answer,'<reference>','exec')
    test=row['test_setup_code']+'\ndef check(candidate):\n'+'\n'.join('    '+s for s in tests[n_examples:])
    return dict(id=f"shape/{split}/{row['task_id']}",name=fn.name,prefix=question,answer=answer,description=statement,
                tests=test,examples=n_examples)


def prepare():
    warnings.filterwarnings('ignore',category=SyntaxWarning)
    he=ev.records()
    blocked_names={r['entry_point'] for r in he}
    blocked_answers={flat(r['canonical_solution']) for r in he}
    prior=read(first.TRAIN/'data.json')
    old_training={r['id']:r for r in map(json.loads,(first.PREVIOUS/'train_functions.jsonl').open()) if r['id'] in prior['train']}
    train_names={r['name'] for r in old_training.values()}
    train_answers={flat(r['answer']) for r in old_training.values()}
    probe=ev.isolation_probe()
    tok=h.load_tokenizer(ev.MODELS/'Qwen3-4B')
    frozen=read(flow.FIRST/'prompts.json')[30]
    original=h.source_prompt(he[30])
    records={};split_keys={};rejected={}
    for split in ('train','validation'):
        parquet,=ROOT.rglob('full/'+split+'-*.parquet')
        good=[]
        for raw in pq.read_table(parquet).to_pylist():
            try: item=adapt(raw,split)
            except (SyntaxError,ValueError):continue
            if not item or item['name'] in blocked_names or flat(item['answer']) in blocked_answers:continue
            if split=='validation' and (item['name'] in train_names or flat(item['answer']) in train_answers):continue
            if split=='train':
                train_names.add(item['name']);train_answers.add(flat(item['answer']))
            good.append(item)
        random.Random(SEED).shuffle(good)
        accepted=[]
        for r in good:
            ref=h.score(dict(entry_point=r['name'],test=r['tests']),r['prefix'],r['answer'],probe)
            if not ref['pass@1']:
                rejected[r['id']]=ref;continue
            msgs=[dict(m) for m in frozen['sender_messages']]
            assert msgs[1]['content'].count(original)==1
            msgs[1]['content']=msgs[1]['content'].replace(original,r['prefix'])
            rendered=ev.runtime.render(tok,msgs)
            s=rendered['rendered_prompt']; enc=tok(s,add_special_tokens=False,return_offsets_mapping=True)
            assert enc['input_ids']==rendered['input_token_ids']
            ends=[0,len(s)];offset=enc['offset_mapping']
            full='\x60\x60\x60python\n'+r['prefix']+r['answer']+'\x60\x60\x60'
            r.update(source=enc['input_ids'],virtual=h.virtual_positions(offset,offset,ends,ends,'interp').tolist(),
                     causal=h.cross_causal_limits(offset,offset,ends,ends).tolist(),full=tok.encode(full,add_special_tokens=False)+[tok.eos_token_id])
            records[r['id']]=r;accepted.append(r['id'])
            if split=='validation' and len(accepted)==48:break
        split_keys[split]=accepted
    assert len(split_keys['train'])>=240 and len(split_keys['validation'])>=32
    obj=dict(rows=records,train=split_keys['train'],valid=split_keys['validation'],suffix=frozen['receiver_ids'],rejected_references=rejected)
    write(OUT/'contracts.json',obj)
    print('Verified train and validation',len(obj['train']),len(obj['valid']),len(rejected),flush=True)


if __name__=='__main__':prepare()
