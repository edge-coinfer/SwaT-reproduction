"""Use the remaining eligible official MBPP validation tasks for independent execution scoring."""
import json
from pathlib import Path
import warnings
import pyarrow.parquet as pq

import prepare_docstring_distill as recipe
from audit_code_body_overlap import body
from distill_native_receiver import ev,flow,h,read,write
from prepare_mutation_feedback import OUT


def prepare():
    warnings.filterwarnings('ignore',category=SyntaxWarning)
    directory=OUT/'additional_validation'
    original=read(recipe.OUT/'contracts.json')
    overlap=set()
    names=set()
    def exclude(r):
        names.add(r['name'])
        signature,_=body(r['prefix']+r['answer'],r['name'])
        overlap.add(signature)
    benchmark=ev.records()
    for r in benchmark:
        exclude(dict(name=r['entry_point'],prefix=h.source_prompt(r),answer=r['canonical_solution']))
    for r in original['rows'].values():
        exclude(r)
    old=read(recipe.first.TRAIN/'data.json')
    used=set(old['train'])|set(old['valid'])
    for line in (recipe.first.PREVIOUS/'train_functions.jsonl').open():
        r=json.loads(line)
        if r['id'] in used:
            exclude(r)
    template=read(flow.FIRST/'prompts.json')[30]
    replaced=h.source_prompt(benchmark[30])
    tok=h.load_tokenizer(ev.MODELS/'Qwen3-4B')
    probe=ev.isolation_probe()
    rows={}
    parquet,=recipe.ROOT.rglob('full/validation-*.parquet')
    for raw in pq.read_table(parquet).to_pylist():
        try:
            r=recipe.adapt(raw,'validation')
        except (SyntaxError,ValueError):
            continue
        if not r or r['id'] in original['rows'] or r['name'] in names:
            continue
        sig,_=body(r['prefix']+r['answer'],r['name'])
        if sig in overlap:
            continue
        ref=h.score(dict(entry_point=r['name'],test=r['tests']),r['prefix'],r['answer'],probe)
        if not ref['pass@1']:
            continue
        messages=[dict(m) for m in template['sender_messages']]
        assert messages[1]['content'].count(replaced)==1
        messages[1]['content']=messages[1]['content'].replace(replaced,r['prefix'])
        rendered=ev.runtime.render(tok,messages)
        text=rendered['rendered_prompt']
        enc=tok(text,add_special_tokens=False,return_offsets_mapping=True)
        assert enc['input_ids']==rendered['input_token_ids']
        offsets=enc['offset_mapping'];ends=[0,len(text)]
        gold=chr(96)*3+'python\n'+r['prefix']+r['answer']+chr(96)*3
        r.update(source=enc['input_ids'],virtual=h.virtual_positions(offsets,offsets,ends,ends,'interp').tolist(),
                 causal=h.cross_causal_limits(offsets,offsets,ends,ends).tolist(),full=tok.encode(gold,add_special_tokens=False)+[tok.eos_token_id])
        rows[r['id']]=r
        exclude(r)
    packet=dict(rows=rows,valid=sorted(rows),train=[],suffix=original['suffix'],source_sha=ev.sha(Path(__file__)),
                parquet_sha=ev.sha(parquet),excluded='Prior training and validation reference names and normalized function bodies, plus HumanEval reference names and normalized bodies.')
    path=directory/'contracts.json'
    if path.exists() and read(path)!=packet:
        raise ValueError('Validation split changed')
    write(path,packet)
    print('Previously unused eligible validation tasks passing hidden reference tests',len(rows),flush=True)


if __name__=='__main__':
    prepare()
