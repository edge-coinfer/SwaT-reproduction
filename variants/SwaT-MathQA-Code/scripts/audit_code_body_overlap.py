"""Compare reference bodies after local identifier renaming. Report scores on the full and unflagged sets."""
import ast
import collections
import csv
import json
from pathlib import Path
import warnings

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'evaluations/m3_native_kv_distill_v1/body_overlap'


def read(path):
    return json.loads(path.read_text())


def body(code,name):
    fn=next(n for n in ast.parse(code).body if isinstance(n,ast.FunctionDef) and n.name==name)
    if ast.get_docstring(fn,clean=False) is not None:fn.body=fn.body[1:]
    args=[*fn.args.posonlyargs,*fn.args.args,*fn.args.kwonlyargs]
    names={a.arg:f'_arg{i}' for i,a in enumerate(args)}
    names[name]='_this'
    for n in ast.walk(fn):
        if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store):
            names.setdefault(n.id,f'_local{len(names)}')
    for n in ast.walk(fn):
        if isinstance(n,ast.Name):n.id=names.get(n.id,n.id)
        if isinstance(n,ast.arg):n.arg=names.get(n.arg,n.arg)
    return ast.dump(ast.Module(body=fn.body,type_ignores=[]),include_attributes=False),sum(1 for stmt in fn.body for _ in ast.walk(stmt))


def main():
    warnings.filterwarnings('ignore',category=SyntaxWarning)
    old=read(ROOT/'outputs/m3_native_kv_distill_v1/data.json')
    shaped=read(ROOT/'outputs/m3_docstring_distill_v2/contracts.json')
    functions=ROOT/'outputs/m3_plan_continuation_v1/train_functions.jsonl'
    keys=set(old['train'])
    matching=collections.defaultdict(list)
    groups=[('round1_train',[r for r in map(json.loads,functions.open()) if r['id'] in keys]),
                        ('shaped_train',[shaped['rows'][k] for k in shaped['train']]),
                        ('shaped_validation',[shaped['rows'][k] for k in shaped['valid']])]
    paired=ROOT/'outputs/m3_paired_rule_distill_v6'
    if (paired/'complete.json').exists():
        generated=read(paired/'contracts.json')['rows']
        spec=read(paired/'protocol.json')
        for field in ('train_pairs','heldout_pairs'):
            groups.append((field,[generated[f'{k}/{s}'] for k in spec[field] for s in (0,1)]))
    mutation=ROOT/'outputs/m3_mutation_distill_v7'
    if (mutation/'complete.json').exists() or (ROOT/'outputs/m3_prefix_scale_v8/complete.json').exists():
        extra=read(mutation/'additional_validation/contracts.json')
        groups.append(('additional_mbpp_validation',[extra['rows'][k] for k in extra['valid']]))
    natural=ROOT/'outputs/m3_natural_code_distill_v10'
    if (natural/'complete.json').exists():
        source=read(natural/'contracts.json')
        for field in ('train','valid'):
            groups.append(('natural_'+field,[source['rows'][k] for k in source[field]]))
    for group,items in groups:
        for r in items:
            signature,_=body(r['prefix']+r['answer'],r['name'])
            matching[signature].append((group,r['id'],r['name']))
    benchmark=ROOT.parent/'Subproblem4UnifiedReproduction/data/canonical/eval/humaneval_test.jsonl'
    pairs=[]
    for r in map(json.loads,benchmark.open()):
        source=r['messages'][0]['content'].split('\n\n',1)[1]
        signature,size=body(source+r['canonical_solution'],r['entry_point'])
        for group,identifier,name in matching.get(signature,[]):
            pairs.append(dict(task=r['task_id'],entry=r['entry_point'],body_nodes=size,group=group,source=identifier,source_name=name))
    exclusion={int(r['task'].split('/')[-1]) for r in pairs}
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'matches.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['task','entry','body_nodes','group','source','source_name'])
        w.writeheader();w.writerows(pairs)
    remaining=sorted(set(range(164))-exclusion)
    base=[read(ROOT/'evaluations/m3_native_kv_distill_v1/tasks'/f'{i}.json') for i in range(164)]
    scores=dict(original=[r['original_pass'] for r in base],round1=[r['student']['execution']['pass@1'] for r in base],
                native=[r['native_pass'] for r in base])
    for experiment in ('m3_docstring_distill_v2','m3_layer_state_v3','m3_layer_state_distill_v4','m3_execution_feedback_v5','m3_paired_rule_distill_v6','m3_mutation_distill_v7','m3_prefix_scale_v8','m3_strong_code_teacher_v9','m3_natural_code_distill_v10'):
        folder=ROOT/'evaluations'/experiment
        if (folder/'summary.json').exists():
            scores[experiment]=[read(folder/'tasks'/f'{i}.json')['student']['execution']['pass@1'] for i in range(164)]
    result=dict(flagged_humaneval=sorted(exclusion),other_tasks=len(remaining),
                matches_per_split=dict(collections.Counter(r['group'] for r in pairs)),
                shared_training_mbpp_ids=len(keys & {x.replace('shape/train/','mbpp/train/') for x in shaped['train']}),
                scores={k:dict(full=int(sum(a)),unflagged=int(sum(a[i] for i in remaining)),
                               flagged=int(sum(a[i] for i in exclusion))) for k,a in scores.items()})
    dest=OUT/'summary.json'
    temp=dest.with_suffix('.tmp');temp.write_text(json.dumps(result,indent=2)+'\n');temp.replace(dest)
    print(result)


if __name__=='__main__':main()
