"""Record historical use of the 23 MBPP tasks added to the 47-question validation panel."""
import json
import warnings
from pathlib import Path
from audit_code_body_overlap import body

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs'
DEST=OUT/'m3_mutation_distill_v7/additional_validation'


def read(path):return json.loads(path.read_text())


def main():
    warnings.filterwarnings('ignore',category=SyntaxWarning)
    new=read(DEST/'contracts.json')
    shaped=read(OUT/'m3_docstring_distill_v2/contracts.json')
    old=read(OUT/'m3_native_kv_distill_v1/data.json')
    val0=[json.loads(x) for x in (OUT/'m3_plan_continuation_v1/validation_functions.jsonl').read_text().splitlines()]
    train0=[json.loads(x) for x in (OUT/'m3_plan_continuation_v1/train_functions.jsonl').read_text().splitlines()]
    used=read(OUT/'m3_plan_continuation_v1/run_config.json')['sampled_code_ids']
    assert {r['id'] for r in val0}==set(old['valid'])
    cohorts=dict(prior32=val0,earlier_shaped48=[shaped['rows'][k] for k in shaped['valid']],
                 round1_train=[r for r in train0 if r['id'] in old['train']],
                 shaped_train=[shaped['rows'][k] for k in shaped['train']],
                 original_continuation_sample=[r for r in train0 if r['id'] in used])
    keys={}
    for name,samples in cohorts.items():
        keys[name]=({(r['id'].split('/')[-2],r['id'].split('/')[-1]) for r in samples if not r['id'].startswith('codealpaca/')},
                    {body(r['prefix']+r['answer'],r['name'])[0] for r in samples})
    details={}
    for k,r in new['rows'].items():
        ident=tuple(k.split('/')[-2:]);sig=body(r['prefix']+r['answer'],r['name'])[0]
        details[k]={name:dict(source_id=ident in ids,normalized_body=sig in bodies) for name,(ids,bodies) in keys.items()}
    counts={name:sum(any(row[name].values()) for row in details.values()) for name in keys}
    new_to_prior=[k for k,v in details.items() if not any(any(val.values()) for val in v.values())]
    doc=dict(total=len(details),counts=counts,keys_without_matches_in_listed_cohorts=sorted(new_to_prior),matches=details,
             interpretation='All 23 were additional to the 47-question shaped validation panel. Some source tasks were used in the earlier 32-question MBPP validation panel. They remain validation-only relative to the identified training cohorts. The 70-question selection rule is unchanged.')
    dest=DEST/'prior_use_audit.json';temp=dest.with_suffix('.tmp');temp.write_text(json.dumps(doc,indent=2)+'\n');temp.replace(dest)
    print(counts,'no match in checked cohorts',len(new_to_prior))
if __name__=='__main__':main()
