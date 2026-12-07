"""Replay individual original assertions for the native-only HumanEval disagreements in the 64-pass run."""
import ast
import collections
import copy
import csv
import re

from distill_native_receiver import ev, h, mixed, read, write

ROOT=h.ROOT/'evaluations/m3_docstring_distill_v2'
OUT=ROOT/'assertion_diagnostic'


def stated_examples(question,entry):
    """Read only named calls with literal arguments and an explicit literal expected value."""
    fn=next(n for n in ast.parse(question).body if isinstance(n,ast.FunctionDef) and n.name==entry)
    lines=(ast.get_docstring(fn,clean=True) or '').splitlines()
    examples={}
    for i,raw in enumerate(lines):
        source=raw.strip().removeprefix('>>>').strip().removeprefix('*').strip()
        if not source.startswith(entry+'('):continue
        match=re.fullmatch(r'(.+\))\s*(?:==>|=>|==|=|➞|->|#\s*returns|returns)\s*(.+)',source)
        if match:
            call,want=match.groups()
        elif raw.strip().startswith('>>>') and i+1<len(lines):
            call,want=source,lines[i+1].strip()
        else:continue
        try:
            tree=ast.parse(call.strip(),mode='eval').body
            if not isinstance(tree,ast.Call) or not isinstance(tree.func,ast.Name) or tree.func.id!=entry or tree.keywords:continue
            args=[ast.literal_eval(a) for a in tree.args]
            value=ast.literal_eval({'true':'True','false':'False'}.get(want,want))
        except (ValueError,SyntaxError):continue
        check='candidate('+', '.join(map(repr,args))+') == '+repr(value)
        examples[check]=None
    return list(examples)


def isolated_checks(test):
    tree=ast.parse(test)
    check=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='check')
    sites=sorted((n for n in ast.walk(check) if isinstance(n,ast.Assert)
                  and not (isinstance(n.test,ast.Constant) and n.test.value is True)),key=lambda x:(x.lineno,x.col_offset))
    if len(sites)==1:
        return [(sites[0].lineno,ast.unparse(sites[0]),test)]
    # Keeping other setup while omitting independent sibling assertions is valid for these records.
    # Nested/conditional assertions would require a reachability check.
    if any(n not in check.body for n in sites):
        raise ValueError('Multiple nested assertion sites in this record')
    result=[]
    for site in sites:
        one=copy.deepcopy(tree)
        fn=next(n for n in one.body if isinstance(n,ast.FunctionDef) and n.name=='check')
        fn.body=[n for n in fn.body if not isinstance(n,ast.Assert) or n.lineno==site.lineno]
        assert sum(isinstance(n,ast.Assert) for n in ast.walk(fn))==1
        result.append((site.lineno,ast.unparse(site),ast.unparse(one)))
    return result


def main():
    probe=ev.isolation_probe()
    summary=[];examples=[]
    for i,record in enumerate(ev.records()):
        test=read(ROOT/'tasks'/f'{i}.json')
        if not test['native_pass'] or test['student']['execution']['pass@1']:
            continue
        gold_native=read(mixed.OUT/'humaneval'/f'{i}.json')['groups']['native']['prediction']
        student=test['student']['prediction']
        question=h.source_prompt(record)
        full=h.score(record,question,student,probe)
        assert not full['pass@1'] and h.score(record,question,gold_native,probe)['pass@1']
        rows=[]
        for line,condition,suite in isolated_checks(record['test']):
            r=dict(entry_point=record['entry_point'],test=suite)
            native=h.score(r,question,gold_native,probe)
            got=h.score(r,question,student,probe)
            assert native['pass@1'],(record['task_id'],line,native)
            rows.append(dict(line=line,condition=condition,native=native,converted=got))
        failed=sum(not r['converted']['pass@1'] for r in rows)
        assert failed>0,(record['task_id'],'full failure did not replay at an individual assertion')
        counts=dict(task=record['task_id'],function=record['entry_point'],assertions=len(rows),
                    passed=len(rows)-failed,failed=failed,full_exception=full.get('exception_type'),
                    finish_reason=test['student']['finish_reason'])
        write(OUT/'tasks'/f'{i}.json',dict(**counts,rows=rows))
        for check in stated_examples(question,record['entry_point']):
            example=dict(entry_point=record['entry_point'],test='def check(candidate):\n    assert '+check)
            native=h.score(example,question,gold_native,probe)
            actual=h.score(example,question,student,probe)
            examples.append(dict(task=record['task_id'],condition=check,native=int(native['pass@1']),converted=int(actual['pass@1'])))
        summary.append(counts)
    assert len(summary)==22
    with (OUT/'paired.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=summary[0].keys());writer.writeheader();writer.writerows(summary)
    packet=dict(tasks=len(summary),sites=sum(r['assertions'] for r in summary),passed=sum(r['passed'] for r in summary),
                exactly_one_failure=sum(r['failed']==1 for r in summary),
                none_passed=sum(r['passed']==0 for r in summary),
                some_passed=sum(0<r['passed']<r['assertions'] for r in summary),
                majority_passed=sum(r['passed']>r['failed'] for r in summary),
                full_exceptions=dict(collections.Counter(r['full_exception'] for r in summary)),
                finish_reasons=dict(collections.Counter(r['finish_reason'] for r in summary)))
    write(OUT/'summary.json',packet);print(packet)
    by_task=collections.defaultdict(list)
    for row in examples:by_task[row['task']].append(row)
    with (OUT/'stated_examples.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=('task','condition','native','converted'));w.writeheader();w.writerows(examples)
    example_summary=dict(covered_tasks=len(by_task),examples=len(examples),native_passed=sum(r['native'] for r in examples),
                         converted_passed=sum(r['converted'] for r in examples),
                         native_all=sum(all(r['native'] for r in rs) for rs in by_task.values()),
                         converted_all=sum(all(r['converted'] for r in rs) for rs in by_task.values()))
    write(OUT/'stated_examples.json',example_summary);print(example_summary)


if __name__=='__main__':main()
