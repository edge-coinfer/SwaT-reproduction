"""Measure the effect of collecting the sender cache in blocks or one generated token at a time."""
import argparse
from pathlib import Path
from statistics import mean
import time

import torch

import collect_code_feedback as feedback
import distill_code_contracts as contracts
import distill_code_feedback as grader
import distill_native_receiver as first
from distill_native_receiver import ev, flow, h, read, write
from distill_layer_state_renderer import pairs

OUT = h.ROOT / 'evaluations/m3_execution_feedback_v5/sender_replay'
RUNS = (contracts.OUT, feedback.OUT)


@torch.no_grad()
def collect(deadline, shard, shards):
    entries, teachers, records = contracts.materialize()
    eligible = read(feedback.OUT / 'feedback_protocol.json')['valid']
    m = first.Models()
    nets, controls, sha = {}, {}, {}
    for run in RUNS:
        path = run / 'selected/renderer.pt'
        sha[run.name] = ev.sha(path)
        nets[run.name], meta = h.load_renderer_checkpoint(path, 'cuda')
        controls[run.name] = read(run/f"validation_{meta['step']}.json")['rows']
        del meta
    sig = flow.digest(dict(source=ev.sha(Path(__file__)), sha=sha, eligible=eligible,
                           upstream=flow.digest(read(contracts.OUT/'upstream.json'))))
    for key in eligible[shard::shards]:
        path = OUT / 'tasks' / (key.split('/')[-1]+'.json')
        if path.exists():
            assert read(path)['protocol'] == sig
            continue
        if time.time() > deadline - 120:
            return
        e = entries[key]
        speaker = m.upstream(e)
        sequential = m.upstream(e, incremental=True)
        ids = teachers[key]
        suffix = records['suffix']
        r = records['rows'][key]
        pos = torch.linspace(0, len(ids)-1, min(64, len(ids)), device='cuda').round().long()
        row = {}
        for run in RUNS:
            name = run.name
            outputs = {}
            logs = {}
            m.net = nets[name]
            for mode, cache in (('block', speaker), ('incremental', sequential)):
                kv = pairs(m, m.converted(e, cache))
                ans = first.answer(m, h.tuple_to_dynamic_cache(kv, m.receiver.config), suffix)
                grade = h.score(dict(test=r['tests'], entry_point=r['name']), r['prefix'], ans['prediction'], m.probe)
                logs[mode] = grader.read_logits(m, kv, suffix, ids, pos)
                outputs[mode] = dict(ids=ans['answer_ids'], passed=int(grade['pass@1']))
            original = controls[name][key]
            expected = original['student']['answer_ids'] if 'student' in original else original['answer_ids']
            assert outputs['block']['ids'] == expected, (key, name)
            a,b = logs['block'],logs['incremental']
            row[name] = dict(outputs=outputs, kl=(a.exp()*(a-b)).sum(-1).mean().item(),
                             top1_same=(a.argmax(-1)==b.argmax(-1)).float().mean().item(),
                             same=outputs['block']['ids']==outputs['incremental']['ids'])
        write(path, dict(key=key, protocol=sig, sha=sha, models=row))
        m.verify_frozen()


def report():
    eligible = read(feedback.OUT / 'feedback_protocol.json')['valid']
    rows = [read(OUT/'tasks'/(k.split('/')[-1]+'.json')) for k in eligible]
    assert len(rows) == 47 and len({r['protocol'] for r in rows}) == 1
    result = {}
    for run in RUNS:
        by_model = [r['models'][run.name] for r in rows]
        outputs = [r['outputs'] for r in by_model]
        result[run.name] = dict(
            block=sum(o['block']['passed'] for o in outputs), incremental=sum(o['incremental']['passed'] for o in outputs),
            gained=sum(o['incremental']['passed']>o['block']['passed'] for o in outputs),
            lost=sum(o['incremental']['passed']<o['block']['passed'] for o in outputs),
            same=sum(r['same'] for r in by_model), mean_kl=mean(r['kl'] for r in by_model),
            top1_same=mean(r['top1_same'] for r in by_model))
    write(OUT/'summary.json',dict(eligible=len(eligible), source=rows[0]['protocol'], results=result))
    print(result,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=('collect','report'))
    p.add_argument('--deadline', type=float)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--shards', type=int, default=1)
    a = p.parse_args()
    if a.mode == 'report':
        report()
    else:
        collect(a.deadline,a.shard,a.shards)
