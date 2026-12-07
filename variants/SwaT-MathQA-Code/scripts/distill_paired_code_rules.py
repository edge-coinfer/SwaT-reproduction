"""Supervise opposing code requirements at the first implementation token on which their verified answers differ."""
import argparse
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F

import collect_code_feedback as feedback
import distill_code_contracts as contracts
import distill_code_feedback as grader
import distill_native_receiver as first
import docstring_trajectories as trajectories
import prepare_paired_code_contracts as paired
from distill_native_receiver import ev, flow, h, read, write
from distill_layer_state_renderer import pairs

OUT = paired.OUT
PARENT = feedback.OUT / 'selected/renderer.pt'
POINTS = (0, 200, 600, 1100, 1700)


def prepare():
    data = read(OUT / 'contracts.json')
    families = defaultdict(list)
    for r in data['rows'].values():
        if r['side'] == 0:
            families[r['family']].append(r['id'][:-2])
    rng = random.Random(paired.SEED + 1)
    train, holdout = [], []
    for family in sorted(families):
        keys = sorted(families[family])
        rng.shuffle(keys)
        holdout.extend(keys[:4])
        train.extend(keys[4:])
    assert len(train) == 120 and len(holdout) == 24 and set(train).isdisjoint(holdout)
    for key in train + holdout:
        a, b = [data['rows'][f'{key}/{s}'] for s in (0, 1)]
        assert a['name'] == b['name'] and a['parent'] == b['parent'] and a['full'] != b['full']
    parent = read(feedback.OUT / 'complete.json')
    assert ev.sha(PARENT) == parent['selected_sha']
    spec = dict(source_sha=ev.sha(Path(__file__)), contracts_sha=flow.digest(data),
                trajectories_sha=ev.sha(Path(trajectories.__file__)), parent_run=feedback.OUT.name,
                parent_sha=parent['selected_sha'], parent_step=parent['selection']['step'], train_pairs=train,
                heldout_pairs=holdout, steps=list(POINTS), seed=paired.SEED + 2, learning_rate=2.5e-6,
                selection='MBPP passes on 47 unflagged validation questions, then held-out pairs with both branches correct, then native-trajectory KL and earlier step.',
                objective='One opposing-rule update per four steps. At the identical answer history learn opposite token preferences and the verified gold suffix. Rehearse MBPP attention and behavior distillation on executable positives and natural native histories.')
    path = OUT / 'protocol.json'
    if path.exists() and read(path) != spec:
        raise ValueError('Training protocol changed')
    write(path, spec)


def sender_plans(data, spec, deadline):
    assert ev.sha(Path(trajectories.__file__)) == spec['trajectories_sha']
    path = OUT / 'upstream.json'
    packet = read(path) if path.exists() else dict(contracts_sha=spec['contracts_sha'], rows={})
    assert packet['contracts_sha'] == spec['contracts_sha']
    remaining = sorted(set(data['rows']) - set(packet['rows']), key=lambda k: (len(data['rows'][k]['source']), k))
    if remaining:
        sender = h.load_model(ev.MODELS / 'Qwen3-4B', torch.bfloat16, 'cuda')
        ends = ev.stop_ids(sender)
        pad = sender.config.pad_token_id if sender.config.pad_token_id is not None else min(ends)
        for start in range(0, len(remaining), 16):
            if time.time() > deadline - 150:
                return None
            keys = remaining[start:start + 16]
            plans = trajectories.upstream_batch(sender, [data['rows'][k]['source'] for k in keys], pad, ends)
            packet['rows'].update(zip(keys, plans))
            write(path, packet)
            print('Paired upstream plans', len(packet['rows']), flush=True)
        del sender
        torch.cuda.empty_cache()
    assert set(packet['rows']) == set(data['rows'])
    return packet['rows']


def branch_position(programs):
    return next(i for i, (a, b) in enumerate(zip(*programs)) if a != b)


def preference(logp, programs, side, branch):
    return logp[0, programs[side][branch]] - logp[0, programs[1 - side][branch]]


def rule_arm(m, entries, programs, keys, side, branch, suffix, probe_only=False):
    ids = programs[side]
    entry = entries[keys[side]]
    kv = pairs(m, m.converted(entry, m.upstream(entry)))
    if probe_only:
        pos = torch.tensor([branch], device='cuda')
        logp = grader.read_logits(m, kv, suffix, ids[:branch + 1], pos)
        return preference(logp, programs, side, branch).item()
    pos = torch.linspace(branch, len(ids)-1, min(48, len(ids)-branch), device='cuda').round().long()
    logp = grader.read_logits(m, kv, suffix, ids, pos)
    margin = preference(logp, programs, side, branch)
    labels = h.input_ids(ids)[0].index_select(0, pos)
    ce = -logp.gather(1, labels[:, None]).mean()
    with torch.no_grad():
        native = grader.read_logits(m, pairs(m, m.native(entry)), suffix, ids, pos)
    kl = (native.exp() * (native - logp)).sum(-1).mean()
    loss = .65 * F.softplus(.5 - margin) + .28 * ce + .45 * kl
    return loss, margin.item()


def examples(key, entries):
    keys = [f'{key}/{side}' for side in (0, 1)]
    ids = [entries[k]['target'] for k in keys]
    return keys, ids, branch_position(ids)


@torch.no_grad()
def validate(m, spec, entries, data, teachers, paired_entries, step):
    path = OUT / f'validation_{step}.json'
    sig = flow.digest(spec)
    if path.exists():
        saved = read(path)
        assert saved['protocol'] == sig
        return saved
    m.net.eval()
    originals = read(feedback.OUT / f"validation_{spec['parent_step']}.json")['rows'] if step == 0 else {}
    rows = {}
    suffix = data['suffix']
    for key in data['valid']:
        e, r = entries[key], data['rows'][key]
        kv = pairs(m, m.converted(e, m.upstream(e)))
        result = first.answer(m, h.tuple_to_dynamic_cache(kv, m.receiver.config), suffix)
        grade = h.score(dict(test=r['tests'], entry_point=r['name']), r['prefix'], result['prediction'], m.probe)
        if step == 0:
            assert result['answer_ids'] == originals[key]['answer_ids']
        ids = teachers[key]
        pos = torch.linspace(0, len(ids)-1, min(72, len(ids)), device='cuda').round().long()
        native = grader.read_logits(m, pairs(m, m.native(e)), suffix, ids, pos)
        student = grader.read_logits(m, kv, suffix, ids, pos)
        kl = (native.exp() * (native-student)).sum(-1).mean().item()
        rows[key] = dict(answer_ids=result['answer_ids'], passed=int(grade['pass@1']), kl=kl)
    rule_results = {}
    for key in spec['heldout_pairs']:
        keys, programs, branch = examples(key, paired_entries)
        margins = [rule_arm(m, paired_entries, programs, keys, s, branch, suffix, True) for s in (0, 1)]
        rule_results[key] = dict(branch=branch, margins=margins, both=all(x > 0 for x in margins))
    eligible = read(feedback.OUT / 'feedback_protocol.json')['valid']
    summary = dict(step=step, protocol=sig, rows=rows, paired=rule_results,
                   passed=sum(rows[k]['passed'] for k in eligible), total_passed=sum(x['passed'] for x in rows.values()),
                   both=sum(x['both'] for x in rule_results.values()), mean_kl=mean(rows[k]['kl'] for k in eligible))
    write(path, summary)
    m.verify_frozen()
    print('Validation', step, 'MBPP', summary['passed'], 'paired preference', summary['both'], flush=True)
    return summary


def train(deadline):
    if time.time() >= deadline - 150:
        return
    spec = read(OUT / 'protocol.json')
    sig = flow.digest(spec)
    data = read(OUT / 'contracts.json')
    assert ev.sha(Path(__file__)) == spec['source_sha'] and flow.digest(data) == spec['contracts_sha']
    plans = sender_plans(data, spec, deadline)
    if plans is None:
        write(OUT / 'yielded.json', dict(phase='upstream', protocol=sig))
        return
    paired_entries = {k: dict(prefix=r['source'], extra=plans[k], virtual=r['virtual'], causal=r['causal'], target=r['full'])
                      for k, r in data['rows'].items()}
    m = first.Models()
    assert ev.sha(PARENT) == spec['parent_sha']
    m.net, meta = h.load_renderer_checkpoint(PARENT, 'cuda')
    m.net.bound_exact_grad = bool(meta['args'].get('bound_stats_exact_grad', False))
    m.net.requires_grad_(True)
    m.spec = read(contracts.OUT / 'protocol.json')
    del meta
    entries, teachers, original = contracts.materialize()
    assert data['suffix'] == original['suffix']
    suffix = data['suffix']
    feedback_spec = read(feedback.OUT / 'protocol.json')
    grades = grader.training_rows(m, original, feedback_spec)
    params = list(m.net.parameters())
    assert not set(map(id, params)).intersection(map(id, m.frozen))
    rng = random.Random(spec['seed'])
    def shuffled(keys):
        items = sorted(keys)
        while True:
            rng.shuffle(items)
            yield from items
    arms, mbpp = shuffled(spec['train_pairs']), shuffled(grades)
    schedule = []
    for i in range(max(POINTS)):
        if i % 4 == 0:
            schedule.append((next(arms), None))
        else:
            key = next(mbpp)
            chosen = rng.choice(grades[key]['good']) if i % 4 != 3 else None
            schedule.append((key, chosen))
    opt = torch.optim.AdamW(params, lr=spec['learning_rate'], weight_decay=.001, fused=True)
    resume = OUT / 'resume.pt'
    last = 0
    if resume.exists():
        saved = torch.load(resume, map_location='cpu', weights_only=False, mmap=True)
        assert saved['protocol'] == sig
        last = saved['step']
        m.net.load_state_dict(saved['net'])
        opt.load_state_dict(saved['opt'])
        del saved
    def save(step):
        first.atomic_torch(resume, dict(protocol=sig, step=step, net=m.net.state_dict(), opt=opt.state_dict()))
    def evaluate(step):
        result = validate(m, spec, entries, original, teachers, paired_entries, step)
        rank = (result['passed'], result['both'], -result['mean_kl'], -step)
        path = OUT / 'selection.json'
        if not path.exists() or rank > tuple(read(path)['rank']):
            first.atomic_torch(OUT / 'best.pt', dict(step=step, protocol=sig, net=m.net.state_dict()))
            write(path, dict(step=step, protocol=sig, rank=rank))
        m.net.train()
    if last in POINTS:
        evaluate(last)
    for i in range(last, max(POINTS)):
        if time.time() > deadline - 170:
            save(i)
            write(OUT / 'yielded.json', dict(phase='training', step=i, protocol=sig))
            return
        key, pos = schedule[i]
        step = i + 1
        opt.param_groups[0]['lr'] = spec['learning_rate'] * min(1., step/32) * (.35+.65*(1+math.cos(math.pi*step/max(POINTS)))/2)
        opt.zero_grad(set_to_none=True)
        if i % 4 == 0:
            keys, programs, branch = examples(key, paired_entries)
            for side in (0, 1):
                loss, margin = rule_arm(m, paired_entries, programs, keys, side, branch, suffix)
                (.5 * loss).backward()
                del loss
        else:
            ids = pos['ids'] if pos else teachers[key]
            loss, _ = contracts.loss_fn(m, entries[key], suffix, ids, pos['start'] if pos else None)
            loss.backward()
            del loss
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        opt.step()
        if step == 1 or step % 25 == 0:
            m.verify_frozen()
            write(OUT / 'status.json', dict(step=step, protocol=sig))
        if step in POINTS:
            save(step)
            evaluate(step)
    selected = read(OUT / 'selection.json')
    pack = torch.load(OUT / 'best.pt', map_location='cpu', mmap=True, weights_only=False)
    parent = torch.load(PARENT, map_location='cpu', mmap=True, weights_only=False)
    assert selected['protocol'] == pack['protocol'] == sig and selected['step'] == pack['step']
    package = {k: parent[k] for k in ('args','sender_model','receiver_model','position_mode','no_sender_memory','token_alignment','renderer_config')}
    package.update(renderer_state_dict=pack['net'], run_signature=sig, step=selected['step'], phase='paired_requirements')
    dest = OUT / 'selected/renderer.pt'
    dest.parent.mkdir(exist_ok=True)
    first.atomic_torch(dest, package)
    m.net, meta = h.load_renderer_checkpoint(dest, 'cuda')
    assert meta['run_signature'] == sig and all(torch.equal(v.cpu(),pack['net'][k]) for k,v in m.net.state_dict().items())
    stored = read(OUT / f"validation_{selected['step']}.json")['rows']
    with torch.no_grad():
        for k in original['valid']:
            e = entries[k]
            assert first.answer(m, m.converted(e, m.upstream(e)), suffix)['answer_ids'] == stored[k]['answer_ids']
    m.verify_frozen()
    write(OUT / 'complete.json', dict(protocol=sig, selection=selected, parent_run=spec['parent_run'],
                                      selected_sha=ev.sha(dest), steps=max(POINTS), controls=len(stored),
                                      unchanged_parameter_tensors=len(m.frozen), rule_pairs=len(spec['train_pairs']),
                                      heldout_pairs=len(spec['heldout_pairs'])))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=('prepare','train'))
    p.add_argument('--deadline', type=float, default=0.)
    a = p.parse_args()
    if a.mode == 'prepare':
        prepare()
    else:
        train(a.deadline)
