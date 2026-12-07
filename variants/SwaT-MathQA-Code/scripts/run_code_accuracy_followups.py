"""Finish the selected, distinct HumanEval candidates after the paired-rule benchmark releases its lease."""
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from run_distillation_booking import BASE, PY, api, epoch, store

ROOT=BASE/'SwaT-MathQA-Code'
EVAL=ROOT/'evaluations'
OUT=ROOT/'outputs'
PAIRED='m3_paired_rule_distill_v6'
EDIT='m3_mutation_distill_v7'
SCALE='m3_prefix_scale_v8'
QUEUE=EVAL/EDIT/'followup_queue'
RUNNER=Path(__file__).with_name('run_selected_renderer_booking.py')


def get(path):
    return json.loads(path.read_text())


def score(run):
    path=EVAL/run/'summary.json'
    if path.exists():
        s=get(path)
        assert s['totals']['native']==71 and s['target_minimum']==68
        return s['totals']['selected']
    inherited=EVAL/run/'identical_parent.json'
    if inherited.exists():
        return get(inherited)['parent_passed']
    return None


def identical_edit_parent():
    if not (OUT/EDIT/'complete.json').exists():
        return False
    complete=get(OUT/EDIT/'complete.json')
    if complete['selection']['step']!=0:
        return False
    cmd=[str(PY),str(Path(__file__).with_name('verify_unchanged_renderer.py')),EDIT]
    subprocess.run(cmd,check=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2'))
    assert score(EDIT)==64
    return True


def ready_time():
    now=dt.datetime.now().astimezone()
    if now.second==0 and now.microsecond==0 and now.minute%20==0:
        return now
    return now.replace(minute=0,second=0,microsecond=0)+dt.timedelta(minutes=(now.minute//20+1)*20)


def reserve(minutes):
    initial=ready_time()
    slots=api('list','--start',initial.isoformat(),'--end',(initial+dt.timedelta(days=1)).isoformat())
    for i in range(72):
        start=initial+dt.timedelta(minutes=20*i);end=start+dt.timedelta(minutes=minutes)
        if not any(r['status']=='active' and 2 in r['resource_ids'] and epoch(r['starts_at'])<end.timestamp() and epoch(r['ends_at'])>start.timestamp() for r in slots):
            break
    else:
        raise RuntimeError('No available PRO 6000 reservation in the next 24 hours')
    rid=str(uuid.uuid5(uuid.NAMESPACE_URL,'lewis-M3-accuracy-followups-'+start.isoformat()))
    packet=api('create','--resource','2','--start',start.isoformat(),'--minutes',minutes,'--share-count','1',
               '--purpose','M3 frozen-endpoint selected KV converters, complete matched HumanEval and early release','--request-id',rid)
    slot=packet.get('reservation',{})
    if slot.get('status')!='active' or slot.get('share_count')!=1 or slot.get('resource_ids')!=[2]:
        raise RuntimeError(packet)
    store(QUEUE/f"request-{slot['id']}.json",packet)
    return slot


def run_phase(booking,run,*flags):
    store(QUEUE/'status.json',dict(booking=booking,run=run,flags=flags,phase='running'))
    subprocess.run([sys.executable,str(RUNNER),str(booking),run,*flags],check=True)


def wait_for_release():
    owner=EVAL/PAIRED
    while not (owner/'summary.json').is_file() or not (owner/'queue/release-336.json').exists():
        time.sleep(8)


def main():
    QUEUE.mkdir(parents=True,exist_ok=True)
    lock=(QUEUE/'followup.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    wait_for_release()
    if score(PAIRED)>=68:
        store(QUEUE/'status.json',dict(phase='target_reached',run=PAIRED))
        return
    identical_edit_parent()
    while True:
        if any((score(n) or 0)>=68 for n in (SCALE,EDIT)):
            break
        pending=[n for n in (SCALE,EDIT) if score(n) is None]
        if not pending:break
        needs_train=any(not (OUT/n/'complete.json').exists() for n in pending)
        slot=reserve(120 if needs_train else 80 if len(pending)==2 else 60)
        booking=slot['id']
        print('Reserved',booking,slot['starts_at'],slot['ends_at'],flush=True)
        for name in pending:
            state=api('show',booking)['reservation']
            if state['status']!='active' or time.time()>epoch(state['ends_at'])-360:
                break
            if name==EDIT and not (OUT/name/'complete.json').exists():
                run_phase(booking,name,'--train','--train-only')
                if not (OUT/name/'complete.json').exists():
                    break
            if name==EDIT and identical_edit_parent():
                continue
            flags=['--shards','3']
            if not (OUT/name/'complete.json').exists():
                flags.append('--train')
            run_phase(booking,name,*flags)
            if score(name)>=68:
                break
        state=api('show',booking)['reservation']
        if state['status']=='active':
            receipt=api('cancel',booking,'--if-version',state['version'],'--reason','Selected converter work completed or saved, all lease workers exited.')
            assert receipt['reservation']['status']=='cancelled'
            store(QUEUE/f'release-{booking}.json',receipt)
        if all(score(n) is not None for n in (SCALE,EDIT)):
            break
    store(QUEUE/'status.json',dict(phase='finished',scores={n:score(n) for n in (PAIRED,SCALE,EDIT)}))


if __name__=='__main__':
    main()
