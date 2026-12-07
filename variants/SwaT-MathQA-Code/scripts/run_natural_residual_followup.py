"""Only after the strong-teacher full result misses the target, finish the independent-domain residual study."""
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from run_code_accuracy_followups import ROOT,EVAL,OUT,RUNNER,ready_time,score
from run_distillation_booking import api,epoch,store,GPU,PY,halt

NAME='m3_natural_code_distill_v10'
PRE='m3_strong_code_teacher_v9'
Q=EVAL/NAME/'queue'


def reservation():
    initial=ready_time()
    slots=api('list','--start',initial.isoformat(),'--end',(initial+dt.timedelta(days=1)).isoformat())
    # Match the shortest useful duration to the remaining work.
    minutes=60 if (OUT/NAME/'complete.json').is_file() else 120
    for i in range(72):
        start=initial+dt.timedelta(minutes=20*i);end=start+dt.timedelta(minutes=minutes)
        if not any(r['status']=='active' and 2 in r['resource_ids'] and epoch(r['starts_at'])<end.timestamp() and epoch(r['ends_at'])>start.timestamp() for r in slots):
            break
    else:raise RuntimeError('No available contiguous slot in the next day')
    rid=str(uuid.uuid5(uuid.NAMESPACE_URL,'M3-natural-residual-'+start.isoformat()))
    packet=api('create','--resource','2','--start',start.isoformat(),'--minutes',minutes,'--share-count','1','--purpose',
               'Frozen-endpoint per-layer code KV residuals on two independent coding corpora, full HumanEval','--request-id',rid)
    slot=packet.get('reservation',{});assert slot.get('status')=='active' and slot.get('resource_ids')==[2] and slot.get('share_count')==1,packet
    store(Q/f"request-{slot['id']}.json",packet)
    print('Reserved',slot['id'],slot['starts_at'],slot['ends_at'],flush=True)
    return slot


def workers(slot,tag,commands):
    booking=slot['id'];end=epoch(slot['ends_at'])
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=GPU,HF_HUB_OFFLINE='1',HF_HUB_DISABLE_PROGRESS_BARS='1',OMP_NUM_THREADS='2',
             MKL_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false',PYTHONUNBUFFERED='1',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    procs=[]
    try:
        for i,cmd in enumerate(commands):
            with (Q/f'{booking}-{tag}-{i}.log').open('a') as log:
                procs.append(subprocess.Popen(cmd,stdout=log,stderr=log,env=env,start_new_session=True))
        store(Q/'preparation_status.json',dict(phase=tag,booking=booking,pids=[p.pid for p in procs]))
        while any(p.poll() is None for p in procs):
            time.sleep(10)
            if any(p.poll() not in (None,0) for p in procs):raise RuntimeError([p.poll() for p in procs])
            cur=api('show',booking)['reservation']
            if cur['status']!='active' or time.time()>end-85:break
    finally:halt(procs)


def consume(slot):
    booking=slot['id'];end=epoch(slot['ends_at'])
    while time.time()<epoch(slot['starts_at'])+1:
        time.sleep(min(12,max(.1,epoch(slot['starts_at'])+1-time.time())))
    decision=api('check',booking,'--node',133,'--linux-user','lewis')
    assert decision.get('ready') and decision['cuda_visible_devices']==GPU,decision
    train=OUT/NAME;scripts=ROOT/'scripts'
    if not (train/'trajectories_complete.json').exists():
        workers(slot,'trajectories',[[str(PY),str(scripts/'natural_code_trajectories.py'),'--deadline',str(end)]])
        if not (train/'trajectories_complete.json').exists():return
    tasks=json.loads((train/'contracts.json').read_text())['train']
    if len(list((train/'parent_train').glob('*.json')))!=len(tasks):
        workers(slot,'parent',[[str(PY),str(scripts/'collect_natural_parent.py'),'--shard',str(i),'--shards','3','--deadline',str(end)] for i in range(3)])
        if len(list((train/'parent_train').glob('*.json')))!=len(tasks):return
    subprocess.run([str(PY),str(scripts/'distill_natural_layer_residuals.py'),'prepare'],env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),check=True)
    if not (train/'complete.json').exists() and time.time()<end-400:
        subprocess.run([sys.executable,str(RUNNER),str(booking),NAME,'--train','--train-only'],check=True)
    if (train/'complete.json').exists() and time.time()<end-500:
        subprocess.run([sys.executable,str(RUNNER),str(booking),NAME,'--shards','3'],check=True)


def main():
    Q.mkdir(parents=True,exist_ok=True)
    lock=(Q/'conditional.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while score(PRE) is None:
        if any((score(n) or 0)>=68 for n in ('m3_paired_rule_distill_v6','m3_prefix_scale_v8','m3_mutation_distill_v7')):return
        time.sleep(8)
    if score(PRE)>=68:return
    while True:
        all_released=list((EVAL/'m3_mutation_distill_v7/followup_queue').glob('release-337.json'))
        if all_released or list((EVAL/PRE/'queue').glob('release-*.json')):break
        time.sleep(5)
    while score(NAME) is None:
        slot=reservation();bid=slot['id'];error=None
        try:consume(slot)
        except Exception as exc:error=exc
        live=api('show',bid)['reservation']
        if live['status']=='active':
            release=api('cancel',bid,'--if-version',live['version'],'--reason','Residual converter work complete or saved; GPU workers exited.')
            assert release['reservation']['status']=='cancelled'
            store(Q/f'release-{bid}.json',release)
        if error and time.time()<epoch(slot['ends_at'])-220:
            raise error
    store(Q/'conditional_status.json',dict(phase='finished',passed=score(NAME)))

if __name__=='__main__':main()
