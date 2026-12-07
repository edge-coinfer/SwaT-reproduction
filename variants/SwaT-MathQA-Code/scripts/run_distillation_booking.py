"""Run the renderer-only experiment within one exclusive PRO 6000 reservation."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

BASE=Path(__file__).resolve().parents[2]
TRAIN=BASE/'SwaT-MathQA-Code/outputs/m3_native_kv_distill_v1'
EVAL=BASE/'SwaT-MathQA-Code/evaluations/m3_native_kv_distill_v1'
WORKER=Path(__file__).with_name('distill_native_receiver.py')
PY=BASE/'SwaTReproduction/env3.10/bin/python'
GPU='GPU-df73fd69-fe53-fbe1-54eb-d824ebe66761'


def api(*args):
    command=[sys.executable,str(BASE/'gpu-reserve.py'),*map(str,args)]
    result=subprocess.run(command,text=True,capture_output=True,timeout=15)
    data=json.loads(result.stdout)
    return data


def epoch(value):
    return datetime.datetime.fromisoformat(value).timestamp()


def store(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


def halt(processes):
    for proc in processes:
        if proc.poll() is None:
            os.killpg(proc.pid,signal.SIGTERM)
    for proc in processes:
        try:proc.wait(10)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGKILL);proc.wait()


def run(booking,stage):
    queue=EVAL/'queue';queue.mkdir(parents=True,exist_ok=True)
    lock=(queue/'worker.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    slot=api('show',booking)['reservation']
    assert slot['resource_ids']==[2] and slot['share_count']==1 and slot['status']=='active'
    store(queue/f'booking-{booking}.json',slot)
    while time.time()<epoch(slot['starts_at'])+1:
        time.sleep(max(.1,min(15,epoch(slot['starts_at'])+1-time.time())))
    ready=api('check',booking,'--node',133,'--linux-user','lewis')
    if not ready.get('ready'):raise RuntimeError(ready)
    env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=GPU,OMP_NUM_THREADS='3',
             MKL_NUM_THREADS='3',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',
             PYTHONUNBUFFERED='1',HF_HUB_DISABLE_PROGRESS_BARS='1',TOKENIZERS_PARALLELISM='false',
             PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    phases=[('train',1),('test',3)]
    if stage==2:phases.insert(0,('trajectories',1))
    for mode,shards in phases:
        if mode=='train' and (TRAIN/'complete.json').exists():continue
        end=epoch(slot['ends_at'])
        processes=[]
        try:
            for shard in range(shards):
                cmd=[str(PY),str(WORKER),mode,'--deadline',str(end),'--shard',str(shard),'--shards',str(shards)]
                if mode=='trajectories':
                    cmd=[str(PY),str(WORKER.with_name('docstring_trajectories.py')),'--deadline',str(end)]
                with (queue/f'{booking}-{mode}-{shard}.log').open('a') as log:
                    processes.append(subprocess.Popen(cmd,cwd=BASE,env=env,start_new_session=True,stdout=log,stderr=subprocess.STDOUT))
            store(queue/'status.json',dict(booking=booking,phase=mode,pids=[p.pid for p in processes],end=end))
            while any(p.poll() is None for p in processes):
                if any(p.poll() not in (None,0) for p in processes):
                    raise RuntimeError([(p.pid,p.poll()) for p in processes])
                if time.time()>=end-35:
                    raise TimeoutError('Stop before reservation expiry')
                time.sleep(min(20,max(0.2,end-35-time.time())))
                state=api('show',booking)['reservation']
                if state['status']!='active':raise RuntimeError('Reservation no longer active')
                end=epoch(state['ends_at'])
            if any(p.returncode!=0 for p in processes):raise RuntimeError([p.returncode for p in processes])
        finally:
            halt(processes)
    # Release only after verifying every test output exists and the tracked workers are gone.
    rows=[json.loads((EVAL/'tasks'/f'{i}.json').read_text()) for i in range(164)]
    step=json.loads((TRAIN/'complete.json').read_text())['selection']['step']
    assert all(r['step']==step and r['task_id']==f'HumanEval/{i}' and r['student']['execution']['pass@1'] in (0,1) for i,r in enumerate(rows))
    slot=api('show',booking)['reservation']
    released=api('cancel',booking,'--if-version',slot['version'],'--reason','Renderer training and 164/164 HumanEval executions complete; GPU workers exited.')
    assert released['reservation']['status']=='cancelled'
    store(queue/f'release-{booking}.json',released)
    store(queue/'status.json',dict(booking=booking,phase='finished',pids=[],step=step))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('booking',type=int)
    p.add_argument('--stage',type=int,choices=(1,2),default=1)
    args=p.parse_args()
    if args.stage==2:
        TRAIN=BASE/'SwaT-MathQA-Code/outputs/m3_docstring_distill_v2'
        EVAL=BASE/'SwaT-MathQA-Code/evaluations/m3_docstring_distill_v2'
        WORKER=WORKER.with_name('distill_code_contracts.py')
    run(args.booking,args.stage)
