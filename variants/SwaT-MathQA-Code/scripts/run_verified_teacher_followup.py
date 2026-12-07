"""Run the stronger offline teacher only if completed earlier candidates miss the project target."""
import datetime as dt
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from run_code_accuracy_followups import QUEUE as PREVIOUS, EDIT, SCALE, PAIRED, EVAL, OUT, ROOT, RUNNER, get, score, ready_time
from run_distillation_booking import PY, GPU, api, epoch, store, halt

NAME='m3_strong_code_teacher_v9'
Q=EVAL/NAME/'queue'


def main():
    while True:
        if any((score(n) or 0)>=68 for n in (PAIRED,SCALE,EDIT)):
            return
        status=PREVIOUS/'status.json'
        if status.exists() and get(status).get('phase')=='finished':
            break
        time.sleep(10)
    assert all(score(n) is not None and score(n)<68 for n in (PAIRED,SCALE,EDIT))
    if score(NAME) is not None:return
    Q.mkdir(parents=True,exist_ok=True)
    initial=ready_time()
    slots=api('list','--start',initial.isoformat(),'--end',(initial+dt.timedelta(days=1)).isoformat())
    for n in range(72):
        start=initial+dt.timedelta(minutes=20*n);end=start+dt.timedelta(minutes=120)
        if not any(x['status']=='active' and 2 in x['resource_ids'] and epoch(x['starts_at'])<end.timestamp() and epoch(x['ends_at'])>start.timestamp() for x in slots):break
    else:raise RuntimeError('No available 120-minute slot')
    token=str(uuid.uuid5(uuid.NAMESPACE_URL,'m3-verified-strong-code-teacher-'+start.isoformat()))
    packet=api('create','--resource','2','--start',start.isoformat(),'--minutes',120,'--share-count','1','--purpose','Frozen 4B executable teacher distillation into KV converter and full HumanEval','--request-id',token)
    slot=packet.get('reservation',{});assert slot.get('resource_ids')==[2] and slot.get('status')=='active' and slot.get('share_count')==1,packet
    booking=slot['id'];store(Q/f'request-{booking}.json',packet)
    print('Reserved',booking,slot['starts_at'],slot['ends_at'],flush=True)
    while time.time()<epoch(slot['starts_at'])+1:
        time.sleep(min(10,max(.1,epoch(slot['starts_at'])+1-time.time())))
    ready=api('check',booking,'--node',133,'--linux-user','lewis')
    assert ready.get('ready') and ready['cuda_visible_devices']==GPU,ready
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=GPU,HF_HUB_OFFLINE='1',HF_HUB_DISABLE_PROGRESS_BARS='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false',PYTHONUNBUFFERED='1',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    cpu=dict(env,CUDA_VISIBLE_DEVICES='')
    worker=ROOT/'scripts/collect_strong_code_teacher.py'
    end=epoch(slot['ends_at'])
    if not (OUT/NAME/'teacher_summary.json').exists():
        with (Q/f'{booking}-labels.log').open('a') as log:
            p=subprocess.Popen([str(PY),str(worker),'collect','--deadline',str(end)],env=env,stdout=log,stderr=log,start_new_session=True)
        try:
            store(Q/'label-status.json',dict(booking=booking,phase='collect',pids=[p.pid]))
            while p.poll() is None:
                time.sleep(10)
                if api('show',booking)['reservation']['status']!='active' or time.time()>end-100:raise RuntimeError('Lease closing')
            if p.returncode:raise RuntimeError(p.returncode)
        finally:halt([p])
        subprocess.run([str(PY),str(worker),'report'],env=cpu,check=True)
        store(Q/'label-status.json',dict(booking=booking,phase='finished',pids=[]))
    subprocess.run([str(PY),str(ROOT/'scripts/distill_strong_code_teacher.py'),'prepare'],env=cpu,check=True)
    os.execv(sys.executable,[sys.executable,str(RUNNER),str(booking),NAME,'--train','--shards','3','--release'])

if __name__=='__main__':
    main()
