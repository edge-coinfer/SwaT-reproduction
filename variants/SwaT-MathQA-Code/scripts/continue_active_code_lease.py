"""Adopt the current selected-renderer worker and keep its lease for any still-needed verified candidate."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

from run_code_accuracy_followups import ROOT,EVAL,OUT,QUEUE,RUNNER,SCALE,EDIT,PAIRED,get,score,identical_edit_parent,run_phase
from run_distillation_booking import api,epoch,store,PY

STRONG='m3_strong_code_teacher_v9'
NATURAL='m3_natural_code_distill_v10'


def live(pid):
    f=Path(f'/proc/{pid}/stat')
    return f.exists() and f.read_text().rsplit(')',1)[1].split()[0]!='Z'


def main(booking,adopted,pid):
    lock=(QUEUE/'followup.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX)
    slot=api('show',booking)['reservation']
    assert slot['share_count']==1 and slot['resource_ids']==[2] and slot['status']=='active'
    end=epoch(slot['ends_at'])
    store(QUEUE/f'adopted-{booking}-{adopted}.json',dict(booking=booking,run=adopted,worker_pid=pid))
    # A previous coordinator started this worker without --release. Wait for all its GPU children.
    while live(pid):
        time.sleep(3)
    if adopted==SCALE and score(SCALE) is None:
        run_phase(booking,SCALE,'--shards','3')
    if adopted==STRONG and score(STRONG) is None:
        run_phase(booking,STRONG,'--shards','3')
    if score(EDIT) is None and (score(SCALE) or 0)<68 and time.time()<end-240:
        if not (OUT/EDIT/'complete.json').exists():
            run_phase(booking,EDIT,'--train','--train-only')
        if (OUT/EDIT/'complete.json').exists() and not identical_edit_parent() and score(EDIT) is None:
            run_phase(booking,EDIT,'--shards','3')
    previous=[score(n) for n in (PAIRED,SCALE,EDIT)]
    if all(v is not None and v<68 for v in previous) and score(STRONG) is None and time.time()<end-800:
        assert (OUT/STRONG/'teacher_summary.json').exists()
        subprocess.run([str(PY),str(ROOT/'scripts/distill_strong_code_teacher.py'),'prepare'],check=True,
                       env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2'))
        if not (OUT/STRONG/'complete.json').exists():
            run_phase(booking,STRONG,'--train','--train-only')
        if (OUT/STRONG/'complete.json').exists() and time.time()<end-900:
            run_phase(booking,STRONG,'--shards','3')
    strong_score=score(STRONG)
    if strong_score is not None and strong_score<68 and score(NATURAL) is None and time.time()<end-590:
        from run_natural_residual_followup import consume
        store(QUEUE/'status.json',dict(booking=booking,run=NATURAL,phase='continue_inside_existing_lease'))
        try:
            consume(api('show',booking)['reservation'])
        except (RuntimeError,subprocess.CalledProcessError):
            if time.time()<end-220:
                raise
    slot=api('show',booking)['reservation']
    if slot['status']=='active':
        receipt=api('cancel',booking,'--if-version',slot['version'],'--reason','All needed selected candidates finished or saved for continuation. All GPU workers exited.')
        assert receipt['reservation']['status']=='cancelled'
        store(QUEUE/f'release-{booking}.json',receipt)
    store(QUEUE/'status.json',dict(phase='finished',booking=booking,scores={n:score(n) for n in (PAIRED,SCALE,EDIT,STRONG,NATURAL)}))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('booking',type=int);p.add_argument('run',choices=(SCALE,EDIT,STRONG));p.add_argument('worker_pid',type=int)
    a=p.parse_args();main(a.booking,a.run,a.worker_pid)
