"""Run or resume a portable-renderer benchmark within its active PRO 6000 lease."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

from run_distillation_booking import BASE, GPU, PY, api, epoch, halt, store


def slot_for(booking):
    slot=api('show',booking)['reservation']
    if slot['status']!='active' or slot['resource_ids']!=[2] or slot['share_count']!=1:
        raise RuntimeError(f'Exclusive lease {booking} is no longer active')
    return slot


def run(args):
    root=BASE/'SwaT-MathQA-Code'
    train=root/'outputs'/args.run
    out=root/'evaluations'/args.run
    queue=out/'queue';queue.mkdir(exist_ok=True,parents=True)
    lock=(queue/'test.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    slot=slot_for(args.booking)
    while time.time()<epoch(slot['starts_at'])+1:
        time.sleep(min(12,max(.2,epoch(slot['starts_at'])+1-time.time())))
        slot=slot_for(args.booking)
    ready=api('check',args.booking,'--node',133,'--linux-user','lewis')
    assert ready['ready'] and ready['cuda_visible_devices']==GPU
    store(queue/f'booking-{args.booking}.json',slot)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=GPU,HF_HUB_OFFLINE='1',HF_HUB_DISABLE_PROGRESS_BARS='1',
             OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false',
             PYTHONUNBUFFERED='1',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')

    def workers(phase,commands):
        procs=[]
        try:
            for j,cmd in enumerate(commands):
                with (queue/f'{args.booking}-{phase}-{j}.log').open('a') as log:
                    procs.append(subprocess.Popen(cmd,env=env,stdout=log,stderr=log,start_new_session=True))
            store(queue/'test-status.json',dict(booking=args.booking,phase=phase,pids=[p.pid for p in procs]))
            last_seen=time.time()
            end=epoch(slot['ends_at'])
            while any(p.poll() is None for p in procs):
                if any(p.poll() not in (0,None) for p in procs):raise RuntimeError([p.poll() for p in procs])
                if args.test_prefix and args.yield_to and len(list((root/'evaluations'/args.yield_to/'tasks').glob('*.json')))>=135:
                    return
                if args.train_only and args.yield_to and (train/'resume.pt').exists() and len(list((root/'evaluations'/args.yield_to/'tasks').glob('*.json')))>=128:
                    store(train/'yielded.json',dict(phase='resume_from_last_saved_step',booking=args.booking))
                    return
                if time.time()>end-45 or time.time()>last_seen+55:raise TimeoutError('Lease closing or no longer verifiable')
                time.sleep(min(12,max(.2,end-45-time.time())))
                try:
                    current=slot_for(args.booking)
                except (subprocess.TimeoutExpired,json.JSONDecodeError,OSError):
                    continue
                last_seen=time.time();end=epoch(current['ends_at'])
            if any(p.returncode!=0 for p in procs):raise RuntimeError([p.returncode for p in procs])
        finally:
            halt(procs)
    deadline=str(epoch(slot['ends_at']))
    cpu=dict(env,CUDA_VISIBLE_DEVICES='')
    if args.collect_only:
        script=str(Path(__file__).with_name('collect_code_feedback.py'))
        workers('feedback',[[str(PY),script,'collect','--shard',str(j),'--shards',str(args.shards),
                             '--deadline',deadline] for j in range(args.shards)])
        subprocess.run([str(PY),script,'summarize'],env=cpu,check=True)
        store(queue/'test-status.json',dict(phase='feedback_complete',booking=args.booking,pids=[]))
        return
    if args.train and not (train/'complete.json').exists():
        training_script={'m3_execution_feedback_v5':'distill_code_feedback.py',
                         'm3_mutation_distill_v7':'distill_mutation_feedback.py',
                         'm3_prefix_scale_v8':'distill_prefix_scales.py',
                         'm3_strong_code_teacher_v9':'distill_strong_code_teacher.py',
                         'm3_natural_code_distill_v10':'distill_natural_layer_residuals.py',
                         'm3_paired_rule_distill_v6':'distill_paired_code_rules.py',
                         'm3_layer_state_distill_v4':'distill_layer_state_renderer.py'}[args.run]
        cmd=[str(PY),str(Path(__file__).with_name(training_script)),'train','--deadline',deadline]
        if args.yield_to:
            cmd.extend(['--yield-to',str(root/'evaluations'/args.yield_to/'tasks')])
        workers('train',[cmd])
    if args.train_only:
        phase='trained' if (train/'complete.json').exists() else 'training_saved'
        if phase=='training_saved' and not (train/'yielded.json').exists():
            raise RuntimeError('Training did not produce a resumable checkpoint')
        store(queue/'test-status.json',dict(phase=phase,booking=args.booking,pids=[]))
        return
    selected=json.loads((train/'complete.json').read_text())
    script=str(Path(__file__).with_name('evaluate_selected_renderer.py'))
    limit=args.test_prefix or 164
    workers('test' if limit==164 else 'test-prefix',[[str(PY),script,'test',args.run,'--shard',str(j),'--shards',str(args.shards),
                     '--deadline',deadline,'--limit',str(limit)] for j in range(args.shards)])
    if limit<164:
        written=sum((out/'tasks'/f'{i}.json').is_file() for i in range(limit))
        if not args.yield_to:assert written==limit
        store(queue/'test-status.json',dict(phase='test_partial',booking=args.booking,pids=[],requested_prefix=limit,completed=written))
        return
    subprocess.run([str(PY),script,'report',args.run],env=cpu,check=True)
    store(queue/'test-status.json',dict(phase='finished',booking=args.booking,pids=[],selected_sha=selected['selected_sha']))
    if args.release:
        slot=slot_for(args.booking)
        receipt=api('cancel',args.booking,'--if-version',slot['version'],'--reason','Training and all 164 paired executions completed; GPU workers exited.')
        assert receipt['reservation']['status']=='cancelled'
        store(queue/f'release-{args.booking}.json',receipt)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('booking',type=int)
    p.add_argument('run',choices=('m3_layer_state_v3','m3_layer_state_distill_v4','m3_execution_feedback_v5','m3_paired_rule_distill_v6','m3_mutation_distill_v7','m3_prefix_scale_v8','m3_strong_code_teacher_v9','m3_natural_code_distill_v10'))
    p.add_argument('--shards',type=int,default=2)
    p.add_argument('--train',action='store_true')
    p.add_argument('--collect-only',action='store_true')
    p.add_argument('--train-only',action='store_true')
    p.add_argument('--yield-to',choices=('m3_layer_state_distill_v4','m3_paired_rule_distill_v6','m3_strong_code_teacher_v9'))
    p.add_argument('--test-prefix',type=int)
    p.add_argument('--release',action='store_true')
    args=p.parse_args()
    if args.train and args.run=='m3_layer_state_v3':p.error('Training requires a distillation run')
    if args.collect_only and (args.run!='m3_execution_feedback_v5' or args.train or args.release):
        p.error('Feedback-only mode runs on the reserved card alongside the existing study')
    if args.train_only and (args.run not in ('m3_execution_feedback_v5','m3_mutation_distill_v7','m3_strong_code_teacher_v9','m3_natural_code_distill_v10') or not args.train or args.release):
        p.error('Train-only mode requires a feedback training job under a shared reservation')
    if args.yield_to and not (args.train_only or args.test_prefix):p.error('An early yield requires a resumable job')
    if args.test_prefix is not None and (args.release or args.train or args.collect_only or not 1<=args.test_prefix<164):
        p.error('Partial evaluation uses a preselected prefix inside a shared lease')
    run(args)
