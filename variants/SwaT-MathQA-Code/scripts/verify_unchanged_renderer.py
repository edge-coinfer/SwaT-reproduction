"""Attribute an exact, independently evaluated parent score only when all inference tensors and settings match."""
import argparse
from pathlib import Path
import torch
import distill_native_receiver as first
from distill_native_receiver import ev, h, read, write

def verify(name):
    out=h.ROOT/'outputs'/name;tested=h.ROOT/'evaluations'/name
    complete=read(out/'complete.json');spec=read(out/'protocol.json')
    assert complete['selection']['step']==0 and name=='m3_mutation_distill_v7'
    parent=h.ROOT/'outputs'/spec['parent_run']
    a,b=[torch.load(p/'selected/renderer.pt',map_location='cpu',mmap=True,weights_only=False) for p in (out,parent)]
    for k in ('sender_model','receiver_model','position_mode','no_sender_memory','token_alignment','renderer_config','args'):
        assert a[k]==b[k],k
    x,y=a['renderer_state_dict'],b['renderer_state_dict']
    assert x.keys()==y.keys() and all(x[k].dtype==y[k].dtype and torch.equal(x[k],y[k]) for k in x)
    src=h.ROOT/'evaluations'/parent.name/'tasks'
    names=[src/f'{n}.json' for n in range(164)]
    records=[read(p) for p in names]
    assert all(r['task_id']==f'HumanEval/{i}' for i,r in enumerate(records))
    passed=sum(r['student']['execution']['pass@1'] for r in records)
    assert passed==64 and ev.sha(parent/'selected/renderer.pt')==spec['parent_sha']
    dest=out/'selected/renderer.pt';assert complete['selected_sha']==ev.sha(dest)
    write(tested/'identical_parent.json',dict(parent_run=parent.name,parent_sha=spec['parent_sha'],selected_sha=complete['selected_sha'],
                                              identical_renderer_tensors=len(x),parent_tasks=len(records),parent_passed=passed,
                                              parent_task_folder=str(src),selected_step=0,validation_controls=complete['controls'],
                                              scoring='The selected parameter tensors and inference configuration match exactly. The reported number comes from the existing 164 parent executions.'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run');verify(p.parse_args().run)
