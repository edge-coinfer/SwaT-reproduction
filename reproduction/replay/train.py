"""Rerun the stored recipes into a new output directory."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

WORK=Path('/mnt/hd2/lewis')
MQ=WORK/'SwaT-MathQA-Code'
DEST=Path('/output')
spec=json.loads((DEST/'request.json').read_text())
sys.path.insert(0,str(MQ/'scripts'))

def classic():
    from run_pair import flags, PAIRS
    key,pair=spec['method'],spec['model']
    name=PAIRS[pair]
    if key=='original':
        stage=spec['stage']
        path=WORK/'SwaTReproduction/outputs/subproblem4_original_recipe'/name/stage/'args.json'
    elif key=='aime':
        path=MQ/'outputs/m3_aime_p4_v1/recipe.json'
    else:
        project=MQ if key=='balanced' else WORK/'SwaT-Code'
        path=project/'configs'/f'{pair}_recipe.json'
    source=WORK/('ReproductionGitRepositories/SwaT-Reproduction' if key in ('balanced','aime') else 'SwaTReproduction')
    raw=json.loads(path.read_text());cfg=dict(raw.get('training_args',raw))
    cfg.update(output_dir=str(DEST/'checkpoints'),resume_from=None)
    # The archived run's initializer is part of the recipe; this is a fresh run.
    if cfg.get('init_weights_from'):
        init=Path(cfg['init_weights_from'])
        if not (init.is_file() or (init/'renderer.pt').is_file()):raise FileNotFoundError(init)
    for data in cfg['datasets']:
        if data.startswith('/') and not Path(data).is_file():raise FileNotFoundError(data)
    command=[sys.executable,str(source/'multiagent/train/train_cache_renderer.py'),*flags(cfg)]
    (DEST/'training_args.json').write_text(json.dumps(cfg,indent=2)+'\n')
    if not spec['prepare_only']:
        (DEST/'checkpoints').mkdir()
        env=dict(os.environ,PYTHONPATH=str(source),HF_DATASETS_CACHE=str(WORK/'SwaTReproduction/datasets/hf_datasets'))
        subprocess.run(command,check=True,env=env,cwd=source)

def strong_teacher():
    import torch
    import distill_strong_code_teacher as trainer
    import distill_native_receiver as first
    import collect_code_feedback as feedback
    from distill_native_receiver import ev, h, flow, read
    dataset=trainer.OUT
    protocol=read(dataset/'protocol.json')
    if ev.sha(trainer.PARENT)!=protocol['parent_sha']:
        raise ValueError('父转换器与配方不匹配')
    shutil.copy2(dataset/'protocol.json',DEST/'protocol.json')
    shutil.copytree(dataset/'teacher',DEST/'teacher')
    val=WORK/'SwaT-MathQA-Code/outputs/m3_mutation_distill_v7/validation_sender'
    assert len(list(val.glob('*.pt')))==70
    if spec['prepare_only']:return
    def models():
        # The archived constructor pins the reservation owner's UUID. Provision the
        # same frozen endpoints on the caller's selected device instead.
        m=first.Models.__new__(first.Models)
        m.spec=read(first.TRAIN/'protocol.json')
        if m.spec['source_sha']!=ev.sha(Path(first.__file__)):raise ValueError('首轮训练源码校验失败')
        m.signature=flow.digest(m.spec);m.tok=h.load_tokenizer(ev.MODELS/'Qwen3-0.6B')
        m.sender=h.load_model(ev.MODELS/'Qwen3-4B',torch.bfloat16,'cuda')
        m.receiver=h.load_model(ev.MODELS/'Qwen3-0.6B',torch.bfloat16,'cuda')
        m.net,payload=h.load_renderer_checkpoint(trainer.PARENT,'cuda')
        assert m.net.token_alignment=='native' and payload['step']==1600
        m.frozen=tuple(p for model in (m.sender,m.receiver) for p in model.parameters())
        m.versions=tuple(p._version for p in m.frozen);m.verify_frozen()
        m.ends=ev.stop_ids(m.receiver);m.probe=ev.isolation_probe()
        return m
    if not torch.cuda.is_bf16_supported():raise RuntimeError('此配方使用支持 BF16 的 CUDA 卡。')
    feedback.models=models
    trainer.OUT=DEST
    trainer.train(float('inf'),None)

if __name__=='__main__':
    if spec['method']=='v9':strong_teacher()
    else:classic()
