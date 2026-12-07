"""Full M3 Phase 2 with historical AIME added to the existing math category."""
import hashlib
import json
import os
import subprocess
import zipfile
from pathlib import Path

from run_pair import ASSETS, PAIRS, PYTHON, ROOT, SOURCE, TRAINER, atomic_json, checkpoint_step, flags

DATA = ROOT/"data/aime_v1"
OUT = ROOT/"outputs/m3_aime_p4_v1"
EVAL = ROOT/"evaluations/m3_aime_p4_v1"
ORIGINAL = ROOT/"outputs"/PAIRS["M3"]/"stage2_balanced_mqc"
TOTAL = 24000
FINAL = OUT/f"exit-checkpoint-{TOTAL}"/"renderer.pt"


def checkpoint_ok(p):
    if not p.is_file() or p.stat().st_size<100_000_000:
        return False
    try:
        with zipfile.ZipFile(p) as archive:
            return any(n.endswith("/data.pkl") for n in archive.namelist())
    except zipfile.BadZipFile:
        return False


def main():
    import torch
    if "RTX PRO 6000" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Unexpected GPU")
    manifest=json.loads((DATA/"manifest.json").read_text())
    assert hashlib.sha256((DATA/"train.jsonl").read_bytes()).hexdigest()==manifest["sha256"]["train.jsonl"]
    cfg=json.loads((ORIGINAL/"args.json").read_text())
    cfg["datasets"].insert(1,str(DATA/"train.jsonl"))
    cfg["dataset_categories"].insert(1,"math")
    cfg.update(output_dir=str(OUT),save_every=1000)
    OUT.mkdir(parents=True,exist_ok=True)
    atomic_json(OUT/"recipe.json",dict(training_args=cfg,data=manifest["sha256"]["train.jsonl"]))
    if not checkpoint_ok(FINAL):
        saved=sorted(OUT.glob("*checkpoint-*"),key=checkpoint_step,reverse=True)
        resume=next((p for p in saved if checkpoint_ok(p/"renderer.pt")),None)
        if resume:
            cfg.update(resume_from=str(resume),init_weights_from=None,category_sampler_start=checkpoint_step(resume))
        env=dict(os.environ,PYTHONPATH=str(SOURCE),MULTIKV_DATASETS_ROOT=str(ASSETS/"datasets"),
                 MULTIKV_MODELS_ROOT=str(ASSETS/"models"),MULTIKV_SCRATCH_ROOT=str(ROOT/"scratch"),
                 HF_HOME=str(ROOT/"cache/huggingface"),TMPDIR=str(ROOT/"tmp"),TRANSFORMERS_OFFLINE="1")
        subprocess.run([PYTHON,"-u",TRAINER,*flags(cfg)],cwd=SOURCE,env=env,check=True)
    if not checkpoint_ok(FINAL):
        raise RuntimeError("Final checkpoint missing")
    atomic_json(OUT/"completed.json",dict(step=TOTAL,checkpoint=str(FINAL),train_sha256=manifest["sha256"]["train.jsonl"]))


if __name__=="__main__":
    main()
