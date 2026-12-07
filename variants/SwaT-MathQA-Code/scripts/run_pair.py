#!/usr/bin/env python3
"""Retrain one SwaT Phase-2 renderer with balanced math/QA/code batches."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path("/mnt/hd2/lewis/SwaT-MathQA-Code")
SOURCE = Path("/mnt/hd2/lewis/ReproductionGitRepositories/SwaT-Reproduction")
ASSETS = Path("/mnt/hd2/lewis/SwaTReproduction")
CODE_ROOT = Path("/mnt/hd2/lewis/SwaT-Code")
PYTHON = ASSETS / "env3.10/bin/python"
TRAINER = SOURCE / "multiagent/train/train_cache_renderer.py"
PAIRS = {
    "M1": "m1_qwen3_0.6b_to_qwen3_1.7b",
    "M2": "m2_qwen3_0.6b_to_qwen3_4b",
    "M3": "m3_qwen3_4b_to_qwen3_0.6b",
}
QA_DATASETS = ["hotpotqa+limit=2500:train", "arc-c:train"]
CODE_DATASETS = [
    CODE_ROOT / "data/mbpp_train_python_traces.jsonl",
    CODE_ROOT / "data/codealpaca_python_7500_traces.jsonl",
]


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def checkpoint_step(path: Path) -> int:
    match = re.search(r"checkpoint-(\d+)$", path.name)
    return int(match.group(1)) if match else -1


def latest_checkpoint(output: Path) -> Path | None:
    candidates = [
        path
        for path in output.glob("*checkpoint-*")
        if checkpoint_step(path) >= 0 and (path / "renderer.pt").is_file()
    ]
    return max(candidates, key=checkpoint_step) if candidates else None


def flags(values: dict) -> list[str]:
    result: list[str] = []
    for name, value in values.items():
        if value is None or value is False:
            continue
        result.append("--" + name.replace("_", "-"))
        if value is True:
            continue
        if isinstance(value, list):
            result.extend(str(item) for item in value)
        else:
            result.append(str(value))
    return result


def status(pair: str, state: str, **extra) -> None:
    atomic_json(
        ROOT / "status" / f"{pair}.json",
        {"pair": pair, "state": state, "updated_unix": time.time(), **extra},
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("pair", choices=sorted(PAIRS))
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()

    pair_name = PAIRS[args.pair]
    original_pair = ASSETS / "outputs/subproblem4_original_recipe" / pair_name
    original_args_path = original_pair / "stage2/args.json"
    original_args = json.loads(original_args_path.read_text(encoding="utf-8"))
    math_dataset = original_pair / "traces/gsm8k_train_clean.jsonl"
    datasets = [
        str(math_dataset),
        *QA_DATASETS,
        *(str(path) for path in CODE_DATASETS),
    ]
    categories = ["math", "qa", "qa", "code", "code"]
    output = ROOT / "outputs" / pair_name / "stage2_balanced_mqc"
    max_steps = 24_000
    final_checkpoint = output / f"exit-checkpoint-{max_steps}"
    initial_checkpoint = original_pair / "stage1/exit-checkpoint-5000"

    for required in [math_dataset, *(Path(path) for path in CODE_DATASETS), initial_checkpoint / "renderer.pt"]:
        if not required.is_file():
            raise FileNotFoundError(required)

    train_args = dict(original_args)
    train_args.update(
        {
            "datasets": datasets,
            "dataset_categories": categories,
            "category_sampler_start": 0,
            "output_dir": str(output),
            "init_weights_from": str(initial_checkpoint),
            "resume_from": None,
            "max_length": 3738,
            "max_trace_length": 1749,
            "preflight_max_receiver_tokens": 3798,
            "epochs": 1,
            "max_steps": max_steps,
            "save_every": 4000,
            "dense_batch_fraction": 0.0,
            "dense_datasets": None,
            "ce_batch_fraction": 1.0,
            "phase_schedule": "mixed",
            "downstream_eval_every": 0,
            "downstream_eval_datasets": None,
            "oom_preflight": True,
        }
    )

    resume = latest_checkpoint(output)
    if resume is not None and checkpoint_step(resume) < max_steps:
        resume_step = checkpoint_step(resume)
        train_args["resume_from"] = str(resume)
        train_args["init_weights_from"] = None
        train_args["category_sampler_start"] = resume_step

    recipe = {
        "schema": "swat-balanced-math-qa-code-v1",
        "pair": args.pair,
        "pair_name": pair_name,
        "design": "Full Phase-2 CE retrain from original Phase-1 with exact 1:1:1 category-balanced draws",
        "initial_checkpoint": str(initial_checkpoint),
        "original_stage2_args": str(original_args_path),
        "categories": {
            "math": [str(math_dataset)],
            "qa": QA_DATASETS,
            "code": [str(path) for path in CODE_DATASETS],
        },
        "target_updates": {"math": 8000, "qa": 8000, "code": 8000},
        "total_steps": max_steps,
        "dense_text_objective": {
            "enabled": False,
            "reason": "The original 4096-token dense backward does not fit on a 24 GiB RTX 3090 and is outside the requested three supervised categories",
        },
        "sequence_audit_bounds": {
            "max_source_tokens": 3738,
            "max_trace_tokens": 1749,
            "max_receiver_context_plus_decode_tokens": 3798,
            "truncates_selected_pool": False,
            "basis": str(CODE_ROOT / "manifests/receiver_length_audit.json"),
        },
        "training_args": train_args,
    }
    atomic_json(ROOT / "configs" / f"{args.pair}_recipe.json", recipe)
    if args.prepare_only:
        print(json.dumps(recipe, ensure_ascii=False, indent=2))
        return

    if not (final_checkpoint / "renderer.pt").is_file():
        status(
            args.pair,
            "training",
            output=str(output),
            initialized_from=str(initial_checkpoint),
            resumed_from=str(resume) if resume else None,
            target_steps=max_steps,
        )
        subprocess.run(
            [str(PYTHON), "-u", str(TRAINER), *flags(train_args)],
            cwd=SOURCE,
            env=os.environ.copy(),
            check=True,
        )
    status(
        args.pair,
        "training_complete",
        checkpoint=str(final_checkpoint / "renderer.pt"),
        target_steps=max_steps,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        pair = next((item for item in sys.argv[1:] if item in PAIRS), "unknown")
        status(pair, "failed", error=f"{type(error).__name__}: {error}")
        raise

