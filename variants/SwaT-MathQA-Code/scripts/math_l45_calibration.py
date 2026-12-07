"""Freeze and evaluate the L4/L5 extension with the unchanged L1–3 inference code."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import prepare_math_calibration as sample
from run_pair import ROOT, atomic_json

DATA = ROOT / "data/math_l45_v1"
OUT = ROOT / "evaluations/m3_math_l45_v1"
SAMPLE = DATA / "calibration_holdout.jsonl"
LEVELS = (4, 5)
SUBJECTS = sample.SUBJECTS
N_PER_STRATUM = 100
WORKERS = 2
OLD_OUT = ROOT / "evaluations/m3_math_calibration_v1"


def read(path):
    return json.loads(path.read_text())


def rows():
    return [json.loads(line) for line in SAMPLE.read_text().splitlines()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(path, payload):
    if path.exists():
        if read(path) != payload:
            raise ValueError(f"Attempt to change a frozen manifest: {path}")
    else:
        atomic_json(path, payload)


def prepare():
    original = read(sample.DATA / "manifest.json")
    held = sample.DATA / "calibration_holdout.jsonl"
    assert sha(held) == original["sample_sha256"]
    seen = {json.loads(x)["question_key"] for x in held.read_text().splitlines()}
    strata = defaultdict(list)
    for subject in SUBJECTS:
        path = sample.DATA / "source" / f"{subject}-train.parquet"
        assert sha(path) == original["files"][subject]["file_sha256"]
        for index, row in enumerate(sample.pq.read_table(path).to_pylist()):
            level = int(row["level"].split()[-1])
            question = row["problem"].strip()
            gold = sample.boxed_gold(row["solution"])
            if level not in LEVELS or gold is None or "[asy]" in question.lower():
                continue
            key = sample.question_key(question)
            if key in seen:
                continue
            seen.add(key)
            strata[level, subject].append(dict(id=f"MATH/train/{subject}/{index}", level=level,
                                                subject=subject, question=question, question_key=key, gold=gold))
    for group in strata.values():
        assert len(group) >= N_PER_STRATUM
        group.sort(key=lambda r:sample.digest_bytes(f"{sample.SEED}|{r['id']}|{r['question_key']}".encode()))
    questions = [strata[level, subject][i] for i in range(N_PER_STRATUM) for level in LEVELS for subject in SUBJECTS]
    assert len(set(r["question_key"] for r in questions)) == len(questions) == 400
    raw = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in questions)
    DATA.mkdir(parents=True, exist_ok=True)
    if SAMPLE.exists():
        assert SAMPLE.read_text() == raw
    else:
        SAMPLE.write_text(raw)
    freeze(DATA / "manifest.json", dict(repository=original["repository"], revision=original["revision"],
           source_split="train", sources=original["files"], seed=sample.SEED, sample_sha256=sha(SAMPLE),
           eligible={f"L{k[0]}/{k[1]}":len(v) for k,v in strata.items()}, per_stratum=N_PER_STRATUM,
           selection="First 100 per stratum ordered by SHA256(seed|id|normalized question hash); no model outputs used.",
           exclusion_sample=original["sample_sha256"], heldout_for_future_training=True))
    old_config = read(OLD_OUT / "config.json")
    cfg = dict(old_config)
    cfg["signature_inputs"] = dict(cfg["signature_inputs"], sample_sha256=sha(SAMPLE), extension_sha256=sha(Path(__file__)))
    cfg["whole_batch_workers"] = WORKERS
    cfg["paired_reference_difference_pp"] = -100*32/164
    cfg["review"] = "Original integer extractor and separate blinded review of explicit integer answers in unparsed EOS outputs."
    freeze(OUT / "config.json", cfg)


def shard_indices(shard, n):
    batch = read(OUT / "config.json")["batch"]
    return [i for i in range(n) if i // batch % WORKERS == shard]


def shard_dir(shard):
    return OUT / f"shard_{shard}"


def evaluate(shard):
    import evaluate_math_calibration as runner
    import math_calibration_metrics as metrics
    from evaluate_aime_direct_4b import sha as signature
    base = runner.base
    cfg = read(OUT / "config.json")
    sig = cfg["signature_inputs"]
    for path,key in ((Path(__file__),"extension_sha256"),(Path(runner.__file__),"script_sha256"),
                     (Path(metrics.__file__),"scorer_sha256"),(Path(base.__file__),"reference_evaluator"),
                     (Path(base.swat.__file__),"swat_source_sha256"),(base.CONFIG/"prompts.json","prompts_sha256"),
                     (SAMPLE,"sample_sha256")):
        assert sha(path) == sig[key], path
    assert [str(base.OLD), base.OLD.stat().st_size, base.OLD.stat().st_mtime_ns] == sig["checkpoint"]
    assert (base.SENDER_LIMIT,base.RECEIVER_LIMIT,runner.BATCH) == (cfg["sender_limit"],cfg["receiver_limit"],cfg["batch"])
    tasks = rows()
    assert Counter((r["level"],r["subject"]) for r in tasks) == {(l,s):N_PER_STRATUM for l in LEVELS for s in SUBJECTS}
    indices = shard_indices(shard, len(tasks))
    tasks = [tasks[i] for i in indices]
    paths = [Path(base.ARGS[k]) for k in ("sender_model","receiver_model")]
    assert list(map(str,paths)) == sig["models"]
    toks = [base.h.load_tokenizer(p) for p in paths]
    for tok in toks:
        tok.padding_side = "left"
    inputs = [base.inputs(row) for row in tasks]
    for row,(t2t,solver) in zip(tasks,inputs):
        assert row["question"] in solver[-1]["content"] and row["question"] in t2t["sender_messages"][-1]["content"]
        assert t2t["receiver_prefix_messages"][-1]["content"] == base.TASK["p0"]
        assert all(len(base.render(tok,solver)["input_token_ids"]) < 8192 for tok in toks)
    metrics.check_extractor()
    runner.OUT = shard_dir(shard)
    runner.OUT.mkdir(parents=True,exist_ok=True)
    freeze(runner.OUT / "global_indices.json", indices)
    runner.evaluate(tasks,inputs,paths,toks,signature(cfg))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare",action="store_true")
    group.add_argument("--shard",type=int,choices=range(WORKERS))
    args = parser.parse_args()
    if args.prepare:
        prepare()
    else:
        evaluate(args.shard)
