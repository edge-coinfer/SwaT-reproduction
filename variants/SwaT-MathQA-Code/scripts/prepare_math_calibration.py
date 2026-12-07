"""Freeze a model-independent sample of 25 training questions per subject and level."""
import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from run_pair import ROOT, atomic_json

DATA = ROOT / "data/math_calibration_v1"
REVISION = "21a5633873b6a120296cce3e2df9d5550074f4a3"
SEED = 44
SUBJECTS = ("prealgebra", "algebra")
LEVELS = (1, 2, 3)


def digest_bytes(value):
    return hashlib.sha256(value).hexdigest()


def question_key(question):
    return digest_bytes(" ".join(unicodedata.normalize("NFKC", question).casefold().split()).encode())


def boxed_gold(solution):
    start = solution.rfind(r"\boxed")
    if start < 0:
        return None
    match = re.match(r"\\boxed\s*\{\s*([+-]?[0-9]+)\s*\}", solution[start:])
    return int(match[1]) if match else None


def prepare():
    strata = defaultdict(list)
    files = {}
    seen = set()
    for subject in SUBJECTS:
        path = DATA / "source" / f"{subject}-train.parquet"
        files[subject] = dict(file_sha256=digest_bytes(path.read_bytes()),
                              url=f"https://huggingface.co/datasets/EleutherAI/hendrycks_math/resolve/{REVISION}/{subject}/train-00000-of-00001.parquet")
        for i, row in enumerate(pq.read_table(path).to_pylist()):
            level = int(row["level"].split()[-1])
            q = row["problem"].strip()
            gold = boxed_gold(row["solution"])
            if level not in LEVELS or gold is None or "[asy]" in q.lower():
                continue
            key = question_key(q)
            if key in seen:
                continue
            seen.add(key)
            strata[level,subject].append(dict(id=f"MATH/train/{subject}/{i}",level=level,subject=subject,
                                                question=q,question_key=key,gold=gold))
    for items in strata.values():
        items.sort(key=lambda r:digest_bytes(f"{SEED}|{r['id']}|{r['question_key']}".encode()))
        assert len(items) >= 25
    rows = [strata[level,subject][i] for i in range(25) for level in LEVELS for subject in SUBJECTS]
    assert len(set(r["question_key"] for r in rows))==len(rows)==150
    raw = "".join(json.dumps(row,ensure_ascii=False)+"\n" for row in rows)
    sample = DATA / "calibration_holdout.jsonl"
    if sample.exists() and sample.read_text()!=raw:
        raise RuntimeError("Existing calibration sample differs")
    sample.write_text(raw)
    atomic_json(DATA / "manifest.json", dict(repository="EleutherAI/hendrycks_math", revision=REVISION,
        source_split="train", files=files,seed=SEED,sample_sha256=digest_bytes(raw.encode()),
        sampling="First 25 unique eligible normalized questions per stratum, sorted by SHA256(seed|source row ID|question key).",
        stratum_sizes={f"L{level}/{subject}":len(strata[level,subject]) for level in LEVELS for subject in SUBJECTS},
        holdout_in_future_MATH_training=[r["question_key"] for r in rows]))
    print("Frozen",len(rows),"calibration questions",digest_bytes(raw.encode()))


if __name__=="__main__":
    prepare()
