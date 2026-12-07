"""Freeze historical AIME supervision and four held-out exam years for M3."""
import csv
import hashlib
import json
import os
import re
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer

from run_pair import ASSETS, ROOT, SOURCE, atomic_json

os.environ.setdefault("MULTIKV_DATASETS_ROOT", str(ASSETS/"datasets"))
sys.path.insert(0, str(SOURCE))
from multiagent.dataset.math_dataset import numeric_messages
from multiagent.dataset.c2c import chat_prompt_ids, generation_prompt_ids

DATA = ROOT / "data/aime_v1"
SRC = DATA / "source"
MODEL = ASSETS / "models/qwen/Qwen3-0.6B"


def clean(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())


def dump(path, rows):
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    tmp.replace(path)


def main():
    historic = list(csv.DictReader(next(SRC.glob("gneubig_*.csv")).open()))
    solutions = pq.read_table(next(SRC.glob("hxlhassam_*.parquet"))).to_pylist()
    solved = {(int(x["Year"]), x["Type"].split("_")[-1], int(x["Problem"].split()[-1])):x for x in solutions}
    test = []
    for x in pq.read_table(next(SRC.glob("aimo_*.parquet"))).to_pylist():
        year, part, number = re.search(r"(\d{4})_AIME_(II?)_Problems/Problem_(\d+)$", x["url"]).groups()
        test.append(dict(id=f"{year}-{part}-{number}", year=int(year), question=x["problem"].strip(), gold=int(x["answer"])))
    for line in (SRC/"math-ai_test.jsonl").read_text().splitlines():
        x=json.loads(line)
        test.append(dict(id=f"2025-dataset-{x['id']}", year=2025, question=x["problem"].strip(), gold=int(x["answer"])))
    assert len({x["id"] for x in test}) == len({clean(x["question"]) for x in test}) == 120
    assert Counter(x["year"] for x in test) == dict.fromkeys(range(2022,2026),30)
    assert all(x["question"] and 0<=x["gold"]<=999 for x in test)
    normalized_test = [clean(x["question"]) for x in test]
    def shingles(text):
        return {text[i:i+10] for i in range(len(text)-9)}
    test_shingles = [shingles(x) for x in normalized_test]
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    train, excluded, used = [], [], set()
    for x in historic:
        y, q = int(x["Year"]), x["Question"].strip()
        if y>2021:
            continue
        def skip(reason):
            excluded.append(dict(id=x["ID"],reason=reason))
        partner=solved.get((y,x["Part"] or "AIME",int(x["Problem Number"])))
        if not partner or not x["Answer"].strip().isdigit():
            skip("missing worked solution or integer key")
            continue
        answer=int(x["Answer"])
        solution=str(partner["Solution"] or "").strip()
        boxes=re.findall(r"\\boxed\s*\{\s*(\d{1,3})\s*\}",solution)
        if not boxes or int(boxes[-1])!=answer or len(solution)<55:
            skip("worked solution lacks a matching final numeric box")
            continue
        norm=clean(q)
        # The historical rendering can append an Asymptote listing that the solution source omits.
        if SequenceMatcher(None,clean(re.sub(r"\[asy\].*?\[/asy\]", "", q, flags=re.S|re.I)),clean(partner["Question"]),autojunk=False).ratio()<0.80:
            skip("problem statements do not align")
            continue
        ng=shingles(norm)
        if norm in used or any(len(ng & h)/max(1,len(ng | h))>=0.70 for h in test_shingles):
            skip("duplicate training question or held-out near match")
            continue
        messages=numeric_messages(q)
        trace=f"{solution}\n\nAnswer: {answer}"
        source_n=len(chat_prompt_ids(tok,messages,None,False))
        target_n=len(tok.encode(trace,add_special_tokens=False))+1
        if source_n>3738 or target_n>1749 or source_n+target_n+len(generation_prompt_ids(tok))>3798:
            skip("outside original untruncated training limits")
            continue
        used.add(norm)
        train.append(dict(id="aime/train/"+x["ID"],year=y,dataset="aime",split="train",question=q,messages=messages,
                          gold_answer=str(answer),trace=trace,trace_mode="published_worked_solution"))
    assert len(train)>400 and len(train)==len({r["id"] for r in train})
    assert all(1983<=r["year"]<=2021 for r in train)
    dump(DATA/"train.jsonl",train)
    dump(DATA/"test.jsonl",test)
    dump(DATA/"excluded_train.jsonl",excluded)
    files=[*sorted(SRC.iterdir()), DATA/"train.jsonl",DATA/"test.jsonl",DATA/"excluded_train.jsonl"]
    manifest=dict(train=len(train),train_years=[1983,2021],held_out=len(test),test_year_counts=dict(Counter(r["year"] for r in test)),
                  exclusions=dict(Counter(r["reason"] for r in excluded)),sha256={str(f.relative_to(DATA)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    atomic_json(DATA/"manifest.json",manifest)
    print(json.dumps(manifest,indent=2))


if __name__=="__main__":
    main()
