"""Prepare matched function-prefix supervision and a disjoint MBPP validation split."""

import ast
import hashlib
import json
import random
import textwrap
import warnings
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT.parent / "SwaT-Code"
OUT = ROOT / "outputs/m3_plan_continuation_v1"
HE = ROOT.parent / "Subproblem4UnifiedReproduction/data/canonical/eval/humaneval_test.jsonl"


def flat(s):
    return " ".join(s.lower().split())


def description(row):
    if row["id"].startswith("mbpp/train/"):
        return row["question"].split("\n\nTask: ", 1)[1].split("\n\nPublic tests:", 1)[0].strip()
    return row["question"].removesuffix("\n\nReturn only executable Python code, without Markdown fences.").strip()


def extract(key, question, code):
    try:
        module = ast.parse(code)
    except (SyntaxError, ValueError):
        return None
    functions = [n for n in module.body if isinstance(n, ast.FunctionDef)]
    if len(functions) != 1 or functions[0].decorator_list or "Input/context:" in question:
        return None
    fn = functions[0]
    imports = [n for n in module.body if n is not fn]
    if any(not isinstance(n, ast.ImportFrom) or n.module != "typing" for n in imports):
        return None
    body = fn.body[1:] if ast.get_docstring(fn, clean=False) is not None else fn.body
    if not body or all(isinstance(n, ast.Pass) for n in body):
        return None
    signature = f"def {fn.name}({ast.unparse(fn.args)})"
    if fn.returns:
        signature += " -> " + ast.unparse(fn.returns)
    lines = [ast.unparse(n) for n in imports] + [signature + ":", "    " + repr(question)]
    prefix = "\n".join(lines) + "\n"
    answer = textwrap.indent(ast.unparse(ast.Module(body=body, type_ignores=[])), "    ") + "\n"
    try:
        compile(prefix + answer, key, "exec")
    except (SyntaxError, ValueError):
        return None
    return {"id": key, "name": fn.name, "description": question, "prefix": prefix, "answer": answer}


def write_rows(name, rows):
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
    path = OUT / name
    if path.exists() and path.read_bytes() != data:
        raise RuntimeError(f"Existing input changed: {path}")
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
    return hashlib.sha256(data).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    he = [json.loads(line) for line in HE.open()]
    blocked_names = {r["entry_point"] for r in he}
    blocked_answers = {flat(r["canonical_solution"]) for r in he}
    old_names, old_questions, old_answers = set(), set(), set()
    train = []
    seen = set()
    for path in sorted((CODE / "data").glob("*traces.jsonl")):
        for line in path.open():
            r = json.loads(line)
            q = description(r)
            old_questions.add(flat(q))
            tree = ast.parse(r["trace"])
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    old_names.add(node.name)
                    body = node.body[1:] if ast.get_docstring(node) is not None else node.body
                    old_answers.add(flat(ast.unparse(ast.Module(body=body, type_ignores=[]))))
            item = extract(r["id"], q, r["trace"])
            if item and item["name"] not in blocked_names and flat(item["answer"]) not in blocked_answers:
                content = (flat(q), flat(item["answer"]))
                if content not in seen:
                    train.append(item)
                    seen.add(content)
    val_path, = (CODE / "cache/huggingface/hub").rglob("full/validation-*.parquet")
    valid = []
    for r in pq.read_table(val_path).to_pylist():
        item = extract(f"mbpp/validation/{r['task_id']}", r["text"], r["code"])
        if (item and item["name"] not in old_names | blocked_names and
                flat(item["description"]) not in old_questions and
                flat(item["answer"]) not in old_answers | blocked_answers):
            valid.append(item)
    random.Random(44).shuffle(valid)
    if len(valid) < 32 or len(train) < 900:
        raise ValueError(f"Eligible pools: training={len(train)}, validation={len(valid)}")
    valid = valid[:32]
    print("training", len(train), write_rows("train_functions.jsonl", train))
    print("validation", len(valid), write_rows("validation_functions.jsonl", valid))


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=SyntaxWarning)
    main()
