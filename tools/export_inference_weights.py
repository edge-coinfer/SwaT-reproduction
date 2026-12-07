#!/usr/bin/env python3
"""Export exact, optimizer-free SwaT checkpoints and build a checksum manifest."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path

import torch


REPO = Path(__file__).resolve().parents[1]
WORKSPACE = Path(os.environ.get("SWAT_WORKSPACE_ROOT", "/mnt/hd2/lewis"))

def checkpoint_sources():
    catalog = json.loads((REPO / "reproduction/replay/catalog.json").read_text())
    experiments = json.loads((REPO / "weights/experiments.json").read_text())
    sources = {}
    for method, item in catalog.items():
        for name, source in item["models"].items():
            relative = experiments[method]["models"][name].removeprefix("weights/")
            original = source.removeprefix("workspace/")
            if relative in sources and sources[relative] != original:
                raise ValueError(f"Conflicting sources for {relative}")
            sources[relative] = original
    return sources


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def state_stats(state: dict[str, torch.Tensor]) -> tuple[int, int, dict[str, int]]:
    dtypes: Counter[str] = Counter()
    parameters = 0
    tensor_bytes = 0
    for tensor in state.values():
        parameters += tensor.numel()
        size = tensor.numel() * tensor.element_size()
        tensor_bytes += size
        dtypes[str(tensor.dtype)] += size
    return parameters, tensor_bytes, dict(sorted(dtypes.items()))


def equal_state(left: dict[str, torch.Tensor], right: dict[str, torch.Tensor]) -> None:
    if left.keys() != right.keys():
        raise ValueError("state-dict keys changed during export")
    for name in left:
        a, b = left[name], right[name]
        if a.shape != b.shape or a.dtype != b.dtype or not torch.equal(a, b):
            raise ValueError(f"tensor changed during export: {name}")


def equal_metadata(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal_metadata(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(equal_metadata(x, y) for x, y in zip(a, b))
    return a == b



# These files contain fitted map/scaling parameters or the last training step,
# as distinct from the selected renderer used for the reported benchmark.
COMPONENTS = [
    ("v3", "m3_layer_state_v3", "state_maps.pt"),
    ("v4", "m3_layer_state_distill_v4", "selected_maps.pt"),
    ("v4", "m3_layer_state_distill_v4", "resume.pt"),
    ("v6", "m3_paired_rule_distill_v6", "resume.pt"),
    ("v7", "m3_mutation_distill_v7", "resume.pt"),
    ("v8", "m3_prefix_scale_v8", "scale_fit.pt"),
]


def tensors(item):
    if isinstance(item, torch.Tensor):
        yield item
    elif isinstance(item, dict):
        for value in item.values():
            yield from tensors(value)
    elif isinstance(item, (tuple, list)):
        for value in item:
            yield from tensors(value)


def export_components():
    entries = []
    for version, run, filename in COMPONENTS:
        source = WORKSPACE / "SwaT-MathQA-Code" / "outputs" / run / filename
        final_step = filename == "resume.pt"
        name = "last-step.pt" if final_step else filename
        relative = Path("weights/human-eval") / version / name
        destination = REPO / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        tmp = destination.with_suffix(".pt.tmp")
        src = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
        payload = {k: v for k, v in src.items() if k != "opt"}
        if final_step:
            torch.save(payload, tmp)
        else:
            shutil.copyfile(source, tmp)
        verified = torch.load(tmp, map_location="cpu", weights_only=True, mmap=True)
        if not equal_metadata(verified, payload):
            raise ValueError(f"component changed during export: {source}")
        parameters, nbytes, dtypes = state_stats(dict(enumerate(tensors(payload))))
        os.replace(tmp, destination)
        entries.append(dict(id=f"{version}_{name[:-3]}", kind="training_component",
                            path=str(relative), sender="Qwen3-4B", receiver="Qwen3-0.6B",
                            parameters=parameters, tensor_bytes=nbytes, dtypes_by_bytes=dtypes,
                            file_bytes=destination.stat().st_size, sha256=sha256(destination),
                            source_path=str(source), source_file_bytes=source.stat().st_size,
                            dropped_training_only_keys=["opt"] if final_step else [],
                            load_api="torch.load(weights_only=True, map_location='cpu')"))
    return entries


def main() -> None:
    output_root = REPO / "weights"
    records = []
    for relative, original in checkpoint_sources().items():
        source = WORKSPACE / original
        kind = "query_transfer" if relative.endswith("query_transfer.pt") else "renderer"
        if not source.is_file():
            raise FileNotFoundError(source)
        destination = output_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
        if kind == "renderer":
            state_key = "renderer_state_dict"
            drop = ["optimizer_state_dict", "scheduler_state_dict"]
        else:
            state_key = "query_transfer_state_dict"
            drop = [
                "optimizer_state_dict",
                "losses",
                "torch_rng_state",
                "python_random_state",
            ]
        state = payload[state_key]
        parameters, tensor_bytes, dtypes = state_stats(state)
        exported = {key: value for key, value in payload.items() if key not in drop}
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        drop = [key for key in drop if key in payload]
        if drop:
            torch.save(exported, temporary)
        else:
            # Selected checkpoints carry hashes used by the historical evaluators.
            shutil.copyfile(source, temporary)
        verified = torch.load(temporary, map_location="cpu", weights_only=True, mmap=True)
        equal_state(state, verified[state_key])
        os.replace(temporary, destination)
        records.append(
            {
                "id": relative.removesuffix(".pt").replace("/", "_"),
                "kind": kind,
                "path": str(Path("weights") / relative),
                "sender": Path(str(payload["sender_model"])).name,
                "receiver": Path(str(payload["receiver_model"])).name,
                "parameters": parameters,
                "tensor_bytes": tensor_bytes,
                "dtypes_by_bytes": dtypes,
                "file_bytes": destination.stat().st_size,
                "sha256": sha256(destination),
                "source_path": str(source),
                "source_file_bytes": source.stat().st_size,
                "dropped_training_only_keys": drop,
                "load_api": (
                    "multiagent.model.cache_renderer.load_renderer_checkpoint"
                    if kind == "renderer"
                    else "multiagent.model.query_transfer.load_query_transfer"
                ),
            }
        )
        print(f"exported {destination}: {destination.stat().st_size} bytes")

    records.extend(export_components())
    manifest = {
        "schema_version": 1,
        "snapshot_date": "2026-12-07",
        "precision_policy": "Exact inference tensors; no dtype conversion",
        "entries": records,
        "total_file_bytes": sum(record["file_bytes"] for record in records),
    }
    manifest_tmp = output_root / "manifest.json.tmp"
    manifest_tmp.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    os.replace(manifest_tmp, output_root / "manifest.json")


if __name__ == "__main__":
    main()
