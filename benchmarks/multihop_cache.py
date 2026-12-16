#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Shared provenance checks for the HotpotQA and MuSiQue benchmarks."""

from __future__ import annotations

import hashlib
import json
from functools import cache
from importlib import metadata
from pathlib import Path
from typing import Any

import logit_vm


def signature(*values: Any) -> str:
    """Hash ordered JSON inputs independently of dict insertion order."""
    digest = hashlib.sha256()
    for value in values:
        digest.update(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())
        digest.update(b"\0")
    return digest.hexdigest()


@cache
def implementation(script: str) -> str:
    # The index, filters, prompts and decoding settings live in the benchmark
    # source. Include the VM implementation too, even for unversioned checkouts.
    root = Path(logit_vm.__file__).parent
    sources = [Path(script), Path(__file__), *sorted(root.glob("*.py")), *sorted(root.glob("*.c"))]
    return signature(
        metadata.version("uqa"), *(hashlib.sha256(p.read_bytes()).hexdigest() for p in sources)
    )


def _source_revision(source: str) -> Any:
    path = Path(source).expanduser()
    if not path.exists():
        return source
    # Local models may be multi-GB. Include the resolved path and filesystem
    # change times of the weights, config and tokenizer, without loading them.
    path = path.resolve()
    files = [path] if path.is_file() else sorted(p for p in path.iterdir() if p.is_file())
    manifest = []
    for file in files:
        stat = file.stat()
        manifest.append((file.name, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    return str(path), manifest


def reader_signature(runner: Any, source: str | None = None, backend: str | None = None) -> str:
    """Identify a loaded GGUF file or HF revision, including its tokenizer."""
    model = getattr(runner, "model", None)
    config = getattr(model, "config", None)
    adapter = getattr(runner, "tokenizer_adapter", None)
    tokenizer = getattr(adapter, "tokenizer", getattr(runner, "tokenizer", adapter))
    source = (
        source
        or getattr(runner, "model_path", None)
        or getattr(runner, "model_id", None)
        or getattr(config, "_name_or_path", None)
    )
    if not source:
        raise ValueError("A model path or model_id is required to cache multihop results")
    return signature(
        backend or type(runner).__qualname__,
        _source_revision(str(source)),
        getattr(config, "_commit_hash", None),
        getattr(runner, "revision", None),
        str(getattr(model, "dtype", None)),
        getattr(runner, "hidden_size", None),
        getattr(runner, "num_layers", None),
        type(tokenizer).__qualname__,
        str(getattr(tokenizer, "name_or_path", "")),
        getattr(tokenizer, "init_kwargs", {}).get("_commit_hash"),
        getattr(tokenizer, "revision", None),
        getattr(tokenizer, "chat_template", None),
        getattr(getattr(adapter, "processor", None), "chat_template", None),
    )


def embedding_key(runner: Any, layers: tuple[int, int], text: str) -> str:
    reader = getattr(runner, "_multihop_reader_signature", None) or reader_signature(runner)
    return signature("dual-layer-v1", implementation(__file__), reader, layers, text)


def read_records(path: Path | None, generation_sig: str) -> dict[str, dict[str, Any]]:
    """Only resume signed rows for this reader and the exact generation inputs."""
    records = {}
    if path is not None and path.exists():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    row = json.loads(line)
                    if row.get("generation_signature") == generation_sig:
                        records[str(row["qid"])] = row
    return records


def commit_records(
    path: Path, generation_sig: str, qids: list[str], part: str
) -> list[dict[str, Any]]:
    """Part C depends on a complete, ordered set of matching A2 records."""
    records = read_records(path, generation_sig)
    if not records or any(qid not in records for qid in qids):
        raise ValueError(
            f"No complete matching checkpoint at {path}. Run --only-parts {part} first."
        )
    return [records[qid] for qid in qids]
