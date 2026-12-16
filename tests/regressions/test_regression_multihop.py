#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Regression tests for model and retrieval provenance in the P1 and P2 CLIs.

Only inference and document retrieval are stubbed. The CLI, aggregation, metrics,
checkpoint read/write, and result serialization run normally on a temporary corpus.
"""

import importlib
import json
import sys
from types import SimpleNamespace

import pytest


@pytest.fixture(params=["hotpotqa", "musique"])
def benchmark_run(request, monkeypatch, tmp_path):
    module = importlib.import_module(f"{request.param}_uqa_benchmark")
    hotpot = request.param == "hotpotqa"
    part = "p1" if hotpot else "p2"
    qid = "2hop__q1"
    data = tmp_path / "fixture.data"
    out = tmp_path / "results.json"
    for var in (
        "LVM_OUT_PATH",
        "LVM_GGUF_PATH",
        "LVM_HOTPOT_CKPT_RECORDS",
        "LVM_MUSIQUE_CKPT_RECORDS",
        "LVM_HOTPOT_RET_CACHE",
        "LVM_MUSIQUE_RET_CACHE",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(module, "DEFAULT_OUT_PATH", out)
    monkeypatch.setattr(module, "REPO_ROOT", tmp_path)
    monkeypatch.setenv("LVM_GEMMA4_MODEL", "reader-a")

    def fake_runner(model, **kwargs):
        return SimpleNamespace(
            model_id=model,
            hidden_size=8,
            num_layers=2,
            answer="Seoul" if model == "reader-a" else "Paris",
        )

    monkeypatch.setattr(module.HFLVMRunner, "from_pretrained", staticmethod(fake_runner))
    monkeypatch.setattr(module.LlamaCppLVMRunner, "from_gguf", staticmethod(fake_runner))
    monkeypatch.setattr(module, "generate_closed_book", lambda r, *a, **k: (r.answer, 1.0))
    monkeypatch.setattr(module, "generate_cold_rag", lambda r, *a, **k: (r.answer, 1.0))
    monkeypatch.setattr(
        module, "generate_lvm_kv_register", lambda r, *a, **k: (r.answer, 1.0, 0.0, True)
    )
    if not hotpot:
        monkeypatch.setattr(
            module, "execute_lvm_symbolic_multihop", lambda *a, **k: (None, [], 1.0)
        )
        monkeypatch.setattr(
            module, "execute_lvm_coi_multihop", lambda *a, **k: ([1], ["city"], 1.0)
        )

    def retrieve(db, vm, items, titles, bodies, key_to_id):
        ret = (
            {"bm25_top4": [1], "lvm_top4": [1], "gold_ids": [1]}
            if hotpot
            else {"bm25_top6": [1], "lvm_sym_top6": [1], "gold_ids": [1], "scope_ids": [1]}
        )
        return {"first_document": bodies[0]}, {qid: ret}

    monkeypatch.setattr(module, f"run_part_{part}_a1_retrieval", retrieve)

    def run(second=False, city="Seoul", skip=False):
        item = {"question": "Where?", "answer": city}
        if hotpot:
            item.update(_id=qid, type="bridge", context=[["City", [city]]])
            data.write_text(json.dumps([item]), encoding="utf-8")
        else:
            item.update(id=qid, paragraphs=[{"title": "City", "paragraph_text": city}])
            data.write_text(
                "".join(json.dumps({**item, "answerable": v}) + "\n" for v in (True, False)),
                encoding="utf-8",
            )
        argv = [
            "benchmark",
            "--data-path",
            str(data),
            "--n-gen",
            "1",
            "--n-retrieval",
            "1",
            "--only-parts",
            f"{part}_a2",
        ]
        if second:
            monkeypatch.setenv("LVM_GGUF_PATH", "reader-b.gguf")
        if skip:
            argv.extend(["--skip-gen", "--ret-cache", str(tmp_path / "ret-cache.json")])
        monkeypatch.setattr(sys, "argv", argv)
        module.main()
        payloads = [json.loads(p.read_text(encoding="utf-8")) for p in tmp_path.rglob("*.json")]
        results = [p for p in payloads if isinstance(p, dict) and f"{part}_a1_retrieval" in p]
        if skip:
            return results[0][f"{part}_a1_retrieval"]["first_document"]
        expected_model = "reader-b.gguf" if second else "reader-a"
        payload = next(p for p in results if p["model_id"] == expected_model)
        return payload[f"{part}_a2_generation"]["closed_book"]["overall"]["em"]

    return run


def test_reader_change_does_not_reuse_previous_model_predictions(benchmark_run):
    """The second model always answers Paris, whereas the gold answer is Seoul."""
    assert benchmark_run() == 1.0
    assert benchmark_run(second=True) == 0.0


def test_retrieval_cache_detects_same_size_corpus_change(benchmark_run):
    """Editing the only document must invalidate the optional retrieval cache."""
    assert benchmark_run(skip=True) == "Seoul"
    assert benchmark_run(skip=True, city="Paris") == "Paris"


@pytest.mark.parametrize("suite", ["hotpotqa", "musique"])
def test_witness_embedding_cache_distinguishes_encoders(suite):
    """Changing the encoder must not return the preceding encoder's vector."""
    import torch

    module = importlib.import_module(f"{suite}_uqa_benchmark")

    def encoder(model_id, vector):
        return SimpleNamespace(
            model_id=model_id,
            extract_multilayer_prompt_token_states=lambda *a, **kw: torch.tensor(
                [[vector], [vector]]
            ),
        )

    first = encoder("model-a", [1.0, 0.0])
    second = encoder("model-b", [0.0, 1.0])
    cache = {}
    module._encode_dual_layer_vec(first, "city", (1, 2), cache)
    resumed = module._encode_dual_layer_vec(second, "city", (1, 2), cache)
    fresh = module._encode_dual_layer_vec(second, "city", (1, 2), {})
    assert torch.equal(resumed, fresh)
