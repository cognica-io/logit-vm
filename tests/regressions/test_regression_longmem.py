#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Offline regressions for LongMemEval. No model or network access is required."""

import json
import sys
from types import SimpleNamespace

import longmemeval_distilled_benchmark as distilled
import longmemeval_openai_benchmark as api
import longmemeval_uqa_benchmark as local
import pytest


def _sample(qid="q1"):
    return {
        "question_id": qid,
        "model_id": "qa",
        "question_type": "single-session-user",
        "question": "Which city did I move to?",
        "question_date": "2024/01/01 (Mon) 10:00",
        "gold_answer": "Seoul",
        "answer": "Seoul",
        "is_abs": False,
        "preds": {"demo": "Seoul", "oracle_gold_kv": "Seoul"},
        "haystack_session_ids": ["s1"],
        "haystack_dates": ["2024/01/01 (Mon) 09:00"],
        "haystack_sessions": [[{"role": "user", "content": "I moved to Seoul."}]],
        "answer_session_ids": ["s1"],
    }


class _Stub:
    def __init__(self, reply):
        self.reply = reply
        self.calls = 0

    def chat(self, *args, **kwargs):
        self.calls += 1
        return self.reply, 0.0

    def generate_with_episode(self, *args, **kwargs):
        self.calls += 1
        return SimpleNamespace(generated_text=self.reply)

    def usage_summary(self):
        return {}

    def close(self):
        pass


def _judge_cli(tmp_path, monkeypatch, out, judge_path, runner, *flags):
    data = tmp_path / "dataset.json"
    data.write_text(json.dumps([_sample()]))
    monkeypatch.setattr(local.LlamaCppLVMRunner, "from_gguf", staticmethod(lambda *a, **k: runner))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lme",
            "--data-path",
            str(data),
            "--judge-only",
            "--judge-gguf",
            str(judge_path),
            "--out",
            str(out),
            *flags,
        ],
    )
    local.main()
    return json.loads(out.read_text())


def test_judge_same_basename_different_weights(tmp_path, monkeypatch):
    out = tmp_path / "run.json"
    out.write_text(json.dumps({"model_id": "qa"}))
    out.with_suffix(".p3a2_records.jsonl").write_text(json.dumps(_sample()) + "\n")
    for folder, reply in [("a", "yes"), ("b", "no")]:
        path = tmp_path / folder / "model.gguf"
        path.parent.mkdir()
        path.write_bytes(folder.encode())
        runner = _Stub(reply)
        payload = _judge_cli(tmp_path, monkeypatch, out, path, runner)
        score = payload["p3_a2_generation"]["official_judge_accuracy"]["demo"]["overall_acc"]
        assert (runner.calls, score) == (1, float(reply == "yes")), folder


@pytest.mark.parametrize("backend", ["local", "api"])
def test_changed_prediction_requires_regrading(tmp_path, backend):
    path = tmp_path / "judge.jsonl"
    for city, reply in [("Seoul", "yes"), ("Paris", "no")]:
        rec = _sample()
        rec["preds"]["demo"] = city
        judge = _Stub(reply)
        keys = list(rec["preds"])
        if backend == "local":
            result = local.judge_records_with_official_prompts(
                judge,
                [rec],
                keys,
                judge_ckpt_path=path,
                judge_model_id="judge",
                expected_qa_model_id="qa",
            )
        else:
            result = api.stage4_official_openai_judge(
                judge,
                "judge",
                [rec],
                keys,
                judge_ckpt_path=path,
                workers=1,
                expected_qa_model_id="qa",
            )
        assert result["demo"]["overall_acc"] == float(reply == "yes"), (city, judge.calls)


def test_distillation_cache_respects_ingest_model(tmp_path):
    for model in ["model-a", "model-b"]:
        client = _Stub(json.dumps({"facts": [{"text": "Extracted by " + model}]}))
        facts = distilled.stage1_distill_unique_sessions(
            client,
            model,
            [_sample()],
            cache_path=tmp_path / "facts.jsonl",
            workers=1,
        )
        assert next(iter(facts.values()))[0]["text"] == "Extracted by " + model


def test_coi_retrieval_cache_requires_requested_question_ids(tmp_path):
    for qid in ["q1", "q2"]:
        result = api.stage2_deterministic_uqa_coi_retrieval(
            [_sample(qid)],
            {qid: {"text_top12_ex": [1], "hyb_top12_ex": [1]}},
            {qid: {"subqueries": []}},
            SimpleNamespace(model_name="test"),
            ckpt_path=tmp_path / "coi.json",
        )
        assert qid in result


def test_coi_query_cache_respects_compiler_model(tmp_path):
    rec = dict(_sample(), question="How many cities have I lived in?")
    for model in ["model-a", "model-b"]:
        result = api.stage1_compile_coi_subqueries(
            _Stub("compiled by " + model),
            model,
            [rec],
            ckpt_path=tmp_path / "coi.json",
            workers=1,
        )
        assert result["q1"]["subqueries"] == ["compiled by " + model]


def test_judge_only_checks_source_qa_identity(tmp_path, monkeypatch):
    out = tmp_path / "run.json"
    out.write_text(json.dumps({"model_id": "qa-new"}))
    out.with_suffix(".p3a2_records.jsonl").write_text(json.dumps(_sample()) + "\n")
    runner = _Stub("yes")
    with pytest.raises(ValueError):
        _judge_cli(tmp_path, monkeypatch, out, tmp_path / "judge.gguf", runner)
    assert runner.calls == 0


def test_embedding_cache_uses_dataset_content(tmp_path, monkeypatch):
    import numpy as np

    def fake_encode(self, texts, **kwargs):
        return np.ones((len(texts), 3), dtype=np.float32)

    monkeypatch.setattr(local.CachedDenseEmbedder, "encode_batch", fake_encode)
    for city in ["Seoul", "Paris"]:
        sample = _sample()
        sample["haystack_sessions"][0][0]["content"] = f"I moved to {city}."
        emb = local.CachedDenseEmbedder("test", tmp_path / "emb.npz")
        emb.build_or_load_cache([sample])
        _, exchanges = local.extract_user_memory(sample)
        assert exchanges[0]["u_emb_text"] in emb.u_index


def test_judge_only_commit_sample_limit(tmp_path, monkeypatch):
    out = tmp_path / "run.json"
    out.write_text(json.dumps({"model_id": "qa", "p3_c_commit_edits": {"n_edited_questions": 1}}))
    sys_keys = [
        "stale_cached_rag",
        "lvm_kv_commit_vec_off",
        "lvm_kv_commit_vec_on",
        "lvm_hybrid_commit_scale1",
    ]
    records = [
        dict(_sample(qid), question_type="knowledge-update", preds=dict.fromkeys(sys_keys, "Seoul"))
        for qid in ["q1", "q2"]
    ]
    out.with_suffix(".p3c_records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    payload = _judge_cli(
        tmp_path, monkeypatch, out, tmp_path / "judge.gguf", _Stub("yes"), "--n-commit", "1"
    )
    summary = payload["p3_c_commit_edits"]
    for key in sys_keys:
        metrics = summary["official_judge_accuracy"][key]
        assert metrics["by_type"]["knowledge-update"]["n"] == summary["n_edited_questions"] == 1


def test_local_retrieval_cache_respects_question_ids(tmp_path, monkeypatch):
    """P3-A1 on real UQA. Only the embedding encoder is a stand-in."""
    import numpy as np

    def fake_encode(self, texts, **kwargs):
        return np.ones((len(texts), 3), dtype=np.float32)

    monkeypatch.setattr(local.CachedDenseEmbedder, "encode_batch", fake_encode)
    results = tmp_path / "results.json"
    for qid in ["q1", "q2"]:
        sample = _sample(qid)
        sample["haystack_sessions"][0][0]["has_answer"] = True
        embedder = local.CachedDenseEmbedder("test", tmp_path / (qid + ".npz"))
        embedder.build_or_load_cache([sample])
        _, records = local.run_part_p3_a1_retrieval([sample], embedder, ret_cache_path=results)
        assert set(records) == {qid}


def test_same_gguf_via_different_paths_reuses_runner(tmp_path, monkeypatch):
    """Passing the same GGUF via relative and absolute paths must not reload the judge."""
    import numpy as np

    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"weights")
    data = tmp_path / "dataset.json"
    sample = _sample()
    sample["haystack_sessions"][0][0]["has_answer"] = True
    data.write_text(json.dumps([sample]))
    out = tmp_path / "out.json"

    loads = 0

    class _RunStub(_Stub):
        hidden_size = 8
        num_layers = 2

    def fake_from_gguf(path, **kwargs):
        nonlocal loads
        loads += 1
        return _RunStub("yes")

    monkeypatch.setattr(local.LlamaCppLVMRunner, "from_gguf", staticmethod(fake_from_gguf))
    monkeypatch.setattr(
        local.CachedDenseEmbedder,
        "encode_batch",
        lambda self, texts, **kw: np.ones((len(texts), 3), dtype=np.float32),
    )
    monkeypatch.setattr(
        local,
        "run_part_p3_c_knowledge_update_commit",
        lambda *a, **kw: ({"n_edited_questions": 0}, []),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lme",
            "--data-path",
            str(data),
            "--emb-cache",
            str(tmp_path / "emb.npz"),
            "--ret-cache",
            str(tmp_path / "ret.json"),
            "--gguf-path",
            "model.gguf",
            "--judge-gguf",
            str(gguf),
            "--only-parts",
            "p3_c",
            "--out",
            str(out),
        ],
    )
    local.main()
    assert loads == 1
    payload = json.loads(out.read_text())
    assert payload["judge_model_id"] == payload["model_id"]
