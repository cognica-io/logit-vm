#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Regression tests for LongMemEval benchmark checkpoint scoping and provenance guards."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
_BENCH_DIR = _REPO_ROOT / "benchmarks"


def _load_benchmark_module(name: str) -> Any:
    if str(_BENCH_DIR) not in sys.path:
        sys.path.insert(0, str(_BENCH_DIR))
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _BENCH_DIR / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_longmemeval_default_out_paths_are_model_and_judge_scoped() -> None:
    lme = _load_benchmark_module("longmemeval_uqa_benchmark")
    lme_oai = _load_benchmark_module("longmemeval_openai_benchmark")
    lme_dist = _load_benchmark_module("longmemeval_distilled_benchmark")

    # P3-A3 distilled paths must NEVER collide across gpt-4o, gpt-5.4, and local 26B GGUF
    p_4o = lme_dist.default_distilled_out_path("gpt-4o-2024-08-06", "gpt-4o-2024-08-06")
    p_54 = lme_dist.default_distilled_out_path("gpt-5.4", "gpt-4o-2024-08-06")
    p_26b = lme_dist.default_distilled_out_path(
        "/models/gemma-4-26B-A4B-it-UD-Q8_K_XL.gguf", "gpt-4o-2024-08-06"
    )
    p_54_alt_judge = lme_dist.default_distilled_out_path("gpt-5.4", "gpt-5.4")
    assert len({p_4o, p_54, p_26b, p_54_alt_judge}) == 4
    assert p_4o.with_suffix(".qa_records.jsonl") != p_54.with_suffix(".qa_records.jsonl")
    assert p_54.with_suffix(".qa_records.jsonl") != p_26b.with_suffix(".qa_records.jsonl")

    # P3 OpenAI and local UQA paths are also model-scoped
    assert lme_oai.default_openai_out_path("gpt-4o-2024-08-06", "gpt-4o-2024-08-06") != (
        lme_oai.default_openai_out_path("gpt-5.4", "gpt-4o-2024-08-06")
    )
    assert lme.default_p3_out_path("google/gemma-4-E2B-it") != lme.default_p3_out_path(
        "gemma-4-26B-A4B-it-UD-Q8_K_XL.gguf"
    )


def test_longmemeval_checkpoint_loader_rejects_cross_model_and_untagged_reuse(
    tmp_path: Path,
) -> None:
    lme = _load_benchmark_module("longmemeval_uqa_benchmark")
    ckpt = tmp_path / "shared.qa_records.jsonl"
    ckpt.write_text(
        json.dumps(
            {
                "question_id": "q1",
                "qa_model_id": "gpt-4o-2024-08-06",
                "max_tokens": 256,
                "preds": {"lvm_distilled_hybrid": "Paris"},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # Exact matching provenance resumes cleanly
    loaded = lme.load_verified_jsonl_checkpoint(
        ckpt,
        expected_metadata={"qa_model_id": "gpt-4o-2024-08-06", "max_tokens": 256},
    )
    assert "q1" in loaded and loaded["q1"]["preds"]["lvm_distilled_hybrid"] == "Paris"

    # Switching QA model onto the same checkpoint path MUST fail loudly instead of reusing responses
    with pytest.raises(ValueError, match="Checkpoint provenance mismatch"):
        lme.load_verified_jsonl_checkpoint(
            ckpt,
            expected_metadata={"qa_model_id": "gpt-5.4", "max_tokens": 256},
        )

    # Switching max_tokens MUST also fail loudly
    with pytest.raises(ValueError, match="max_tokens"):
        lme.load_verified_jsonl_checkpoint(
            ckpt,
            expected_metadata={"qa_model_id": "gpt-4o-2024-08-06", "max_tokens": 512},
        )

    # Untagged legacy checkpoint cannot be silently reused across model runs
    legacy = tmp_path / "legacy.qa_records.jsonl"
    legacy.write_text(json.dumps({"question_id": "q1", "preds": {}}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="qa_model_id=None"):
        lme.load_verified_jsonl_checkpoint(
            legacy,
            expected_metadata={"qa_model_id": "gpt-5.4"},
        )


def test_local_judge_only_isolates_judge_models_and_honors_overwrite_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: switching local judge model or passing --overwrite-checkpoints in --judge-only must re-score."""
    from types import SimpleNamespace

    lme = _load_benchmark_module("longmemeval_uqa_benchmark")

    class _MockJudgeRunner:
        def __init__(self, verdict_text: str) -> None:
            self.verdict_text = verdict_text
            self.calls = 0

        def generate_with_episode(
            self,
            messages: list[dict[str, str]],
            *,
            episode: Any = None,
            max_new_tokens: int = 6,
        ) -> Any:
            del messages, episode, max_new_tokens
            self.calls += 1
            return SimpleNamespace(generated_text=self.verdict_text)

        def close(self) -> None:
            pass

    sample_rec = {
        "question_id": "q1",
        "question_type": "single-session-user",
        "is_abs": False,
        "question": "What city did I move to?",
        "gold_answer": "Seoul",
        "preds": {"lvm_hybrid_coi_kv": "Seoul"},
    }

    # 1. Direct judge_records_with_official_prompts provenance guard on a shared checkpoint path
    shared_ckpt = tmp_path / "shared.judge.jsonl"
    ja = _MockJudgeRunner("yes")
    res_a = lme.judge_records_with_official_prompts(
        ja,
        [sample_rec],
        ["lvm_hybrid_coi_kv"],
        judge_ckpt_path=shared_ckpt,
        judge_model_id="JudgeA.gguf",
        expected_qa_model_id="E2B",
    )
    assert ja.calls == 1 and res_a["lvm_hybrid_coi_kv"]["overall_acc"] == pytest.approx(1.0)

    # Different judge on the SAME checkpoint path MUST fail loudly rather than reusing Judge A
    jb = _MockJudgeRunner("no")
    with pytest.raises(ValueError, match="Checkpoint provenance mismatch"):
        lme.judge_records_with_official_prompts(
            jb,
            [sample_rec],
            ["lvm_hybrid_coi_kv"],
            judge_ckpt_path=shared_ckpt,
            judge_model_id="JudgeB.gguf",
            expected_qa_model_id="E2B",
        )
    assert jb.calls == 0

    # Explicit overwrite_checkpoint=True replaces Judge A's checkpoint cleanly
    res_b_ow = lme.judge_records_with_official_prompts(
        jb,
        [sample_rec],
        ["lvm_hybrid_coi_kv"],
        judge_ckpt_path=shared_ckpt,
        judge_model_id="JudgeB.gguf",
        expected_qa_model_id="E2B",
        overwrite_checkpoint=True,
    )
    assert jb.calls == 1 and res_b_ow["lvm_hybrid_coi_kv"]["overall_acc"] == pytest.approx(0.0)

    # 2. End-to-end --judge-only CLI path with same --out across Judge A -> Judge B -> overwrite
    out_json = tmp_path / "run_results.json"
    out_json.write_text(json.dumps({"model_id": "E2B"}), encoding="utf-8")
    ckpt_a2 = out_json.with_suffix(".p3a2_records.jsonl")
    ckpt_a2.write_text(json.dumps(sample_rec) + "\n", encoding="utf-8")

    # Stub dataset loader (not needed for judging saved ckpt_a2)
    dummy_data = [
        {
            "question_id": "q1",
            "question_type": "single-session-user",
            "question": "What city did I move to?",
            "answer": "Seoul",
            "question_date": "2024/01/01 (Mon) 10:00",
            "haystack_session_ids": ["s1"],
            "haystack_dates": ["2024/01/01 (Mon) 09:00"],
            "haystack_sessions": [[{"role": "user", "content": "I moved to Seoul."}]],
            "answer_session_ids": ["s1"],
        }
    ]
    monkeypatch.setattr(lme, "ensure_longmemeval_data", lambda _p, allow_download=False: dummy_data)
    monkeypatch.setattr(
        lme,
        "build_nested_evaluation_order",
        lambda d, seed=42: (
            d,
            {"p3b_train": [], "p3b_cal": [], "p3b_abs_official": [], "p3b_heldout_del": []},
        ),
    )

    runners: dict[str, _MockJudgeRunner] = {}

    def _fake_from_gguf(path: str, **_kwargs: Any) -> _MockJudgeRunner:
        name = Path(path).name
        verdict = "yes" if "JudgeA" in name else "no"
        r = _MockJudgeRunner(verdict)
        runners[name] = r
        return r

    monkeypatch.setattr(lme.LlamaCppLVMRunner, "from_gguf", staticmethod(_fake_from_gguf))

    # Run 1: JudgeA -> 1 call, 100%
    monkeypatch.setattr(
        sys,
        "argv",
        ["prog", "--judge-only", "--out", str(out_json), "--judge-gguf", "/tmp/JudgeA.gguf", "--n-gen", "1"],
    )
    lme.main()
    p1 = json.loads(out_json.read_text(encoding="utf-8"))
    assert runners["JudgeA.gguf"].calls == 1
    assert p1["judge_model_id"] == lme.gguf_model_identity("/tmp/JudgeA.gguf")
    assert p1["judge_model_id"].startswith("JudgeA.gguf@")
    assert p1["p3_a2_generation"]["official_judge_accuracy"]["lvm_hybrid_coi_kv"]["overall_acc"] == pytest.approx(1.0)

    # Run 2: JudgeB on SAME --out -> MUST NOT reuse JudgeA cache! 1 call, 0%
    monkeypatch.setattr(
        sys,
        "argv",
        ["prog", "--judge-only", "--out", str(out_json), "--judge-gguf", "/tmp/JudgeB.gguf", "--n-gen", "1"],
    )
    lme.main()
    p2 = json.loads(out_json.read_text(encoding="utf-8"))
    assert runners["JudgeB.gguf"].calls == 1
    assert p2["judge_model_id"] == lme.gguf_model_identity("/tmp/JudgeB.gguf")
    assert p2["judge_model_id"].startswith("JudgeB.gguf@")
    assert p2["p3_a2_generation"]["official_judge_accuracy"]["lvm_hybrid_coi_kv"]["overall_acc"] == pytest.approx(0.0)

    # Run 3: JudgeB again WITH --overwrite-checkpoints -> MUST re-invoke judge (1 call) while keeping ckpt_a2!
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prog",
            "--judge-only",
            "--overwrite-checkpoints",
            "--out",
            str(out_json),
            "--judge-gguf",
            "/tmp/JudgeB.gguf",
            "--n-gen",
            "1",
        ],
    )
    lme.main()
    assert runners["JudgeB.gguf"].calls == 1
    assert ckpt_a2.exists()

    # Run 4: Same GGUF basename in different directories (v1/model.gguf vs v2/model.gguf) MUST NOT collide!
    v1_gguf = tmp_path / "v1" / "model.gguf"
    v2_gguf = tmp_path / "v2" / "model.gguf"
    v1_gguf.parent.mkdir(parents=True)
    v2_gguf.parent.mkdir(parents=True)
    v1_gguf.write_bytes(b"weights-v1")
    v2_gguf.write_bytes(b"weights-v2-longer")

    id_v1 = lme.gguf_model_identity(v1_gguf)
    id_v2 = lme.gguf_model_identity(v2_gguf)
    assert id_v1 != id_v2
    assert str(tmp_path) not in id_v1 and str(tmp_path) not in id_v2
    assert lme.judge_checkpoint_path(out_json, "a2", id_v1) != lme.judge_checkpoint_path(
        out_json, "a2", id_v2
    )

    path_runners: dict[str, _MockJudgeRunner] = {}

    def _fake_from_gguf_by_path(path: str, **_kwargs: Any) -> _MockJudgeRunner:
        verdict = "yes" if Path(path).resolve() == v1_gguf.resolve() else "no"
        r = _MockJudgeRunner(verdict)
        path_runners[str(Path(path).resolve())] = r
        return r

    monkeypatch.setattr(lme.LlamaCppLVMRunner, "from_gguf", staticmethod(_fake_from_gguf_by_path))

    monkeypatch.setattr(
        sys,
        "argv",
        ["prog", "--judge-only", "--out", str(out_json), "--judge-gguf", str(v1_gguf), "--n-gen", "1"],
    )
    lme.main()
    pv1 = json.loads(out_json.read_text(encoding="utf-8"))
    assert path_runners[str(v1_gguf.resolve())].calls == 1
    assert pv1["p3_a2_generation"]["official_judge_accuracy"]["lvm_hybrid_coi_kv"]["overall_acc"] == pytest.approx(1.0)

    monkeypatch.setattr(
        sys,
        "argv",
        ["prog", "--judge-only", "--out", str(out_json), "--judge-gguf", str(v2_gguf), "--n-gen", "1"],
    )
    lme.main()
    pv2 = json.loads(out_json.read_text(encoding="utf-8"))
    assert path_runners[str(v2_gguf.resolve())].calls == 1
    assert pv2["p3_a2_generation"]["official_judge_accuracy"]["lvm_hybrid_coi_kv"]["overall_acc"] == pytest.approx(0.0)
    assert pv1["judge_model_id"] != pv2["judge_model_id"]
    assert str(tmp_path) not in pv2["judge_model_id"]

    # Overwriting v1/model.gguf with updated weights changes identity automatically
    v1_gguf.write_bytes(b"weights-v1-retrained-artifact")
    assert lme.gguf_model_identity(v1_gguf) != id_v1

