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
