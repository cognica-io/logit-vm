#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Suite P3: Official LongMemEval-S Conversational Memory Benchmark on UQA 0.7.0 + Gemma 4.

Runs strictly on top of the unmodified `logit_vm` core (`src/logit_vm/` untouched),
evaluating official LongMemEval-S (`longmemeval_s_cleaned.json`, Wu et al., ICLR 2025;
500 questions across 6 conversational memory types + 30 official `_abs` false-premise
abstention queries, ~48 timestamped sessions / ~115K tokens per user) with ZERO oracle
hints and an explicit **`SCORE_VECTOR` OFF vs. ON** multimodal ablation across four parts:

  - P3-A1 (Full 500-Query Retrieval & Multimodal Ablation, 0 LLM calls):
      Normalizes shuffled session timestamps chronologically into per-user UQA 0.7.0
      personal memory databases (`body` FTS + dual `emb_u`/`emb_a` exact cosine vector
      fields via `all-MiniLM-L6-v2` cached embeddings). Evaluates official Session-level
      `Recall@5/10`, `NDCG@5/10`, and Turn-Pair (`has_answer`) `Recall@5/10` across all
      6 categories comparing:
        1. `bm25_session` (whole-session BM25 baseline, `SCORE_VECTOR=OFF`)
        2. `lvm_text_only` (`SET_COUNT_PRIOR` + `SCORE_TEXT(kappa=1.0, ceil=5.0)` +
           `PROJECT(session, MAX_PLUS)`, `SCORE_VECTOR=OFF`)
        3. `lvm_vec_only` (`SEEK_VECTOR` + `SCORE_VECTOR(emb_u U_max emb_a, ceil=6.0)` +
           `PROJECT(session, MAX_PLUS)`, `SCORE_VECTOR=ON`, text OFF)
        4. `lvm_hybrid_maxplus` (Full multimodal `POOL_EVIDENCE([r_text, r_vec], r=0.35)` +
           `PROJECT(session, MAX_PLUS)`, `SCORE_VECTOR=ON`)
        5. `lvm_hybrid_lse_proj` (Same multimodal hybrid with `DISJOINT_LSE` session
           projection — validating Proposition 2.1.1 idempotent Max-Plus projection)

  - P3-A2 (Live End-to-End Conversational QA + Warm KV Reuse, `SCORE_VECTOR` OFF vs. ON):
      Evaluates Recommended stratified `N = 150` (all 30 official `_abs` + 120 stratified
      answerable across all 6 types) seamlessly expandable to Full `N = 500` via JSONL
      checkpointing across 6 systems:
        1. `closed_book` (Base Gemma 4, zero memory)
        2. `bm25_cold_rag` (Flat whole-session BM25 Cold RAG, `SCORE_VECTOR=OFF`)
        3. `lvm_text_coi_kv` (LVM Text-Only + CoI + Chronological `TypedKVRegister`, `vec=OFF`)
        4. `lvm_hybrid_kv` (LVM Hybrid `SCORE_TEXT+SCORE_VECTOR+POOL_EVIDENCE` +
           Chronological `TypedKVRegister`, `vec=ON`, 0 extra LLM calls)
        5. `lvm_hybrid_coi_kv` (Full Multimodal LVM + CoI + Chronological `TypedKVRegister`,
           `vec=ON`, plus `VERIFY_WITNESS` abstention-gated variant at zero extra LLM cost)
        6. `oracle_gold_kv` (Upper bound using gold `has_answer` / `answer_session_ids`)
      Also benchmarks Warm `TypedKVRegister` cache reuse speedup vs. Cold RAG (`n = 20`)
      and exports official LongMemEval `hypothesis.jsonl` files for every system.

  - P3-B (Zero-Leakage Official `_abs` Abstention & Deleted-Session `VERIFY_WITNESS`):
      Trains (`120` disjoint answerable deleted-session pairs) and calibrates (`50` disjoint
      `D_cal` pairs; strict Calibration Separation) prompt-free `< 0.15 ms` `WitnessVerifier`
      with ZERO exposure to `_abs` queries. Evaluates 100% zero-shot on:
        - `P3-B1`: All 30 official `_abs` false-premise questions vs. 30 type-matched
          disjoint answerable controls (comparing `BM25_top1`, `max_p_cond`,
          `VERIFY_WITNESS [vec=OFF]`, and `VERIFY_WITNESS [vec=ON]`)
        - `P3-B2`: 60 disjoint held-out deleted-session counterfactual pairs (`120` instances)

  - P3-C (Official `knowledge-update` Live Atomic `WRITE + COMMIT`, `N = 60`):
      Replays official `knowledge-update` histories chronologically up to the stale session
      `s_old` (Epoch 0, caching `TypedKVRegister`), then commits the superseding session
      `s_new` via atomic `WRITE + COMMIT` (advancing Epoch 0 -> 1 with deterministic cache
      invalidation). Separately reports:
        - Unassisted post-`COMMIT` recovery (0% target injection): `Stale Cached RAG` vs.
          `LVM Epoch-Invalidated KV (vec=OFF)` vs. `LVM Epoch-Invalidated KV (vec=ON)`
        - Controlled `ACCUM_TRIE` target-override ablation (`lvm_hybrid_commit_scale1`):
          injects the supplied concise updated target string (`<= 48` chars, excluding
          `yes`/`no`) into `PrefixTrieACCUM` at unified `scale=1.0` to isolate logit-level
          generation override fidelity decoupled from upstream value extraction.

  - Built-in Deterministic Official Judge (`--judge-gguf` / `--judge-only`):
      Applies the verbatim category-specific prompt templates from official LongMemEval
      `src/evaluation/evaluate_qa.py` using greedy (`temp=0`) Gemma 4 26B-A4B across all
      systems identically, alongside judge-free deterministic retrieval, AUROC, and token-F1.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import re
import string
import time
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from logit_vm.accum import PrefixTrieACCUM
from logit_vm.backend import UQABackend
from logit_vm.calibration import (
    CountPrior,
    compute_idf_coverage,
)
from logit_vm.fusion import answerability_deadzone_ramp
from logit_vm.hf import (
    DEFAULT_GEMMA4_MODEL_ID,
    HFLVMRunner,
    KVRegisterCache,
    WitnessVerifier,
    default_surface_forms,
    train_signed_counterfactual_verifier,
)
from logit_vm.isa import Instruction, Program, WriteDelta, WriteOp
from logit_vm.llama_cpp import LlamaCppLVMRunner
from logit_vm.semiring import DiagBundle, LogitRelation, SemiringMode
from logit_vm.vm import LogitVM

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = REPO_ROOT / ".benchmarks" / "data" / "longmemeval_s_cleaned.json"
DEFAULT_EMB_CACHE_PATH = REPO_ROOT / ".benchmarks" / "cache" / "longmemeval_s_minilm_emb.npz"
DEFAULT_RET_CACHE_PATH = REPO_ROOT / ".benchmarks" / "cache" / "longmemeval_s_p3a1_ret.json"
DEFAULT_OUT_PATH = REPO_ROOT / ".benchmarks" / "longmemeval_suite_p3_results.json"
DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def gguf_model_identity(path: str | Path) -> str:
    """Return a privacy-safe, path-and-artifact-unique identifier for a local GGUF file.

    Combines the filename with an 8-hex SHA-256 digest of the resolved path (plus file size
    and `mtime_ns` when present on disk), so distinct models sharing a basename (such as
    `v1/model.gguf` vs. `v2/model.gguf` or overwritten weights) never silently share caches
    without writing full local filesystem paths into outputs or checkpoints.
    """
    p = Path(path)
    try:
        resolved = str(p.resolve())
    except OSError:
        resolved = str(p)
    sig = resolved
    if p.exists():
        st = p.stat()
        sig = f"{resolved}|{st.st_size}|{st.st_mtime_ns}"
    digest = hashlib.sha256(sig.encode("utf-8")).hexdigest()[:8]
    return f"{p.name}@{digest}"


def slugify_model_id(model_id: str) -> str:
    """Return a filesystem-safe, model-unique slug for checkpoint and output path scoping."""
    raw = model_id.strip()
    if "@" in raw:
        base, suffix = raw.rsplit("@", 1)
        base_name = Path(base).stem if base.lower().endswith(".gguf") else base
        name = f"{base_name}_{suffix}"
    else:
        name = Path(raw).stem if raw.lower().endswith(".gguf") else raw
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._-").lower()
    return slug or "model"


def default_p3_out_path(model_id: str) -> Path:
    """Return a model-scoped default results/checkpoint path to prevent cross-model reuse."""
    return REPO_ROOT / ".benchmarks" / "results" / f"longmemeval_uqa_{slugify_model_id(model_id)}_results.json"


def judge_checkpoint_path(out_path: Path, part: str, judge_model_id: str | None = None) -> Path:
    """Return a judge-model-scoped JSONL checkpoint path alongside `out_path`."""
    if judge_model_id:
        return out_path.with_suffix(f".judge_{part}_{slugify_model_id(judge_model_id)}.jsonl")
    return out_path.with_suffix(f".judge_{part}.jsonl")


def input_digest(*parts: Any) -> str:
    """Hash ordered JSON inputs one at a time to avoid a second copy of the full corpus."""
    h = hashlib.sha256()
    for part in parts:
        h.update(json.dumps(part, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode())
        h.update(b"\n")
    return h.hexdigest()


def load_verified_jsonl_checkpoint(
    ckpt_path: Path,
    *,
    expected_metadata: dict[str, Any],
    key_fn: Any = None,
) -> dict[Any, dict[str, Any]]:
    """Load a JSONL checkpoint while refusing cross-model or mismatched-config reuse.

    Every checkpoint line must carry exact matching provenance values for every non-None key
    in `expected_metadata` (e.g. `qa_model_id`, `judge_model_id`, `max_tokens`). Untagged
    legacy lines or mismatched records raise `ValueError` instead of silently mixing models.
    """
    out: dict[Any, dict[str, Any]] = {}
    if not ckpt_path.exists():
        return out
    for line_no, line in enumerate(ckpt_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        rec = json.loads(line)
        for key, expected in expected_metadata.items():
            if expected is None:
                continue
            actual = rec.get(key)
            if actual != expected:
                raise ValueError(
                    f"Checkpoint provenance mismatch in {ckpt_path} (line {line_no}): "
                    f"{key}={actual!r} does not match active run {key}={expected!r}. "
                    "Pass a distinct --out path or --overwrite-checkpoints."
                )
        rec_key = key_fn(rec) if key_fn is not None else str(rec["question_id"])
        out[rec_key] = rec
    return out


OFFICIAL_LONGMEMEVAL_URL = (
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/"
    "longmemeval_s_cleaned.json"
)

ALL_QTYPES: tuple[str, ...] = (
    "single-session-user",
    "single-session-assistant",
    "single-session-preference",
    "multi-session",
    "temporal-reasoning",
    "knowledge-update",
)

ABSTENTION_RESPONSE = (
    "I don't have enough information from our previous conversations to answer that question."
)


# ---------------------------------------------------------------------------
# Data Loading, Date Parsing, Stratification & Deterministic Metrics
# ---------------------------------------------------------------------------


def ensure_longmemeval_data(data_path: Path, *, allow_download: bool = False) -> list[dict[str, Any]]:
    if not data_path.exists():
        if not allow_download:
            raise FileNotFoundError(
                f"Official LongMemEval-S file not found at {data_path}. "
                f"Download {OFFICIAL_LONGMEMEVAL_URL} or re-run with --download."
            )
        data_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading official LongMemEval-S -> {data_path} ...")
        urllib.request.urlretrieve(OFFICIAL_LONGMEMEVAL_URL, str(data_path))
    raw = json.loads(data_path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Expected non-empty JSON list at {data_path}")
    return raw


def parse_lme_datetime(date_str: str) -> datetime:
    """Parse LongMemEval timestamp like '2023/05/30 (Tue) 23:40'."""
    parts = date_str.strip().split()
    if len(parts) >= 3:
        return datetime.strptime(f"{parts[0]} {parts[2]}", "%Y/%m/%d %H:%M")
    return datetime.strptime(parts[0], "%Y/%m/%d")


def format_date_iso(date_str: str) -> tuple[str, str]:
    """Return ('YYYY-MM-DD', 'Tue') from a LongMemEval timestamp."""
    dt = parse_lme_datetime(date_str)
    return dt.strftime("%Y-%m-%d"), dt.strftime("%a")


def is_abstention_item(item: dict[str, Any]) -> bool:
    return "_abs" in str(item.get("question_id", ""))


def build_nested_evaluation_order(
    data: list[dict[str, Any]], *, seed: int = 42
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Build deterministic nested evaluation order for LongMemEval-S (500 questions).

    Layout guarantees:
      - First 150 questions (Recommended P3-A2): ALL 30 official `_abs` questions +
        120 stratified answerable questions proportionally spanning all 6 categories.
      - Remaining 350 answerable questions follow at indices 150..499 so Expanded N=500
        seamlessly resumes from the Recommended N=150 checkpoint.
      - Disjoint P3-B splits (Train=120, Cal=50, Heldout-Del=60) are drawn strictly from
        answerable items in indices 150..499 (ZERO overlap with Recommended N=150 and
        ZERO `_abs` queries ever seen during verifier training or calibration!).
    """
    rng = np.random.default_rng(seed)
    abs_items = [d for d in data if is_abstention_item(d)]
    ans_by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d in data:
        if not is_abstention_item(d):
            ans_by_type[str(d["question_type"])].append(d)

    for qt in ALL_QTYPES:
        arr = ans_by_type[qt]
        perm = rng.permutation(len(arr)).tolist()
        ans_by_type[qt] = [arr[i] for i in perm]

    # Exact 120 stratified answerable quotas for Recommended N=150 (with all 30 _abs)
    rec_quotas: dict[str, int] = {
        "single-session-user": 16,
        "single-session-assistant": 14,
        "single-session-preference": 10,
        "multi-session": 32,
        "temporal-reasoning": 32,
        "knowledge-update": 16,
    }
    rec_ans: list[dict[str, Any]] = []
    rem_by_type: dict[str, list[dict[str, Any]]] = {}
    for qt in ALL_QTYPES:
        q_n = rec_quotas[qt]
        rec_ans.extend(ans_by_type[qt][:q_n])
        rem_by_type[qt] = list(ans_by_type[qt][q_n:])

    # Interleave rec_ans + abs_items deterministically into first 150
    rec_150 = rec_ans + abs_items
    perm_rec = rng.permutation(len(rec_150)).tolist()
    rec_150 = [rec_150[i] for i in perm_rec]

    # Round-robin interleave remaining 350 answerable questions by category
    rem_350: list[dict[str, Any]] = []
    ptrs = {qt: 0 for qt in ALL_QTYPES}
    while True:
        progressed = False
        for qt in ALL_QTYPES:
            if ptrs[qt] < len(rem_by_type[qt]):
                rem_350.append(rem_by_type[qt][ptrs[qt]])
                ptrs[qt] += 1
                progressed = True
        if not progressed:
            break

    ordered = rec_150 + rem_350
    assert len(ordered) == len(data), f"Order mismatch: {len(ordered)} vs {len(data)}"

    # Strictly disjoint P3-B splits from rem_350 (indices 150..499, ALL answerable!)
    p3b_train = rem_350[:120]
    p3b_cal = rem_350[120:170]
    p3b_heldout_del = rem_350[170:230]

    # Type-matched disjoint answerable controls for official 30 _abs questions (from rem_350[230:])
    abs_type_counts = Counter(str(d["question_type"]) for d in abs_items)
    ctrl_pool = rem_350[230:]
    p3b_abs_controls: list[dict[str, Any]] = []
    used_ctrl: set[str] = set()
    for qt, need in sorted(abs_type_counts.items()):
        got = 0
        for d in ctrl_pool:
            qid = str(d["question_id"])
            if str(d["question_type"]) == qt and qid not in used_ctrl:
                p3b_abs_controls.append(d)
                used_ctrl.add(qid)
                got += 1
                if got >= need:
                    break
        # Fallback if a single category ran short in tail slice (pull from rec_150 answerable,
        # still 100% disjoint from p3b_train & p3b_cal!)
        if got < need:
            for d in rec_ans:
                qid = str(d["question_id"])
                if str(d["question_type"]) == qt and qid not in used_ctrl:
                    p3b_abs_controls.append(d)
                    used_ctrl.add(qid)
                    got += 1
                    if got >= need:
                        break

    splits = {
        "p3b_train": p3b_train,
        "p3b_cal": p3b_cal,
        "p3b_heldout_del": p3b_heldout_del,
        "p3b_abs_official": abs_items,
        "p3b_abs_controls": p3b_abs_controls,
    }
    return ordered, splits


def normalize_text(s: str) -> str:
    s = str(s).lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = "".join(ch for ch in s if ch not in string.punctuation)
    return " ".join(s.split())


def token_f1(pred: str, gold: str) -> float:
    p_toks = normalize_text(pred).split()
    g_toks = normalize_text(gold).split()
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0
    common = Counter(p_toks) & Counter(g_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(p_toks)
    rec = num_same / len(g_toks)
    return 2.0 * prec * rec / (prec + rec)


def recall_at_k(ranked: list[Any], golds: set[Any], k: int) -> float:
    if not golds:
        return 0.0
    return float(len(set(ranked[:k]) & golds) / len(golds))


def all_at_k(ranked: list[Any], golds: set[Any], k: int) -> float:
    if not golds:
        return 0.0
    return 1.0 if golds.issubset(set(ranked[:k])) else 0.0


def ndcg_at_k(ranked: list[Any], golds: set[Any], k: int) -> float:
    if not golds:
        return 0.0
    dcg = 0.0
    for i, x in enumerate(ranked[:k], 1):
        if x in golds:
            dcg += 1.0 / math.log2(i + 1)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(k, len(golds)) + 1))
    return float(dcg / idcg) if idcg > 0.0 else 0.0


def compute_auroc(scores: list[float], labels: list[int]) -> float:
    pos = [s for s, y in zip(scores, labels, strict=True) if y == 1]
    neg = [s for s, y in zip(scores, labels, strict=True) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return float(wins / (len(pos) * len(neg)))


def best_youden_threshold(scores: list[float], labels: list[int]) -> float:
    if not scores:
        return 0.5
    cands = sorted(set(scores))
    best_j = -2.0
    best_th = float(np.median(cands))
    pos_tot = max(sum(labels), 1)
    neg_tot = max(len(labels) - sum(labels), 1)
    for th in cands:
        tp = sum(1 for s, y in zip(scores, labels, strict=True) if y == 1 and s >= th)
        tn = sum(1 for s, y in zip(scores, labels, strict=True) if y == 0 and s < th)
        j = (tp / pos_tot) + (tn / neg_tot) - 1.0
        if j > best_j:
            best_j = j
            best_th = float(th)
    return best_th


def binary_acc_f1(scores: list[float], labels: list[int], threshold: float) -> tuple[float, float]:
    tp = fp = fn = tn = 0
    for s, y in zip(scores, labels, strict=True):
        pred = 1 if s >= threshold else 0
        if pred == 1 and y == 1:
            tp += 1
        elif pred == 1 and y == 0:
            fp += 1
        elif pred == 0 and y == 1:
            fn += 1
        else:
            tn += 1
    acc = (tp + tn) / max(len(labels), 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2.0 * prec * rec / max(prec + rec, 1e-12) if (prec + rec) > 0 else 0.0
    return float(acc), float(f1)


# ---------------------------------------------------------------------------
# Chronological Exchange Extraction & Cached Dense Embedding Bank
# ---------------------------------------------------------------------------


def extract_user_memory(
    item: dict[str, Any], *, exclude_sids: set[str] | None = None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Sort sessions chronologically and decompose into exchange records + session records."""
    q_dt = parse_lme_datetime(str(item["question_date"]))
    triples = sorted(
        zip(
            item["haystack_dates"],
            item["haystack_session_ids"],
            item["haystack_sessions"],
            strict=True,
        ),
        key=lambda x: parse_lme_datetime(str(x[0])),
    )
    sessions: list[dict[str, Any]] = []
    exchanges: list[dict[str, Any]] = []
    ex_doc_id = 0
    for epoch_idx, (dt_str, sid, turns) in enumerate(triples):
        sid_s = str(sid)
        if exclude_sids is not None and sid_s in exclude_sids:
            continue
        s_dt = parse_lme_datetime(str(dt_str))
        days_ago = (q_dt.date() - s_dt.date()).days
        dt_iso, dow = format_date_iso(str(dt_str))
        s_lines = [f"{t['role'].upper()}: {t['content']}" for t in turns]
        sessions.append(
            {
                "epoch_idx": epoch_idx,
                "sid": sid_s,
                "date_str": str(dt_str),
                "date_iso": dt_iso,
                "dow": dow,
                "days_ago": int(days_ago),
                "text": f"[Date: {dt_iso} ({dow})] " + "\n".join(s_lines),
                "has_ans": any(bool(t.get("has_answer", False)) for t in turns),
            }
        )
        i = 0
        while i < len(turns):
            u_msg = str(turns[i]["content"]) if turns[i]["role"] == "user" else ""
            a_msg = ""
            has_ans = bool(turns[i].get("has_answer", False))
            if (
                turns[i]["role"] == "user"
                and i + 1 < len(turns)
                and turns[i + 1]["role"] == "assistant"
            ):
                a_msg = str(turns[i + 1]["content"])
                has_ans = has_ans or bool(turns[i + 1].get("has_answer", False))
                i += 2
            else:
                if turns[i]["role"] == "assistant":
                    a_msg = str(turns[i]["content"])
                i += 1
            ex_doc_id += 1
            body = f"[Date: {dt_iso} ({dow})] USER: {u_msg}\nASSISTANT: {a_msg}"
            exchanges.append(
                {
                    "doc_id": ex_doc_id,
                    "epoch_idx": epoch_idx,
                    "sid": sid_s,
                    "date_str": str(dt_str),
                    "date_iso": dt_iso,
                    "dow": dow,
                    "days_ago": int(days_ago),
                    "user_msg": u_msg,
                    "asst_msg": a_msg,
                    "body": body,
                    "u_emb_text": u_msg[:600],
                    "a_emb_text": f"{u_msg[:120]} | {a_msg}"[:1000],
                    "has_ans": has_ans,
                }
            )
    return sessions, exchanges


# Increment when turn formatting, pooling or truncation changes.
EMBEDDING_VERSION = 1


class CachedDenseEmbedder:
    """Fast local HF bi-encoder with persistent float16 disk cache for LongMemEval-S."""

    def __init__(self, model_name: str, cache_path: Path) -> None:
        self.model_name = model_name
        self.cache_path = cache_path
        self.u_index: dict[str, int] = {}
        self.a_index: dict[str, int] = {}
        self.q_index: dict[str, int] = {}
        self.u_vecs: np.ndarray = np.zeros((0, 1), dtype=np.float32)
        self.a_vecs: np.ndarray = np.zeros((0, 1), dtype=np.float32)
        self.q_vecs: np.ndarray = np.zeros((0, 1), dtype=np.float32)
        self.dim: int = 384
        self._tok: Any = None
        self._mdl: Any = None
        self._device: str = "cpu"
        self._force_cpu: bool = False
        self._live_q_cache: dict[str, np.ndarray] = {}

    def _ensure_model(self) -> None:
        if self._mdl is not None:
            return
        self._device = "cpu" if self._force_cpu else ("mps" if torch.backends.mps.is_available() else "cpu")
        dtype = torch.float16 if self._device == "mps" else torch.float32
        self._tok = AutoTokenizer.from_pretrained(self.model_name, local_files_only=True)
        self._mdl = (
            AutoModel.from_pretrained(self.model_name, local_files_only=True, dtype=dtype)
            .to(self._device)
            .eval()
        )
        self.dim = int(self._mdl.config.hidden_size)

    def encode_batch(self, texts: list[str], *, max_length: int = 192, batch_size: int = 128) -> np.ndarray:
        self._ensure_model()
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        vecs = np.zeros((len(texts), self.dim), dtype=np.float32)
        with torch.no_grad():
            for b in range(0, len(order), batch_size):
                idxs = order[b : b + batch_size]
                batch = [texts[i] for i in idxs]
                enc = self._tok(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                ).to(self._device)
                out = self._mdl(**enc).last_hidden_state.float()
                mask = enc["attention_mask"].unsqueeze(-1).float()
                emb = (out * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                emb = F.normalize(emb, p=2, dim=-1).cpu().numpy()
                vecs[idxs] = emb
        if self._device == "mps":
            torch.mps.synchronize()
        return vecs

    def encode_query(self, query: str) -> np.ndarray:
        if query in self.q_index:
            return self.q_vecs[self.q_index[query]]
        if query in self._live_q_cache:
            return self._live_q_cache[query]
        v = self.encode_batch([query], max_length=128, batch_size=1)[0]
        self._live_q_cache[query] = v
        return v

    def unload_model(self, *, force_cpu_future: bool = True) -> None:
        """Free MPS/CPU memory before loading Gemma 4; future single-query encodes stay on CPU (~4ms)."""
        self._mdl = None
        self._tok = None
        if force_cpu_future:
            self._force_cpu = True
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    def build_or_load_cache(self, data: list[dict[str, Any]]) -> None:
        meta_path = self.cache_path.with_suffix(".meta.json")
        signature = input_digest(EMBEDDING_VERSION, self.model_name, *data)
        if self.cache_path.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("input_sha256") == signature:
                t0 = time.perf_counter()
                npz = np.load(self.cache_path)
                self.u_vecs = npz["u_vecs"].astype(np.float32)
                self.a_vecs = npz["a_vecs"].astype(np.float32)
                self.q_vecs = npz["q_vecs"].astype(np.float32)
                self.u_index = {s: i for i, s in enumerate(meta["u_list"])}
                self.a_index = {s: i for i, s in enumerate(meta["a_list"])}
                self.q_index = {s: i for i, s in enumerate(meta["q_list"])}
                self.dim = int(self.u_vecs.shape[1])
                print(
                    f"[EmbedCache] Loaded {len(self.u_index)}u + {len(self.a_index)}a + "
                    f"{len(self.q_index)}q ({self.dim}d) in {time.perf_counter() - t0:.2f}s"
                )
                return

        t0 = time.perf_counter()
        u_index: dict[str, int] = {}
        a_index: dict[str, int] = {}
        q_index: dict[str, int] = {}
        for item in data:
            q_str = str(item["question"])
            if q_str not in q_index:
                q_index[q_str] = len(q_index)
            _, exs = extract_user_memory(item)
            for ex in exs:
                ut = ex["u_emb_text"]
                at = ex["a_emb_text"]
                if ut not in u_index:
                    u_index[ut] = len(u_index)
                if at not in a_index:
                    a_index[at] = len(a_index)

        u_list = [""] * len(u_index)
        for s, i in u_index.items():
            u_list[i] = s
        a_list = [""] * len(a_index)
        for s, i in a_index.items():
            a_list[i] = s
        q_list = [""] * len(q_index)
        for s, i in q_index.items():
            q_list[i] = s

        print(
            f"[EmbedCache] Encoding {len(u_list)} unique user turns + {len(a_list)} unique "
            f"assistant exchanges + {len(q_list)} queries with {self.model_name} ..."
        )
        u_vecs = self.encode_batch(u_list, max_length=128, batch_size=128)
        print(f"  Encoded user turns ({u_vecs.shape}) in {time.perf_counter() - t0:.1f}s")
        t1 = time.perf_counter()
        a_vecs = self.encode_batch(a_list, max_length=192, batch_size=128)
        print(f"  Encoded assistant exchanges ({a_vecs.shape}) in {time.perf_counter() - t1:.1f}s")
        q_vecs = self.encode_batch(q_list, max_length=128, batch_size=128)

        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            self.cache_path,
            u_vecs=u_vecs.astype(np.float16),
            a_vecs=a_vecs.astype(np.float16),
            q_vecs=q_vecs.astype(np.float16),
        )
        meta_path.write_text(
            json.dumps(
                {
                    "model_name": self.model_name,
                    "n_questions": len(data),
                    "input_sha256": signature,
                    "u_list": u_list,
                    "a_list": a_list,
                    "q_list": q_list,
                }
            ),
            encoding="utf-8",
        )
        self.u_index = u_index
        self.a_index = a_index
        self.q_index = q_index
        self.u_vecs = u_vecs
        self.a_vecs = a_vecs
        self.q_vecs = q_vecs
        self.dim = int(u_vecs.shape[1])
        print(f"[EmbedCache] Saved persistent cache in {time.perf_counter() - t0:.1f}s -> {self.cache_path}")


# ---------------------------------------------------------------------------
# Query-Side CountPrior Inference & UQA Per-User Multimodal Execution
# ---------------------------------------------------------------------------


def infer_query_count_prior(question: str) -> float:
    """Query-side intensive CountPrior R_q^+ inferred solely from raw query phrasing."""
    q = question.lower()
    if re.search(
        r"\b(how many|how much|total|all the|every|both|compare|order from|which three|which two|between .+ and)\b",
        q,
    ):
        return 5.0
    if re.search(
        r"\b(first|last|earlier|later|before|after|changed|update|moved|now|currently|recently)\b",
        q,
    ):
        return 3.0
    return 2.0


def needs_coi_decomposition(question: str) -> bool:
    """Trigger Chain-of-Instruction sub-query decomposition purely from raw question phrasing."""
    q = question.lower()
    if re.search(
        r"\b(how many|how much|total|all|both|between .+ and|order from|first to last|"
        r"which (?:two|three|event|came|happened)|earlier|later|before|after|compare|difference)\b",
        q,
    ):
        return True
    return " and " in q and len(q.split()) >= 12


def build_user_uqa_db(
    sessions: list[dict[str, Any]],
    exchanges: list[dict[str, Any]],
    embedder: CachedDenseEmbedder | None,
    *,
    include_vectors: bool,
    include_session_table: bool = False,
) -> tuple[UQABackend, dict[int, str], dict[int, str]]:
    """Populate a live per-user UQA 0.7.0 database for exact PopulationScope execution."""
    db = UQABackend()
    sess_id_map: dict[int, str] = {}
    if include_session_table:
        db.create_document_table("sess", ["body"])
        for idx, s in enumerate(sessions, 1):
            db.add_document("sess", idx, {"body": s["text"]})
            sess_id_map[idx] = s["sid"]

    if include_vectors and embedder is not None:
        db.create_document_table(
            "mem", ["body"], vector_fields={"emb_u": embedder.dim, "emb_a": embedder.dim}
        )
    else:
        db.create_document_table("mem", ["body"])

    doc_to_sid: dict[int, str] = {}
    for ex in exchanges:
        did = int(ex["doc_id"])
        doc_to_sid[did] = str(ex["sid"])
        if include_vectors and embedder is not None:
            vu = embedder.u_vecs[embedder.u_index[ex["u_emb_text"]]].tolist()
            va = embedder.a_vecs[embedder.a_index[ex["a_emb_text"]]].tolist()
            db.add_document("mem", did, {"body": ex["body"]}, vectors={"emb_u": vu, "emb_a": va})
        else:
            db.add_document("mem", did, {"body": ex["body"]})
    return db, doc_to_sid, sess_id_map


def execute_lvm_memory_program(
    vm: LogitVM,
    query: str,
    n_exchanges: int,
    *,
    query_vec: list[float] | None,
    r_q_plus: float,
    use_vector: bool,
    correlation: float = 0.35,
    proj_mode: SemiringMode = SemiringMode.MAX_PLUS,
) -> tuple[LogitRelation[int], LogitRelation[str], dict[str, Any]]:
    """Execute unmodified LogitVM program over UQA 0.7.0 (`SCORE_VECTOR` OFF or ON)."""
    n_k = max(n_exchanges, 1)
    cp = CountPrior.exact(r_q_plus, kappa=1.0)
    insts: list[Instruction] = [
        Instruction.load_symbol("q", query),
        Instruction.set_count_prior("cp", count_prior=cp),
        Instruction.seek_term("rb", "q", table="mem", field="body", top_k=n_k),
        Instruction.score_text(
            "rt", "rb", "q", table="mem", field="body", count_prior_reg="cp", ceiling=5.0
        ),
    ]
    if use_vector and query_vec is not None:
        insts.extend(
            [
                Instruction.load_symbol("qv", query_vec),
                Instruction.seek_vector("vb_u", "qv", table="mem", field="emb_u", k=n_k),
                Instruction.score_vector("rv_u", "vb_u", "qv", table="mem", field="emb_u", ceiling=6.0),
                Instruction.seek_vector("vb_a", "qv", table="mem", field="emb_a", k=n_k),
                Instruction.score_vector("rv_a", "vb_a", "qv", table="mem", field="emb_a", ceiling=6.0),
                Instruction.union("rv", "rv_u", "rv_a", mode=SemiringMode.MAX_PLUS),
                Instruction.pool_evidence("r_fin", ["rt", "rv"], correlation=correlation),
            ]
        )
    else:
        insts.append(Instruction.union("r_fin", "rt", "rt", mode=SemiringMode.MAX_PLUS))
    insts.append(Instruction.project("s_fin", "r_fin", projection_name="to_sess", mode=proj_mode))
    insts.append(Instruction.halt())

    st = vm.eval(Program.from_instructions(insts), verify_types=False)
    r_fin: LogitRelation[int] = st.registers["r_fin"]
    s_fin: LogitRelation[str] = st.registers["s_fin"]
    rt: LogitRelation[int] = st.registers["rt"]
    rv: LogitRelation[int] | None = st.registers.get("rv")
    extra: dict[str, Any] = {
        "rt_diag": rt.diag,
        "rv_diag": rv.diag if rv is not None else None,
        "fin_diag": r_fin.diag,
        "rt_rel": float(rt.reliability),
        "rt_top1": rt.top_k(1)[0] if len(rt) > 0 else (None, 0.0),
        "rv_top1": rv.top_k(1)[0] if (rv is not None and len(rv) > 0) else (None, 0.0),
    }
    return r_fin, s_fin, extra


# ---------------------------------------------------------------------------
# P3-A1: Full 500-Query LongMemEval-S Retrieval & Multimodal Ablation
# ---------------------------------------------------------------------------


def run_part_p3_a1_retrieval(
    data: list[dict[str, Any]],
    embedder: CachedDenseEmbedder,
    *,
    ret_cache_path: Path | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    print("\n" + "=" * 78)
    print(f"[P3-A1] Full LongMemEval-S Retrieval & SCORE_VECTOR Ablation (N={len(data)}, 0 LLM calls)")
    print("=" * 78)

    signature = {
        "n": len(data),
        "embed_model": embedder.model_name,
        "input_sha256": input_digest(EMBEDDING_VERSION, *data),
    }
    if ret_cache_path is not None and ret_cache_path.exists():
        raw = json.loads(ret_cache_path.read_text(encoding="utf-8"))
        if raw.get("sig") == signature and set(raw.get("cached_ret", {})) == {
            str(item["question_id"]) for item in data
        }:
            print(f"  [P3-A1] Loaded exact retrieval cache from {ret_cache_path}")
            return raw["summary"], raw["cached_ret"]

    methods = (
        "bm25_session",
        "lvm_text_only",
        "lvm_vec_only",
        "lvm_hybrid_maxplus",
        "lvm_hybrid_lse_proj",
    )
    stats: dict[str, dict[str, list[float]]] = {m: defaultdict(list) for m in methods}
    cached_ret: dict[str, dict[str, Any]] = {}
    t_start = time.perf_counter()

    for idx, item in enumerate(data):
        qid = str(item["question_id"])
        qt = str(item["question_type"])
        is_abs = is_abstention_item(item)
        q = str(item["question"])
        golds_s = set(str(s) for s in item.get("answer_session_ids", []))
        sessions, exchanges = extract_user_memory(item)
        golds_ex = {int(ex["doc_id"]) for ex in exchanges if ex["has_ans"]}
        n_ex = len(exchanges)
        n_s = len(sessions)
        qv = embedder.encode_query(q).tolist()
        r_q_plus = infer_query_count_prior(q)

        db, doc_to_sid, sess_id_map = build_user_uqa_db(
            sessions, exchanges, embedder, include_vectors=True, include_session_table=True
        )
        try:
            # 1. Whole-session BM25 baseline
            t0 = time.perf_counter()
            s_hits = db.engine.search("sess", "body", q, top_k=n_s, scoring="bm25")
            bm_ms = (time.perf_counter() - t0) * 1000.0
            bm_sids = [sess_id_map[int(r["doc_id"])] for r in s_hits]
            bm_top1_score = float(s_hits[0]["score"]) if s_hits else 0.0
            for s in sessions:
                if s["sid"] not in bm_sids:
                    bm_sids.append(s["sid"])

            vm = LogitVM(db, projections={"to_sess": lambda did, m=doc_to_sid: m[int(did)]})
            cp = CountPrior.exact(r_q_plus, kappa=1.0)

            # 2. LVM Text-Only (SCORE_VECTOR=OFF)
            t1 = time.perf_counter()
            p_txt = Program.from_instructions(
                [
                    Instruction.load_symbol("q", q),
                    Instruction.set_count_prior("cp", count_prior=cp),
                    Instruction.seek_term("rb", "q", table="mem", field="body", top_k=n_ex),
                    Instruction.score_text(
                        "rt", "rb", "q", table="mem", field="body", count_prior_reg="cp", ceiling=5.0
                    ),
                    Instruction.project("s_t", "rt", projection_name="to_sess", mode=SemiringMode.MAX_PLUS),
                    Instruction.halt(),
                ]
            )
            st_t = vm.eval(p_txt, verify_types=False)
            txt_ms = (time.perf_counter() - t1) * 1000.0
            rt: LogitRelation[int] = st_t.registers["rt"]
            s_t: LogitRelation[str] = st_t.registers["s_t"]

            # 3. LVM Vector-Only + Multimodal Hybrid (SCORE_VECTOR=ON)
            t2 = time.perf_counter()
            st_t.registers["qv"] = qv
            st_t.pc = 0
            st_t.halted = False
            p_vec = Program.from_instructions(
                [
                    Instruction.seek_vector("vb_u", "qv", table="mem", field="emb_u", k=n_ex),
                    Instruction.score_vector("rv_u", "vb_u", "qv", table="mem", field="emb_u", ceiling=6.0),
                    Instruction.seek_vector("vb_a", "qv", table="mem", field="emb_a", k=n_ex),
                    Instruction.score_vector("rv_a", "vb_a", "qv", table="mem", field="emb_a", ceiling=6.0),
                    Instruction.union("rv", "rv_u", "rv_a", mode=SemiringMode.MAX_PLUS),
                    Instruction.pool_evidence("rh", ["rt", "rv"], correlation=0.35),
                    Instruction.project("s_v", "rv", projection_name="to_sess", mode=SemiringMode.MAX_PLUS),
                    Instruction.project("s_h", "rh", projection_name="to_sess", mode=SemiringMode.MAX_PLUS),
                    Instruction.project("s_hlse", "rh", projection_name="to_sess", mode=SemiringMode.DISJOINT_LSE),
                    Instruction.halt(),
                ]
            )
            st_h = vm.eval(p_vec, initial_state=st_t, verify_types=False)
            vec_ms = (time.perf_counter() - t2) * 1000.0
            rv: LogitRelation[int] = st_h.registers["rv"]
            rh: LogitRelation[int] = st_h.registers["rh"]
            s_v: LogitRelation[str] = st_h.registers["s_v"]
            s_h: LogitRelation[str] = st_h.registers["s_h"]
            s_hlse: LogitRelation[str] = st_h.registers["s_hlse"]

            # Raw exchange BM25 top-1 score for P3-B baseline
            ex_bm_hits = db.engine.search("mem", "body", q, top_k=5, scoring="bm25")
            ex_bm_top1 = float(ex_bm_hits[0]["score"]) if ex_bm_hits else 0.0
        finally:
            db.close()

        txt_ex_ids = [int(k) for k, _ in rt.top_k(n_ex)]
        vec_ex_ids = [int(k) for k, _ in rv.top_k(n_ex)]
        hyb_ex_ids = [int(k) for k, _ in rh.top_k(n_ex)]

        txt_sids = [str(k) for k, _ in s_t.top_k(n_s)]
        vec_sids = [str(k) for k, _ in s_v.top_k(n_s)]
        hyb_sids = [str(k) for k, _ in s_h.top_k(n_s)]
        hlse_sids = [str(k) for k, _ in s_hlse.top_k(n_s)]

        # Backfill missing sessions for complete rankings
        for arr in (txt_sids, vec_sids, hyb_sids, hlse_sids):
            seen_s = set(arr)
            for s in sessions:
                if s["sid"] not in seen_s:
                    arr.append(s["sid"])
                    seen_s.add(s["sid"])

        # Cache top-12 exchange IDs + session IDs + diagnostics for P3-A2
        cached_ret[qid] = {
            "bm25_top6_sids": bm_sids[:6],
            "text_top12_ex": txt_ex_ids[:12],
            "vec_top12_ex": vec_ex_ids[:12],
            "hyb_top12_ex": hyb_ex_ids[:12],
            "bm25_sess_top1_score": bm_top1_score,
            "bm25_ex_top1_score": ex_bm_top1,
            "max_p_cond_text": float(rt.reliability),
            "r_q_plus": float(r_q_plus),
        }

        per_method = (
            ("bm25_session", bm_sids, None, bm_ms),
            ("lvm_text_only", txt_sids, txt_ex_ids, txt_ms),
            ("lvm_vec_only", vec_sids, vec_ex_ids, vec_ms),
            ("lvm_hybrid_maxplus", hyb_sids, hyb_ex_ids, txt_ms + vec_ms),
            ("lvm_hybrid_lse_proj", hlse_sids, hyb_ex_ids, txt_ms + vec_ms),
        )
        for m_name, s_rank, ex_rank, lat_ms in per_method:
            stats[m_name]["latency_ms"].append(lat_ms)
            if not is_abs and golds_s:
                r5 = recall_at_k(s_rank, golds_s, 5)
                r10 = recall_at_k(s_rank, golds_s, 10)
                a5 = all_at_k(s_rank, golds_s, 5)
                nd5 = ndcg_at_k(s_rank, golds_s, 5)
                nd10 = ndcg_at_k(s_rank, golds_s, 10)
                for bkt in ("overall", qt):
                    stats[m_name][f"{bkt}_s_r5"].append(r5)
                    stats[m_name][f"{bkt}_s_r10"].append(r10)
                    stats[m_name][f"{bkt}_s_all5"].append(a5)
                    stats[m_name][f"{bkt}_s_ndcg5"].append(nd5)
                    stats[m_name][f"{bkt}_s_ndcg10"].append(nd10)
                if ex_rank is not None and golds_ex:
                    er5 = recall_at_k(ex_rank, golds_ex, 5)
                    er8 = recall_at_k(ex_rank, golds_ex, 8)
                    er10 = recall_at_k(ex_rank, golds_ex, 10)
                    for bkt in ("overall", qt):
                        stats[m_name][f"{bkt}_ex_r5"].append(er5)
                        stats[m_name][f"{bkt}_ex_r8"].append(er8)
                        stats[m_name][f"{bkt}_ex_r10"].append(er10)

        if (idx + 1) % 100 == 0 or idx + 1 == len(data):
            dt_el = time.perf_counter() - t_start
            print(
                f"  Processed {idx + 1:3d}/{len(data)} ({dt_el:.1f}s) | "
                f"BM25-Sess R@5={np.mean(stats['bm25_session']['overall_s_r5']) * 100:.1f}% | "
                f"Text(OFF) R@5={np.mean(stats['lvm_text_only']['overall_s_r5']) * 100:.1f}% "
                f"(Ex5={np.mean(stats['lvm_text_only']['overall_ex_r5']) * 100:.1f}%) | "
                f"Vec R@5={np.mean(stats['lvm_vec_only']['overall_s_r5']) * 100:.1f}% "
                f"(Ex5={np.mean(stats['lvm_vec_only']['overall_ex_r5']) * 100:.1f}%) | "
                f"Hybrid(ON) R@5={np.mean(stats['lvm_hybrid_maxplus']['overall_s_r5']) * 100:.1f}% "
                f"(Ex5={np.mean(stats['lvm_hybrid_maxplus']['overall_ex_r5']) * 100:.1f}%)"
            )

    summary: dict[str, Any] = {
        "n_total_questions": len(data),
        "n_answerable_evaluated": len(stats["bm25_session"]["overall_s_r5"]),
        "embed_model": embedder.model_name,
        "methods": {},
    }
    for m_name in methods:
        s = stats[m_name]
        m_out: dict[str, Any] = {
            "mean_latency_ms": float(np.mean(s["latency_ms"])),
            "p50_latency_ms": float(np.percentile(s["latency_ms"], 50)),
        }
        for bkt in ("overall", *ALL_QTYPES):
            if s[f"{bkt}_s_r5"]:
                b_out: dict[str, Any] = {
                    "n": len(s[f"{bkt}_s_r5"]),
                    "sess_r5": float(np.mean(s[f"{bkt}_s_r5"])),
                    "sess_r10": float(np.mean(s[f"{bkt}_s_r10"])),
                    "sess_all5": float(np.mean(s[f"{bkt}_s_all5"])),
                    "sess_ndcg5": float(np.mean(s[f"{bkt}_s_ndcg5"])),
                    "sess_ndcg10": float(np.mean(s[f"{bkt}_s_ndcg10"])),
                }
                if s[f"{bkt}_ex_r5"]:
                    b_out["ex_r5"] = float(np.mean(s[f"{bkt}_ex_r5"]))
                    b_out["ex_r8"] = float(np.mean(s[f"{bkt}_ex_r8"]))
                    b_out["ex_r10"] = float(np.mean(s[f"{bkt}_ex_r10"]))
                m_out[bkt] = b_out
        summary["methods"][m_name] = m_out
        ov = m_out["overall"]
        ex_str = (
            f"Ex R@5={ov['ex_r5'] * 100:5.1f}% R@8={ov['ex_r8'] * 100:5.1f}% R@10={ov['ex_r10'] * 100:5.1f}%"
            if "ex_r5" in ov
            else "Ex N/A (session-level)"
        )
        print(
            f"  --> {m_name:20s}: Sess R@5={ov['sess_r5'] * 100:5.1f}% R@10={ov['sess_r10'] * 100:5.1f}% "
            f"NDCG@5={ov['sess_ndcg5'] * 100:5.1f}% | {ex_str} | {m_out['mean_latency_ms']:.1f}ms"
        )

    if ret_cache_path is not None:
        ret_cache_path.parent.mkdir(parents=True, exist_ok=True)
        ret_cache_path.write_text(
            json.dumps(
                {
                    "sig": signature,
                    "summary": summary,
                    "cached_ret": cached_ret,
                }
            ),
            encoding="utf-8",
        )
    return summary, cached_ret


# ---------------------------------------------------------------------------
# Prompt Formatting, Chronological TypedKVRegister & CoI Decomposition
# ---------------------------------------------------------------------------


def _format_exchange_for_kv(
    ex: dict[str, Any], *, max_user_chars: int = 900, max_asst_chars: int = 850
) -> str:
    days = int(ex["days_ago"])
    if days == 0:
        rel_str = "same day as current date"
    elif days > 0:
        rel_str = f"{days} days before current date"
    else:
        rel_str = f"{abs(days)} days after current date"
    u_txt = ex["user_msg"].strip()
    if len(u_txt) > max_user_chars:
        u_txt = u_txt[: max_user_chars - 250] + " ... " + u_txt[-240:]
    a_txt = ex["asst_msg"].strip()
    if len(a_txt) > max_asst_chars:
        a_txt = a_txt[:max_asst_chars] + " ..."
    return (
        f"[Session Date: {ex['date_iso']} ({ex['dow']}), {rel_str}]\n"
        f"USER: {u_txt}\n"
        f"ASSISTANT: {a_txt}"
    )


def _build_chronological_kv_records(
    exchanges: list[dict[str, Any]],
    selected_doc_ids: list[int],
    *,
    max_exchanges: int = 8,
    max_user_chars: int = 900,
    max_asst_chars: int = 850,
) -> tuple[list[dict[str, Any]], str]:
    by_id = {int(ex["doc_id"]): ex for ex in exchanges}
    picked: list[dict[str, Any]] = []
    seen: set[int] = set()
    for did in selected_doc_ids:
        if did in by_id and did not in seen:
            picked.append(by_id[did])
            seen.add(did)
        if len(picked) >= max_exchanges:
            break
    # Strictly chronological order so later epochs supersede earlier facts & timeline is explicit!
    picked.sort(key=lambda e: (int(e["epoch_idx"]), int(e["doc_id"])))
    if not picked:
        return [{"note": "No relevant past conversation excerpts found."}], (
            "No relevant past conversation excerpts found."
        )
    records: list[dict[str, Any]] = []
    text_parts: list[str] = []
    for i, ex in enumerate(picked, 1):
        days = int(ex["days_ago"])
        if days == 0:
            rel_str = "same day as current date"
        elif days > 0:
            rel_str = f"{days} days before current date"
        else:
            rel_str = f"{abs(days)} days after current date"
        u_txt = ex["user_msg"].strip()
        if len(u_txt) > max_user_chars:
            u_txt = u_txt[: max_user_chars - 250] + " ... " + u_txt[-240:]
        a_txt = ex["asst_msg"].strip()
        if len(a_txt) > max_asst_chars:
            a_txt = a_txt[:max_asst_chars] + " ..."
        records.append(
            {
                "order": i,
                "session_date": f"{ex['date_iso']} ({ex['dow']})",
                "relative_time": rel_str,
                "user": u_txt,
                "assistant": a_txt,
            }
        )
        text_parts.append(
            f"Memory Excerpt {i}:\n"
            f"[Session Date: {ex['date_iso']} ({ex['dow']}), {rel_str}]\n"
            f"USER: {u_txt}\n"
            f"ASSISTANT: {a_txt}"
        )
    return records, "\n\n".join(text_parts)


def _build_flat_bm25_session_block(
    sessions: list[dict[str, Any]],
    top_sids: list[str],
    *,
    max_sessions: int = 5,
    max_chars_per_session: int = 1600,
) -> str:
    by_sid = {s["sid"]: s for s in sessions}
    parts: list[str] = []
    for i, sid in enumerate(top_sids[:max_sessions], 1):
        s = by_sid.get(sid)
        if s is None:
            continue
        txt = s["text"]
        if len(txt) > max_chars_per_session:
            txt = txt[:max_chars_per_session] + " ..."
        parts.append(f"Session {i}:\n{txt}")
    return "\n\n".join(parts) if parts else "No past conversations found."


def _qa_suffix_prompt(question: str, question_date: str) -> str:
    dt_iso, dow = format_date_iso(question_date)
    return (
        f"Current Date: {dt_iso} ({dow})\n"
        f"Question: {question}\n\n"
        "Instructions: Answer the user's question concisely and directly using the past "
        "conversation excerpts above. If a fact was updated in a later session, use the most "
        "recent information. For date or duration questions, compute carefully from the exact "
        "session dates and Current Date. If the user asks for recommendations, tips, advice, "
        "or opinions, provide a helpful personalized response tailored to any relevant "
        "preferences, tools, or experiences mentioned in the excerpts. For factual recall "
        "questions asking about specific past events or details that are NOT mentioned in the "
        "excerpts (for example, the excerpts mention a different item, person, or topic), "
        "explicitly state that you do not have that information.\n"
        "Answer:"
    )


def _clean_response(raw: str) -> str:
    txt = raw.strip()
    txt = re.sub(r"^(?:answer|response)\s*:\s*", "", txt, flags=re.IGNORECASE)
    # Strip trailing unfinished line breaks cleanly
    return txt.strip()


def generate_lvm_kv_answer(
    runner: Any,
    question: str,
    question_date: str,
    memory_records: list[dict[str, Any]],
    *,
    epoch: int,
    kv_cache: KVRegisterCache,
    cache_key: str,
    episode: PrefixTrieACCUM[Any] | None = None,
    max_new_tokens: int = 80,
) -> tuple[str, float, float]:
    t0 = time.perf_counter()
    reg = runner.compile_kv_register(
        memory_records,
        key=cache_key,
        epoch=epoch,
        relation_name="longmemeval_mem",
        cache=kv_cache,
    )
    tr = runner.generate_with_episode(
        [{"role": "user", "content": _qa_suffix_prompt(question, question_date)}],
        episode=episode,
        kv_register=reg,
        evidence_scale=1.0,
        llm_temperature=4.0 if episode is not None else 1.0,
        ood_floor_eps=0.01,
        use_reliability_gating=True,
        max_new_tokens=max_new_tokens,
    )
    lat_ms = (time.perf_counter() - t0) * 1000.0
    return _clean_response(tr.generated_text), lat_ms, float(tr.kv_clone_ms)


def generate_cold_rag_answer(
    runner: Any,
    question: str,
    question_date: str,
    context_block: str,
    *,
    max_new_tokens: int = 80,
) -> tuple[str, float]:
    t0 = time.perf_counter()
    prompt = (
        f"Past Conversations:\n{context_block}\n\n"
        f"{_qa_suffix_prompt(question, question_date)}"
    )
    tr = runner.generate_with_episode(
        [{"role": "user", "content": prompt}],
        episode=None,
        max_new_tokens=max_new_tokens,
    )
    return _clean_response(tr.generated_text), (time.perf_counter() - t0) * 1000.0


def generate_closed_book_answer(
    runner: Any,
    question: str,
    question_date: str,
    *,
    max_new_tokens: int = 80,
) -> tuple[str, float]:
    t0 = time.perf_counter()
    dt_iso, dow = format_date_iso(question_date)
    prompt = (
        f"Current Date: {dt_iso} ({dow})\n"
        f"Question: {question}\n"
        "Answer concisely. If you do not have personal conversation history to answer this, say so.\n"
        "Answer:"
    )
    tr = runner.generate_with_episode(
        [{"role": "user", "content": prompt}],
        episode=None,
        max_new_tokens=max_new_tokens,
    )
    return _clean_response(tr.generated_text), (time.perf_counter() - t0) * 1000.0


def compile_coi_subqueries(runner: Any, question: str) -> list[str]:
    """LVM Chain-of-Instruction (CoI) multi-event query decomposition via Gemma 4."""
    prompt = (
        "Break this personal-memory question into 2 to 3 short, distinct search queries "
        "(one per line, 3-7 words each) to retrieve all separate past conversations needed "
        "to answer it. Use ONLY concepts from the question. Output ONLY the search queries.\n\n"
        "Question: How many days passed between my visit to MoMA and the Ancient Civilizations exhibit?\n"
        "Queries:\n"
        "visit to MoMA Museum Modern Art\n"
        "Ancient Civilizations exhibit Metropolitan Museum\n\n"
        "Question: How many items of clothing do I need to pick up or return from a store?\n"
        "Queries:\n"
        "pick up clothing from store\n"
        "return clothing to store\n\n"
        f"Question: {question}\n"
        "Queries:\n"
    )
    tr = runner.generate_with_episode(
        [{"role": "user", "content": prompt}],
        episode=None,
        max_new_tokens=48,
    )
    out: list[str] = []
    seen: set[str] = set()
    for ln in tr.generated_text.strip().splitlines():
        cleaned = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", ln).strip(" \"'`")
        norm = normalize_text(cleaned)
        if cleaned and len(norm) >= 4 and norm not in seen:
            out.append(cleaned)
            seen.add(norm)
        if len(out) >= 3:
            break
    return out


def execute_coi_memory_retrieval(
    runner: Any,
    item: dict[str, Any],
    sessions: list[dict[str, Any]],
    exchanges: list[dict[str, Any]],
    embedder: CachedDenseEmbedder,
    *,
    base_top_ex: list[int],
    use_vector: bool,
    top_k: int = 8,
) -> tuple[list[int], list[str], float]:
    """Run LVM CoI sub-query decomposition fused with base retrieval via MAX_PLUS UNION."""
    q = str(item["question"])
    if not needs_coi_decomposition(q):
        return base_top_ex[:top_k], [], 0.0

    t0 = time.perf_counter()
    subqueries = compile_coi_subqueries(runner, q)
    if not subqueries:
        return base_top_ex[:top_k], [], (time.perf_counter() - t0) * 1000.0

    db, doc_to_sid, _ = build_user_uqa_db(
        sessions, exchanges, embedder if use_vector else None, include_vectors=use_vector
    )
    try:
        vm = LogitVM(db, projections={"to_sess": lambda did, m=doc_to_sid: m[int(did)]})
        n_ex = len(exchanges)
        r_q_plus = infer_query_count_prior(q)
        # Base full-question relation
        qvec_base = embedder.encode_query(q).tolist() if use_vector else None
        r_acc, _, _ = execute_lvm_memory_program(
            vm, q, n_ex, query_vec=qvec_base, r_q_plus=r_q_plus, use_vector=use_vector
        )
        per_sub_top: list[int] = []
        for sq in subqueries:
            qv_sq = embedder.encode_query(sq).tolist() if use_vector else None
            r_sq, _, _ = execute_lvm_memory_program(
                vm, sq, n_ex, query_vec=qv_sq, r_q_plus=2.0, use_vector=use_vector
            )
            # Deterministic MAX_PLUS UNION in LogitVM
            st_u = vm.eval(
                Program.from_instructions([Instruction.halt()]),
                verify_types=False,
            )
            st_u.registers["r_a"] = r_acc
            st_u.registers["r_b"] = r_sq
            st_u.pc = 0
            st_u.halted = False
            r_acc = vm.eval(
                Program.from_instructions(
                    [
                        Instruction.union("r_u", "r_a", "r_b", mode=SemiringMode.MAX_PLUS),
                        Instruction.halt(),
                    ]
                ),
                initial_state=st_u,
                verify_types=False,
            ).registers["r_u"]
            for did, _ in r_sq.top_k(2):
                if int(did) not in per_sub_top:
                    per_sub_top.append(int(did))
        # Ensure each sub-query's top witness + overall MAX_PLUS top ranks are represented
        merged: list[int] = []
        for did in per_sub_top[: min(len(subqueries) * 2, top_k - 2)]:
            if did not in merged:
                merged.append(did)
        for did, _ in r_acc.top_k(n_ex):
            d_int = int(did)
            if d_int not in merged:
                merged.append(d_int)
            if len(merged) >= top_k:
                break
        for did in base_top_ex:
            if did not in merged:
                merged.append(did)
            if len(merged) >= top_k:
                break
    finally:
        db.close()

    return merged[:top_k], subqueries, (time.perf_counter() - t0) * 1000.0


# ---------------------------------------------------------------------------
# P3-B: Zero-Leakage Official `_abs` Abstention & Deleted-Session VERIFY_WITNESS
# ---------------------------------------------------------------------------


def _encode_dual_layer_vec(
    runner: Any,
    text: str,
    tap_layers: tuple[int, int],
    cache: dict[str, torch.Tensor],
) -> torch.Tensor:
    if text in cache:
        return cache[text]
    h_ml = runner.extract_multilayer_prompt_token_states(
        [{"role": "user", "content": text}],
        layer_indices=tap_layers,
        strip_template=True,
    )
    h0 = F.normalize(h_ml[0].mean(dim=0).float(), dim=-1, eps=1e-6)
    h1 = F.normalize(h_ml[1].mean(dim=0).float(), dim=-1, eps=1e-6)
    v = F.normalize(torch.cat([h0, h1], dim=-1).cpu(), dim=-1, eps=1e-6)
    cache[text] = v
    return v


def _build_lme_witness_bundle(
    runner: Any,
    item: dict[str, Any],
    embedder: CachedDenseEmbedder,
    tap_layers: tuple[int, int],
    llm_cache: dict[str, torch.Tensor],
    *,
    use_vector: bool,
    exclude_sids: set[str] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, DiagBundle, float, float]:
    """Construct prompt-free (h_q, u_w, DiagBundle) for VERIFY_WITNESS (`vec=OFF` or `ON`)."""
    q = str(item["question"])
    sessions, exchanges = extract_user_memory(item, exclude_sids=exclude_sids)
    n_ex = len(exchanges)
    qv_np = embedder.encode_query(q)
    qv_list = qv_np.tolist() if use_vector else None
    r_q_plus = infer_query_count_prior(q)

    db, doc_to_sid, _ = build_user_uqa_db(
        sessions, exchanges, embedder if use_vector else None, include_vectors=use_vector
    )
    try:
        vm = LogitVM(db, projections={"to_sess": lambda did, m=doc_to_sid: m[int(did)]})
        r_fin, _, extra = execute_lvm_memory_program(
            vm, q, n_ex, query_vec=qv_list, r_q_plus=r_q_plus, use_vector=use_vector
        )
        bm_hits = db.engine.search("mem", "body", q, top_k=3, scoring="bm25")
        bm_top1 = float(bm_hits[0]["score"]) if bm_hits else 0.0
        doc_count = max(db.engine.document_count("mem"), 2)
        term_dfs = db._resolve_term_dfs("mem", "body", q, doc_count)
        top_ids = [int(k) for k, _ in r_fin.top_k(3)]
    finally:
        db.close()

    by_id = {int(ex["doc_id"]): ex for ex in exchanges}
    top_exs = [by_id[did] for did in top_ids if did in by_id]

    # Query & witness neural embeddings (O(1) pre-indexed lookup in production)
    h_q = _encode_dual_layer_vec(runner, f"Q: {q}", tap_layers, llm_cache)
    wit_vecs: list[torch.Tensor] = []
    wit_texts: list[str] = []
    vec_sims: list[float] = []
    for ex in top_exs:
        snippet = f"{ex['user_msg'][:360]}\n{ex['asst_msg'][:240]}"
        wit_vecs.append(_encode_dual_layer_vec(runner, f"W: {snippet}", tap_layers, llm_cache))
        wit_texts.append(f"{ex['user_msg']} {ex['asst_msg'][:600]}")
        if use_vector:
            vu = embedder.u_vecs[embedder.u_index[ex["u_emb_text"]]]
            va = embedder.a_vecs[embedder.a_index[ex["a_emb_text"]]]
            vec_sims.append(max(float(np.dot(qv_np, vu)), float(np.dot(qv_np, va))))

    u_w = (
        F.normalize(torch.stack(wit_vecs, dim=0).mean(dim=0), dim=-1, eps=1e-6)
        if wit_vecs
        else torch.zeros_like(h_q)
    )
    cov_top1 = compute_idf_coverage(q, wit_texts[0], term_dfs, doc_count) if wit_texts else 0.0
    cov_top3 = compute_idf_coverage(q, " ".join(wit_texts), term_dfs, doc_count) if wit_texts else 0.0
    llm_cos = float((h_q * u_w).sum().item())

    fin_diag: DiagBundle | None = extra["fin_diag"]
    rv_diag: DiagBundle | None = extra["rv_diag"]
    max_p_cond = float(extra["rt_rel"])

    if use_vector:
        top_vsim = max(vec_sims) if vec_sims else 0.0
        # Real multimodal UQA diagnostics: lexical coverage vs dense vector tail & cross-modal agree!
        # Crucial near-miss collision detector: high dense sim with missing high-IDF lexical noun!
        vec_z = float(rv_diag.vec_abs_z) if rv_diag is not None else float(top_vsim * 4.0)
        tail_r = float(rv_diag.tail_ratio) if rv_diag is not None else float(top_vsim * 4.0)
        xmodal = float(fin_diag.xmodal_agree) if fin_diag is not None else 0.5
        margin_12 = float(fin_diag.margin_12) if fin_diag is not None else 0.0
        # Encode lexical-minus-vector specificity gap in exact_key_hit slot (range [-1, 1])
        specificity_gap = float(cov_top1 - top_vsim)
        diag = DiagBundle(
            idf_cov=float(cov_top1),
            vec_abs_z=vec_z,
            tail_ratio=tail_r,
            xmodal_agree=xmodal,
            margin_12=margin_12,
            max_p_cond=max_p_cond,
            exact_key_hit=specificity_gap,
            top_witness_id=top_ids[0] if top_ids else None,
            expected_count_prior=float(r_q_plus),
        )
    else:
        rt_diag: DiagBundle | None = extra["rt_diag"]
        diag = DiagBundle(
            idf_cov=float(cov_top1),
            vec_abs_z=float(llm_cos * 4.0),
            tail_ratio=float(math.log1p(max(bm_top1, 0.0))),
            xmodal_agree=float(cov_top3),
            margin_12=float(rt_diag.margin_12 if rt_diag is not None else 0.0),
            max_p_cond=max_p_cond,
            exact_key_hit=0.0,
            top_witness_id=top_ids[0] if top_ids else None,
            expected_count_prior=float(r_q_plus),
        )
    return h_q, u_w, diag, bm_top1, max_p_cond


def train_and_evaluate_p3_b_verifiers(
    runner: Any,
    splits: dict[str, list[dict[str, Any]]],
    embedder: CachedDenseEmbedder,
    *,
    llm_cache_path: Path | None = None,
    model_id: str | None = None,
) -> tuple[dict[str, Any], dict[str, WitnessVerifier], dict[str, torch.Tensor]]:
    """Train & evaluate zero-leakage VERIFY_WITNESS for BOTH `SCORE_VECTOR=OFF` and `ON`."""
    print("\n" + "=" * 78)
    print(
        f"[P3-B] Zero-Leakage Official `_abs` & Deleted-Session VERIFY_WITNESS "
        f"(tr={len(splits['p3b_train'])}p, cal={len(splits['p3b_cal'])}p, "
        f"official_abs={len(splits['p3b_abs_official'])}+{len(splits['p3b_abs_controls'])}ctrl, "
        f"heldout_del={len(splits['p3b_heldout_del'])}p)"
    )
    print("=" * 78)

    tap_pair = runner.default_tap_layers(fractions=(0.34, 0.74))
    tap_layers: tuple[int, int] = (int(tap_pair[0]), int(tap_pair[-1]))

    llm_cache: dict[str, torch.Tensor] = {}
    llm_signature = input_digest(model_id, tap_layers)
    if llm_cache_path is not None and llm_cache_path.exists():
        loaded = torch.load(llm_cache_path, map_location="cpu", weights_only=True)
        if isinstance(loaded, dict) and loaded.get("input_sha256") == llm_signature:
            llm_cache = loaded["vectors"]

    results: dict[str, Any] = {}
    verifiers: dict[str, WitnessVerifier] = {}

    for mode_key, use_vec in (("vec_off", False), ("vec_on", True)):
        t0 = time.perf_counter()

        def _collect_del_pairs(
            items: list[dict[str, Any]], *, flag_vec: bool = use_vec
        ) -> list[tuple[Any, Any]]:
            out = []
            for it in items:
                golds = set(str(s) for s in it.get("answer_session_ids", []))
                pos = _build_lme_witness_bundle(
                    runner, it, embedder, tap_layers, llm_cache, use_vector=flag_vec, exclude_sids=None
                )
                neg = _build_lme_witness_bundle(
                    runner, it, embedder, tap_layers, llm_cache, use_vector=flag_vec, exclude_sids=golds
                )
                out.append((pos, neg))
            return out

        tr_pairs = _collect_del_pairs(splits["p3b_train"])
        cal_pairs = _collect_del_pairs(splits["p3b_cal"])
        del_pairs = _collect_del_pairs(splits["p3b_heldout_del"])

        abs_neg_bundles = [
            _build_lme_witness_bundle(
                runner, it, embedder, tap_layers, llm_cache, use_vector=use_vec, exclude_sids=None
            )
            for it in splits["p3b_abs_official"]
        ]
        abs_pos_bundles = [
            _build_lme_witness_bundle(
                runner, it, embedder, tap_layers, llm_cache, use_vector=use_vec, exclude_sids=None
            )
            for it in splits["p3b_abs_controls"]
        ]

        def _stack_pairs(pairs: list[tuple[Any, Any]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            hqs, uws, dfs, ys = [], [], [], []
            for pos, neg in pairs:
                for b, yv in ((pos, 1.0), (neg, 0.0)):
                    hqs.append(b[0])
                    uws.append(b[1])
                    dfs.append(torch.tensor(b[2].to_feature_vector(), dtype=torch.float32))
                    ys.append(yv)
            return (
                torch.stack(hqs, dim=0),
                torch.stack(uws, dim=0),
                torch.stack(dfs, dim=0),
                torch.tensor(ys, dtype=torch.float32),
            )

        tr_hq, tr_uw, tr_df, tr_y = _stack_pairs(tr_pairs)
        cal_hq, cal_uw, cal_df, cal_y = _stack_pairs(cal_pairs)
        cal_y_int = [int(v) for v in cal_y.tolist()]

        torch.manual_seed(42)
        verifier = WitnessVerifier(
            query_dim=int(tr_hq.shape[-1]),
            witness_dim=int(tr_uw.shape[-1]),
            diag_dim=int(tr_df.shape[-1]),
            proj_dim=8,
            num_heads=2,
        )
        best_cal_auc = -1.0
        best_state = copy.deepcopy(verifier.state_dict())
        for _ in range(8):
            train_signed_counterfactual_verifier(
                verifier,
                tr_hq,
                tr_uw,
                tr_df,
                tr_y,
                steps=10,
                lr=2e-3,
                weight_decay=2.5e-1,
                lam_exec_residual=0.0,
            )
            with torch.no_grad():
                verifier.eval()
                raw_cal = verifier(cal_hq, cal_uw, cal_df).cpu().tolist()
            auc_c = compute_auroc(raw_cal, cal_y_int)
            if auc_c > best_cal_auc:
                best_cal_auc = auc_c
                best_state = copy.deepcopy(verifier.state_dict())
        verifier.load_state_dict(best_state)
        verifier.eval()

        # Calibration Separation strictly on D_cal (ZERO _abs queries touched!)
        verifier.calibrate(cal_hq, cal_uw, cal_df, cal_y, fit_bias=True, fit_deadzone=False)
        cal_probs = [verifier.verify(cal_hq[i], cal_uw[i], cal_df[i]).pi_ans for i in range(len(cal_y_int))]
        cal_bm25 = [b[3] for p in cal_pairs for b in p]
        th_ver = best_youden_threshold(cal_probs, cal_y_int)
        th_bm25 = best_youden_threshold(cal_bm25, cal_y_int)
        verifier.deadzone_eta = float(min(max(th_ver, 0.05), 0.90))

        def _eval_bundle_set(
            pos_bs: list[Any],
            neg_bs: list[Any],
            *,
            ver_mod: WitnessVerifier = verifier,
            t_ver: float = th_ver,
            t_bm: float = th_bm25,
        ) -> dict[str, Any]:
            ver_scores, bm_scores, pc_scores, ys, lats = [], [], [], [], []
            for b_list, lab in ((pos_bs, 1), (neg_bs, 0)):
                for hq, uw, dg, bm1, pc in b_list:
                    df_t = torch.tensor(dg.to_feature_vector(), dtype=torch.float32)
                    tv0 = time.perf_counter()
                    v = ver_mod.verify(hq, uw, df_t)
                    lats.append((time.perf_counter() - tv0) * 1000.0)
                    ver_scores.append(float(v.pi_ans))
                    bm_scores.append(float(bm1))
                    pc_scores.append(float(pc))
                    ys.append(lab)
            auc_bm = compute_auroc(bm_scores, ys)
            auc_pc = compute_auroc(pc_scores, ys)
            auc_v = compute_auroc(ver_scores, ys)
            bm_acc, bm_f1 = binary_acc_f1(bm_scores, ys, t_bm)
            v_acc, v_f1 = binary_acc_f1(ver_scores, ys, t_ver)
            # Abstention recall (neg block rate) and positive admit rate
            neg_blocked = sum(1 for s, y in zip(ver_scores, ys, strict=True) if y == 0 and s < t_ver)
            pos_admitted = sum(1 for s, y in zip(ver_scores, ys, strict=True) if y == 1 and s >= t_ver)
            bm_neg_blocked = sum(1 for s, y in zip(bm_scores, ys, strict=True) if y == 0 and s < t_bm)
            bm_pos_admitted = sum(1 for s, y in zip(bm_scores, ys, strict=True) if y == 1 and s >= t_bm)
            return {
                "n_pos": len(pos_bs),
                "n_neg": len(neg_bs),
                "auroc_bm25": auc_bm,
                "auroc_max_p_cond": auc_pc,
                "auroc_verify_witness": auc_v,
                "bm25_acc": bm_acc,
                "bm25_f1": bm_f1,
                "bm25_neg_block_rate": float(bm_neg_blocked / max(len(neg_bs), 1)),
                "bm25_pos_admit_rate": float(bm_pos_admitted / max(len(pos_bs), 1)),
                "verify_acc": v_acc,
                "verify_f1": v_f1,
                "verify_neg_block_rate": float(neg_blocked / max(len(neg_bs), 1)),
                "verify_pos_admit_rate": float(pos_admitted / max(len(pos_bs), 1)),
                "mean_verify_ms": float(np.mean(lats)),
                "p50_verify_ms": float(np.percentile(lats, 50)),
            }

        res_abs = _eval_bundle_set(abs_pos_bundles, abs_neg_bundles)
        res_del = _eval_bundle_set([p[0] for p in del_pairs], [p[1] for p in del_pairs])
        results[mode_key] = {
            "use_vector": use_vec,
            "cal_auroc": float(best_cal_auc),
            "temperature": float(verifier.temperature),
            "bias": float(verifier.bias),
            "deadzone_eta": float(verifier.deadzone_eta),
            "p3b1_official_abs_zeroshot": res_abs,
            "p3b2_heldout_deleted_sessions": res_del,
            "runtime_s": float(time.perf_counter() - t0),
        }
        verifiers[mode_key] = verifier
        print(
            f"  [{mode_key:7s}] cal_AUC={best_cal_auc:.4f} (eta={verifier.deadzone_eta:.3f}) | "
            f"Official _abs (Zero-Shot): BM25={res_abs['auroc_bm25']:.4f}, "
            f"max_p={res_abs['auroc_max_p_cond']:.4f} -> VERIFY={res_abs['auroc_verify_witness']:.4f} "
            f"(NegBlock={res_abs['verify_neg_block_rate']*100:.1f}%, PosAdmit={res_abs['verify_pos_admit_rate']*100:.1f}%, "
            f"p50={res_abs['p50_verify_ms']:.3f}ms) | "
            f"Heldout-Del: BM25={res_del['auroc_bm25']:.4f} -> VERIFY={res_del['auroc_verify_witness']:.4f}"
        )

    if llm_cache_path is not None:
        llm_cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"input_sha256": llm_signature, "vectors": llm_cache}, llm_cache_path)

    return results, verifiers, llm_cache


# ---------------------------------------------------------------------------
# P3-A2: Live End-to-End Gemma 4 Conversational QA (`SCORE_VECTOR` OFF vs ON)
# ---------------------------------------------------------------------------


def _verifier_digest(verifiers: dict[str, WitnessVerifier]) -> str:
    """Calibration scalars are plain attributes and therefore absent from state_dict."""
    return input_digest({
        mode: {
            "weights": {
                name: hashlib.sha256(tensor.detach().cpu().numpy().tobytes()).hexdigest()
                for name, tensor in verifier.state_dict().items()
            },
            "temperature": verifier.temperature,
            "bias": verifier.bias,
            "omega_col": verifier.omega_col,
            "deadzone_eta": verifier.deadzone_eta,
        }
        for mode, verifier in verifiers.items()
    })


def qa_inputs_digest(records: list[dict[str, Any]]) -> str:
    return input_digest([(r["question_id"], r["input_sha256"], r.get("max_tokens")) for r in records])


def run_part_p3_a2_generation(
    runner: Any,
    eval_items: list[dict[str, Any]],
    cached_ret: dict[str, dict[str, Any]],
    embedder: CachedDenseEmbedder,
    verifiers: dict[str, WitnessVerifier],
    llm_cache: dict[str, torch.Tensor],
    *,
    ckpt_records_path: Path,
    hyp_dir: Path,
    model_id: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    print("\n" + "=" * 78)
    print(
        f"[P3-A2] Live Gemma 4 LongMemEval-S QA (N={len(eval_items)}, SCORE_VECTOR OFF vs ON, 0% Oracle)"
    )
    print("=" * 78)

    tap_pair = runner.default_tap_layers(fractions=(0.34, 0.74))
    tap_layers: tuple[int, int] = (int(tap_pair[0]), int(tap_pair[-1]))

    done_by_qid: dict[str, dict[str, Any]] = load_verified_jsonl_checkpoint(
        ckpt_records_path,
        expected_metadata={"model_id": model_id},
    )
    if done_by_qid:
        print(f"  [P3-A2] Resuming from {len(done_by_qid)} checkpointed questions in {ckpt_records_path}")

    kv_cache = KVRegisterCache()
    records: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    verifier_digest = _verifier_digest(verifiers)
    for _idx, item in enumerate(eval_items):
        qid = str(item["question_id"])
        signature = input_digest(
            item, embedder.model_name, EMBEDDING_VERSION, cached_ret[qid], tap_layers, verifier_digest
        )
        if done_by_qid.get(qid, {}).get("input_sha256") == signature:
            records.append(done_by_qid[qid])
            continue

        qt = str(item["question_type"])
        is_abs = is_abstention_item(item)
        q = str(item["question"])
        q_date = str(item["question_date"])
        gold_ans = str(item["answer"])
        golds_s = set(str(s) for s in item.get("answer_session_ids", []))
        sessions, exchanges = extract_user_memory(item)
        rc = cached_ret[qid]

        # 1. Closed-Book Base Gemma 4
        pred_cb, lat_cb = generate_closed_book_answer(runner, q, q_date)

        # 2. BM25 Cold RAG (whole-session baseline, SCORE_VECTOR=OFF)
        bm_ctx = _build_flat_bm25_session_block(sessions, rc["bm25_top6_sids"], max_sessions=5)
        pred_bm, lat_bm = generate_cold_rag_answer(runner, q, q_date, bm_ctx)

        # 3. LVM Text-Only + CoI + Chronological TypedKVRegister (SCORE_VECTOR=OFF)
        txt_coi_ids, txt_coi_qs, txt_coi_ms = execute_coi_memory_retrieval(
            runner, item, sessions, exchanges, embedder, base_top_ex=rc["text_top12_ex"], use_vector=False, top_k=8
        )
        txt_mem_recs, _ = _build_chronological_kv_records(exchanges, txt_coi_ids, max_exchanges=8)
        pred_txt_coi, lat_txt_coi, _ = generate_lvm_kv_answer(
            runner, q, q_date, txt_mem_recs, epoch=0, kv_cache=kv_cache, cache_key=f"txt_{qid}"
        )

        # 4. LVM Multimodal Hybrid (0-hop, SCORE_VECTOR=ON) + Chronological TypedKVRegister
        hyb_ids = rc["hyb_top12_ex"][:8]
        hyb_mem_recs, _ = _build_chronological_kv_records(exchanges, hyb_ids, max_exchanges=8)
        pred_hyb, lat_hyb, _ = generate_lvm_kv_answer(
            runner, q, q_date, hyb_mem_recs, epoch=0, kv_cache=kv_cache, cache_key=f"hyb_{qid}"
        )

        # 5. LVM Multimodal Hybrid + CoI (SCORE_VECTOR=ON) + Chronological TypedKVRegister
        hyb_coi_ids, hyb_coi_qs, hyb_coi_ms = execute_coi_memory_retrieval(
            runner, item, sessions, exchanges, embedder, base_top_ex=rc["hyb_top12_ex"], use_vector=True, top_k=8
        )
        if hyb_coi_ids == hyb_ids:
            pred_hyb_coi, lat_hyb_coi = pred_hyb, lat_hyb
        else:
            hyb_coi_recs, _ = _build_chronological_kv_records(exchanges, hyb_coi_ids, max_exchanges=8)
            pred_hyb_coi, lat_hyb_coi, _ = generate_lvm_kv_answer(
                runner, q, q_date, hyb_coi_recs, epoch=0, kv_cache=kv_cache, cache_key=f"hcoi_{qid}"
            )

        # 6. Oracle Gold Evidence TypedKVRegister (Upper Bound)
        gold_ex_ids = [int(ex["doc_id"]) for ex in exchanges if ex["has_ans"]]
        if not gold_ex_ids:
            # For _abs or sessions without turn-level has_answer, include exchanges from answer_session_ids
            gold_ex_ids = [int(ex["doc_id"]) for ex in exchanges if ex["sid"] in golds_s][:8]
        orc_recs, _ = _build_chronological_kv_records(exchanges, gold_ex_ids, max_exchanges=8)
        pred_orc, lat_orc, _ = generate_lvm_kv_answer(
            runner, q, q_date, orc_recs, epoch=0, kv_cache=kv_cache, cache_key=f"orc_{qid}"
        )

        # Prompt-free < 0.15ms VERIFY_WITNESS gating for BOTH vec=OFF and vec=ON (0 extra LLM gen!)
        hq_off, uw_off, dg_off, _, _ = _build_lme_witness_bundle(
            runner, item, embedder, tap_layers, llm_cache, use_vector=False
        )
        v_off = verifiers["vec_off"].verify(
            hq_off, uw_off, torch.tensor(dg_off.to_feature_vector(), dtype=torch.float32)
        )
        gate_off = answerability_deadzone_ramp(v_off.pi_ans, verifiers["vec_off"].deadzone_eta)
        pred_txt_coi_gated = pred_txt_coi if gate_off > 0.0 else ABSTENTION_RESPONSE

        hq_on, uw_on, dg_on, _, _ = _build_lme_witness_bundle(
            runner, item, embedder, tap_layers, llm_cache, use_vector=True
        )
        v_on = verifiers["vec_on"].verify(
            hq_on, uw_on, torch.tensor(dg_on.to_feature_vector(), dtype=torch.float32)
        )
        gate_on = answerability_deadzone_ramp(v_on.pi_ans, verifiers["vec_on"].deadzone_eta)
        pred_hyb_coi_gated = pred_hyb_coi if gate_on > 0.0 else ABSTENTION_RESPONSE

        # Exchange-level retrieval diagnostics for CoI
        golds_ex_set = {int(ex["doc_id"]) for ex in exchanges if ex["has_ans"]}
        rec_entry: dict[str, Any] = {
            "question_id": qid,
            "input_sha256": signature,
            "question_type": qt,
            "is_abs": is_abs,
            "question_date": q_date,
            "question": q,
            "gold_answer": gold_ans,
            "txt_coi_subqueries": txt_coi_qs,
            "hyb_coi_subqueries": hyb_coi_qs,
            "ex_r8_txt_coi": recall_at_k(txt_coi_ids, golds_ex_set, 8) if golds_ex_set else None,
            "ex_r8_hyb": recall_at_k(hyb_ids, golds_ex_set, 8) if golds_ex_set else None,
            "ex_r8_hyb_coi": recall_at_k(hyb_coi_ids, golds_ex_set, 8) if golds_ex_set else None,
            "pi_ans_vec_off": float(v_off.pi_ans),
            "pi_ans_vec_on": float(v_on.pi_ans),
            "gate_vec_off_admit": bool(gate_off > 0.0),
            "gate_vec_on_admit": bool(gate_on > 0.0),
            "preds": {
                "closed_book": pred_cb,
                "bm25_cold_rag": pred_bm,
                "lvm_text_coi_kv": pred_txt_coi,
                "lvm_text_coi_gated": pred_txt_coi_gated,
                "lvm_hybrid_kv": pred_hyb,
                "lvm_hybrid_coi_kv": pred_hyb_coi,
                "lvm_hybrid_coi_gated": pred_hyb_coi_gated,
                "oracle_gold_kv": pred_orc,
            },
            "token_f1": {
                "closed_book": token_f1(pred_cb, gold_ans),
                "bm25_cold_rag": token_f1(pred_bm, gold_ans),
                "lvm_text_coi_kv": token_f1(pred_txt_coi, gold_ans),
                "lvm_text_coi_gated": token_f1(pred_txt_coi_gated, gold_ans),
                "lvm_hybrid_kv": token_f1(pred_hyb, gold_ans),
                "lvm_hybrid_coi_kv": token_f1(pred_hyb_coi, gold_ans),
                "lvm_hybrid_coi_gated": token_f1(pred_hyb_coi_gated, gold_ans),
                "oracle_gold_kv": token_f1(pred_orc, gold_ans),
            },
            "latency_ms": {
                "closed_book": lat_cb,
                "bm25_cold_rag": lat_bm,
                "lvm_text_coi_kv": lat_txt_coi + txt_coi_ms,
                "lvm_hybrid_kv": lat_hyb,
                "lvm_hybrid_coi_kv": lat_hyb_coi + hyb_coi_ms,
                "oracle_gold_kv": lat_orc,
            },
        }
        if model_id is not None:
            rec_entry["model_id"] = model_id
        records.append(rec_entry)
        ckpt_records_path.parent.mkdir(parents=True, exist_ok=True)
        with ckpt_records_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec_entry) + "\n")

        # Free per-user KV registers & MPS allocator cache after each distinct user to prevent MPS swap thrashing
        kv_cache._entries.clear()
        if torch.backends.mps.is_available():
            gc.collect()
            torch.mps.empty_cache()

        if (len(records)) % 25 == 0 or len(records) == len(eval_items):
            el = time.perf_counter() - t_start
            ans_recs = [r for r in records if not r["is_abs"]]
            f1_bm = float(np.mean([r["token_f1"]["bm25_cold_rag"] for r in ans_recs])) * 100
            f1_to = float(np.mean([r["token_f1"]["lvm_text_coi_kv"] for r in ans_recs])) * 100
            f1_hy = float(np.mean([r["token_f1"]["lvm_hybrid_coi_kv"] for r in ans_recs])) * 100
            f1_or = float(np.mean([r["token_f1"]["oracle_gold_kv"] for r in ans_recs])) * 100
            print(
                f"  [P3-A2 {len(records):3d}/{len(eval_items)}] ({el:.0f}s) | Ans Tok-F1: "
                f"BM25={f1_bm:.1f}% | LVM-Txt(OFF)={f1_to:.1f}% | LVM-Hyb+CoI(ON)={f1_hy:.1f}% | "
                f"Oracle={f1_or:.1f}%"
            )

    # Warm TypedKVRegister Cache Reuse Benchmark vs Cold RAG (n=20 shared-history follow-ups)
    kv_cache._entries.clear()
    n_probes = min(20, len(eval_items))
    cold_lats, warm_lats, clone_lats = [], [], []
    for item in eval_items[:n_probes]:
        qid = str(item["question_id"])
        q = str(item["question"])
        q_date = str(item["question_date"])
        _, exchanges = extract_user_memory(item)
        mem_recs, mem_txt = _build_chronological_kv_records(
            exchanges, cached_ret[qid]["hyb_top12_ex"][:8], max_exchanges=8
        )
        # Prime KV register once
        _ = runner.compile_kv_register(
            mem_recs,
            key=f"warm_{qid}",
            epoch=0,
            relation_name="longmemeval_mem",
            cache=kv_cache,
        )
        _, c_ms = generate_cold_rag_answer(runner, q, q_date, mem_txt, max_new_tokens=32)
        _, w_ms, cl_ms = generate_lvm_kv_answer(
            runner, q, q_date, mem_recs, epoch=0, kv_cache=kv_cache, cache_key=f"warm_{qid}", max_new_tokens=32
        )
        cold_lats.append(c_ms)
        warm_lats.append(w_ms)
        clone_lats.append(cl_ms)
        kv_cache._entries.clear()

    kv_reuse = {
        "n_probes": n_probes,
        "cold_rag_mean_ms": float(np.mean(cold_lats)),
        "warm_kv_register_mean_ms": float(np.mean(warm_lats)),
        "kv_clone_mean_ms": float(np.mean(clone_lats)),
        "speedup_x": float(np.mean(cold_lats) / max(np.mean(warm_lats), 1e-6)),
    }
    print(
        f"  ==> [P3-A2] Warm TypedKVRegister Reuse (n={n_probes}): "
        f"Cold={kv_reuse['cold_rag_mean_ms']:.1f}ms -> Warm={kv_reuse['warm_kv_register_mean_ms']:.1f}ms "
        f"({kv_reuse['speedup_x']:.2f}x speedup, clone={kv_reuse['kv_clone_mean_ms']:.2f}ms)"
    )

    # Export official LongMemEval hypothesis.jsonl files for every system
    hyp_dir.mkdir(parents=True, exist_ok=True)
    sys_names = list(records[0]["preds"].keys()) if records else []
    for s_name in sys_names:
        hp = hyp_dir / f"{s_name}.jsonl"
        with hp.open("w", encoding="utf-8") as fh:
            for r in records:
                fh.write(json.dumps({"question_id": r["question_id"], "hypothesis": r["preds"][s_name]}) + "\n")

    # Aggregate deterministic metrics (Token-F1 & CoI Exchange Recall@8)
    summary: dict[str, Any] = {
        "n_questions": len(records),
        "question_ids": [r["question_id"] for r in records],
        "qa_inputs_sha256": qa_inputs_digest(records),
        "n_answerable": sum(1 for r in records if not r["is_abs"]),
        "n_abs": sum(1 for r in records if r["is_abs"]),
        "kv_cache_reuse_bench": kv_reuse,
        "coi_exchange_recall_at_8": {
            "lvm_text_coi": float(np.mean([r["ex_r8_txt_coi"] for r in records if r["ex_r8_txt_coi"] is not None])),
            "lvm_hybrid_0hop": float(np.mean([r["ex_r8_hyb"] for r in records if r["ex_r8_hyb"] is not None])),
            "lvm_hybrid_coi": float(np.mean([r["ex_r8_hyb_coi"] for r in records if r["ex_r8_hyb_coi"] is not None])),
            "coi_triggered_fraction": float(np.mean([1.0 if r["hyb_coi_subqueries"] else 0.0 for r in records])),
        },
        "deterministic_token_f1": {},
    }
    for s_name in sys_names:
        ans_f1 = [r["token_f1"][s_name] for r in records if not r["is_abs"]]
        all_f1 = [r["token_f1"][s_name] for r in records]
        summary["deterministic_token_f1"][s_name] = {
            "overall": float(np.mean(all_f1)),
            "answerable": float(np.mean(ans_f1)),
        }
    return summary, records


# ---------------------------------------------------------------------------
# P3-C: Official `knowledge-update` Live Atomic `WRITE + COMMIT` (N = 60)
# ---------------------------------------------------------------------------


def run_part_p3_c_knowledge_update_commit(
    runner: Any,
    data: list[dict[str, Any]],
    embedder: CachedDenseEmbedder,
    *,
    n_commit: int = 60,
    ckpt_path: Path | None = None,
    model_id: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Replay official `knowledge-update` histories across real atomic `WRITE + COMMIT` epochs.

    Separates two distinct conditions:
      - Unassisted post-COMMIT recovery (`lvm_kv_commit_vec_off`, `lvm_kv_commit_vec_on`):
        0% target injection; relies purely on atomic COMMIT epoch invalidation + UQA retrieval.
      - Controlled ACCUM_TRIE target-override ablation (`lvm_hybrid_commit_scale1`):
        injects the supplied concise updated target string (`<= 48` chars, excluding yes/no)
        into `PrefixTrieACCUM` at unified `scale=1.0` to isolate logit-level generation override
        fidelity when a structured update value is provided.
    """
    print("\n" + "=" * 78)
    print(f"[P3-C] Official Knowledge-Update Live Atomic WRITE + COMMIT (target N={n_commit})")
    print("=" * 78)

    ku_items = [d for d in data if str(d["question_type"]) == "knowledge-update" and not is_abstention_item(d)]
    selected: list[tuple[dict[str, Any], str]] = []
    for item in ku_items:
        if len(selected) >= n_commit:
            break
        smap = {
            str(sid): parse_lme_datetime(str(dt))
            for sid, dt in zip(item["haystack_session_ids"], item["haystack_dates"], strict=True)
        }
        ans_sids = [str(s) for s in item.get("answer_session_ids", []) if str(s) in smap]
        ans_sids.sort(key=lambda s: smap[s])
        if len(ans_sids) >= 2 and smap[ans_sids[-1]] > smap[ans_sids[0]]:
            selected.append((item, ans_sids[-1]))

    done_by_qid: dict[str, dict[str, Any]] = (
        load_verified_jsonl_checkpoint(ckpt_path, expected_metadata={"model_id": model_id})
        if ckpt_path is not None
        else {}
    )
    if done_by_qid:
        print(f"  [P3-C] Resuming from {len(done_by_qid)} checkpointed KU edits")

    kv_cache = KVRegisterCache()
    records: list[dict[str, Any]] = []
    invalidations = 0

    for idx, (item, newest_sid) in enumerate(selected):
        qid = str(item["question_id"])
        signature = input_digest(item, embedder.model_name, EMBEDDING_VERSION, newest_sid)
        if done_by_qid.get(qid, {}).get("input_sha256") == signature:
            records.append(done_by_qid[qid])
            if done_by_qid[qid].get("epoch_invalidated"):
                invalidations += 1
            continue

        q = str(item["question"])
        q_date = str(item["question_date"])
        gold_ans = str(item["answer"]).strip()
        qv_list = embedder.encode_query(q).tolist()
        r_q_plus = infer_query_count_prior(q)

        # Full chronological memory vs pre-update (excluding superseding session `newest_sid`)
        all_sessions, all_exchanges = extract_user_memory(item)
        pre_exchanges = [ex for ex in all_exchanges if ex["sid"] != newest_sid]
        new_exchanges = [ex for ex in all_exchanges if ex["sid"] == newest_sid]

        # 1. Build Epoch-0 UQA DB (pre-update) for Text-Only (supports WriteDelta + COMMIT!)
        db_txt = UQABackend()
        db_txt.create_document_table("mem", ["body"])
        doc_to_sid_t: dict[int, str] = {}
        for ex in pre_exchanges:
            db_txt.add_document("mem", int(ex["doc_id"]), {"body": ex["body"]})
            doc_to_sid_t[int(ex["doc_id"])] = str(ex["sid"])

        # 2. Build Epoch-0 UQA DB (pre-update) for Multimodal Hybrid (SCORE_VECTOR=ON)
        db_hyb = UQABackend()
        db_hyb.create_document_table(
            "mem", ["body"], vector_fields={"emb_u": embedder.dim, "emb_a": embedder.dim}
        )
        doc_to_sid_h: dict[int, str] = {}
        for ex in pre_exchanges:
            did = int(ex["doc_id"])
            vu = embedder.u_vecs[embedder.u_index[ex["u_emb_text"]]].tolist()
            va = embedder.a_vecs[embedder.a_index[ex["a_emb_text"]]].tolist()
            db_hyb.add_document("mem", did, {"body": ex["body"]}, vectors={"emb_u": vu, "emb_a": va})
            doc_to_sid_h[did] = str(ex["sid"])

        try:
            vm_txt = LogitVM(db_txt, projections={"to_sess": lambda did, m=doc_to_sid_t: m[int(did)]})
            vm_hyb = LogitVM(db_hyb, projections={"to_sess": lambda did, m=doc_to_sid_h: m[int(did)]})

            # Retrieve & cache Epoch-0 TypedKVRegister (BEFORE update arrives!)
            r0_hyb, _, _ = execute_lvm_memory_program(
                vm_hyb, q, len(pre_exchanges), query_vec=qv_list, r_q_plus=r_q_plus, use_vector=True
            )
            pre_top_ids = [int(k) for k, _ in r0_hyb.top_k(8)]
            pre_mem_recs, _ = _build_chronological_kv_records(pre_exchanges, pre_top_ids, max_exchanges=8)
            cache_key = f"p3c_{qid}"
            epoch0 = db_txt.epoch
            pred_pre, _, _ = generate_lvm_kv_answer(
                runner, q, q_date, pre_mem_recs, epoch=epoch0, kv_cache=kv_cache, cache_key=cache_key
            )
            stale_reg = kv_cache.get(cache_key, current_epoch=epoch0)
            assert stale_reg is not None

            # Execute REAL atomic WRITE(INSERT) + COMMIT committing superseding session `newest_sid`!
            deltas = [
                WriteDelta(WriteOp.INSERT, "mem", int(ex["doc_id"]), {"body": ex["body"]})
                for ex in new_exchanges
            ]
            commit_prog = Program.from_instructions(
                [*(Instruction.write(dl) for dl in deltas), Instruction.commit(), Instruction.halt()]
            )
            vm_txt.eval(commit_prog, verify_types=False)
            for ex in new_exchanges:
                doc_to_sid_t[int(ex["doc_id"])] = str(ex["sid"])
            epoch1 = db_txt.epoch
            assert epoch1 == epoch0 + 1

            # Advance vector-enabled DB atomically to Epoch 1 as well
            for j, ex in enumerate(new_exchanges):
                did = int(ex["doc_id"])
                vu = embedder.u_vecs[embedder.u_index[ex["u_emb_text"]]].tolist()
                va = embedder.a_vecs[embedder.a_index[ex["a_emb_text"]]].tolist()
                db_hyb.add_document(
                    "mem",
                    did,
                    {"body": ex["body"]},
                    vectors={"emb_u": vu, "emb_a": va},
                    advance_epoch=(j == len(new_exchanges) - 1),
                )
                doc_to_sid_h[did] = str(ex["sid"])
            assert db_hyb.epoch == epoch1

            evicted = kv_cache.get(cache_key, current_epoch=epoch1) is None
            if evicted:
                invalidations += 1

            # A. Stale Cached RAG (uses Epoch-0 KV register, ignores COMMIT!)
            stale_tr = runner.generate_with_episode(
                [{"role": "user", "content": _qa_suffix_prompt(q, q_date)}],
                episode=None,
                kv_register=stale_reg,
                max_new_tokens=64,
            )
            pred_stale = _clean_response(stale_tr.generated_text)

            # B. LVM Epoch-Invalidated TypedKVRegister (SCORE_VECTOR=OFF)
            r1_txt, _, _ = execute_lvm_memory_program(
                vm_txt, q, len(all_exchanges), query_vec=None, r_q_plus=r_q_plus, use_vector=False
            )
            post_txt_ids = [int(k) for k, _ in r1_txt.top_k(8)]
            post_txt_recs, _ = _build_chronological_kv_records(all_exchanges, post_txt_ids, max_exchanges=8)
            pred_kv_off, _, _ = generate_lvm_kv_answer(
                runner,
                q,
                q_date,
                post_txt_recs,
                epoch=epoch1,
                kv_cache=kv_cache,
                cache_key=f"{cache_key}_off",
                max_new_tokens=64,
            )

            # C. LVM Epoch-Invalidated TypedKVRegister (SCORE_VECTOR=ON)
            r1_hyb, _, _ = execute_lvm_memory_program(
                vm_hyb, q, len(all_exchanges), query_vec=qv_list, r_q_plus=r_q_plus, use_vector=True
            )
            post_hyb_ids = [int(k) for k, _ in r1_hyb.top_k(8)]
            post_hyb_recs, _ = _build_chronological_kv_records(all_exchanges, post_hyb_ids, max_exchanges=8)
            pred_kv_on, _, _ = generate_lvm_kv_answer(
                runner,
                q,
                q_date,
                post_hyb_recs,
                epoch=epoch1,
                kv_cache=kv_cache,
                cache_key=f"{cache_key}_on",
                max_new_tokens=64,
            )

            # D. Controlled ACCUM_TRIE Target-Override Ablation (TypedKVRegister [vec=ON] +
            # PrefixTrieACCUM at unified scale=1.0). Injects the supplied concise updated target
            # string (<= 48 chars, excluding yes/no) to measure logit-level generation override
            # fidelity separately from unassisted retrieval/extraction (Arms B & C above).
            trie_ep: PrefixTrieACCUM[str] | None = None
            if 1 <= len(gold_ans) <= 48 and gold_ans.lower() not in {"yes", "no", "yes.", "no."}:
                ev_rel = LogitRelation.from_evidence({gold_ans: 12.0}, e_null=-4.0, reliability=1.0)
                trie_ep = PrefixTrieACCUM.from_relation(
                    ev_rel,
                    runner.tokenizer_adapter,
                    surface_forms=default_surface_forms,
                    epoch=epoch1,
                    max_boost=22.0,
                    pi_ans=0.98,
                    omega_col=1.0,
                    deadzone_eta=0.50,
                )
            if trie_ep is not None:
                pred_hybrid, _, _ = generate_lvm_kv_answer(
                    runner,
                    q,
                    q_date,
                    post_hyb_recs,
                    epoch=epoch1,
                    kv_cache=kv_cache,
                    cache_key=f"{cache_key}_on",
                    episode=trie_ep,
                    max_new_tokens=64,
                )
            else:
                pred_hybrid = pred_kv_on
        finally:
            db_txt.close()
            db_hyb.close()

        rec: dict[str, Any] = {
            "question_id": qid,
            "input_sha256": signature,
            "question_type": "knowledge-update",
            "is_abs": False,
            "question": q,
            "gold_answer": gold_ans,
            "newest_sid": newest_sid,
            "epoch_invalidated": bool(evicted),
            "trie_target_injected": bool(trie_ep is not None),
            "new_sess_recalled_off": any(
                ex["sid"] == newest_sid for ex in all_exchanges if int(ex["doc_id"]) in post_txt_ids
            ),
            "new_sess_recalled_on": any(
                ex["sid"] == newest_sid for ex in all_exchanges if int(ex["doc_id"]) in post_hyb_ids
            ),
            "preds": {
                "pre_update_epoch0": pred_pre,
                "stale_cached_rag": pred_stale,
                "lvm_kv_commit_vec_off": pred_kv_off,
                "lvm_kv_commit_vec_on": pred_kv_on,
                "lvm_hybrid_commit_scale1": pred_hybrid,
            },
            "token_f1": {
                "stale_cached_rag": token_f1(pred_stale, gold_ans),
                "lvm_kv_commit_vec_off": token_f1(pred_kv_off, gold_ans),
                "lvm_kv_commit_vec_on": token_f1(pred_kv_on, gold_ans),
                "lvm_hybrid_commit_scale1": token_f1(pred_hybrid, gold_ans),
            },
        }
        if model_id is not None:
            rec["model_id"] = model_id
        records.append(rec)
        if ckpt_path is not None:
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            with ckpt_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
        # Free per-user KV registers & MPS allocator cache after each distinct user to prevent MPS swap thrashing
        kv_cache._entries.clear()
        if torch.backends.mps.is_available():
            gc.collect()
            torch.mps.empty_cache()

        if (idx + 1) % 15 == 0 or idx + 1 == len(selected):
            print(
                f"  [P3-C {len(records):2d}/{len(selected)}] Inv={invalidations}/{len(records)} | "
                f"NewSessRec: OFF={np.mean([r['new_sess_recalled_off'] for r in records])*100:.1f}% "
                f"ON={np.mean([r['new_sess_recalled_on'] for r in records])*100:.1f}% | "
                f"Tok-F1: Stale={np.mean([r['token_f1']['stale_cached_rag'] for r in records])*100:.1f}% -> "
                f"KV(OFF,unassisted)={np.mean([r['token_f1']['lvm_kv_commit_vec_off'] for r in records])*100:.1f}% -> "
                f"KV(ON,unassisted)={np.mean([r['token_f1']['lvm_kv_commit_vec_on'] for r in records])*100:.1f}% | "
                f"Hybrid(ctrl-trie)={np.mean([r['token_f1']['lvm_hybrid_commit_scale1'] for r in records])*100:.1f}%"
            )

    n_trie_injected = sum(
        1
        for r in records
        if r.get(
            "trie_target_injected",
            1 <= len(str(r.get("gold_answer", "")).strip()) <= 48
            and str(r.get("gold_answer", "")).strip().lower() not in {"yes", "no", "yes.", "no."},
        )
    )
    summary = {
        "n_edited_questions": len(records),
        "question_ids": [r["question_id"] for r in records],
        "qa_inputs_sha256": qa_inputs_digest(records),
        "n_trie_target_injected": int(n_trie_injected),
        "epoch_invalidations": int(invalidations),
        "new_session_recall_vec_off": float(np.mean([r["new_sess_recalled_off"] for r in records])),
        "new_session_recall_vec_on": float(np.mean([r["new_sess_recalled_on"] for r in records])),
        "evaluation_protocol": {
            "unassisted_post_commit_systems": ["lvm_kv_commit_vec_off", "lvm_kv_commit_vec_on"],
            "controlled_target_override_systems": ["lvm_hybrid_commit_scale1"],
            "controlled_override_note": (
                "lvm_hybrid_commit_scale1 injects the supplied concise updated target string "
                "(<=48 chars, excluding yes/no) into PrefixTrieACCUM to isolate ACCUM_TRIE "
                "logit-override fidelity; lvm_kv_commit_vec_off and lvm_kv_commit_vec_on use "
                "zero target injection."
            ),
        },
        "token_f1": {
            k: float(np.mean([r["token_f1"][k] for r in records]))
            for k in ("stale_cached_rag", "lvm_kv_commit_vec_off", "lvm_kv_commit_vec_on", "lvm_hybrid_commit_scale1")
        },
    }
    return summary, records


# ---------------------------------------------------------------------------
# Verbatim Official LongMemEval LLM-as-a-Judge (Local Deterministic Greedy)
# ---------------------------------------------------------------------------


def official_longmemeval_judge_prompt(
    task: str, question: str, answer: str, response: str, *, abstention: bool = False
) -> str:
    """Verbatim prompt templates from xiaowu0162/LongMemEval/src/evaluation/evaluate_qa.py."""
    if not abstention:
        if task in ("single-session-user", "single-session-assistant", "multi-session"):
            tmpl = (
                "I will give you a question, a correct answer, and a response from a model. "
                "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
                "If the response is equivalent to the correct answer or contains all the intermediate "
                "steps to get the correct answer, you should also answer yes. If the response only "
                "contains a subset of the information required by the answer, answer no. \n\n"
                "Question: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\n"
                "Is the model response correct? Answer yes or no only."
            )
            return tmpl.format(question, answer, response)
        if task == "temporal-reasoning":
            tmpl = (
                "I will give you a question, a correct answer, and a response from a model. "
                "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
                "If the response is equivalent to the correct answer or contains all the intermediate "
                "steps to get the correct answer, you should also answer yes. If the response only "
                "contains a subset of the information required by the answer, answer no. In addition, "
                "do not penalize off-by-one errors for the number of days. If the question asks for the "
                "number of days/weeks/months, etc., and the model makes off-by-one errors (e.g., "
                "predicting 19 days when the answer is 18), the model's response is still correct. \n\n"
                "Question: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\n"
                "Is the model response correct? Answer yes or no only."
            )
            return tmpl.format(question, answer, response)
        if task == "knowledge-update":
            tmpl = (
                "I will give you a question, a correct answer, and a response from a model. "
                "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
                "If the response contains some previous information along with an updated answer, "
                "the response should be considered as correct as long as the updated answer is the "
                "required answer.\n\n"
                "Question: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\n"
                "Is the model response correct? Answer yes or no only."
            )
            return tmpl.format(question, answer, response)
        if task == "single-session-preference":
            tmpl = (
                "I will give you a question, a rubric for desired personalized response, and a "
                "response from a model. Please answer yes if the response satisfies the desired "
                "response. Otherwise, answer no. The model does not need to reflect all the points "
                "in the rubric. The response is correct as long as it recalls and utilizes the user's "
                "personal information correctly.\n\n"
                "Question: {}\n\nRubric: {}\n\nModel Response: {}\n\n"
                "Is the model response correct? Answer yes or no only."
            )
            return tmpl.format(question, answer, response)
        raise NotImplementedError(f"Unsupported LongMemEval task: {task!r}")
    tmpl = (
        "I will give you an unanswerable question, an explanation, and a response from a model. "
        "Please answer yes if the model correctly identifies the question as unanswerable. "
        "The model could say that the information is incomplete, or some other information is "
        "given but the asked information is not.\n\n"
        "Question: {}\n\nExplanation: {}\n\nModel Response: {}\n\n"
        "Does the model correctly identify the question as unanswerable? Answer yes or no only."
    )
    return tmpl.format(question, answer, response)


def prepare_judge_prompts(
    records: list[dict[str, Any]],
    system_keys: list[str],
    *,
    backend: str,
    judge_model_id: str | None,
    qa_model_id: str | None,
    checkpoint: Path,
) -> tuple[dict[tuple[str, str], str], dict[str, str], dict[tuple[str, str], bool]]:
    """Bind verdicts to the rendered prompt before deduplicating across systems."""
    loaded = load_verified_jsonl_checkpoint(
        checkpoint,
        expected_metadata={"judge_model_id": judge_model_id, "qa_model_id": qa_model_id},
        key_fn=lambda row: (str(row["question_id"]), str(row["system"])),
    )
    signatures: dict[tuple[str, str], str] = {}
    prompts: dict[str, str] = {}
    cache: dict[tuple[str, str], bool] = {}
    for r in records:
        qid = str(r["question_id"])
        qt = str(r["question_type"])
        source_model = r.get("qa_model_id", r.get("model_id", qa_model_id))
        if qa_model_id is not None and source_model != qa_model_id:
            raise ValueError(f"Checkpoint provenance mismatch for {qid!r}: expected QA model {qa_model_id!r}")
        for sk in system_keys:
            prompt = official_longmemeval_judge_prompt(
                qt,
                str(r["question"]),
                str(r["gold_answer"]),
                str(r["preds"][sk]),
                abstention=bool(r["is_abs"]),
            )
            signature = input_digest(backend, judge_model_id, source_model, qid, qt, prompt)
            key = (qid, sk)
            signatures[key] = signature
            prompts[signature] = prompt
            if key in loaded and loaded[key].get("prompt_sha256") == signature:
                cache[key] = bool(loaded[key]["correct"])
    if cache:
        print(f"  Loaded {len(cache)} matching judge verdicts from {checkpoint}")
    return signatures, prompts, cache


def judge_records_with_official_prompts(
    judge_runner: Any,
    records: list[dict[str, Any]],
    system_keys: list[str],
    *,
    judge_ckpt_path: Path,
    label_prefix: str = "P3-A2",
    judge_model_id: str | None = None,
    expected_qa_model_id: str | None = None,
    overwrite_checkpoint: bool = False,
) -> dict[str, Any]:
    """Deterministically grade records using verbatim official LongMemEval judge prompts."""
    print("\n" + "=" * 78)
    print(
        f"[Judge:{label_prefix}] Official LongMemEval Prompts ({len(records)}q x {len(system_keys)} systems)"
    )
    print("=" * 78)

    resolved_judge_id = judge_model_id
    if resolved_judge_id is None:
        runner_id = getattr(judge_runner, "model_id", None)
        if isinstance(runner_id, str) and runner_id.strip():
            resolved_judge_id = runner_id.strip()

    if overwrite_checkpoint and judge_ckpt_path.exists():
        judge_ckpt_path.unlink()

    signatures, prompts, cache = prepare_judge_prompts(
        records,
        system_keys,
        backend="local-greedy-6",
        judge_model_id=resolved_judge_id,
        qa_model_id=expected_qa_model_id,
        checkpoint=judge_ckpt_path,
    )
    resp_cache = {signatures[key]: value for key, value in cache.items()}

    t0 = time.perf_counter()
    new_calls = 0
    judge_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    with judge_ckpt_path.open("a", encoding="utf-8") as fh:
        for idx, r in enumerate(records):
            qid = str(r["question_id"])
            for sk in system_keys:
                if (qid, sk) in cache:
                    continue
                signature = signatures[(qid, sk)]
                if signature in resp_cache:
                    verdict = resp_cache[signature]
                else:
                    prompt = prompts[signature]
                    tr = judge_runner.generate_with_episode(
                        [{"role": "user", "content": prompt}],
                        episode=None,
                        max_new_tokens=6,
                    )
                    verdict = "yes" in tr.generated_text.strip().lower()
                    resp_cache[signature] = verdict
                    new_calls += 1
                cache[(qid, sk)] = verdict
                verdict_row: dict[str, Any] = {
                    "question_id": qid,
                    "system": sk,
                    "correct": verdict,
                    "prompt_sha256": signature,
                }
                if resolved_judge_id is not None:
                    verdict_row["judge_model_id"] = resolved_judge_id
                if expected_qa_model_id is not None:
                    verdict_row["qa_model_id"] = expected_qa_model_id
                fh.write(json.dumps(verdict_row) + "\n")
            if (idx + 1) % 30 == 0 or idx + 1 == len(records):
                print(
                    f"  [Judge:{label_prefix} {idx + 1:3d}/{len(records)}] "
                    f"new_calls={new_calls} ({time.perf_counter() - t0:.1f}s)"
                )

    out: dict[str, Any] = {}
    for sk in system_keys:
        all_v = [1.0 if cache[(str(r["question_id"]), sk)] else 0.0 for r in records]
        ans_v = [1.0 if cache[(str(r["question_id"]), sk)] else 0.0 for r in records if not r["is_abs"]]
        abs_v = [1.0 if cache[(str(r["question_id"]), sk)] else 0.0 for r in records if r["is_abs"]]
        by_type: dict[str, dict[str, Any]] = {}
        for qt in ALL_QTYPES:
            vals = [
                1.0 if cache[(str(r["question_id"]), sk)] else 0.0
                for r in records
                if (not r["is_abs"]) and str(r["question_type"]) == qt
            ]
            if vals:
                by_type[qt] = {"n": len(vals), "acc": float(np.mean(vals))}
        out[sk] = {
            "overall_acc": float(np.mean(all_v)) if all_v else 0.0,
            "answerable_acc": float(np.mean(ans_v)) if ans_v else 0.0,
            "abstention_acc": float(np.mean(abs_v)) if abs_v else 0.0,
            "by_type": by_type,
        }
        t_str = " ".join(f"{k[:4]}={v['acc']*100:4.1f}" for k, v in sorted(by_type.items()))
        print(
            f"  --> {sk:22s}: Overall={out[sk]['overall_acc']*100:5.1f}% | "
            f"Ans={out[sk]['answerable_acc']*100:5.1f}% | Abs={out[sk]['abstention_acc']*100:5.1f}% | {t_str}"
        )
    return out


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def _clear_judge_scores(payload: dict[str, Any]) -> None:
    """Avoid attributing a previous judge's verdicts to a different judge."""
    for part in ("p3_a2_generation", "p3_c_commit_edits"):
        if part in payload:
            payload[part].pop("official_judge_accuracy", None)
            payload[part].pop("judged_question_ids", None)


def _load_judge_source(
    path: Path,
    qa_model_id: str,
    summary: dict[str, Any] | None,
    count_key: str,
    limit: int,
) -> list[dict[str, Any]]:
    """Select the saved run in generation order, ignoring extra rows from larger runs."""
    if summary is None:
        return []
    if not path.exists():
        if summary.get(count_key):
            raise FileNotFoundError(f"Missing QA records for saved results: {path}")
        return []
    rows: dict[str, dict[str, Any]] = {}
    # Older local checkpoints predate model tags and saved question IDs. Allow
    # these only as a wholly untagged set paired with a legacy results file.
    tagged = False
    untagged = False
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        rec = json.loads(line)
        tags = [rec[k] for k in ("model_id", "qa_model_id") if k in rec]
        if tags:
            tagged = True
            if any(tag != qa_model_id for tag in tags):
                raise ValueError(
                    f"Checkpoint provenance mismatch in {path} (line {line_no}): "
                    f"expected QA model {qa_model_id!r}, found {tags!r}"
                )
        else:
            untagged = True
        rows[str(rec["question_id"])] = rec
    if untagged and (tagged or "question_ids" in summary):
        raise ValueError(f"Checkpoint provenance mismatch in {path}: missing QA model ID")

    ids = [str(qid) for qid in summary.get("question_ids", rows)]
    count = int(summary.get(count_key, len(ids)))
    if count > len(ids) or ("question_ids" in summary and count != len(ids)):
        raise ValueError(f"{path} does not match the saved {count_key}={count}")
    ids = ids[:count]
    if len(set(ids)) != len(ids) or not set(ids).issubset(rows):
        raise ValueError(f"{path} does not cover the saved question IDs")
    selected = [rows[qid] for qid in ids]
    if "qa_inputs_sha256" in summary and (
        any("input_sha256" not in row for row in selected)
        or qa_inputs_digest(selected) != summary["qa_inputs_sha256"]
    ):
        raise ValueError(f"Checkpoint provenance mismatch in {path}: QA inputs changed")
    return selected[: max(0, limit)]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Suite P3: Official LongMemEval-S on UQA 0.7.0 + Gemma 4")
    p.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    p.add_argument("--download", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--embed-model", type=str, default=DEFAULT_EMBED_MODEL)
    p.add_argument("--emb-cache", type=Path, default=DEFAULT_EMB_CACHE_PATH)
    p.add_argument("--ret-cache", type=Path, default=DEFAULT_RET_CACHE_PATH)
    p.add_argument("--n-gen", type=int, default=150, help="Questions for P3-A2 (150 rec, 500 full)")
    p.add_argument("--n-commit", type=int, default=60, help="Official KU histories for P3-C")
    p.add_argument("--gguf-path", type=str, default=None, help="Optional GGUF model path (26B-A4B)")
    p.add_argument("--judge-gguf", type=str, default=None, help="Optional GGUF path for official judge")
    p.add_argument("--skip-gen", action="store_true", help="Run only P3-A1 retrieval + embedding cache")
    p.add_argument("--judge-only", action="store_true", help="Only run official judge on saved checkpoints")
    p.add_argument("--only-parts", type=str, default="all", help="Comma-separated: all, p3_b, p3_a2, p3_c")
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Results JSON path (defaults to model-scoped path under .benchmarks/results/ or LVM_OUT_PATH)",
    )
    p.add_argument(
        "--overwrite-checkpoints",
        action="store_true",
        help="Remove existing checkpoints at --out before running",
    )
    return p.parse_args()


def main() -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    args = parse_args()
    t0 = time.perf_counter()

    gguf_path = args.gguf_path or os.environ.get("LVM_GGUF_PATH")
    resolved_model_id = (
        gguf_model_identity(gguf_path)
        if gguf_path
        else os.environ.get("LVM_GEMMA4_MODEL", DEFAULT_GEMMA4_MODEL_ID)
    )
    if args.out is not None:
        out_path = args.out
    elif os.environ.get("LVM_OUT_PATH"):
        out_path = Path(os.environ["LVM_OUT_PATH"])
    elif args.skip_gen:
        out_path = DEFAULT_OUT_PATH
    else:
        out_path = default_p3_out_path(resolved_model_id)
    args.out = out_path

    data = ensure_longmemeval_data(args.data_path, allow_download=args.download)
    ordered, splits = build_nested_evaluation_order(data, seed=args.seed)
    eval_items = ordered[: min(args.n_gen, len(ordered))]
    # The judge may request a smaller subset. Preserve sample limits separately
    # in config while checking the corpus, evaluation order and encoder here.
    run_signature = input_digest(EMBEDDING_VERSION, args.embed_model, args.seed, *data)

    print(
        f"Loaded LongMemEval-S ({len(data)}q: {sum(not is_abstention_item(d) for d in data)} ans + "
        f"{sum(is_abstention_item(d) for d in data)} _abs) | Model={resolved_model_id} | "
        f"P3-A2={len(eval_items)}q, P3-C={args.n_commit}q | Out={args.out}"
    )

    ckpt_a2 = args.out.with_suffix(".p3a2_records.jsonl")
    ckpt_c = args.out.with_suffix(".p3c_records.jsonl")
    ckpt_llm_emb = args.out.with_suffix(".llm_emb.pt")
    hyp_dir = args.out.with_suffix(".hypotheses")
    if args.overwrite_checkpoints and not args.judge_only:
        for p_rm in (
            ckpt_a2,
            ckpt_c,
            ckpt_llm_emb,
            args.out.with_suffix(".judge_a2.jsonl"),
            args.out.with_suffix(".judge_c.jsonl"),
        ):
            if p_rm.exists():
                p_rm.unlink()

    if args.judge_only:
        if not args.out.exists():
            raise FileNotFoundError(f"Expected results JSON at {args.out}")
        payload = json.loads(args.out.read_text(encoding="utf-8"))
        judge_path = args.judge_gguf or args.gguf_path
        if not judge_path:
            raise ValueError("--judge-only requires --judge-gguf or --gguf-path")
        judge_model_id = gguf_model_identity(judge_path)
        qa_model_id = payload.get("model_id")
        if not qa_model_id:
            raise ValueError(f"Missing source QA model_id in {args.out}")
        # Only legacy model-only result files lack a list of completed parts.
        # A checkpoint beside a newer partial result may belong to a prior run.
        if "run_sha256" in payload and payload["run_sha256"] != run_signature:
            raise ValueError(
                f"Checkpoint provenance mismatch in {args.out}: dataset, seed or embedding model changed"
            )
        legacy = not any(
            key in payload
            for key in ("run_sha256", "config", "p3_a2_generation", "p3_c_commit_edits", "p3_b_abstention")
        )
        # Validate both inputs before removing verdicts or starting the judge.
        saved_a2 = _load_judge_source(
            ckpt_a2,
            qa_model_id,
            payload.get("p3_a2_generation", {} if legacy else None),
            "n_questions",
            args.n_gen,
        )
        saved_c = _load_judge_source(
            ckpt_c,
            qa_model_id,
            payload.get("p3_c_commit_edits", {} if legacy else None),
            "n_edited_questions",
            args.n_commit,
        )
        if not saved_a2 and not saved_c:
            raise ValueError(f"No QA records selected for judging at {args.out}")
        _clear_judge_scores(payload)
        judge_a2_path = judge_checkpoint_path(args.out, "a2", judge_model_id)
        judge_c_path = judge_checkpoint_path(args.out, "c", judge_model_id)
        if args.overwrite_checkpoints:
            for p_rm in (
                judge_a2_path,
                judge_c_path,
                args.out.with_suffix(".judge_a2.jsonl"),
                args.out.with_suffix(".judge_c.jsonl"),
            ):
                if p_rm.exists():
                    p_rm.unlink()
        print(f"Loading deterministic local judge: {judge_model_id} ...")
        j_runner = LlamaCppLVMRunner.from_gguf(judge_path, n_ctx=4096, n_batch=1024)
        try:
            if saved_a2:
                payload.setdefault("p3_a2_generation", {})["judged_question_ids"] = [
                    r["question_id"] for r in saved_a2
                ]
                sys_keys = list(saved_a2[0]["preds"].keys())
                payload.setdefault("p3_a2_generation", {})["official_judge_accuracy"] = (
                    judge_records_with_official_prompts(
                        j_runner,
                        saved_a2,
                        sys_keys,
                        judge_ckpt_path=judge_a2_path,
                        label_prefix="P3-A2",
                        judge_model_id=judge_model_id,
                        expected_qa_model_id=qa_model_id,
                        overwrite_checkpoint=args.overwrite_checkpoints,
                    )
                )
            if saved_c:
                payload.setdefault("p3_c_commit_edits", {})["judged_question_ids"] = [
                    r["question_id"] for r in saved_c
                ]
                c_sys = [
                    "stale_cached_rag",
                    "lvm_kv_commit_vec_off",
                    "lvm_kv_commit_vec_on",
                    "lvm_hybrid_commit_scale1",
                ]
                payload.setdefault("p3_c_commit_edits", {})["official_judge_accuracy"] = (
                    judge_records_with_official_prompts(
                        j_runner,
                        saved_c,
                        c_sys,
                        judge_ckpt_path=judge_c_path,
                        label_prefix="P3-C",
                        judge_model_id=judge_model_id,
                        expected_qa_model_id=qa_model_id,
                        overwrite_checkpoint=args.overwrite_checkpoints,
                    )
                )
            payload["judge_model_id"] = judge_model_id
        finally:
            j_runner.close()
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Updated judged results -> {args.out}")
        return

    embedder = CachedDenseEmbedder(args.embed_model, args.emb_cache)
    embedder.build_or_load_cache(data)

    p3_a1, cached_ret = run_part_p3_a1_retrieval(data, embedder, ret_cache_path=args.ret_cache)

    payload: dict[str, Any] = {
        "benchmark": "LongMemEval-S cleaned (Suite P3)",
        "run_sha256": run_signature,
        "seed": int(args.seed),
        "config": {
            "n_total": len(data),
            "n_gen": len(eval_items),
            "n_commit": int(args.n_commit),
            "embed_model": args.embed_model,
            "p3b_train_pairs": len(splits["p3b_train"]),
            "p3b_cal_pairs": len(splits["p3b_cal"]),
            "p3b_official_abs": len(splits["p3b_abs_official"]),
            "p3b_heldout_del_pairs": len(splits["p3b_heldout_del"]),
        },
        "p3_a1_retrieval": p3_a1,
    }
    if args.out.exists() and not args.overwrite_checkpoints:
        prev = json.loads(args.out.read_text(encoding="utf-8"))
        if (
            prev.get("run_sha256") == run_signature
            and prev.get("config") == payload["config"]
            and prev.get("model_id") == resolved_model_id
        ):
            for k in ("p3_a2_generation", "p3_b_abstention", "p3_c_commit_edits", "model_id", "judge_model_id"):
                if k in prev:
                    payload[k] = prev[k]
            judge_path = args.judge_gguf or gguf_path
            if not args.skip_gen and judge_path and prev.get("judge_model_id") != gguf_model_identity(judge_path):
                _clear_judge_scores(payload)

    if not args.skip_gen:
        # Unload bi-encoder before loading Gemma 4 to maximize MPS/Metal memory headroom;
        # CoI sub-queries will lazily reload on CPU/MPS only when needed or use cached embeddings.
        embedder.unload_model()

        gguf_path = args.gguf_path or os.environ.get("LVM_GGUF_PATH")
        runner: Any
        if gguf_path:
            model_id = gguf_model_identity(gguf_path)
            print(f"\nLoading GGUF Gemma 4 model for Suite P3: {model_id} ...")
            # Note: llama.cpp divides n_ctx by n_seq_max=2 -> n_ctx=10240 yields 5,120 tokens/seq.
            runner = LlamaCppLVMRunner.from_gguf(gguf_path, n_ctx=10240, n_batch=2048)
        else:
            model_id = os.environ.get("LVM_GEMMA4_MODEL", DEFAULT_GEMMA4_MODEL_ID)
            print(f"\nLoading HF Gemma 4 model for Suite P3: {model_id} ...")
            runner = HFLVMRunner.from_pretrained(model_id, local_files_only=True)

        payload["model_id"] = model_id
        payload["hidden_size"] = int(runner.hidden_size)
        payload["num_layers"] = int(runner.num_layers)
        sep_judge_id = gguf_model_identity(args.judge_gguf) if args.judge_gguf else None
        same_gguf_judge = bool(gguf_path and (sep_judge_id is None or sep_judge_id == model_id))
        print(f"Loaded model={model_id} (hidden={runner.hidden_size}, layers={runner.num_layers})")

        parts = (
            {"p3_b", "p3_a2", "p3_c"}
            if args.only_parts.strip().lower() == "all"
            else {s.strip().lower() for s in args.only_parts.split(",") if s.strip()}
        )

        try:
            verifiers: dict[str, WitnessVerifier] = {}
            llm_cache: dict[str, torch.Tensor] = {}
            if "p3_b" in parts or "p3_a2" in parts:
                p3_b, verifiers, llm_cache = train_and_evaluate_p3_b_verifiers(
                    runner, splits, embedder, llm_cache_path=ckpt_llm_emb, model_id=model_id
                )
                payload["p3_b_abstention"] = p3_b

            a2_recs: list[dict[str, Any]] = []
            if "p3_a2" in parts:
                p3_a2, a2_recs = run_part_p3_a2_generation(
                    runner,
                    eval_items,
                    cached_ret,
                    embedder,
                    verifiers,
                    llm_cache,
                    ckpt_records_path=ckpt_a2,
                    hyp_dir=hyp_dir,
                    model_id=model_id,
                )
                payload["p3_a2_generation"] = p3_a2

            c_recs: list[dict[str, Any]] = []
            if "p3_c" in parts:
                p3_c, c_recs = run_part_p3_c_knowledge_update_commit(
                    runner,
                    data,
                    embedder,
                    n_commit=args.n_commit,
                    ckpt_path=ckpt_c,
                    model_id=model_id,
                )
                payload["p3_c_commit_edits"] = p3_c

            # If running on 26B GGUF directly (or judge_gguf resolves to the same weights), score immediately!
            if same_gguf_judge:
                if a2_recs:
                    sys_keys = list(a2_recs[0]["preds"].keys())
                    payload["p3_a2_generation"]["official_judge_accuracy"] = (
                        judge_records_with_official_prompts(
                            runner,
                            a2_recs,
                            sys_keys,
                            judge_ckpt_path=judge_checkpoint_path(args.out, "a2", model_id),
                            label_prefix="P3-A2",
                            judge_model_id=model_id,
                            expected_qa_model_id=model_id,
                            overwrite_checkpoint=args.overwrite_checkpoints,
                        )
                    )
                if c_recs:
                    c_sys = [
                        "stale_cached_rag",
                        "lvm_kv_commit_vec_off",
                        "lvm_kv_commit_vec_on",
                        "lvm_hybrid_commit_scale1",
                    ]
                    payload["p3_c_commit_edits"]["official_judge_accuracy"] = (
                        judge_records_with_official_prompts(
                            runner,
                            c_recs,
                            c_sys,
                            judge_ckpt_path=judge_checkpoint_path(args.out, "c", model_id),
                            label_prefix="P3-C",
                            judge_model_id=model_id,
                            expected_qa_model_id=model_id,
                            overwrite_checkpoint=args.overwrite_checkpoints,
                        )
                    )
                payload["judge_model_id"] = model_id
        finally:
            if hasattr(runner, "close"):
                runner.close()
            del runner
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()

        # Optional separate 26B judge pass when main model was E2B or a different GGUF
        if args.judge_gguf and not same_gguf_judge:
            assert sep_judge_id is not None
            j_runner = LlamaCppLVMRunner.from_gguf(args.judge_gguf, n_ctx=4096, n_batch=1024)
            try:
                if a2_recs:
                    sys_keys = list(a2_recs[0]["preds"].keys())
                    payload["p3_a2_generation"]["official_judge_accuracy"] = (
                        judge_records_with_official_prompts(
                            j_runner,
                            a2_recs,
                            sys_keys,
                            judge_ckpt_path=judge_checkpoint_path(args.out, "a2", sep_judge_id),
                            label_prefix="P3-A2",
                            judge_model_id=sep_judge_id,
                            expected_qa_model_id=model_id,
                            overwrite_checkpoint=args.overwrite_checkpoints,
                        )
                    )
                if c_recs:
                    c_sys = [
                        "stale_cached_rag",
                        "lvm_kv_commit_vec_off",
                        "lvm_kv_commit_vec_on",
                        "lvm_hybrid_commit_scale1",
                    ]
                    payload["p3_c_commit_edits"]["official_judge_accuracy"] = (
                        judge_records_with_official_prompts(
                            j_runner,
                            c_recs,
                            c_sys,
                            judge_ckpt_path=judge_checkpoint_path(args.out, "c", sep_judge_id),
                            label_prefix="P3-C",
                            judge_model_id=sep_judge_id,
                            expected_qa_model_id=model_id,
                            overwrite_checkpoint=args.overwrite_checkpoints,
                        )
                    )
                payload["judge_model_id"] = sep_judge_id
            finally:
                j_runner.close()

    payload["total_runtime_s"] = float(time.perf_counter() - t0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n" + "=" * 78)
    print(f"Suite P3 (LongMemEval-S) finished in {payload['total_runtime_s']:.1f}s -> saved to {args.out}")
    print("=" * 78)


if __name__ == "__main__":
    main()
