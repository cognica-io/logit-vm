#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Suite P3 Offline-Distilled Extension: LVM WRITE+COMMIT Atomic Fact Ledger on LongMemEval-S.

Compares LVM's zero-LLM raw-transcript ingestion (73.2% on gpt-4o-2024-08-06) against
SOTA-style offline ingestion preprocessing:
  1. Stage 1 (Offline WRITE+COMMIT Distillation): Distills each unique session (content-
     deduplicated across the 500 user histories) with an LLM extractor (default:
     ``gpt-4.1-mini-2025-04-14``) into typed atomic memory facts
     (``FACT | PREF | EVENT | UPDATE | ASST``) with content-relative temporal markers
     deterministically resolved against each user's exact ``session_date`` at COMMIT time.
  2. Stage 2 (Local Dense Index): Encodes all unique distilled atomic facts once on local
     MPS/CPU via ``sentence-transformers/all-MiniLM-L6-v2`` ($0 API embedding cost).
  3. Stage 3 (Dual-Table UQA 0.7.0 LVM Execution): Commits distilled atomic facts into a
     UQA 0.7.0 ``memory_facts`` table alongside raw untruncated ``exchanges``, running
     unmodified ``LogitVM`` (``SET_COUNT_PRIOR``, ``SCORE_TEXT``, ``SCORE_VECTOR``,
     ``POOL_EVIDENCE``, ``FILTER``, ``MAX_PLUS UNION``) with deterministic temporal-window
     and preference-scope unions.
  4. Stage 4 (Frontier QA & Official Judge): Evaluates ``gpt-4o-2024-08-06`` across three
     clean ablations (``lvm_distilled_facts_only``, ``lvm_distilled_hybrid``, and
     ``oracle_gold_full``) graded by the exact official ``gpt-4o-2024-08-06`` LongMemEval
     ``evaluate_qa.py`` judge prompts.

Zero modifications to ``src/logit_vm/`` and zero external HTTP dependencies.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

_BENCH_DIR = Path(__file__).resolve().parent
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

import longmemeval_openai_benchmark as lme_oai  # noqa: E402
import longmemeval_uqa_benchmark as lme  # noqa: E402

from logit_vm.backend import UQABackend  # noqa: E402
from logit_vm.calibration import CountPrior  # noqa: E402
from logit_vm.hf import format_kv_register_block  # noqa: E402
from logit_vm.isa import Instruction, Program  # noqa: E402
from logit_vm.llama_cpp import LlamaCppLVMRunner  # noqa: E402
from logit_vm.semiring import SemiringMode  # noqa: E402
from logit_vm.vm import LogitVM  # noqa: E402

DEFAULT_INGEST_MODEL = "gpt-4.1-mini-2025-04-14"
DEFAULT_QA_MODEL = "gpt-4o-2024-08-06"
DEFAULT_JUDGE_MODEL = "gpt-4o-2024-08-06"
DEFAULT_DISTILL_CACHE = Path(".benchmarks/cache/longmemeval_s_distilled_41mini.jsonl")
DEFAULT_FACT_EMB_CACHE = Path(".benchmarks/cache/longmemeval_s_distilled_41mini_emb.npz")
DEFAULT_OUT_PATH = Path(".benchmarks/results/longmemeval_distilled_gpt4o_results.json")


def default_distilled_out_path(qa_model_id: str, judge_model_id: str) -> Path:
    """Return a QA-model- and judge-model-scoped default output/checkpoint path.

    Prevents runs with different `--qa-model` / `--qa-gguf` or `--judge-model` flags from
    sharing default `.qa_records.jsonl` / `.judge.jsonl` checkpoints.
    """
    qa_slug = lme.slugify_model_id(qa_model_id)
    j_slug = lme.slugify_model_id(judge_model_id)
    return lme.REPO_ROOT / ".benchmarks" / "results" / f"longmemeval_distilled_{qa_slug}__judge_{j_slug}_results.json"

_DOW_MAP = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}

_MONTH_MAP = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}

_NUM_WORDS = {
    "one": 1,
    "a": 1,
    "an": 1,
    "two": 2,
    "couple": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
}


# ---------------------------------------------------------------------------
# Stage 1: Content-Deduplicated Offline WRITE+COMMIT Session Distillation
# ---------------------------------------------------------------------------


def session_content_hash(turns: list[dict[str, Any]]) -> str:
    return lme.input_digest([(t["role"], t["content"]) for t in turns])


def format_session_for_distillation(
    turns: list[dict[str, Any]], *, max_asst_chars: int = 450, max_total_chars: int = 12000
) -> str:
    """Keep 100% of user turns intact plus concise lead of assistant turns."""
    lines: list[str] = []
    total = 0
    for t in turns:
        role = str(t["role"]).upper()
        content = str(t["content"]).strip()
        if role != "USER" and len(content) > max_asst_chars:
            content = content[:max_asst_chars] + " ..."
        entry = f"{role}: {content}"
        if total + len(entry) > max_total_chars and role != "USER":
            entry = entry[: max(120, max_total_chars - total)] + " ..."
        lines.append(entry)
        total += len(entry)
    return "\n".join(lines)


def _distillation_messages(session_text: str) -> list[dict[str, str]]:
    sys_msg = (
        "You are a precision memory extractor compiling a user-assistant chat session into "
        "atomic database records for a long-term personal memory ledger.\n"
        "Extract EVERY concrete personal fact, event, purchase, activity, numeric quantity "
        "(counts, hours, prices, scores, durations, page counts, distances, ratings), "
        "person/pet/place name, preference/constraint/owned gear, life update/change, AND "
        "any key specific recommendation/answer given by the assistant that the user may "
        "later reference.\n"
        "Rules:\n"
        "1. Output ONLY valid JSON: {\"facts\": [{\"cat\": \"...\", \"rel_time\": \"...\", \"text\": \"...\"}]}.\n"
        "2. Allowed \"cat\" values:\n"
        "   - \"FACT\": personal attributes, background, possessions, people, locations, counts\n"
        "   - \"EVENT\": specific past/planned activities, trips, visits, purchases, completions\n"
        "   - \"PREF\": user likes, dislikes, habits, dietary/budget constraints, tools/equipment owned\n"
        "   - \"UPDATE\": explicit changes replacing an earlier fact (preserve BOTH old and new if stated)\n"
        "   - \"ASST\": key specific names, titles, handles, numbers, or recommendations provided by the assistant\n"
        "3. \"rel_time\" records when an event happened relative to this chat session:\n"
        "   - \"same_day\" (happened today / during session), \"yesterday\" (-1 day), \"-N_days\" (e.g., \"-3_days\", \"-14_days\"), "
        "\"+N_days\" (planned N days later), \"last_<weekday>\" (e.g., \"last_saturday\"), "
        "\"month:<Month>\" or \"date:<Month Day>\" if explicitly stated, or \"none\".\n"
        "4. Each \"text\" MUST be self-contained (resolve pronouns like \"it\"/\"they\"), concise "
        "(10-35 words), and preserve EXACT numbers, proper nouns, brands, and phrasing.\n"
        "5. Do NOT invent facts not present in the transcript. If the session is purely generic "
        "Q&A with zero personal details and zero memorable specific items, return {\"facts\": []}."
    )
    user_msg = f"Chat Session Transcript:\n{session_text}\n\nExtract atomic memory JSON:"
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def _parse_distilled_json(raw: str) -> list[dict[str, str]]:
    txt = raw.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt)
        txt = re.sub(r"\s*```$", "", txt)
    # Try direct JSON parse first, then fallback to outer {...} slice
    obj: Any = None
    try:
        obj = json.loads(txt)
    except Exception:
        m = re.search(r"\{.*\}", txt, flags=re.S)
        if m:
            try:
                obj = json.loads(m.group(0))
            except Exception:
                obj = None
    facts_raw = obj.get("facts", []) if isinstance(obj, dict) else (obj if isinstance(obj, list) else [])
    valid_cats = {"FACT", "EVENT", "PREF", "UPDATE", "ASST"}
    out: list[dict[str, str]] = []
    seen_txt: set[str] = set()
    for f in facts_raw:
        if not isinstance(f, dict):
            continue
        t = str(f.get("text", "")).strip()
        if len(t) < 6:
            continue
        norm = lme.normalize_text(t)
        if norm in seen_txt:
            continue
        seen_txt.add(norm)
        cat = str(f.get("cat", "FACT")).strip().upper()
        if cat not in valid_cats:
            cat = "FACT"
        rel_time = str(f.get("rel_time", "none")).strip().lower() or "none"
        out.append({"cat": cat, "rel_time": rel_time, "text": t})
    return out


def stage1_distill_unique_sessions(
    client: lme_oai.OpenAIChatClient,
    ingest_model: str,
    eval_items: list[dict[str, Any]],
    *,
    cache_path: Path,
    workers: int,
) -> dict[str, list[dict[str, str]]]:
    """Distill all unique sessions across eval_items into cached atomic memory facts."""
    print("\n" + "=" * 78)
    print(f"[Stage 1] Offline WRITE+COMMIT Session Distillation ({ingest_model}, N={len(eval_items)} users)")
    print("=" * 78)

    # Collect unique sessions needed for eval_items
    needed: dict[str, list[dict[str, Any]]] = {}
    for it in eval_items:
        for turns in it["haystack_sessions"]:
            h = session_content_hash(turns)
            if h not in needed:
                needed[h] = turns

    signatures = {
        h: lme.input_digest(ingest_model, _distillation_messages(format_session_for_distillation(turns)), 640)
        for h, turns in needed.items()
    }
    cached: dict[str, list[dict[str, str]]] = {}
    if cache_path.exists():
        for ln in cache_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                row = json.loads(ln)
                h = str(row["hash"])
                if h in signatures and row.get("input_sha256") == signatures[h]:
                    cached[h] = list(row["facts"])
        print(f"  Loaded {len(cached):,} cached distilled sessions from {cache_path}")

    todo = [(h, turns) for h, turns in needed.items() if h not in cached]
    print(f"  Unique sessions needed={len(needed):,} | cached={len(needed) - len(todo):,} | to_distill={len(todo):,}")

    t0 = time.perf_counter()
    write_lock = threading.Lock()
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    def _distill_one(pair: tuple[str, list[dict[str, Any]]]) -> tuple[str, list[dict[str, str]]]:
        h, turns = pair
        stxt = format_session_for_distillation(turns)
        raw, _ = client.chat(
            ingest_model,
            _distillation_messages(stxt),
            max_tokens=640,
            temperature=0.0,
            bucket="ingest",
            json_mode=True,
        )
        facts = _parse_distilled_json(raw)
        with write_lock:
            cached[h] = facts
            with cache_path.open("a", encoding="utf-8") as fh:
                row = {
                    "hash": h,
                    "ingest_model_id": ingest_model,
                    "input_sha256": signatures[h],
                    "facts": facts,
                }
                fh.write(json.dumps(row) + "\n")
        return h, facts

    if todo:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_distill_one, pair) for pair in todo]
            try:
                for done, fut in enumerate(as_completed(futs), 1):
                    _ = fut.result()
                    if done % 250 == 0 or done == len(todo):
                        el = time.perf_counter() - t0
                        rate = done / max(el, 1e-3)
                        eta_s = (len(todo) - done) / max(rate, 1e-3)
                        cost_now = client.usage_summary().get("total_est_cost_usd", 0.0)
                        print(
                            f"  [Distill {done:5d}/{len(todo):5d}] ({el:.0f}s, {rate:.1f}/s, ETA {eta_s:.0f}s) "
                            f"| est_cost=${cost_now:.2f}"
                        )
            except BaseException:
                for f in futs:
                    f.cancel()
                raise

    total_facts = sum(len(cached[h]) for h in needed)
    print(
        f"  Distillation ready: {len(needed):,} unique sessions -> {total_facts:,} atomic facts "
        f"(avg {total_facts / max(len(needed), 1):.2f} facts/session)"
    )
    return {h: cached[h] for h in needed}


# ---------------------------------------------------------------------------
# Deterministic Temporal Resolution (Session Date + rel_time -> Exact Calendar Date)
# ---------------------------------------------------------------------------


def resolve_fact_event_date(
    session_dt: datetime, rel_time: str
) -> tuple[str | None, int | None]:
    """Resolve content-relative rel_time against exact session_dt deterministically."""
    rt = rel_time.strip().lower()
    if not rt or rt == "none":
        return None, None
    s_date = session_dt.date()
    if rt in ("same_day", "today", "0", "0_days"):
        return s_date.isoformat(), 0
    if rt == "yesterday":
        d = s_date - timedelta(days=1)
        return d.isoformat(), -1
    if rt == "tomorrow":
        d = s_date + timedelta(days=1)
        return d.isoformat(), 1
    m_unit = re.match(r"^([+-]?\d+)[_\s]*(day|week|month|year)s?$", rt)
    if m_unit:
        val, unit = int(m_unit.group(1)), m_unit.group(2)
        mult = 1 if unit == "day" else 7 if unit == "week" else 30 if unit == "month" else 365
        delta = val * mult
        if -1095 <= delta <= 1095:
            d = s_date + timedelta(days=delta)
            return d.isoformat(), delta
    m_num = re.match(r"^([+-]?\d+)$", rt)
    if m_num:
        delta = int(m_num.group(1))
        if -730 <= delta <= 730:
            d = s_date + timedelta(days=delta)
            return d.isoformat(), delta
    m_mon = re.match(r"^month[:\s]+([a-z]+)$", rt)
    if m_mon and m_mon.group(1) in _MONTH_MAP:
        mon_n = _MONTH_MAP[m_mon.group(1)]
        yr = s_date.year if mon_n <= s_date.month else s_date.year - 1
        return f"{yr:04d}-{mon_n:02d}-15", None
    m_dow = re.match(r"^last[_\s]+([a-z]+)$", rt)
    if m_dow and m_dow.group(1) in _DOW_MAP:
        target_wd = _DOW_MAP[m_dow.group(1)]
        diff = (s_date.weekday() - target_wd) % 7
        if diff == 0:
            diff = 7
        d = s_date - timedelta(days=diff)
        return d.isoformat(), -diff
    return None, None


def extract_query_temporal_targets(
    question: str, question_date: str
) -> tuple[list[tuple[int, int]], set[int]]:
    """Extract deterministic (min_days_ago, max_days_ago) windows & target months from query."""
    q_low = question.lower()
    q_dt = lme.parse_lme_datetime(question_date).date()
    windows: list[tuple[int, int]] = []
    months: set[int] = set()

    # Pattern 1: "N days/weeks/months ago" or "past/last N days/weeks/months"
    num_pat = r"(\d+|one|a|an|two|couple|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
    for m in re.finditer(
        rf"(?:past|last|over the past|in the past|within the last)\s+{num_pat}\s+(day|week|month)s?",
        q_low,
    ):
        raw_n, unit = m.group(1), m.group(2)
        n = int(raw_n) if raw_n.isdigit() else _NUM_WORDS.get(raw_n, 1)
        span = n * (1 if unit == "day" else 7 if unit == "week" else 31)
        windows.append((0, span + 4))

    for m in re.finditer(rf"\b{num_pat}\s+(day|week|month)s?\s+ago\b", q_low):
        raw_n, unit = m.group(1), m.group(2)
        n = int(raw_n) if raw_n.isdigit() else _NUM_WORDS.get(raw_n, 1)
        center = n * (1 if unit == "day" else 7 if unit == "week" else 30)
        tol = 2 if unit == "day" else 5 if unit == "week" else 12
        windows.append((max(0, center - tol), center + tol))

    if "yesterday" in q_low:
        windows.append((0, 3))
    if "last week" in q_low or "earlier this week" in q_low:
        windows.append((0, 12))
    if "last month" in q_low:
        windows.append((15, 62))
    if "earlier this month" in q_low or "this month" in q_low:
        months.add(q_dt.month)

    # Pattern 2: "last <weekday>"
    for m in re.finditer(r"\blast\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", q_low):
        wd = _DOW_MAP[m.group(1)]
        diff = (q_dt.weekday() - wd) % 7
        if diff == 0:
            diff = 7
        windows.append((max(0, diff - 3), diff + 5))

    # Pattern 3: Explicit month names ("in January and March")
    for m_name, m_num in _MONTH_MAP.items():
        if len(m_name) >= 4 and re.search(rf"\b{m_name}\b", q_low):
            months.add(m_num)

    return windows, months


def is_preference_question(question: str) -> bool:
    q = question.lower()
    return any(
        k in q
        for k in (
            "recommend",
            "suggestion",
            "suggest",
            "any tips",
            "tips on",
            "tips for",
            "advice",
            "what do you think",
            "should i ",
            "ideas for",
            "good options",
            "what would you",
            "looking for a ",
            "help me choose",
            "help me decide",
            "any good ",
        )
    )


# ---------------------------------------------------------------------------
# Stage 2: Local Dense Embedding Bank for Distilled Facts ($0 Cost)
# ---------------------------------------------------------------------------


class DistilledFactEmbedder:
    """Batch-encodes all unique distilled atomic fact strings once on local MPS/CPU."""

    def __init__(self, model_name: str, cache_path: Path) -> None:
        self.model_name = model_name
        self.cache_path = cache_path
        self.index: dict[str, int] = {}
        self.vecs: np.ndarray = np.zeros((0, 1), dtype=np.float32)

    def build_or_load(self, fact_texts: list[str]) -> None:
        meta_path = self.cache_path.with_suffix(".meta.json")
        uniq = sorted(set(fact_texts))
        if self.cache_path.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            cached_list: list[str] = meta.get("texts", [])
            cached_set = set(cached_list)
            if meta.get("model_name") == self.model_name and all(t in cached_set for t in uniq):
                t0 = time.perf_counter()
                npz = np.load(self.cache_path)
                self.vecs = npz["vecs"].astype(np.float32)
                self.index = {s: i for i, s in enumerate(cached_list)}
                print(
                    f"[FactEmbCache] Loaded {len(self.index):,} fact vecs ({self.vecs.shape[1]}d) "
                    f"in {time.perf_counter() - t0:.2f}s"
                )
                return

        t0 = time.perf_counter()
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        dtype = torch.float16 if device == "mps" else torch.float32
        print(f"[FactEmbCache] Encoding {len(uniq):,} unique atomic facts on {device} ({self.model_name})...")
        tok = AutoTokenizer.from_pretrained(self.model_name, local_files_only=True)
        mdl = AutoModel.from_pretrained(self.model_name, local_files_only=True, dtype=dtype).to(device).eval()
        dim = int(mdl.config.hidden_size)
        order = sorted(range(len(uniq)), key=lambda i: len(uniq[i]))
        vecs = np.zeros((len(uniq), dim), dtype=np.float32)
        bs = 256
        with torch.no_grad():
            for start in range(0, len(order), bs):
                idxs = order[start : start + bs]
                batch = [uniq[i] for i in idxs]
                enc = tok(batch, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
                out = mdl(**enc).last_hidden_state.float()
                mask = enc["attention_mask"].unsqueeze(-1).float()
                emb = (out * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                vecs[idxs] = F.normalize(emb, p=2, dim=-1).cpu().numpy()
        if device == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()

        self.vecs = vecs
        self.index = {s: i for i, s in enumerate(uniq)}
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.cache_path, vecs=vecs.astype(np.float16))
        meta_path.write_text(json.dumps({"model_name": self.model_name, "texts": uniq}), encoding="utf-8")
        print(f"[FactEmbCache] Saved {len(uniq):,} fact vecs ({dim}d) in {time.perf_counter() - t0:.1f}s")


# ---------------------------------------------------------------------------
# Stage 3: Dual-Table UQA 0.7.0 LVM Atomic-Fact Retrieval
# ---------------------------------------------------------------------------


def build_user_fact_ledger(
    item: dict[str, Any], distilled_by_hash: dict[str, list[dict[str, str]]]
) -> list[dict[str, Any]]:
    """Materialize a user's chronologically ordered WRITE+COMMIT atomic fact ledger."""
    q_dt = lme.parse_lme_datetime(str(item["question_date"]))
    triples = sorted(
        zip(
            item["haystack_dates"],
            item["haystack_session_ids"],
            item["haystack_sessions"],
            strict=True,
        ),
        key=lambda x: lme.parse_lme_datetime(str(x[0])),
    )
    ledger: list[dict[str, Any]] = []
    fid = 0
    for epoch_idx, (dt_str, sid, turns) in enumerate(triples):
        s_dt = lme.parse_lme_datetime(str(dt_str))
        dt_iso, dow = lme.format_date_iso(str(dt_str))
        s_days_ago = (q_dt.date() - s_dt.date()).days
        h = session_content_hash(turns)
        for f in distilled_by_hash.get(h, []):
            fid += 1
            ev_iso, ev_offset = resolve_fact_event_date(s_dt, f["rel_time"])
            ev_days_ago = (
                (q_dt.date() - datetime.fromisoformat(ev_iso).date()).days
                if ev_iso is not None
                else s_days_ago
            )
            ev_month = (
                datetime.fromisoformat(ev_iso).month if ev_iso is not None else s_dt.month
            )
            ledger.append(
                {
                    "fact_id": fid,
                    "epoch_idx": epoch_idx,
                    "sid": str(sid),
                    "session_date": dt_iso,
                    "dow": dow,
                    "session_month": s_dt.month,
                    "session_days_ago": int(s_days_ago),
                    "event_date": ev_iso,
                    "event_offset": ev_offset,
                    "event_days_ago": int(ev_days_ago),
                    "event_month": int(ev_month),
                    "cat": f["cat"],
                    "rel_time": f["rel_time"],
                    "text": f["text"],
                }
            )
    return ledger


def retrieve_user_distilled_facts(
    item: dict[str, Any],
    ledger: list[dict[str, Any]],
    subqueries: list[str],
    q_embedder: lme.CachedDenseEmbedder,
    fact_embedder: DistilledFactEmbedder,
    *,
    top_k: int = 28,
) -> tuple[list[dict[str, Any]], float]:
    """Execute unmodified LogitVM multimodal retrieval over user's UQA memory_facts ledger."""
    t0 = time.perf_counter()
    if not ledger:
        return [], 0.0

    q = str(item["question"])
    q_date = str(item["question_date"])
    n_facts = len(ledger)

    # Populate ephemeral UQA 0.7.0 memory_facts table (FTS + exact cosine vector)
    db = UQABackend()
    dim = int(fact_embedder.vecs.shape[1])
    db.create_document_table("facts", ["body"], vector_fields={"emb": dim})
    for f in ledger:
        fid = int(f["fact_id"])
        body = f"[{f['cat']}] {f['session_date']} ({f['dow']}) {f['text']}"
        vec = fact_embedder.vecs[fact_embedder.index[f["text"]]].tolist()
        db.add_document("facts", fid, {"body": body}, vectors={"emb": vec})

    vm = LogitVM(db)

    def _score_fact_query(query_str: str, r_q_plus: float) -> Any:
        qv = q_embedder.encode_query(query_str).tolist()
        n_k = max(n_facts, 1)
        cp = CountPrior.exact(min(r_q_plus, max(1.0, float(n_facts) * 0.5)), kappa=1.0)
        ins: list[Instruction] = [
            Instruction.load_symbol("q", query_str),
            Instruction.set_count_prior("cp", count_prior=cp),
            Instruction.seek_term("rb", "q", table="facts", field="body", top_k=n_k),
            Instruction.score_text(
                "rt", "rb", "q", table="facts", field="body", count_prior_reg="cp", ceiling=5.0
            ),
            Instruction.load_symbol("qv", qv),
            Instruction.seek_vector("vb", "qv", table="facts", field="emb", k=n_k),
            Instruction.score_vector("rv", "vb", "qv", table="facts", field="emb", ceiling=6.0),
            Instruction.pool_evidence("r_hyb", ["rt", "rv"], correlation=0.35),
            Instruction.halt(),
        ]
        st = vm.eval(Program.from_instructions(ins), verify_types=False)
        return st.registers["r_hyb"]

    r_q_base = max(4.0, lme.infer_query_count_prior(q) * 2.5)
    r_acc = _score_fact_query(q, r_q_base)

    per_sub_top: list[int] = []
    for sq in subqueries:
        r_sq = _score_fact_query(sq, 4.0)
        st_u = vm.eval(Program.from_instructions([Instruction.halt()]), verify_types=False)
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
        for fid, _ in r_sq.top_k(4):
            if int(fid) not in per_sub_top:
                per_sub_top.append(int(fid))

    by_fid = {int(f["fact_id"]): f for f in ledger}

    # Deterministic temporal-window boost (handles "two weeks ago", "last Saturday", "January and March")
    temp_windows, target_months = extract_query_temporal_targets(q, q_date)
    temp_ids: list[int] = []
    if temp_windows or target_months:
        qv_main = q_embedder.encode_query(q)
        temp_scored: list[tuple[float, int]] = []
        for f in ledger:
            in_win = any(
                (lo <= f["session_days_ago"] <= hi) or (lo <= f["event_days_ago"] <= hi)
                for lo, hi in temp_windows
            )
            in_mon = (f["session_month"] in target_months) or (f["event_month"] in target_months)
            if in_win or in_mon:
                fv = fact_embedder.vecs[fact_embedder.index[f["text"]]]
                sim = float(np.dot(qv_main, fv))
                temp_scored.append((sim, int(f["fact_id"])))
        temp_scored.sort(reverse=True)
        temp_ids = [fid for _, fid in temp_scored[:10]]

    # Deterministic preference-scope boost for recommendation/advice queries
    pref_ids: list[int] = []
    if is_preference_question(q):
        qv_main = q_embedder.encode_query(q)
        pref_scored: list[tuple[float, int]] = []
        for f in ledger:
            if f["cat"] == "PREF":
                fv = fact_embedder.vecs[fact_embedder.index[f["text"]]]
                pref_scored.append((float(np.dot(qv_main, fv)), int(f["fact_id"])))
        pref_scored.sort(reverse=True)
        pref_ids = [fid for _, fid in pref_scored[:10]]

    ranked_main = [int(fid) for fid, _ in r_acc.top_k(top_k + 12)]
    selected_ids: list[int] = []
    # Interleave main top facts, CoI sub-query top facts, temporal-window facts, and preference facts
    for fid in ranked_main[:8] + temp_ids[:6] + pref_ids[:6] + per_sub_top[:8] + ranked_main + temp_ids + pref_ids:
        if fid in by_fid and fid not in selected_ids:
            selected_ids.append(fid)
        if len(selected_ids) >= top_k:
            break

    picked = [by_fid[fid] for fid in selected_ids]
    picked.sort(key=lambda f: (int(f["epoch_idx"]), int(f["fact_id"])))
    return picked, (time.perf_counter() - t0) * 1000.0


# ---------------------------------------------------------------------------
# Stage 4: Dual-Channel [LVM_KV_REGISTER] Formatting & Frontier QA + Official Judge
# ---------------------------------------------------------------------------


def _format_facts_register(facts: list[dict[str, Any]]) -> str:
    if not facts:
        return "[LVM_KV_REGISTER name=longmemeval_facts epoch=0]\n(none)\n[/LVM_KV_REGISTER]"
    records: list[dict[str, Any]] = []
    for i, f in enumerate(facts, 1):
        days = int(f["session_days_ago"])
        rel = "same day" if days == 0 else (f"{days}d before current" if days > 0 else f"{abs(days)}d after")
        ev_str = f"{f['event_date']} ({f['event_days_ago']}d before)" if f["event_date"] else "session_date"
        records.append(
            {
                "id": i,
                "session_date": f"{f['session_date']} ({f['dow']}, {rel})",
                "event_date": ev_str,
                "cat": f["cat"],
                "fact": f["text"],
            }
        )
    return format_kv_register_block(
        records,
        epoch=0,
        relation_name="longmemeval_facts",
        bos_token="",
        use_gemma4_chat_turn=False,
    ).strip()


def _qa_prompt_v2(question: str, question_date: str) -> str:
    dt_iso, dow = lme.format_date_iso(question_date)
    return (
        f"Current Date: {dt_iso} ({dow})\n"
        f"Question: {question}\n\n"
        "Instructions:\n"
        "- Answer directly and accurately using the chronological memory facts and raw conversation "
        "excerpts in the system registers above.\n"
        "- If a fact was updated in a later session, use the MOST RECENT information—UNLESS the "
        "question explicitly asks for a previous, older, or initial value.\n"
        "- For counting, summing, or date/duration calculations, briefly list each distinct "
        "item/date/quantity from the evidence and compute the exact total or difference step-by-step "
        "before stating the final answer (avoid double-counting the same event if it appears in both "
        "a distilled fact and a raw excerpt).\n"
        "- If the user asks for recommendations, tips, advice, or opinions, give a helpful "
        "personalized response explicitly reflecting the user's stated preferences, tools, constraints, "
        "and past experiences from the registers.\n"
        "- For factual recall questions asking about specific past events, entities, or details that "
        "are NOT present in the registers (e.g., the registers mention a different person, pet, item, "
        "or location than asked), explicitly state that you do not have that information.\n"
        "Answer:"
    )


def stage4_run_distilled_qa_and_judge(
    client: lme_oai.OpenAIChatClient,
    qa_model: str,
    judge_model: str,
    eval_items: list[dict[str, Any]],
    distilled_by_hash: dict[str, list[dict[str, str]]],
    coi_subq: dict[str, dict[str, Any]],
    coi_ret: dict[str, dict[str, Any]],
    q_embedder: lme.CachedDenseEmbedder,
    fact_embedder: DistilledFactEmbedder,
    *,
    ckpt_qa: Path,
    ckpt_judge: Path,
    hyp_dir: Path,
    workers: int,
    max_tokens: int,
    qa_gguf: str | None = None,
    ingest_model: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    print("\n" + "=" * 78)
    qa_model_id = lme.gguf_model_identity(qa_gguf) if qa_gguf else qa_model
    print(f"[Stage 3-4] UQA Distilled Retrieval + {qa_model_id} QA (N={len(eval_items)}, 3 systems)")
    print("=" * 78)

    # Pre-encode any CoI subqueries not yet in q_embedder
    uniq_sqs = sorted(
        {
            sq
            for it in eval_items
            for sq in coi_subq.get(str(it["question_id"]), {}).get("subqueries", [])
            if sq not in q_embedder.q_index and sq not in q_embedder._live_q_cache
        }
    )
    if uniq_sqs:
        vecs = q_embedder.encode_batch(uniq_sqs, max_length=128, batch_size=128)
        for sq, v in zip(uniq_sqs, vecs, strict=True):
            q_embedder._live_q_cache[sq] = v
        q_embedder.unload_model()

    done_by_qid: dict[str, dict[str, Any]] = lme.load_verified_jsonl_checkpoint(
        ckpt_qa,
        expected_metadata={"qa_model_id": qa_model_id, "max_tokens": int(max_tokens)},
    )
    if done_by_qid:
        print(f"  Resuming from {len(done_by_qid)} checkpointed QA records in {ckpt_qa}")

    # Deterministically execute UQA retrieval for all un-checkpointed items on CPU first (thread-safe!)
    signatures: dict[str, str] = {}
    todo_items: list[dict[str, Any]] = []
    for it in eval_items:
        qid = str(it["question_id"])
        signatures[qid] = lme.input_digest(
            it,
            ingest_model,
            [distilled_by_hash[session_content_hash(turns)] for turns in it["haystack_sessions"]],
            coi_subq.get(qid, {}).get("subqueries", []),
            coi_ret[qid]["hyb_coi_ids"][:5],
            q_embedder.model_name,
            fact_embedder.model_name,
            lme.EMBEDDING_VERSION,
        )
        if done_by_qid.get(qid, {}).get("input_sha256") != signatures[qid]:
            todo_items.append(it)
    prepared: list[dict[str, Any]] = []
    t_ret = time.perf_counter()
    for idx, item in enumerate(todo_items, 1):
        qid = str(item["question_id"])
        sqs = list(coi_subq.get(qid, {}).get("subqueries", []))
        ledger = build_user_fact_ledger(item, distilled_by_hash)
        top_facts_30, ret_ms = retrieve_user_distilled_facts(
            item, ledger, sqs, q_embedder, fact_embedder, top_k=30
        )
        _, exchanges = lme.extract_user_memory(item)
        raw_ids = list(coi_ret[qid]["hyb_coi_ids"])[:5]
        raw_recs, _ = lme._build_chronological_kv_records(
            exchanges, raw_ids, max_exchanges=5, max_user_chars=1500, max_asst_chars=3500
        )
        raw_block = format_kv_register_block(
            raw_recs,
            epoch=0,
            relation_name="longmemeval_raw_witnesses",
            bos_token="",
            use_gemma4_chat_turn=False,
        ).strip()

        golds_s = {str(s) for s in item.get("answer_session_ids", [])}
        gold_ex_ids = [int(ex["doc_id"]) for ex in exchanges if ex["has_ans"]]
        if not gold_ex_ids:
            gold_ex_ids = [int(ex["doc_id"]) for ex in exchanges if ex["sid"] in golds_s][:12]
        orc_recs, _ = lme._build_chronological_kv_records(
            exchanges, gold_ex_ids, max_exchanges=12, max_user_chars=2500, max_asst_chars=4000
        )
        orc_block = format_kv_register_block(
            orc_recs,
            epoch=0,
            relation_name="longmemeval_oracle_gold",
            bos_token="",
            use_gemma4_chat_turn=False,
        ).strip()

        # Check session coverage of retrieved top-30 facts
        fact_sids = {str(f["sid"]) for f in top_facts_30}
        sess_cov = (
            float(len(fact_sids & golds_s) / len(golds_s))
            if (golds_s and not lme.is_abstention_item(item))
            else None
        )
        prepared.append(
            {
                "item": item,
                "facts_only_sys": _format_facts_register(top_facts_30),
                "hybrid_sys": _format_facts_register(top_facts_30[:28]) + "\n\n" + raw_block,
                "oracle_sys": orc_block,
                "n_ledger_facts": len(ledger),
                "fact_sess_cov": sess_cov,
                "uqa_fact_ret_ms": ret_ms,
            }
        )
        if idx % 100 == 0 or idx == len(todo_items):
            print(f"  [UQA Fact Retrieval {idx:3d}/{len(todo_items)}] ({time.perf_counter() - t_ret:.1f}s)")

    # Concurrently execute OpenAI QA generation across the 3 systems
    write_lock = threading.Lock()
    ckpt_qa.parent.mkdir(parents=True, exist_ok=True)
    t_qa = time.perf_counter()

    def _run_qa(prep: dict[str, Any]) -> dict[str, Any]:
        it = prep["item"]
        qid = str(it["question_id"])
        q = str(it["question"])
        q_date = str(it["question_date"])
        user_p = _qa_prompt_v2(q, q_date)

        raw_fo, lat_fo = client.chat(
            qa_model,
            [{"role": "system", "content": prep["facts_only_sys"]}, {"role": "user", "content": user_p}],
            max_tokens=max_tokens,
            temperature=0.0,
            bucket="qa",
        )
        raw_hy, lat_hy = client.chat(
            qa_model,
            [{"role": "system", "content": prep["hybrid_sys"]}, {"role": "user", "content": user_p}],
            max_tokens=max_tokens,
            temperature=0.0,
            bucket="qa",
        )
        raw_or, lat_or = client.chat(
            qa_model,
            [{"role": "system", "content": prep["oracle_sys"]}, {"role": "user", "content": user_p}],
            max_tokens=max_tokens,
            temperature=0.0,
            bucket="qa",
        )
        rec = {
            "question_id": qid,
            "qa_model_id": qa_model_id,
            "input_sha256": signatures[qid],
            "max_tokens": int(max_tokens),
            "question_type": str(it["question_type"]),
            "is_abs": lme.is_abstention_item(it),
            "question_date": q_date,
            "question": q,
            "gold_answer": str(it["answer"]),
            "n_ledger_facts": prep["n_ledger_facts"],
            "fact_sess_cov": prep["fact_sess_cov"],
            "uqa_fact_ret_ms": prep["uqa_fact_ret_ms"],
            "preds": {
                "lvm_distilled_facts_only": lme._clean_response(raw_fo),
                "lvm_distilled_hybrid": lme._clean_response(raw_hy),
                "oracle_gold_full": lme._clean_response(raw_or),
            },
            "latency_ms": {
                "lvm_distilled_facts_only": lat_fo + prep["uqa_fact_ret_ms"],
                "lvm_distilled_hybrid": lat_hy + prep["uqa_fact_ret_ms"],
                "oracle_gold_full": lat_or,
            },
        }
        with write_lock:
            done_by_qid[qid] = rec
            with ckpt_qa.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
        return rec

    if prepared:
        if qa_gguf:
            print(f"  Loading local GGUF QA runner: {Path(qa_gguf).name} (n_ctx=14336)...")
            local_runner = LlamaCppLVMRunner.from_gguf(qa_gguf, n_ctx=14336, n_batch=2048)
            try:
                for done, prep in enumerate(prepared, 1):
                    it = prep["item"]
                    qid = str(it["question_id"])
                    q = str(it["question"])
                    q_date = str(it["question_date"])
                    user_p = _qa_prompt_v2(q, q_date)

                    def _gen_local(sys_txt: str, u_txt: str = user_p) -> tuple[str, float]:
                        # Keep safely below n_ctx//2 (7,168 tokens/seq) on rare giant oracle histories
                        s_safe = sys_txt[:20000] if len(sys_txt) > 20000 else sys_txt
                        t_g = time.perf_counter()
                        tr = local_runner.generate_with_episode(
                            [{"role": "system", "content": s_safe}, {"role": "user", "content": u_txt}],
                            episode=None,
                            max_new_tokens=max_tokens,
                        )
                        return lme._clean_response(tr.generated_text), (time.perf_counter() - t_g) * 1000.0

                    pred_fo, lat_fo = _gen_local(prep["facts_only_sys"])
                    pred_hy, lat_hy = _gen_local(prep["hybrid_sys"])
                    pred_or, lat_or = _gen_local(prep["oracle_sys"])
                    rec = {
                        "question_id": qid,
                        "qa_model_id": qa_model_id,
                        "input_sha256": signatures[qid],
                        "max_tokens": int(max_tokens),
                        "question_type": str(it["question_type"]),
                        "is_abs": lme.is_abstention_item(it),
                        "question_date": q_date,
                        "question": q,
                        "gold_answer": str(it["answer"]),
                        "n_ledger_facts": prep["n_ledger_facts"],
                        "fact_sess_cov": prep["fact_sess_cov"],
                        "uqa_fact_ret_ms": prep["uqa_fact_ret_ms"],
                        "preds": {
                            "lvm_distilled_facts_only": pred_fo,
                            "lvm_distilled_hybrid": pred_hy,
                            "oracle_gold_full": pred_or,
                        },
                        "latency_ms": {
                            "lvm_distilled_facts_only": lat_fo + prep["uqa_fact_ret_ms"],
                            "lvm_distilled_hybrid": lat_hy + prep["uqa_fact_ret_ms"],
                            "oracle_gold_full": lat_or,
                        },
                    }
                    done_by_qid[qid] = rec
                    with ckpt_qa.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec) + "\n")
                    if done % 25 == 0 or done == len(prepared):
                        el = time.perf_counter() - t_qa
                        eta = (len(prepared) - done) * (el / max(done, 1))
                        print(f"  [Local QA {len(done_by_qid):3d}/{len(eval_items)}] ({el:.0f}s, ETA {eta:.0f}s)")
            finally:
                local_runner.close()
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_run_qa, p) for p in prepared]
                try:
                    for done, fut in enumerate(as_completed(futs), 1):
                        _ = fut.result()
                        if done % 25 == 0 or done == len(prepared):
                            print(f"  [QA {len(done_by_qid):3d}/{len(eval_items)}] ({time.perf_counter() - t_qa:.0f}s)")
                except BaseException:
                    for f in futs:
                        f.cancel()
                    raise

    records = [done_by_qid[str(it["question_id"])] for it in eval_items]
    sys_keys = ["lvm_distilled_facts_only", "lvm_distilled_hybrid", "oracle_gold_full"]

    hyp_dir.mkdir(parents=True, exist_ok=True)
    for sk in sys_keys:
        with (hyp_dir / f"{sk}.jsonl").open("w", encoding="utf-8") as fh:
            for r in records:
                fh.write(json.dumps({"question_id": r["question_id"], "hypothesis": r["preds"][sk]}) + "\n")

    # Official gpt-4o-2024-08-06 judge (verbatim evaluate_qa.py prompts)
    # Reuse stage4_official_openai_judge; temporarily map oracle key cleanly
    for r in records:
        r["preds"]["oracle_gold_kv"] = r["preds"]["oracle_gold_full"]
    judge_out = lme_oai.stage4_official_openai_judge(
        client,
        judge_model,
        records,
        ["lvm_distilled_facts_only", "lvm_distilled_hybrid", "oracle_gold_kv"],
        judge_ckpt_path=ckpt_judge,
        workers=workers,
        expected_qa_model_id=qa_model_id,
    )
    # Rename oracle_gold_kv -> oracle_gold_full cleanly in output
    judge_clean = {
        "lvm_distilled_facts_only": judge_out["lvm_distilled_facts_only"],
        "lvm_distilled_hybrid": judge_out["lvm_distilled_hybrid"],
        "oracle_gold_full": judge_out["oracle_gold_kv"],
    }

    covs = [r["fact_sess_cov"] for r in records if r["fact_sess_cov"] is not None]
    uqa_ms = [r["uqa_fact_ret_ms"] for r in records]
    meta = {
        "n_questions": len(records),
        "mean_ledger_facts_per_user": float(np.mean([r["n_ledger_facts"] for r in records])),
        "fact_top30_session_coverage": float(np.mean(covs)) if covs else 0.0,
        "mean_uqa_fact_ret_ms": float(np.mean(uqa_ms)) if uqa_ms else 0.0,
    }
    return meta, judge_clean


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Suite P3 Offline-Distilled LVM WRITE+COMMIT Benchmark on LongMemEval-S"
    )
    p.add_argument("--data-path", type=Path, default=lme.DEFAULT_DATA_PATH)
    p.add_argument("--emb-cache", type=Path, default=lme.DEFAULT_EMB_CACHE_PATH)
    p.add_argument("--ret-cache", type=Path, default=lme.DEFAULT_RET_CACHE_PATH)
    p.add_argument("--coi-subq-cache", type=Path, required=True)
    p.add_argument("--coi-ret-cache", type=Path, required=True)
    p.add_argument("--embed-model", type=str, default=lme.DEFAULT_EMBED_MODEL)
    p.add_argument("--ingest-model", type=str, default=DEFAULT_INGEST_MODEL)
    p.add_argument("--qa-model", type=str, default=DEFAULT_QA_MODEL)
    p.add_argument("--qa-gguf", type=str, default=None, help="Optional local GGUF path for QA generation ($0 gen)")
    p.add_argument("--judge-model", type=str, default=DEFAULT_JUDGE_MODEL)
    p.add_argument("--distill-cache", type=Path, default=DEFAULT_DISTILL_CACHE)
    p.add_argument("--fact-emb-cache", type=Path, default=DEFAULT_FACT_EMB_CACHE)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-gen", type=int, default=500)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--ingest-workers", type=int, default=32)
    p.add_argument("--qa-workers", type=int, default=16)
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Results JSON path (defaults to QA/judge model-scoped path under .benchmarks/results/)",
    )
    p.add_argument(
        "--overwrite-checkpoints",
        action="store_true",
        help="Remove existing QA and judge checkpoints at --out before running",
    )
    return p.parse_args()


def main() -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    args = parse_args()
    t0 = time.perf_counter()

    qa_model_id = lme.gguf_model_identity(args.qa_gguf) if args.qa_gguf else args.qa_model
    if args.out is None:
        args.out = default_distilled_out_path(qa_model_id, args.judge_model)

    data = lme.ensure_longmemeval_data(args.data_path, allow_download=False)
    ordered, _ = lme.build_nested_evaluation_order(data, seed=args.seed)
    eval_items = ordered[: min(args.n_gen, len(ordered))]

    print(
        f"Loaded LongMemEval-S ({len(data)}q) | Ingest={args.ingest_model} | "
        f"QA={qa_model_id} | Judge={args.judge_model} | N={len(eval_items)} | Out={args.out}"
    )

    # Validate the supplied CoI pair before incurring any session extraction charges.
    coi_subq = json.loads(args.coi_subq_cache.read_text(encoding="utf-8"))
    coi_ret = json.loads(args.coi_ret_cache.read_text(encoding="utf-8"))
    for it in eval_items:
        qid = str(it["question_id"])
        query = coi_subq.get(qid, {})
        compiler = query.get("compiler_model_id")
        if (
            not compiler
            or query.get("input_sha256") != lme_oai.coi_query_signature(compiler, str(it["question"]))
            or coi_ret.get(qid, {}).get("source_sha256")
            != lme_oai.coi_source_signature(it, query, args.embed_model)
        ):
            raise ValueError(
                f"CoI checkpoint provenance mismatch for {qid!r}. "
                "Regenerate both CoI files with longmemeval_openai_benchmark.py."
            )

    ckpt_qa = args.out.with_suffix(".qa_records.jsonl")
    ckpt_judge = args.out.with_suffix(".judge.jsonl")
    if args.overwrite_checkpoints:
        for p_rm in (ckpt_qa, ckpt_judge):
            if p_rm.exists():
                p_rm.unlink()

    client = lme_oai.OpenAIChatClient()
    distilled_by_hash = stage1_distill_unique_sessions(
        client,
        args.ingest_model,
        eval_items,
        cache_path=args.distill_cache,
        workers=args.ingest_workers,
    )

    all_fact_texts = [f["text"] for facts in distilled_by_hash.values() for f in facts]
    fact_embedder = DistilledFactEmbedder(args.embed_model, args.fact_emb_cache)
    fact_embedder.build_or_load(all_fact_texts)

    q_embedder = lme.CachedDenseEmbedder(args.embed_model, args.emb_cache)
    q_embedder.build_or_load_cache(data)

    meta, judge_clean = stage4_run_distilled_qa_and_judge(
        client,
        args.qa_model,
        args.judge_model,
        eval_items,
        distilled_by_hash,
        coi_subq,
        coi_ret,
        q_embedder,
        fact_embedder,
        ckpt_qa=ckpt_qa,
        ckpt_judge=ckpt_judge,
        hyp_dir=args.out.with_suffix(".hypotheses"),
        workers=args.qa_workers,
        max_tokens=args.max_tokens,
        qa_gguf=args.qa_gguf,
        ingest_model=args.ingest_model,
    )

    payload: dict[str, Any] = {
        "benchmark": "LongMemEval-S cleaned (Suite P3 Offline-Distilled WRITE+COMMIT Ledger)",
        "ingest_model_id": args.ingest_model,
        "qa_model_id": qa_model_id,
        "judge_model_id": args.judge_model,
        "seed": int(args.seed),
        "config": {
            "n_gen": len(eval_items),
            "max_tokens": int(args.max_tokens),
            "embed_model": args.embed_model,
        },
        "distilled_ledger_stats": meta,
        "official_judge_accuracy": judge_clean,
        "api_usage": client.usage_summary(),
        "total_runtime_s": float(time.perf_counter() - t0),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n" + "=" * 78)
    print(
        f"Finished Distilled Suite P3 ({len(eval_items)}q) in {payload['total_runtime_s']:.1f}s | "
        f"Fact Sess Cov={meta['fact_top30_session_coverage']*100:.1f}% | "
        f"Est Cost=${payload['api_usage']['total_est_cost_usd']:.2f} -> {args.out}"
    )
    print("=" * 78)


if __name__ == "__main__":
    main()
