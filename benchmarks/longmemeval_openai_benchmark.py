#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Suite P3 Frontier Extension: Official LongMemEval-S (500/500) on OpenAI GPT Models.

Runs strictly on top of unmodified ``src/logit_vm/`` and reuses the exact UQA 0.7.0
LVM retrieval programs (``SET_COUNT_PRIOR``, ``SCORE_TEXT``, ``SCORE_VECTOR``,
``POOL_EVIDENCE``, ``MAX_PLUS UNION``), chronological ``[LVM_KV_REGISTER]``
serialization, ``CoI`` decomposition prompt, QA prompt, and verbatim official
``LongMemEval/src/evaluation/evaluate_qa.py`` judge prompts from
``benchmarks/longmemeval_uqa_benchmark.py``.

Zero external HTTP dependencies (pure stdlib ``urllib.request`` + thread pool).
Reads ``OPENAI_API_KEY`` exclusively from the environment.

Note on architectural scope for API-only frontier models:
OpenAI REST endpoints do not expose hidden states, full-vocabulary logits, or
serialized KV snapshots. Accordingly, this benchmark isolates LVM's deterministic
UQA 0.7.0 algebraic retrieval, multimodal ``SCORE_VECTOR`` OFF vs. ON
``POOL_EVIDENCE``, neural-compiled ``CoI``, chronological register formatting, and
same-backbone Oracle-Normalized Recovery Ratio (eta_oracle) on a frontier reader
and the exact official ``gpt-4o-2024-08-06`` LongMemEval judge.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

# Ensure sibling benchmark module imports cleanly regardless of CWD
_BENCH_DIR = Path(__file__).resolve().parent
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

import longmemeval_uqa_benchmark as lme  # noqa: E402

from logit_vm.hf import format_kv_register_block  # noqa: E402
from logit_vm.isa import Instruction, Program  # noqa: E402
from logit_vm.semiring import SemiringMode  # noqa: E402
from logit_vm.vm import LogitVM  # noqa: E402

DEFAULT_OPENAI_MODEL = "gpt-4o-2024-08-06"
DEFAULT_OPENAI_JUDGE = "gpt-4o-2024-08-06"
DEFAULT_OUT_PATH = Path(".benchmarks/results/longmemeval_openai_results.json")


def default_openai_out_path(model_id: str, judge_model_id: str) -> Path:
    """Return a model- and judge-scoped default output/checkpoint path."""
    m_slug = lme.slugify_model_id(model_id)
    j_slug = lme.slugify_model_id(judge_model_id)
    return lme.REPO_ROOT / ".benchmarks" / "results" / f"longmemeval_openai_{m_slug}__judge_{j_slug}_results.json"

# Public list prices ($ / 1M tokens) for rough local cost telemetry only.
_APPROX_PRICES_PER_M: dict[str, tuple[float, float, float]] = {
    # model_prefix: (input_usd, cached_input_usd, output_usd)
    "gpt-4o-mini": (0.15, 0.075, 0.60),
    "gpt-4o": (2.50, 1.25, 10.00),
    "gpt-4.1-mini": (0.40, 0.10, 1.60),
    "gpt-4.1": (2.00, 0.50, 8.00),
    "gpt-5.4-nano": (0.20, 0.02, 1.25),
    "gpt-5.4-mini": (0.75, 0.075, 4.50),
    "gpt-5.4": (2.50, 0.25, 15.00),
}


def _estimate_cost_usd(
    model: str, prompt_tokens: int, cached_tokens: int, completion_tokens: int
) -> float:
    m_low = model.lower()
    in_p, cached_p, out_p = (2.50, 1.25, 10.00)
    for prefix, prices in _APPROX_PRICES_PER_M.items():
        if m_low.startswith(prefix):
            in_p, cached_p, out_p = prices
            break
    uncached = max(prompt_tokens - cached_tokens, 0)
    return (uncached * in_p + cached_tokens * cached_p + completion_tokens * out_p) / 1_000_000.0


_FATAL_OPENAI_ERROR_CODES = frozenset(
    {
        "insufficient_quota",
        "credit_balance_exhausted",
        "billing_hard_limit_reached",
        "account_deactivated",
        "invalid_api_key",
    }
)


def _is_fatal_openai_http_error(code: int, err_body: str) -> bool:
    """Return True for permanent quota/billing/auth errors that must never be retried."""
    if code in (401, 403):
        return True
    try:
        parsed = json.loads(err_body)
    except Exception:
        parsed = None
    if isinstance(parsed, dict):
        err = parsed.get("error")
        if isinstance(err, dict):
            if str(err.get("code") or "").lower() in _FATAL_OPENAI_ERROR_CODES:
                return True
            if str(err.get("type") or "").lower() in _FATAL_OPENAI_ERROR_CODES:
                return True
    lower = err_body.lower()
    return any(tok in lower for tok in _FATAL_OPENAI_ERROR_CODES)


class OpenAIChatClient:
    """Thread-safe minimal OpenAI Chat Completions client using stdlib urllib."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        timeout_s: float = 90.0,
        max_retries: int = 8,
    ) -> None:
        key = api_key or os.environ.get("OPENAI_API_KEY", "").strip()
        if not key:
            raise RuntimeError("OPENAI_API_KEY environment variable is not set.")
        self._api_key = key
        self._endpoint = base_url.rstrip("/") + "/chat/completions"
        self._timeout_s = timeout_s
        self._max_retries = max_retries
        self._lock = threading.Lock()
        self._abort = threading.Event()
        self._fatal_error: RuntimeError | None = None
        self._usage: dict[str, dict[str, Any]] = {}

    def _raise_if_aborted(self) -> None:
        if self._abort.is_set():
            with self._lock:
                err = self._fatal_error
            if err is not None:
                raise err

    def _trip_fatal(self, message: str, cause: BaseException | None = None) -> RuntimeError:
        with self._lock:
            if self._fatal_error is None:
                self._fatal_error = RuntimeError(message)
            err = self._fatal_error
        self._abort.set()
        if cause is not None and err.__cause__ is None:
            err.__cause__ = cause
        return err

    def _record_usage(
        self,
        bucket: str,
        model: str,
        prompt_tokens: int,
        cached_tokens: int,
        completion_tokens: int,
        lat_ms: float,
    ) -> None:
        with self._lock:
            row = self._usage.setdefault(
                bucket,
                {
                    "model": model,
                    "calls": 0,
                    "prompt_tokens": 0,
                    "cached_tokens": 0,
                    "completion_tokens": 0,
                    "total_latency_ms": 0.0,
                },
            )
            row["calls"] += 1
            row["prompt_tokens"] += int(prompt_tokens)
            row["cached_tokens"] += int(cached_tokens)
            row["completion_tokens"] += int(completion_tokens)
            row["total_latency_ms"] += float(lat_ms)

    def usage_summary(self) -> dict[str, Any]:
        with self._lock:
            out: dict[str, Any] = {}
            total_cost = 0.0
            for k, v in self._usage.items():
                cost = _estimate_cost_usd(
                    str(v["model"]),
                    int(v["prompt_tokens"]),
                    int(v["cached_tokens"]),
                    int(v["completion_tokens"]),
                )
                total_cost += cost
                out[k] = {
                    **v,
                    "mean_latency_ms": float(v["total_latency_ms"] / max(int(v["calls"]), 1)),
                    "est_cost_usd": round(cost, 4),
                }
            out["total_est_cost_usd"] = round(total_cost, 4)
            return out

    def chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 128,
        temperature: float = 0.0,
        bucket: str = "gen",
        json_mode: bool = False,
    ) -> tuple[str, float]:
        is_reasoning_family = any(
            model.lower().startswith(p) for p in ("gpt-5", "o1", "o3", "o4")
        )
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if is_reasoning_family:
            body["max_completion_tokens"] = int(max_tokens)
        else:
            body["max_tokens"] = int(max_tokens)
            body["temperature"] = float(temperature)
            body["seed"] = 42

        payload_bytes = json.dumps(body).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        last_err: Exception | None = None
        for attempt in range(self._max_retries):
            self._raise_if_aborted()
            t0 = time.perf_counter()
            req = urllib.request.Request(
                self._endpoint, data=payload_bytes, headers=headers, method="POST"
            )
            try:
                with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                lat_ms = (time.perf_counter() - t0) * 1000.0
                text = str(raw["choices"][0]["message"].get("content") or "")
                usage = raw.get("usage") or {}
                pt = int(usage.get("prompt_tokens", 0))
                ct = int(usage.get("completion_tokens", 0))
                p_details = usage.get("prompt_tokens_details") or {}
                cached_t = int(p_details.get("cached_tokens", 0))
                self._record_usage(bucket, model, pt, cached_t, ct, lat_ms)
                return text, lat_ms
            except urllib.error.HTTPError as exc:
                last_err = exc
                err_body = ""
                with contextlib.suppress(Exception):
                    err_body = exc.read().decode("utf-8", errors="ignore")[:600]
                if _is_fatal_openai_http_error(exc.code, err_body):
                    raise self._trip_fatal(
                        f"OpenAI fatal HTTP {exc.code}: {err_body}", exc
                    ) from exc
                if exc.code in (429, 500, 502, 503, 504):
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    sleep_s = (
                        float(retry_after)
                        if retry_after and retry_after.replace(".", "", 1).isdigit()
                        else min(30.0, (1.5**attempt) + random.uniform(0.1, 0.8))
                    )
                    if self._abort.wait(sleep_s):
                        self._raise_if_aborted()
                    continue
                raise RuntimeError(f"OpenAI HTTP {exc.code}: {err_body}") from exc
            except urllib.error.URLError as exc:
                last_err = exc
                if "nodename nor servname" in str(exc.reason) and attempt >= 2:
                    raise RuntimeError(f"Network unreachable: {exc}") from exc
                if self._abort.wait(min(20.0, (1.5**attempt) + random.uniform(0.1, 0.8))):
                    self._raise_if_aborted()
            except Exception as exc:
                last_err = exc
                if self._abort.wait(min(20.0, (1.5**attempt) + random.uniform(0.1, 0.8))):
                    self._raise_if_aborted()
        raise RuntimeError(f"OpenAI call failed after {self._max_retries} retries: {last_err}")


def _coi_prompt(question: str) -> str:
    return (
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


def _parse_coi_subqueries(raw: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for ln in raw.strip().splitlines():
        cleaned = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", ln).strip(" \"'`")
        norm = lme.normalize_text(cleaned)
        if cleaned and len(norm) >= 4 and norm not in seen:
            out.append(cleaned)
            seen.add(norm)
        if len(out) >= 3:
            break
    return out


def coi_query_signature(model: str, question: str) -> str:
    return lme.input_digest(model, lme.needs_coi_decomposition(question), _coi_prompt(question), 48)


def stage1_compile_coi_subqueries(
    client: OpenAIChatClient,
    model: str,
    eval_items: list[dict[str, Any]],
    *,
    ckpt_path: Path,
    workers: int,
) -> dict[str, dict[str, Any]]:
    """Concurrently compile CoI sub-queries for all questions needing multi-event decomposition."""
    print("\n" + "=" * 78)
    print(f"[Stage 1] OpenAI CoI Sub-Query Compilation ({model}, N={len(eval_items)})")
    print("=" * 78)

    loaded = json.loads(ckpt_path.read_text(encoding="utf-8")) if ckpt_path.exists() else {}
    cached: dict[str, dict[str, Any]] = {}
    todo: list[tuple[str, str]] = []
    for it in eval_items:
        qid = str(it["question_id"])
        q = str(it["question"])
        signature = coi_query_signature(model, q)
        if loaded.get(qid, {}).get("input_sha256") == signature:
            cached[qid] = loaded[qid]
            continue
        cached[qid] = {"compiler_model_id": model, "input_sha256": signature}
        if lme.needs_coi_decomposition(q):
            todo.append((qid, q))
        else:
            cached[qid].update(subqueries=[], latency_ms=0.0)

    print(f"  Triggering CoI on {len(todo)} new questions (cached/skipped={len(cached) - len(todo)})")
    t0 = time.perf_counter()

    def _run_one(pair: tuple[str, str]) -> tuple[str, list[str], float]:
        qid, q = pair
        txt, lat_ms = client.chat(
            model,
            [{"role": "user", "content": _coi_prompt(q)}],
            max_tokens=48,
            temperature=0.0,
            bucket="coi",
        )
        return qid, _parse_coi_subqueries(txt), lat_ms

    if todo:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_run_one, pair) for pair in todo]
            try:
                for done, fut in enumerate(as_completed(futs), 1):
                    qid, sqs, lat_ms = fut.result()
                    cached[qid].update(subqueries=sqs, latency_ms=lat_ms)
                    if done % 50 == 0 or done == len(todo):
                        print(f"  [CoI {done:3d}/{len(todo)}] ({time.perf_counter() - t0:.1f}s)")
            except BaseException:
                for f in futs:
                    f.cancel()
                raise

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path.write_text(json.dumps(cached, indent=2), encoding="utf-8")
    return cached


def _execute_uqa_coi_for_subqueries(
    item: dict[str, Any],
    sessions: list[dict[str, Any]],
    exchanges: list[dict[str, Any]],
    embedder: lme.CachedDenseEmbedder,
    subqueries: list[str],
    *,
    base_top_ex: list[int],
    use_vector: bool,
    top_k: int = 8,
) -> tuple[list[int], float]:
    """Deterministic UQA 0.7.0 LogitVM CoI execution (MAX_PLUS UNION) for pre-compiled subqueries."""
    if not subqueries:
        return base_top_ex[:top_k], 0.0

    t0 = time.perf_counter()
    q = str(item["question"])
    db, doc_to_sid, _ = lme.build_user_uqa_db(
        sessions, exchanges, embedder if use_vector else None, include_vectors=use_vector
    )
    try:
        vm = LogitVM(db, projections={"to_sess": lambda did, m=doc_to_sid: m[int(did)]})
        n_ex = len(exchanges)
        r_q_plus = lme.infer_query_count_prior(q)
        qvec_base = embedder.encode_query(q).tolist() if use_vector else None
        r_acc, _, _ = lme.execute_lvm_memory_program(
            vm, q, n_ex, query_vec=qvec_base, r_q_plus=r_q_plus, use_vector=use_vector
        )
        per_sub_top: list[int] = []
        for sq in subqueries:
            qv_sq = embedder.encode_query(sq).tolist() if use_vector else None
            r_sq, _, _ = lme.execute_lvm_memory_program(
                vm, sq, n_ex, query_vec=qv_sq, r_q_plus=2.0, use_vector=use_vector
            )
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
            for did, _ in r_sq.top_k(2):
                if int(did) not in per_sub_top:
                    per_sub_top.append(int(did))
        merged = [int(d) for d, _ in r_acc.top_k(top_k + 6)]
        # Exact same balanced multi-event coverage ordering as longmemeval_uqa_benchmark.py
        final_ids: list[int] = []
        for did in base_top_ex[:2] + per_sub_top + merged:
            if did not in final_ids:
                final_ids.append(did)
            if len(final_ids) >= top_k:
                break
        return final_ids, (time.perf_counter() - t0) * 1000.0
    finally:
        db.close()


def coi_source_signature(
    item: dict[str, Any], query: dict[str, Any], embed_model: str
) -> str:
    """Source inputs shared by the CoI producer and the distilled benchmark."""
    return lme.input_digest(
        item, query.get("input_sha256"), query["subqueries"], embed_model, lme.EMBEDDING_VERSION
    )


def stage2_deterministic_uqa_coi_retrieval(
    eval_items: list[dict[str, Any]],
    cached_ret: dict[str, Any],
    coi_subq: dict[str, dict[str, Any]],
    embedder: lme.CachedDenseEmbedder,
    *,
    ckpt_path: Path,
) -> dict[str, dict[str, Any]]:
    """Run deterministic UQA 0.7.0 LogitVM CoI retrieval for both vec=OFF and vec=ON."""
    print("\n" + "=" * 78)
    print(f"[Stage 2] Deterministic UQA 0.7.0 LogitVM CoI Retrieval (N={len(eval_items)})")
    print("=" * 78)

    loaded = json.loads(ckpt_path.read_text(encoding="utf-8")) if ckpt_path.exists() else {}
    out: dict[str, dict[str, Any]] = {}
    todo: list[dict[str, Any]] = []
    for item in eval_items:
        qid = str(item["question_id"])
        source = coi_source_signature(item, coi_subq[qid], embedder.model_name)
        signature = lme.input_digest(source, cached_ret[qid]["text_top12_ex"], cached_ret[qid]["hyb_top12_ex"])
        if loaded.get(qid, {}).get("input_sha256") == signature:
            out[qid] = loaded[qid]
        else:
            out[qid] = {"source_sha256": source, "input_sha256": signature}
            todo.append(item)
    print(f"  Loaded {len(out) - len(todo)} matching CoI retrieval entries from {ckpt_path}")

    t0 = time.perf_counter()
    # Batch pre-encode all unique CoI sub-queries once for fast deterministic vector scoring
    uniq_sqs = sorted(
        {
            sq
            for it in todo
            for sq in coi_subq[str(it["question_id"])]["subqueries"]
            if sq not in embedder.q_index and sq not in embedder._live_q_cache
        }
    )
    if uniq_sqs:
        print(f"  Encoding {len(uniq_sqs)} unique CoI sub-queries via {embedder.model_name}...")
        vecs = embedder.encode_batch(uniq_sqs, max_length=128, batch_size=128)
        for sq, v in zip(uniq_sqs, vecs, strict=True):
            embedder._live_q_cache[sq] = v
        embedder.unload_model()

    for idx, item in enumerate(todo, 1):
        qid = str(item["question_id"])
        rc = cached_ret[qid]
        sqs = list(coi_subq[qid]["subqueries"])
        sessions, exchanges = lme.extract_user_memory(item)
        txt_ids, txt_uqa_ms = _execute_uqa_coi_for_subqueries(
            item,
            sessions,
            exchanges,
            embedder,
            sqs,
            base_top_ex=rc["text_top12_ex"],
            use_vector=False,
            top_k=8,
        )
        hyb_ids = rc["hyb_top12_ex"][:8]
        hyb_coi_ids, hyb_uqa_ms = _execute_uqa_coi_for_subqueries(
            item,
            sessions,
            exchanges,
            embedder,
            sqs,
            base_top_ex=rc["hyb_top12_ex"],
            use_vector=True,
            top_k=8,
        )
        golds_ex = {int(ex["doc_id"]) for ex in exchanges if ex["has_ans"]}
        out[qid] = {
            **out[qid],
            "subqueries": sqs,
            "txt_coi_ids": txt_ids,
            "hyb_ids": hyb_ids,
            "hyb_coi_ids": hyb_coi_ids,
            "txt_uqa_ms": txt_uqa_ms,
            "hyb_uqa_ms": hyb_uqa_ms,
            "ex_r8_txt_coi": lme.recall_at_k(txt_ids, golds_ex, 8) if golds_ex else None,
            "ex_r8_hyb": lme.recall_at_k(hyb_ids, golds_ex, 8) if golds_ex else None,
            "ex_r8_hyb_coi": lme.recall_at_k(hyb_coi_ids, golds_ex, 8) if golds_ex else None,
        }
        if idx % 100 == 0 or idx == len(todo):
            print(f"  [UQA CoI {idx:3d}/{len(todo)}] ({time.perf_counter() - t0:.1f}s)")

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path.write_text(json.dumps(out), encoding="utf-8")
    return out


def _lvm_register_messages(
    memory_records: list[dict[str, Any]], question: str, question_date: str
) -> list[dict[str, str]]:
    reg_block = format_kv_register_block(
        memory_records,
        epoch=0,
        relation_name="longmemeval_mem",
        bos_token="",
        use_gemma4_chat_turn=False,
    ).strip()
    return [
        {"role": "system", "content": reg_block},
        {"role": "user", "content": lme._qa_suffix_prompt(question, question_date)},
    ]


def stage3_generate_qa_answers(
    client: OpenAIChatClient,
    model: str,
    eval_items: list[dict[str, Any]],
    cached_ret: dict[str, Any],
    coi_ret: dict[str, dict[str, Any]],
    coi_subq: dict[str, dict[str, Any]],
    *,
    ckpt_path: Path,
    hyp_dir: Path,
    workers: int,
    max_tokens: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Generate QA answers for all 6 systems on every question concurrently."""
    print("\n" + "=" * 78)
    print(f"[Stage 3] OpenAI Frontier LongMemEval-S QA ({model}, N={len(eval_items)}, 6 systems)")
    print("=" * 78)

    done_by_qid: dict[str, dict[str, Any]] = lme.load_verified_jsonl_checkpoint(
        ckpt_path,
        expected_metadata={"qa_model_id": model, "max_tokens": int(max_tokens)},
    )
    if done_by_qid:
        print(f"  Resuming from {len(done_by_qid)} checkpointed questions in {ckpt_path}")

    signatures: dict[str, str] = {}
    todo_items: list[dict[str, Any]] = []
    for it in eval_items:
        qid = str(it["question_id"])
        # Timings vary even for identical retrieval outputs and do not affect prompts.
        retrieval = {k: v for k, v in coi_ret[qid].items() if not k.endswith("_ms")}
        signatures[qid] = lme.input_digest(it, cached_ret[qid]["bm25_top6_sids"], retrieval)
        if done_by_qid.get(qid, {}).get("input_sha256") != signatures[qid]:
            todo_items.append(it)
    t0 = time.perf_counter()
    write_lock = threading.Lock()
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    def _process_question(item: dict[str, Any]) -> dict[str, Any]:
        qid = str(item["question_id"])
        qt = str(item["question_type"])
        is_abs = lme.is_abstention_item(item)
        q = str(item["question"])
        q_date = str(item["question_date"])
        gold_ans = str(item["answer"])
        golds_s = {str(s) for s in item.get("answer_session_ids", [])}
        sessions, exchanges = lme.extract_user_memory(item)
        rc = cached_ret[qid]
        cr = coi_ret[qid]
        coi_llm_ms = float(coi_subq[qid]["latency_ms"])

        # 1. Closed-Book
        dt_iso, dow = lme.format_date_iso(q_date)
        cb_prompt = (
            f"Current Date: {dt_iso} ({dow})\n"
            f"Question: {q}\n"
            "Answer concisely. If you do not have personal conversation history to answer this, say so.\n"
            "Answer:"
        )
        raw_cb, lat_cb = client.chat(
            model, [{"role": "user", "content": cb_prompt}], max_tokens=max_tokens, bucket="gen"
        )
        pred_cb = lme._clean_response(raw_cb)

        # 2. BM25 Cold RAG (whole-session, vec=OFF)
        bm_ctx = lme._build_flat_bm25_session_block(sessions, rc["bm25_top6_sids"], max_sessions=5)
        bm_prompt = f"Past Conversations:\n{bm_ctx}\n\n{lme._qa_suffix_prompt(q, q_date)}"
        raw_bm, lat_bm = client.chat(
            model, [{"role": "user", "content": bm_prompt}], max_tokens=max_tokens, bucket="gen"
        )
        pred_bm = lme._clean_response(raw_bm)

        # 3. LVM Text + CoI + Chronological Register (vec=OFF)
        txt_recs, _ = lme._build_chronological_kv_records(exchanges, cr["txt_coi_ids"], max_exchanges=8)
        raw_txt, lat_txt = client.chat(
            model, _lvm_register_messages(txt_recs, q, q_date), max_tokens=max_tokens, bucket="gen"
        )
        pred_txt = lme._clean_response(raw_txt)

        # 4. LVM Hybrid 0-Hop + Chronological Register (vec=ON)
        hyb_recs, _ = lme._build_chronological_kv_records(exchanges, cr["hyb_ids"], max_exchanges=8)
        raw_hyb, lat_hyb = client.chat(
            model, _lvm_register_messages(hyb_recs, q, q_date), max_tokens=max_tokens, bucket="gen"
        )
        pred_hyb = lme._clean_response(raw_hyb)

        # 5. LVM Hybrid + CoI + Chronological Register (vec=ON + CoI)
        if cr["hyb_coi_ids"] == cr["hyb_ids"]:
            pred_hcoi, lat_hcoi = pred_hyb, lat_hyb
        else:
            hcoi_recs, _ = lme._build_chronological_kv_records(
                exchanges, cr["hyb_coi_ids"], max_exchanges=8
            )
            raw_hcoi, lat_hcoi = client.chat(
                model,
                _lvm_register_messages(hcoi_recs, q, q_date),
                max_tokens=max_tokens,
                bucket="gen",
            )
            pred_hcoi = lme._clean_response(raw_hcoi)

        # 6. Oracle Gold Evidence (same frontier backbone)
        gold_ex_ids = [int(ex["doc_id"]) for ex in exchanges if ex["has_ans"]]
        if not gold_ex_ids:
            gold_ex_ids = [int(ex["doc_id"]) for ex in exchanges if ex["sid"] in golds_s][:8]
        orc_recs, _ = lme._build_chronological_kv_records(exchanges, gold_ex_ids, max_exchanges=8)
        raw_orc, lat_orc = client.chat(
            model, _lvm_register_messages(orc_recs, q, q_date), max_tokens=max_tokens, bucket="gen"
        )
        pred_orc = lme._clean_response(raw_orc)

        rec: dict[str, Any] = {
            "question_id": qid,
            "qa_model_id": model,
            "input_sha256": signatures[qid],
            "max_tokens": int(max_tokens),
            "question_type": qt,
            "is_abs": is_abs,
            "question_date": q_date,
            "question": q,
            "gold_answer": gold_ans,
            "coi_subqueries": cr["subqueries"],
            "ex_r8_txt_coi": cr["ex_r8_txt_coi"],
            "ex_r8_hyb": cr["ex_r8_hyb"],
            "ex_r8_hyb_coi": cr["ex_r8_hyb_coi"],
            "preds": {
                "closed_book": pred_cb,
                "bm25_cold_rag": pred_bm,
                "lvm_text_coi_kv": pred_txt,
                "lvm_hybrid_kv": pred_hyb,
                "lvm_hybrid_coi_kv": pred_hcoi,
                "oracle_gold_kv": pred_orc,
            },
            "token_f1": {
                "closed_book": lme.token_f1(pred_cb, gold_ans),
                "bm25_cold_rag": lme.token_f1(pred_bm, gold_ans),
                "lvm_text_coi_kv": lme.token_f1(pred_txt, gold_ans),
                "lvm_hybrid_kv": lme.token_f1(pred_hyb, gold_ans),
                "lvm_hybrid_coi_kv": lme.token_f1(pred_hcoi, gold_ans),
                "oracle_gold_kv": lme.token_f1(pred_orc, gold_ans),
            },
            "latency_ms": {
                "closed_book": lat_cb,
                "bm25_cold_rag": lat_bm,
                "lvm_text_coi_kv": lat_txt + coi_llm_ms + float(cr["txt_uqa_ms"]),
                "lvm_hybrid_kv": lat_hyb,
                "lvm_hybrid_coi_kv": lat_hcoi + coi_llm_ms + float(cr["hyb_uqa_ms"]),
                "oracle_gold_kv": lat_orc,
            },
        }
        with write_lock:
            done_by_qid[qid] = rec
            with ckpt_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
        return rec

    if todo_items:
        q_workers = max(1, workers)
        with ThreadPoolExecutor(max_workers=q_workers) as pool:
            futs = [pool.submit(_process_question, it) for it in todo_items]
            try:
                for done, fut in enumerate(as_completed(futs), 1):
                    _ = fut.result()
                    if done % 25 == 0 or done == len(todo_items):
                        total_now = len(done_by_qid)
                        ans_now = [r for r in done_by_qid.values() if not r["is_abs"]]
                        f_bm = float(np.mean([r["token_f1"]["bm25_cold_rag"] for r in ans_now])) * 100
                        f_off = float(np.mean([r["token_f1"]["lvm_text_coi_kv"] for r in ans_now])) * 100
                        f_on = float(np.mean([r["token_f1"]["lvm_hybrid_coi_kv"] for r in ans_now])) * 100
                        f_or = float(np.mean([r["token_f1"]["oracle_gold_kv"] for r in ans_now])) * 100
                        print(
                            f"  [QA {total_now:3d}/{len(eval_items)}] ({time.perf_counter() - t0:.0f}s) | "
                            f"Ans Tok-F1: BM25={f_bm:.1f}% | OFF={f_off:.1f}% | ON+CoI={f_on:.1f}% | Orc={f_or:.1f}%"
                        )
            except BaseException:
                for f in futs:
                    f.cancel()
                raise

    records = [done_by_qid[str(it["question_id"])] for it in eval_items]

    # Export official LongMemEval hypothesis jsonl files
    hyp_dir.mkdir(parents=True, exist_ok=True)
    sys_keys = list(records[0]["preds"].keys())
    for sk in sys_keys:
        with (hyp_dir / f"{sk}.jsonl").open("w", encoding="utf-8") as fh:
            for r in records:
                fh.write(
                    json.dumps({"question_id": r["question_id"], "hypothesis": r["preds"][sk]}) + "\n"
                )

    ans_recs = [r for r in records if not r["is_abs"]]
    coi_ex_r8 = {
        "lvm_text_coi": float(
            np.mean([r["ex_r8_txt_coi"] for r in ans_recs if r["ex_r8_txt_coi"] is not None])
        ),
        "lvm_hybrid_0hop": float(
            np.mean([r["ex_r8_hyb"] for r in ans_recs if r["ex_r8_hyb"] is not None])
        ),
        "lvm_hybrid_coi": float(
            np.mean([r["ex_r8_hyb_coi"] for r in ans_recs if r["ex_r8_hyb_coi"] is not None])
        ),
        "coi_triggered_fraction": float(np.mean([1.0 if r["coi_subqueries"] else 0.0 for r in records])),
    }
    tok_f1_summary = {
        sk: {
            "overall": float(np.mean([r["token_f1"][sk] for r in records])),
            "answerable": float(np.mean([r["token_f1"][sk] for r in ans_recs])),
        }
        for sk in sys_keys
    }
    summary = {
        "n_questions": len(records),
        "question_ids": [r["question_id"] for r in records],
        "qa_inputs_sha256": lme.qa_inputs_digest(records),
        "n_answerable": len(ans_recs),
        "n_abs": len(records) - len(ans_recs),
        "coi_exchange_recall_at_8": coi_ex_r8,
        "deterministic_token_f1": tok_f1_summary,
    }
    return summary, records


def stage4_official_openai_judge(
    client: OpenAIChatClient,
    judge_model: str,
    records: list[dict[str, Any]],
    system_keys: list[str],
    *,
    judge_ckpt_path: Path,
    workers: int,
    expected_qa_model_id: str | None = None,
) -> dict[str, Any]:
    """Concurrently grade all records using verbatim official LongMemEval evaluate_qa.py prompts."""
    print("\n" + "=" * 78)
    print(f"[Stage 4] Official LongMemEval Judge ({judge_model}, {len(records)}q x {len(system_keys)} sys)")
    print("=" * 78)

    signatures, prompts, cache = lme.prepare_judge_prompts(
        records,
        system_keys,
        backend="openai-greedy-10",
        judge_model_id=judge_model,
        qa_model_id=expected_qa_model_id,
        checkpoint=judge_ckpt_path,
    )
    resp_verdict = {signatures[key]: value for key, value in cache.items()}
    unique_jobs = {key: prompt for key, prompt in prompts.items() if key not in resp_verdict}

    print(f"  Submitting {len(unique_jobs)} unique judge prompts across {workers} workers...")
    t0 = time.perf_counter()

    def _judge_one(key: str, prompt: str) -> tuple[str, bool]:
        txt, _ = client.chat(
            judge_model,
            [{"role": "user", "content": prompt}],
            max_tokens=10,
            temperature=0.0,
            bucket="judge",
        )
        return key, ("yes" in txt.strip().lower())

    if unique_jobs:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_judge_one, k, m) for k, m in unique_jobs.items()]
            try:
                for done, fut in enumerate(as_completed(futs), 1):
                    key, verdict = fut.result()
                    resp_verdict[key] = verdict
                    if done % 200 == 0 or done == len(unique_jobs):
                        print(f"  [Judge {done:4d}/{len(unique_jobs)}] ({time.perf_counter() - t0:.1f}s)")
            except BaseException:
                for f in futs:
                    f.cancel()
                raise

    # Persist all newly filled (qid, system) verdicts cleanly
    judge_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    with judge_ckpt_path.open("a", encoding="utf-8") as fh:
        for r in records:
            qid = str(r["question_id"])
            for sk in system_keys:
                if (qid, sk) in cache:
                    continue
                signature = signatures[(qid, sk)]
                v = resp_verdict[signature]
                cache[(qid, sk)] = v
                verdict_row: dict[str, Any] = {
                    "question_id": qid,
                    "system": sk,
                    "correct": v,
                    "prompt_sha256": signature,
                    "judge_model_id": judge_model,
                }
                if expected_qa_model_id is not None:
                    verdict_row["qa_model_id"] = expected_qa_model_id
                fh.write(json.dumps(verdict_row) + "\n")

    out: dict[str, Any] = {}
    for sk in system_keys:
        all_v = [1.0 if cache[(str(r["question_id"]), sk)] else 0.0 for r in records]
        ans_v = [1.0 if cache[(str(r["question_id"]), sk)] else 0.0 for r in records if not r["is_abs"]]
        abs_v = [1.0 if cache[(str(r["question_id"]), sk)] else 0.0 for r in records if r["is_abs"]]
        by_type: dict[str, dict[str, Any]] = {}
        for qt in lme.ALL_QTYPES:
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

    orc_acc = max(out["oracle_gold_kv"]["overall_acc"], 1e-9)
    orc_ans = max(out["oracle_gold_kv"]["answerable_acc"], 1e-9)
    for sk in system_keys:
        s = out[sk]
        s["oracle_recovery_ratio"] = float(s["overall_acc"] / orc_acc)
        s["oracle_ans_recovery_ratio"] = float(s["answerable_acc"] / orc_ans)
        s["oracle_gap_pp"] = float((s["overall_acc"] - orc_acc) * 100.0)
        t_str = " ".join(f"{k[:4]}={v['acc'] * 100:4.1f}" for k, v in sorted(s["by_type"].items()))
        print(
            f"  --> {sk:18s}: Overall={s['overall_acc'] * 100:5.1f}% "
            f"(Orc={s['oracle_recovery_ratio'] * 100:5.1f}%, d={s['oracle_gap_pp']:+5.1f}) | "
            f"Ans={s['answerable_acc'] * 100:5.1f}% | Abs={s['abstention_acc'] * 100:5.1f}% | {t_str}"
        )
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Suite P3 Frontier Extension: Official LongMemEval-S on OpenAI GPT Models"
    )
    p.add_argument("--data-path", type=Path, default=lme.DEFAULT_DATA_PATH)
    p.add_argument("--emb-cache", type=Path, default=lme.DEFAULT_EMB_CACHE_PATH)
    p.add_argument("--ret-cache", type=Path, default=lme.DEFAULT_RET_CACHE_PATH)
    p.add_argument("--embed-model", type=str, default=lme.DEFAULT_EMBED_MODEL)
    p.add_argument("--model", type=str, default=DEFAULT_OPENAI_MODEL)
    p.add_argument("--judge-model", type=str, default=DEFAULT_OPENAI_JUDGE)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-gen", type=int, default=500)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Results JSON path (defaults to model- and judge-scoped path under .benchmarks/results/)",
    )
    p.add_argument(
        "--overwrite-checkpoints",
        action="store_true",
        help="Remove existing CoI, QA and judge checkpoints at --out before running",
    )
    return p.parse_args()


def main() -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    args = parse_args()
    t0 = time.perf_counter()
    if args.out is None:
        args.out = default_openai_out_path(args.model, args.judge_model)

    data = lme.ensure_longmemeval_data(args.data_path, allow_download=False)
    ordered, _ = lme.build_nested_evaluation_order(data, seed=args.seed)
    eval_items = ordered[: min(args.n_gen, len(ordered))]

    print(
        f"Loaded LongMemEval-S ({len(data)}q) | Model={args.model} | Judge={args.judge_model} | "
        f"N={len(eval_items)} | workers={args.workers} | Out={args.out}"
    )

    embedder = lme.CachedDenseEmbedder(args.embed_model, args.emb_cache)
    embedder.build_or_load_cache(data)
    p3_a1, cached_ret = lme.run_part_p3_a1_retrieval(data, embedder, ret_cache_path=args.ret_cache)

    client = OpenAIChatClient()
    ckpt_coi = args.out.with_suffix(".coi_subqueries.json")
    ckpt_ret = args.out.with_suffix(".coi_retrieval.json")
    ckpt_a2 = args.out.with_suffix(".p3a2_records.jsonl")
    ckpt_judge = args.out.with_suffix(".judge_a2.jsonl")
    hyp_dir = args.out.with_suffix(".hypotheses")
    if args.overwrite_checkpoints:
        for p_rm in (ckpt_coi, ckpt_ret, ckpt_a2, ckpt_judge):
            if p_rm.exists():
                p_rm.unlink()

    coi_subq = stage1_compile_coi_subqueries(
        client, args.model, eval_items, ckpt_path=ckpt_coi, workers=args.workers
    )
    coi_ret = stage2_deterministic_uqa_coi_retrieval(
        eval_items, cached_ret, coi_subq, embedder, ckpt_path=ckpt_ret
    )
    p3_a2, records = stage3_generate_qa_answers(
        client,
        args.model,
        eval_items,
        cached_ret,
        coi_ret,
        coi_subq,
        ckpt_path=ckpt_a2,
        hyp_dir=hyp_dir,
        workers=args.workers,
        max_tokens=args.max_tokens,
    )
    sys_keys = list(records[0]["preds"].keys())
    p3_a2["official_judge_accuracy"] = stage4_official_openai_judge(
        client,
        args.judge_model,
        records,
        sys_keys,
        judge_ckpt_path=ckpt_judge,
        workers=args.workers,
        expected_qa_model_id=args.model,
    )

    payload: dict[str, Any] = {
        "benchmark": "LongMemEval-S cleaned (Suite P3 Frontier OpenAI)",
        "run_sha256": lme.input_digest(lme.EMBEDDING_VERSION, args.embed_model, args.seed, *data),
        "model_id": args.model,
        "judge_model_id": args.judge_model,
        "seed": int(args.seed),
        "config": {
            "n_total": len(data),
            "n_gen": len(eval_items),
            "embed_model": args.embed_model,
            "max_tokens": int(args.max_tokens),
            "workers": int(args.workers),
        },
        "p3_a1_retrieval": p3_a1,
        "p3_a2_generation": p3_a2,
        "api_usage": client.usage_summary(),
        "total_runtime_s": float(time.perf_counter() - t0),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\n" + "=" * 78)
    print(
        f"Finished {args.model} LongMemEval-S ({len(eval_items)}q) in {payload['total_runtime_s']:.1f}s | "
        f"Est Cost=${payload['api_usage']['total_est_cost_usd']:.2f} -> {args.out}"
    )
    print("=" * 78)


if __name__ == "__main__":
    main()
