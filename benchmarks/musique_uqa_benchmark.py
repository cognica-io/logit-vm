#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Suite P2: Official MuSiQue-Full (2/3/4-Hop) Public Multi-Hop Benchmark on UQA 0.7.0 + Gemma 4.

Runs strictly on top of the unmodified `logit_vm` core (`src/logit_vm/` untouched),
evaluating official MuSiQue (`musique_full_v1.0_dev.jsonl`, Trivedi et al., TACL 2022)
with ZERO oracle hints across four complementary parts:

  - P2-A1 (Multi-Hop UQA Retrieval & Semiring Ablation, N=600 rec / N=1,000 exp):
      Pools all unique real Wikipedia paragraphs from stratified 2/3/4-hop MuSiQue pairs
      into ONE live UQA 0.7.0 database + automatic index-time Wikipedia title-mention
      Cypher graph (`LINKS_TO`, zero QA/gold leakage). Compares 1-Hop BM25 vs. LVM
      Symbolic 2-Hop (`MAX_PLUS` vs. `DISJOINT_LSE`) on both Official 20-Doc
      `FILTERED_SCOPE` and Pooled Open-Corpus `CORPUS`, stratified by 2-hop / 3-hop / 4-hop.

  - P2-A2 (Live End-to-End Gemma 4 Multi-Hop QA, N=200 rec / N=400 exp, 0% Oracle):
      Evaluates official MuSiQue `EM` and `F1` (`max` over `answer` + `answer_aliases`)
      stratified across `2hop` / `3hop` / `4hop` / `overall` on 5 systems:
        1. Closed-Book Base Gemma 4 (parametric baseline)
        2. 1-Hop BM25 Cold RAG (Top-6 paragraphs serialized into prompt)
        3. LVM Symbolic 2-Hop + `TypedKVRegister` (0 extra LLM search calls)
        4. LVM Chain-of-Instruction (`CoI`) Multi-Hop + `TypedKVRegister` (interleaved
           neural `LOAD_SYMBOL` <-> deterministic UQA `SET_COUNT_PRIOR` + `SEEK_TERM` +
           `FILTER(FILTERED_SCOPE)` + `TRAVERSE(LINKS_TO)` + `SCORE_TEXT` + `MAX_PLUS`
           `UNION`, adaptive `DONE -> HALT` stopping up to 4 hops, post-CoI `r_base` union)
        5. Oracle Gold-k `TypedKVRegister` (upper bound)
      Also benchmarks warm epoch-cached `TypedKVRegister` reuse speedup vs. Cold RAG.

  - P2-B (Official `MuSiQue-Full` Paired Answerability & Hard-Distractor Safety):
      Uses the EXACT official `MuSiQue-Full` paired `answerable=True` / `answerable=False`
      20-paragraph contexts (where 1-3 supporting hops remain present and the broken hop is
      replaced by an author-curated near-miss distractor — ZERO synthetic deletion). Trains
      and calibrates prompt-free `<0.15 ms` `WitnessVerifier` strictly on disjoint train/cal
      splits (Calibration Separation) and evaluates AUROC, Answerability F1, Official
      `MuSiQue-Full` Group Answer Sufficiency F1, Base-Known Preservation, and Mixed EM/F1.

  - P2-C (Multi-Hop 2-4-Hop Live Atomic `COMMIT` Dynamic Fact Editing):
      Executes real `WriteDelta(UPDATE) + COMMIT` mutations editing verbatim answer facts
      inside supporting Wikipedia paragraphs across 2/3/4-hop chains (advancing epoch
      tau -> tau + 1), comparing Stale Cached RAG vs. Epoch-Invalidated LVM
      `TypedKVRegister` vs. Hybrid `TypedKVRegister + ACCUM_TRIE` at unified `scale = 1.0`.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import string
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from logit_vm.accum import PrefixTrieACCUM
from logit_vm.backend import UQABackend
from logit_vm.calibration import (
    CountPrior,
    PopulationScope,
    compute_idf_coverage,
    tokenize_lexical_terms,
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

if __package__:
    from . import multihop_cache
else:
    import multihop_cache

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = REPO_ROOT / ".benchmarks" / "data" / "musique_full_v1.0_dev.jsonl"
DEFAULT_OUT_PATH = REPO_ROOT / ".benchmarks" / "musique_suite_p2_results.json"
OFFICIAL_MUSIQUE_HF_URL = (
    "https://huggingface.co/datasets/bdsaglam/musique/resolve/main/musique_full_v1.0_dev.jsonl"
)

_STOP_SINGLE_TITLES: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "from", "that", "this", "was", "were", "are",
        "has", "have", "had", "not", "but", "its", "one", "two", "new", "old",
        "man", "men", "war", "day", "way", "time", "life", "love", "home", "city",
        "town", "park", "road", "king", "star", "blue", "red", "black", "white",
        "green", "gold", "rock", "film", "song", "book", "show", "game", "play",
        "live", "best", "first", "last", "world", "house", "water", "earth",
        "north", "south", "east", "west", "great", "little", "american", "british",
        "english", "french", "german", "national", "united", "states", "state",
        "county", "school", "church", "music", "party", "group", "order", "power",
        "light", "night", "river", "lake", "hill", "high", "long", "good", "real",
        "free", "open", "back", "down", "over", "into", "only", "just", "more",
        "most", "many", "much", "such", "well", "even", "also", "after", "before",
        "under", "between", "through", "during", "without", "within", "along",
        "across", "behind", "beyond", "about", "above", "below", "around", "still",
        "since", "until", "while", "where", "when", "what", "which", "who",
        "whom", "whose", "why", "how", "there", "here", "then", "than", "them",
        "they", "their", "these", "those", "been", "being", "both", "each",
        "every", "other", "another", "some", "any", "all", "few", "own", "same",
        "very", "too", "can", "could", "may", "might", "must", "shall", "should",
        "will", "would", "did", "does", "done",
    }
)

_CF_PERSON_NAMES: tuple[str, ...] = (
    "Dr. Henrik Lindholm",
    "Claire Beaumont",
    "Tomasz Kowalski",
    "Nadia Al-Mansoor",
    "Kenji Takahashi",
    "Maren Solberg",
    "Rafael Mendoza",
    "Priya Subramanian",
    "Lukas Novak",
    "Hannah Lindqvist",
    "Mateo Castellanos",
    "Sora Watanabe",
)

_CF_ENTITY_NAMES: tuple[str, ...] = (
    "Valoria",
    "Northbridge",
    "Kaldoria",
    "Veridian",
    "Solstice",
    "Marlow",
    "Oakhaven",
    "Cindervale",
    "Aurelia",
    "Bramwell",
    "Lindenberg",
    "Thornfield",
)


# ---------------------------------------------------------------------------
# Official MuSiQue Evaluation Metrics (EM, F1 with answer_aliases, AUROC)
# ---------------------------------------------------------------------------


def normalize_answer(s: str) -> str:
    """Official SQuAD/MuSiQue answer normalization."""

    def remove_articles(text: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def remove_punc(text: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(s.lower())))


def _single_f1(prediction: str, ground_truth: str) -> float:
    norm_pred = normalize_answer(prediction)
    norm_gold = normalize_answer(ground_truth)
    if norm_pred in {"yes", "no", "noanswer"} and norm_pred != norm_gold:
        return 0.0
    if norm_gold in {"yes", "no", "noanswer"} and norm_pred != norm_gold:
        return 0.0
    pred_toks = norm_pred.split()
    gold_toks = norm_gold.split()
    common = Counter(pred_toks) & Counter(gold_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(pred_toks)
    rec = num_same / len(gold_toks)
    return (2.0 * prec * rec) / (prec + rec)


def musique_em_f1(prediction: str, item: dict[str, Any]) -> tuple[float, float]:
    """Official MuSiQue max-over-aliases `(em, f1)`."""
    golds = [str(item["answer"]), *[str(a) for a in item.get("answer_aliases", [])]]
    norm_pred = normalize_answer(prediction)
    em = 1.0 if any(norm_pred == normalize_answer(g) for g in golds) else 0.0
    f1 = max((_single_f1(prediction, g) for g in golds), default=0.0)
    return em, f1


def exact_match_single(prediction: str, ground_truth: str) -> bool:
    return normalize_answer(prediction) == normalize_answer(ground_truth)


def clean_model_short_answer(raw_text: str) -> str:
    """Identical deterministic short-answer cleanup applied equally to ALL evaluated systems."""
    txt = raw_text.strip()
    if "\n" in txt:
        txt = txt.split("\n", 1)[0].strip()
    txt = re.sub(r"^(?:short\s+)?answer\s*:\s*", "", txt, flags=re.IGNORECASE).strip()
    txt = txt.strip("\"'`*")
    if txt.endswith(".") and not re.search(r"\b(?:Jr|Sr|Dr|Mr|Mrs|Ms|Inc|Ltd|St|U\.S)\.$", txt):
        txt = txt[:-1].strip()
    return txt


def compute_auroc(scores: list[float], labels: list[int]) -> float:
    """Exact rank-based AUROC with average tie handling."""
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    sum_pos = sum(ranks[idx] for idx, y in enumerate(labels) if y == 1)
    return (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def hop_bucket(qid: str) -> str:
    """Map MuSiQue ID prefix (`2hop__...`, `3hop1__...`, `4hop2__...`) to `2hop`/`3hop`/`4hop`."""
    return f"{int(qid[0])}hop"


# ---------------------------------------------------------------------------
# Dataset Loading, Deterministic 5:3:2 Pair Stratification & Link Graph
# ---------------------------------------------------------------------------


def ensure_musique_pairs(
    data_path: Path, *, allow_download: bool = False
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Load official `musique_full_v1.0_dev.jsonl` and return matched `(ans, unans)` pairs."""
    if not data_path.exists():
        if not allow_download:
            raise FileNotFoundError(
                f"MuSiQue dev file not found at {data_path}. "
                "Re-run with --download or set --data-path."
            )
        data_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading official MuSiQue-Full dev set to {data_path} ...")
        urllib.request.urlretrieve(OFFICIAL_MUSIQUE_HF_URL, data_path)

    ans_by_id: dict[str, dict[str, Any]] = {}
    unans_by_id: dict[str, dict[str, Any]] = {}
    with data_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            rid = str(row["id"])
            if row.get("answerable"):
                ans_by_id[rid] = row
            else:
                unans_by_id[rid] = row

    common_ids = sorted(set(ans_by_id) & set(unans_by_id))
    return [(ans_by_id[rid], unans_by_id[rid]) for rid in common_ids]


def stratified_interleave_musique(
    pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    *,
    seed: int = 2026,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Deterministic 5:3:2 (`2hop:3hop:4hop`) interleaving so EVERY prefix is stratified."""
    rng = np.random.default_rng(seed)
    buckets: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {
        "2hop": [],
        "3hop": [],
        "4hop": [],
    }
    for pair in pairs:
        b = hop_bucket(str(pair[0]["id"]))
        if b in buckets:
            buckets[b].append(pair)

    shuf: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for b, items in buckets.items():
        ord_idx = rng.permutation(len(items)).tolist()
        shuf[b] = [items[i] for i in ord_idx]

    out: list[tuple[dict[str, Any], dict[str, Any]]] = []
    ptr = {"2hop": 0, "3hop": 0, "4hop": 0}
    pattern = (("2hop", 5), ("3hop", 3), ("4hop", 2))
    while any(ptr[b] < len(shuf[b]) for b in ptr):
        for b, cnt in pattern:
            for _ in range(cnt):
                if ptr[b] < len(shuf[b]):
                    out.append(shuf[b][ptr[b]])
                    ptr[b] += 1
    return out


def _base_title(title: str) -> str:
    return re.sub(r"\s*\([^)]*\)\s*$", "", title).strip()


def build_pooled_corpus_and_link_graph(
    pairs: list[tuple[dict[str, Any], dict[str, Any]]],
) -> tuple[list[str], list[str], dict[tuple[str, str], int], list[tuple[int, int]]]:
    """Pool unique Wikipedia paragraphs from both ans & unans rows + automatic title-mention links."""
    titles: list[str] = []
    bodies: list[str] = []
    key_to_id: dict[tuple[str, str], int] = {}

    for ans_row, unans_row in pairs:
        for row in (ans_row, unans_row):
            for p in row["paragraphs"]:
                ti = str(p["title"])
                bo = str(p["paragraph_text"])
                k = (ti, bo)
                if k not in key_to_id:
                    did = len(titles) + 1
                    key_to_id[k] = did
                    titles.append(ti)
                    bodies.append(bo)

    phrase_to_ids: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for did, title in enumerate(titles, 1):
        for cand in {title, _base_title(title)}:
            toks = re.findall(r"[A-Za-z0-9]+", cand.lower())
            if not toks or len(toks) > 7 or len(cand) < 4:
                continue
            if len(toks) == 1 and (len(toks[0]) < 5 or toks[0] in _STOP_SINGLE_TITLES):
                continue
            key = tuple(toks)
            if did not in phrase_to_ids[key]:
                phrase_to_ids[key].append(did)

    phrase_to_ids = {k: v for k, v in phrase_to_ids.items() if len(v) <= 4}
    first_lens: dict[str, set[int]] = defaultdict(set)
    for k in phrase_to_ids:
        first_lens[k[0]].add(len(k))

    edge_set: set[tuple[int, int]] = set()
    for src_id, body in enumerate(bodies, 1):
        wtoks = re.findall(r"[A-Za-z0-9]+", body.lower())
        n_w = len(wtoks)
        for i, w in enumerate(wtoks):
            lens = first_lens.get(w)
            if not lens:
                continue
            for span_len in lens:
                if i + span_len <= n_w:
                    dsts = phrase_to_ids.get(tuple(wtoks[i : i + span_len]))
                    if dsts:
                        for dst in dsts:
                            if dst != src_id:
                                edge_set.add((src_id, dst))
                                edge_set.add((dst, src_id))

    return titles, bodies, key_to_id, sorted(edge_set)


def populate_uqa_wiki_store(
    db: UQABackend,
    titles: list[str],
    bodies: list[str],
    edges: list[tuple[int, int]],
) -> float:
    """Populate live UQA 0.7.0 document table `wiki` and Cypher link graph `wiki_g`."""
    t0 = time.perf_counter()
    db.create_document_table("wiki", ["title", "body"])
    db.create_graph("wiki_g", edge_labels=["LINKS_TO"])
    for did, (ti, bo) in enumerate(zip(titles, bodies, strict=True), 1):
        db.add_document("wiki", did, {"title": ti, "body": f"{ti}. {bo}"})
    for u, v in edges:
        db.run_cypher(
            "wiki_g", f"CREATE (a:Page {{name: {u}}})-[:LINKS_TO]->(b:Page {{name: {v}}})"
        )
    return time.perf_counter() - t0


def _row_doc_ids(
    row: dict[str, Any], key_to_id: dict[tuple[str, str], int]
) -> tuple[set[int], list[int]]:
    """Return `(all_scope_ids, supporting_gold_ids)` for a MuSiQue row."""
    all_ids: set[int] = set()
    gold_ids: list[int] = []
    for p in row["paragraphs"]:
        did = key_to_id[(str(p["title"]), str(p["paragraph_text"]))]
        all_ids.add(did)
        if p.get("is_supporting") and did not in gold_ids:
            gold_ids.append(did)
    return all_ids, gold_ids


# ---------------------------------------------------------------------------
# Pure Unmodified LogitVM Symbolic 2-Hop & Neural Chain-of-Instruction Programs
# ---------------------------------------------------------------------------


def search_1hop_bm25(
    db: UQABackend,
    question: str,
    *,
    top_k: int = 8,
    allowed_ids: set[int] | None = None,
) -> tuple[list[int], float, float]:
    """Standard 1-Hop BM25 retrieval (either full `CORPUS` or `FILTERED_SCOPE`)."""
    t0 = time.perf_counter()
    fetch_k = 2000 if allowed_ids is not None else top_k
    hits = db.engine.search("wiki", "body", question, top_k=fetch_k, scoring="bm25")
    ids: list[int] = []
    top1_score = 0.0
    for r in hits:
        did = int(r["doc_id"])
        if allowed_ids is not None and did not in allowed_ids:
            continue
        if not ids:
            top1_score = float(r["score"])
        ids.append(did)
        if len(ids) >= top_k:
            break
    if allowed_ids is not None and len(ids) < top_k:
        for did in sorted(allowed_ids):
            if did not in ids:
                ids.append(did)
            if len(ids) >= top_k:
                break
    return ids, top1_score, (time.perf_counter() - t0) * 1000.0


def execute_lvm_symbolic_multihop(
    vm: LogitVM,
    question: str,
    titles: list[str],
    bodies: list[str],
    *,
    mode: SemiringMode = SemiringMode.MAX_PLUS,
    k_seed: int = 1,
    correlation: float = 0.95,
    allowed_ids: set[int] | None = None,
) -> tuple[LogitRelation[int], LogitRelation[int], float]:
    """Pure zero-LLM unmodified LogitVM Symbolic 2-Hop program (supports CORPUS & FILTERED_SCOPE)."""
    t0 = time.perf_counter()
    if allowed_ids is not None:
        vm.predicates["in_scope"] = lambda x, al=allowed_ids: int(x) in al
        scope_n = max(len(allowed_ids), 2)
        cp_hop1 = CountPrior.exact(3.0, kappa=2.5, scope=PopulationScope.FILTERED_SCOPE)
        p1 = Program.from_instructions(
            [
                Instruction.load_symbol("q", question),
                Instruction.set_count_prior("c0", count_prior=cp_hop1),
                Instruction.seek_term("r0_raw", "q", table="wiki", field="body", top_k=2000),
                Instruction.filter_rel("r0", "r0_raw", predicate_name="in_scope"),
                Instruction.score_text(
                    "r1",
                    "r0",
                    "q",
                    table="wiki",
                    field="body",
                    count_prior_reg="c0",
                    scope_size=scope_n,
                ),
                Instruction.halt(),
            ]
        )
    else:
        cp_hop1 = CountPrior.exact(3.0, kappa=2.5)
        p1 = Program.from_instructions(
            [
                Instruction.load_symbol("q", question),
                Instruction.set_count_prior("c0", count_prior=cp_hop1),
                Instruction.seek_term("r0", "q", table="wiki", field="body", top_k=30),
                Instruction.score_text(
                    "r1", "r0", "q", table="wiki", field="body", count_prior_reg="c0"
                ),
                Instruction.halt(),
            ]
        )

    st1 = vm.eval(p1, verify_types=True)
    r1: LogitRelation[int] = st1.registers["r1"]
    seeds = [int(did) for did, _ in r1.top_k(k_seed)]
    if not seeds:
        return r1, r1, (time.perf_counter() - t0) * 1000.0

    seed_set = set(seeds)
    vm.predicates["seed_top"] = lambda x, s=seed_set: int(x) in s

    top1_id = seeds[0]
    top1_terms = set(tokenize_lexical_terms(f"{titles[top1_id - 1]} {bodies[top1_id - 1]}"))
    resid_terms = [t for t in tokenize_lexical_terms(question) if t not in top1_terms]
    q_resid = " ".join(resid_terms) if resid_terms else question

    st1.pc = 0
    st1.halted = False
    p2_insts: list[Instruction] = [
        Instruction.load_symbol("qr", q_resid),
        Instruction.filter_rel("rs", "r1", predicate_name="seed_top"),
        Instruction.traverse(
            "rg_raw", "rs", graph="wiki_g", edge_label="LINKS_TO", hops=1, mode=mode
        ),
    ]
    if allowed_ids is not None:
        p2_insts.append(Instruction.filter_rel("rg", "rg_raw", predicate_name="in_scope"))
        p2_insts.append(
            Instruction.score_text(
                "rq_g",
                "rg",
                "qr",
                table="wiki",
                field="body",
                count_prior_reg="c0",
                scope_size=max(len(allowed_ids), 2),
            )
        )
        rg_reg = "rg"
    else:
        p2_insts.append(
            Instruction.score_text(
                "rq_g", "rg_raw", "qr", table="wiki", field="body", count_prior_reg="c0"
            )
        )
        rg_reg = "rg_raw"

    p2_insts.extend(
        [
            Instruction.pool_evidence("rhop2", (rg_reg, "rq_g"), correlation=correlation),
            Instruction.union("r_fin", "r1", "rhop2", mode=mode),
            Instruction.halt(),
        ]
    )
    st2 = vm.eval(Program.from_instructions(p2_insts), initial_state=st1, verify_types=False)
    r_fin: LogitRelation[int] = st2.registers["r_fin"]

    # Reliability-gated residual lexical branch (pure LVM ISA)
    if allowed_ids is not None:
        cp_res = CountPrior.exact(1.0, kappa=2.5, scope=PopulationScope.FILTERED_SCOPE)
        p_res = Program.from_instructions(
            [
                Instruction.load_symbol("qr", q_resid),
                Instruction.set_count_prior("c1", count_prior=cp_res),
                Instruction.seek_term("rr0_raw", "qr", table="wiki", field="body", top_k=2000),
                Instruction.filter_rel("rr0", "rr0_raw", predicate_name="in_scope"),
                Instruction.score_text(
                    "rr1",
                    "rr0",
                    "qr",
                    table="wiki",
                    field="body",
                    count_prior_reg="c1",
                    scope_size=max(len(allowed_ids), 2),
                ),
                Instruction.halt(),
            ]
        )
    else:
        p_res = Program.from_instructions(
            [
                Instruction.load_symbol("qr", q_resid),
                Instruction.set_count_prior("c1", count_prior=CountPrior.exact(1.0, kappa=2.5)),
                Instruction.seek_term("rr0", "qr", table="wiki", field="body", top_k=20),
                Instruction.score_text(
                    "rr1", "rr0", "qr", table="wiki", field="body", count_prior_reg="c1"
                ),
                Instruction.halt(),
            ]
        )
    st_r = vm.eval(p_res, verify_types=True)
    rr1: LogitRelation[int] = st_r.registers["rr1"]
    if rr1.reliability >= 0.50:
        cand_res = [int(did) for did, _ in rr1.top_k(2) if int(did) not in seed_set]
        if cand_res:
            top1_res = cand_res[0]
            vm.predicates["res_top1"] = lambda x, t=top1_res: int(x) == t
            st_r.registers["r_graph"] = r_fin
            st_r.pc = 0
            st_r.halted = False
            p_merge = Program.from_instructions(
                [
                    Instruction.filter_rel("rr_f", "rr1", predicate_name="res_top1"),
                    Instruction.union("r_out", "r_graph", "rr_f", mode=mode),
                    Instruction.halt(),
                ]
            )
            r_fin = vm.eval(p_merge, initial_state=st_r, verify_types=False).registers["r_out"]

    return r_fin, r1, (time.perf_counter() - t0) * 1000.0


def _clean_coi_query(raw: str) -> str:
    lines = [ln.strip() for ln in raw.strip().splitlines() if ln.strip()]
    if not lines:
        return ""
    line = lines[0]
    for ln in lines:
        if re.match(r"^(?:query|search|next)\s*:", ln, flags=re.IGNORECASE):
            line = ln
    line = re.sub(
        r"^(?:step\s*\d+\s*)?(?:next\s+)?(?:search\s+)?(?:query|action)\s*:\s*",
        "",
        line,
        flags=re.IGNORECASE,
    )
    return line.strip(" \"'`*.")


def execute_lvm_coi_multihop(
    runner: Any,
    vm: LogitVM,
    question: str,
    titles: list[str],
    bodies: list[str],
    *,
    allowed_ids: set[int],
    r_sym_base: LogitRelation[int] | None = None,
    max_hops: int = 4,
    mode: SemiringMode = SemiringMode.MAX_PLUS,
) -> tuple[list[int], list[str], float]:
    """LVM Chain-of-Instruction (CoI) Multi-Hop (§5.1, §11.7) over unmodified `LogitVM` ISA.

    Starts cleanly from the question (preventing BM25 distractor poisoning during hop
    compilation), interleaves neural `LOAD_SYMBOL` compilation with deterministic UQA
    `SET_COUNT_PRIOR` + `SEEK_TERM` + `FILTER(FILTERED_SCOPE)` + `TRAVERSE(LINKS_TO)` +
    `SCORE_TEXT` + `MAX_PLUS` `UNION`, adapts hop depth via `DONE -> HALT`, and finally
    unions with `r_sym_base` via `MAX_PLUS` so strong full-question anchors are retained.
    """
    t0 = time.perf_counter()
    scope_n = max(len(allowed_ids), 2)
    selected: list[int] = []
    queries_emitted: list[str] = []
    seen_q_norm: set[str] = set()
    acc_rel: LogitRelation[int] | None = None
    st_out = None

    for step in range(max_hops):
        if step == 0:
            prompt = (
                "Extract the FIRST innermost sub-query from the question using ONLY words from the question. "
                "Never guess any answer or entity not written in the question.\n\n"
                "Question: What is the population of the capital of the country where Marie Curie was born?\n"
                "Query: Marie Curie born country\n\n"
                "Question: Who founded the university attended by the author of Solaris?\n"
                "Query: author of Solaris\n\n"
                f"Question: {question}\n"
                "Query:"
            )
        else:
            ctx = "\n".join(
                f"[{i}] {titles[d - 1]}: {bodies[d - 1][:420]}"
                for i, d in enumerate(selected, 1)
            )
            prompt = (
                "You are performing step-by-step search to answer a multi-hop question.\n"
                "Read the passages below. If the passages already contain the final answer, output: DONE\n"
                "Otherwise, use the NEW entity name found inside the passages to write ONLY the next short search query (3-7 words).\n\n"
                "Example:\n"
                "Passages:\n[1] Solaris: Solaris is a 1961 science fiction novel by Polish writer Stanislaw Lem.\n"
                "Question: Who founded the university attended by the author of Solaris?\n"
                "Query: Stanislaw Lem university attended\n\n"
                "Now your turn:\n"
                f"Passages:\n{ctx}\n"
                f"Question: {question}\n"
                "Query:"
            )
        tr = runner.generate_with_episode(
            [{"role": "user", "content": prompt}],
            episode=None,
            max_new_tokens=20,
            stop_strings=("\n",),
        )
        q_step = _clean_coi_query(tr.generated_text)
        if step > 0 and (not q_step or q_step.upper().startswith("DONE")):
            break
        q_norm = normalize_answer(q_step)
        if not q_norm or q_norm in seen_q_norm:
            if step == 0:
                q_step = question
                q_norm = normalize_answer(q_step)
            else:
                break
        seen_q_norm.add(q_norm)
        queries_emitted.append(q_step)

        vis_set = set(selected)
        vm.predicates["cand_ok"] = (
            lambda x, al=allowed_ids, vs=vis_set: int(x) in al and int(x) not in vs
        )
        cp = CountPrior.exact(1.0, kappa=2.5, scope=PopulationScope.FILTERED_SCOPE)
        insts: list[Instruction] = [
            Instruction.load_symbol("qs", q_step),
            Instruction.set_count_prior("c0", count_prior=cp),
            Instruction.seek_term("r0_raw", "qs", table="wiki", field="body", top_k=2000),
            Instruction.filter_rel("r0", "r0_raw", predicate_name="cand_ok"),
            Instruction.score_text(
                "rs", "r0", "qs", table="wiki", field="body", count_prior_reg="c0", scope_size=scope_n
            ),
        ]

        if selected and st_out is not None and acc_rel is not None:
            prev_id = selected[-1]
            vm.predicates["prev_seed"] = lambda x, pid=prev_id: int(x) == pid
            insts.extend(
                [
                    Instruction.filter_rel("f_prev", "acc_prev", predicate_name="prev_seed"),
                    Instruction.traverse(
                        "rg_raw", "f_prev", graph="wiki_g", edge_label="LINKS_TO", hops=1, mode=mode
                    ),
                    Instruction.filter_rel("rg", "rg_raw", predicate_name="cand_ok"),
                    Instruction.score_text(
                        "rq_g",
                        "rg",
                        "qs",
                        table="wiki",
                        field="body",
                        count_prior_reg="c0",
                        scope_size=scope_n,
                    ),
                    Instruction.union("r_step", "rs", "rq_g", mode=mode),
                    Instruction.union("acc_new", "acc_prev", "r_step", mode=mode),
                    Instruction.halt(),
                ]
            )
            st_out.pc = 0
            st_out.halted = False
            st_out.registers["acc_prev"] = acc_rel
            st_out = vm.eval(Program.from_instructions(insts), initial_state=st_out, verify_types=False)
            r_step = st_out.registers["r_step"]
            acc_rel = st_out.registers["acc_new"]
        else:
            insts.append(Instruction.halt())
            st_out = vm.eval(Program.from_instructions(insts), verify_types=True)
            r_step = st_out.registers["rs"]
            acc_rel = r_step

        top_new = [int(d) for d, _ in r_step.top_k(2) if int(d) not in vis_set]
        if top_new:
            selected.append(top_new[0])
        else:
            break

    # Post-CoI algebraic MAX_PLUS UNION with full-question symbolic relation (preserves base hits)
    if acc_rel is not None and r_sym_base is not None and st_out is not None:
        st_out.pc = 0
        st_out.halted = False
        st_out.registers["coi_acc"] = acc_rel
        st_out.registers["sym_acc"] = r_sym_base
        acc_rel = vm.eval(
            Program.from_instructions(
                [
                    Instruction.union("merged", "coi_acc", "sym_acc", mode=mode),
                    Instruction.halt(),
                ]
            ),
            initial_state=st_out,
            verify_types=False,
        ).registers["merged"]

    out = list(selected)
    if acc_rel is not None:
        for d, _ in acc_rel.top_k(12):
            if int(d) not in out:
                out.append(int(d))
            if len(out) >= 6:
                break
    if len(out) < 6:
        for d in sorted(allowed_ids):
            if d not in out:
                out.append(d)
            if len(out) >= 6:
                break

    return out[:6], queries_emitted, (time.perf_counter() - t0) * 1000.0


# ---------------------------------------------------------------------------
# Prompt Formatting & Generation Helpers (Identical Short-Answer Contract)
# ---------------------------------------------------------------------------


def _truncate_para(text: str, max_chars: int = 750) -> str:
    s = text.strip()
    return s if len(s) <= max_chars else s[: max_chars - 3].rstrip() + "..."


def _short_answer_prompt(question: str) -> str:
    return (
        "Answer the multi-hop question concisely using ONLY the exact short answer "
        "(a name, entity, year, or number). Do not explain.\n"
        f"Question: {question}\n"
        "Short answer:"
    )


def generate_closed_book(runner: Any, question: str) -> tuple[str, float]:
    t0 = time.perf_counter()
    trace = runner.generate_with_episode(
        [{"role": "user", "content": _short_answer_prompt(question)}],
        episode=None,
        max_new_tokens=20,
        stop_strings=("\n",),
    )
    return clean_model_short_answer(trace.generated_text), (time.perf_counter() - t0) * 1000.0


def generate_cold_rag(
    runner: Any,
    question: str,
    doc_ids: list[int],
    titles: list[str],
    bodies: list[str],
    *,
    db: UQABackend | None = None,
) -> tuple[str, float]:
    t0 = time.perf_counter()
    ctx_lines: list[str] = ["Reference passages:"]
    for idx, did in enumerate(doc_ids, 1):
        if db is not None:
            doc = db.engine.get_document("wiki", int(did))
            ti = str(doc["title"]) if doc is not None else titles[did - 1]
            bo = str(doc["body"]) if doc is not None else bodies[did - 1]
        else:
            ti = titles[did - 1]
            bo = f"{titles[did - 1]}. {bodies[did - 1]}"
        ctx_lines.append(f"[{idx}] {ti}: {_truncate_para(bo)}")
    ctx_lines.append("")
    ctx_lines.append(_short_answer_prompt(question))
    trace = runner.generate_with_episode(
        [{"role": "user", "content": "\n".join(ctx_lines)}],
        episode=None,
        max_new_tokens=20,
        stop_strings=("\n",),
    )
    return clean_model_short_answer(trace.generated_text), (time.perf_counter() - t0) * 1000.0


def generate_lvm_kv_register(
    runner: Any,
    question: str,
    doc_ids: list[int],
    titles: list[str],
    bodies: list[str],
    *,
    epoch: int,
    kv_cache: KVRegisterCache,
    cache_key: str,
    db: UQABackend | None = None,
    episode: PrefixTrieACCUM[Any] | None = None,
) -> tuple[str, float, float, bool]:
    """Run LVM `TypedKVRegister` (+ optional `ACCUM_TRIE` at unified `scale=1.0`)."""
    t0 = time.perf_counter()
    cache_hit = kv_cache.get(cache_key, current_epoch=epoch) is not None
    records: list[dict[str, Any]] = []
    for did in doc_ids:
        if db is not None:
            doc = db.engine.get_document("wiki", int(did))
            ti = str(doc["title"]) if doc is not None else titles[did - 1]
            bo = str(doc["body"]) if doc is not None else bodies[did - 1]
        else:
            ti = titles[did - 1]
            bo = f"{titles[did - 1]}. {bodies[did - 1]}"
        records.append({"title": ti, "passage": _truncate_para(bo)})

    reg = runner.compile_kv_register(
        records,
        key=cache_key,
        epoch=epoch,
        relation_name="musique_mh",
        cache=kv_cache,
    )
    trace = runner.generate_with_episode(
        [{"role": "user", "content": _short_answer_prompt(question)}],
        episode=episode,
        kv_register=reg,
        evidence_scale=1.0,
        llm_temperature=4.0,
        ood_floor_eps=0.01,
        use_reliability_gating=True,
        max_new_tokens=20,
        stop_strings=("\n",),
    )
    total_ms = (time.perf_counter() - t0) * 1000.0
    return clean_model_short_answer(trace.generated_text), total_ms, float(trace.kv_clone_ms), cache_hit


# ---------------------------------------------------------------------------
# P2-A1: Symbolic Multi-Hop Retrieval & Semiring Ablation (Official + Pooled)
# ---------------------------------------------------------------------------


def _eval_scope_retrieval(
    db: UQABackend,
    vm: LogitVM,
    ans_rows: list[dict[str, Any]],
    titles: list[str],
    bodies: list[str],
    key_to_id: dict[tuple[str, str], int],
    *,
    use_filtered_scope: bool,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    scope_lbl = "Official 20-Doc FILTERED_SCOPE" if use_filtered_scope else f"Pooled {len(titles)}-Doc CORPUS"
    print(f"\n  --- [P2-A1] {scope_lbl} ({len(ans_rows)}q) ---")
    methods = ("bm25_1hop", "lvm_sym_maxplus", "lvm_sym_lse")
    stats: dict[str, dict[str, list[float]]] = {m: defaultdict(list) for m in methods}
    cached_ret: dict[str, dict[str, Any]] = {}

    for idx, item in enumerate(ans_rows):
        qid = str(item["id"])
        q = str(item["question"])
        hb = hop_bucket(qid)
        all_scope, gold_ids = _row_doc_ids(item, key_to_id)
        golds = set(gold_ids)
        if not golds:
            continue
        allowed = all_scope if use_filtered_scope else None

        bm_ids, bm_top1, bm_ms = search_1hop_bm25(db, q, top_k=8, allowed_ids=allowed)
        r_mp, r1_mp, mp_ms = execute_lvm_symbolic_multihop(
            vm, q, titles, bodies, mode=SemiringMode.MAX_PLUS, k_seed=1, allowed_ids=allowed
        )
        mp_ids = [int(d) for d, _ in r_mp.top_k(8)]
        if allowed is not None and len(mp_ids) < 6:
            for d in bm_ids:
                if d not in mp_ids:
                    mp_ids.append(d)

        r_lse, _r1_lse, lse_ms = execute_lvm_symbolic_multihop(
            vm, q, titles, bodies, mode=SemiringMode.DISJOINT_LSE, k_seed=1, allowed_ids=allowed
        )
        lse_ids = [int(d) for d, _ in r_lse.top_k(8)]
        if allowed is not None and len(lse_ids) < 6:
            for d in bm_ids:
                if d not in lse_ids:
                    lse_ids.append(d)

        cached_ret[qid] = {
            "bm25_top6": bm_ids[:6],
            "bm25_top1_score": bm_top1,
            "lvm_sym_top6": mp_ids[:6],
            "gold_ids": gold_ids,
            "scope_ids": sorted(all_scope),
            "max_p_cond": float(r1_mp.reliability),
        }

        for m_name, doc_list, lat_ms in (
            ("bm25_1hop", bm_ids, bm_ms),
            ("lvm_sym_maxplus", mp_ids, mp_ms),
            ("lvm_sym_lse", lse_ids, lse_ms),
        ):
            a4 = float(golds.issubset(doc_list[:4]))
            a6 = float(golds.issubset(doc_list[:6]))
            a8 = float(golds.issubset(doc_list[:8]))
            rec6 = len(golds & set(doc_list[:6])) / len(golds)
            for bucket in ("overall", hb):
                stats[m_name][f"{bucket}_all4"].append(a4)
                stats[m_name][f"{bucket}_all6"].append(a6)
                stats[m_name][f"{bucket}_all8"].append(a8)
                stats[m_name][f"{bucket}_rec6"].append(rec6)
            stats[m_name]["latency_ms"].append(lat_ms)

        if (idx + 1) % 200 == 0 or idx + 1 == len(ans_rows):
            print(
                f"    Processed {idx + 1}/{len(ans_rows)} | "
                f"BM25 All@6={np.mean(stats['bm25_1hop']['overall_all6']) * 100:.1f}% "
                f"(Rec@6={np.mean(stats['bm25_1hop']['overall_rec6']) * 100:.1f}%) | "
                f"LVM-Sym All@6={np.mean(stats['lvm_sym_maxplus']['overall_all6']) * 100:.1f}% "
                f"(Rec@6={np.mean(stats['lvm_sym_maxplus']['overall_rec6']) * 100:.1f}%)"
            )

    summary: dict[str, Any] = {"n_queries": len(cached_ret), "corpus_docs": len(titles)}
    for m_name in methods:
        s = stats[m_name]
        lats = s["latency_ms"]
        m_out: dict[str, Any] = {
            "mean_latency_ms": float(np.mean(lats)),
            "p50_latency_ms": float(np.percentile(lats, 50)),
            "p95_latency_ms": float(np.percentile(lats, 95)),
        }
        for bucket in ("overall", "2hop", "3hop", "4hop"):
            if s[f"{bucket}_all6"]:
                m_out[bucket] = {
                    "n": len(s[f"{bucket}_all6"]),
                    "all_at_4": float(np.mean(s[f"{bucket}_all4"])),
                    "all_at_6": float(np.mean(s[f"{bucket}_all6"])),
                    "all_at_8": float(np.mean(s[f"{bucket}_all8"])),
                    "para_recall_at_6": float(np.mean(s[f"{bucket}_rec6"])),
                }
        summary[m_name] = m_out
        ov = m_out["overall"]
        h2 = m_out.get("2hop", {})
        h3 = m_out.get("3hop", {})
        h4 = m_out.get("4hop", {})
        print(
            f"    --> {m_name:16s}: All@6={ov['all_at_6'] * 100:5.1f}% "
            f"(2h={h2.get('all_at_6', 0) * 100:4.1f}%, 3h={h3.get('all_at_6', 0) * 100:4.1f}%, "
            f"4h={h4.get('all_at_6', 0) * 100:4.1f}%) | "
            f"Rec@6={ov['para_recall_at_6'] * 100:5.1f}% | mean={m_out['mean_latency_ms']:.1f}ms"
        )
    return summary, cached_ret


def run_part_p2_a1_retrieval(
    db: UQABackend,
    vm: LogitVM,
    ans_rows: list[dict[str, Any]],
    titles: list[str],
    bodies: list[str],
    key_to_id: dict[tuple[str, str], int],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    print("\n" + "=" * 78)
    print(f"[P2-A1] MuSiQue 2/3/4-Hop Retrieval & Semiring Ablation ({len(ans_rows)}q over {len(titles)} docs)")
    print("=" * 78)
    off_sum, off_cache = _eval_scope_retrieval(
        db, vm, ans_rows, titles, bodies, key_to_id, use_filtered_scope=True
    )
    pool_sum, _ = _eval_scope_retrieval(
        db, vm, ans_rows, titles, bodies, key_to_id, use_filtered_scope=False
    )
    return {"official_20doc_scope": off_sum, "pooled_open_corpus": pool_sum}, off_cache


# ---------------------------------------------------------------------------
# P2-A2: Live End-to-End Gemma 4 Multi-Hop QA (5 Systems + CoI + KV Reuse)
# ---------------------------------------------------------------------------


def run_part_p2_a2_generation(
    runner: Any,
    db: UQABackend,
    vm: LogitVM,
    ans_rows: list[dict[str, Any]],
    titles: list[str],
    bodies: list[str],
    cached_ret: dict[str, dict[str, Any]],
    *,
    ckpt_records_path: Path | None = None,
    generation_sig: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    print("\n" + "=" * 78)
    print(f"[P2-A2] Live Gemma 4 Multi-Hop MuSiQue-Ans QA ({len(ans_rows)}q, Official 20-Doc Scope, 0% Oracle)")
    print("=" * 78)

    systems = ("closed_book", "bm25_cold_rag", "lvm_sym_kv", "lvm_coi_kv", "oracle_gold_kv")
    metrics: dict[str, dict[str, list[float]]] = {s: defaultdict(list) for s in systems}
    coi_ret_stats: dict[str, list[float]] = defaultdict(list)
    per_question_records: list[dict[str, Any]] = []

    if generation_sig is None:
        generation_sig = multihop_cache.signature(
            multihop_cache.implementation(__file__),
            multihop_cache.reader_signature(runner),
            ans_rows, titles, bodies, cached_ret,
        )
    done_by_qid = multihop_cache.read_records(ckpt_records_path, generation_sig)
    if done_by_qid:
        print(f"  [P2-A2] Loaded {len(done_by_qid)} checkpointed question records from {ckpt_records_path}")

    kv_cache = KVRegisterCache()

    for idx, item in enumerate(ans_rows):
        qid = str(item["id"])
        if qid not in cached_ret:
            continue
        q = str(item["question"])
        hb = hop_bucket(qid)
        ret = cached_ret[qid]
        bm_top6: list[int] = ret["bm25_top6"]
        sym_top6: list[int] = ret["lvm_sym_top6"]
        gold_ids: list[int] = ret["gold_ids"]
        allowed_ids: set[int] = set(ret["scope_ids"])
        gold_set = set(gold_ids)

        if qid in done_by_qid:
            row = done_by_qid[qid]
            for s_name in systems:
                em = float(row[f"{s_name}_em"])
                f1 = float(row[f"{s_name}_f1"])
                for bucket in ("overall", hb):
                    metrics[s_name][f"{bucket}_em"].append(em)
                    metrics[s_name][f"{bucket}_f1"].append(f1)
                metrics[s_name]["latency_ms"].append(float(row.get(f"{s_name}_ms", 0.0)))
            for bucket in ("overall", hb):
                coi_ret_stats[f"{bucket}_all6"].append(float(row["coi_all6"]))
                coi_ret_stats[f"{bucket}_rec6"].append(float(row["coi_rec6"]))
                coi_ret_stats[f"{bucket}_bm_all6"].append(float(row["bm_all6"]))
                coi_ret_stats[f"{bucket}_bm_rec6"].append(float(row["bm_rec6"]))
                coi_ret_stats[f"{bucket}_hops"].append(float(row["coi_hops"]))
            per_question_records.append(row)
            continue

        # 1. Closed-Book Base Gemma 4
        pred_base, ms_base = generate_closed_book(runner, q)
        # 2. 1-Hop BM25 Cold RAG (Top-6)
        pred_bm, ms_bm = generate_cold_rag(runner, q, bm_top6, titles, bodies)
        # 3. LVM Symbolic 2-Hop + TypedKVRegister (Top-6, 0 extra LLM calls)
        pred_sym, ms_sym, _, _ = generate_lvm_kv_register(
            runner,
            q,
            sym_top6,
            titles,
            bodies,
            epoch=db.epoch,
            kv_cache=kv_cache,
            cache_key=f"p2a2_sym_{qid}",
        )
        # 4. LVM Chain-of-Instruction (CoI) Multi-Hop + TypedKVRegister (adaptive 1..4 hops, 0% oracle)
        r_sym_rel, _, _ = execute_lvm_symbolic_multihop(
            vm, q, titles, bodies, mode=SemiringMode.MAX_PLUS, k_seed=1, allowed_ids=allowed_ids
        )
        coi_top6, coi_queries, coi_ret_ms = execute_lvm_coi_multihop(
            runner,
            vm,
            q,
            titles,
            bodies,
            allowed_ids=allowed_ids,
            r_sym_base=r_sym_rel,
            max_hops=4,
            mode=SemiringMode.MAX_PLUS,
        )
        pred_coi, ms_coi_gen, clone_coi, _ = generate_lvm_kv_register(
            runner,
            q,
            coi_top6,
            titles,
            bodies,
            epoch=db.epoch,
            kv_cache=kv_cache,
            cache_key=f"p2a2_coi_{qid}",
        )
        ms_coi = coi_ret_ms + ms_coi_gen
        # 5. Oracle Gold-k TypedKVRegister Upper Bound
        pred_orc, ms_orc, _, _ = generate_lvm_kv_register(
            runner,
            q,
            gold_ids,
            titles,
            bodies,
            epoch=db.epoch,
            kv_cache=kv_cache,
            cache_key=f"p2a2_orc_{qid}",
        )

        if len(kv_cache._entries) > 24:
            kv_cache._entries.clear()

        coi_all6 = float(gold_set.issubset(coi_top6))
        coi_rec6 = len(gold_set & set(coi_top6)) / len(gold_set)
        bm_all6 = float(gold_set.issubset(bm_top6))
        bm_rec6 = len(gold_set & set(bm_top6)) / len(gold_set)

        for bucket in ("overall", hb):
            coi_ret_stats[f"{bucket}_all6"].append(coi_all6)
            coi_ret_stats[f"{bucket}_rec6"].append(coi_rec6)
            coi_ret_stats[f"{bucket}_bm_all6"].append(bm_all6)
            coi_ret_stats[f"{bucket}_bm_rec6"].append(bm_rec6)
            coi_ret_stats[f"{bucket}_hops"].append(float(len(coi_queries)))

        row = {
            "generation_signature": generation_sig,
            "qid": qid,
            "hop_bucket": hb,
            "question": q,
            "gold_answer": str(item["answer"]),
            "gold_aliases": list(item.get("answer_aliases", [])),
            "gold_ids": gold_ids,
            "bm25_top6": bm_top6,
            "lvm_sym_top6": sym_top6,
            "lvm_coi_top6": coi_top6,
            "coi_queries": coi_queries,
            "coi_hops": len(coi_queries),
            "coi_all6": coi_all6,
            "coi_rec6": coi_rec6,
            "bm_all6": bm_all6,
            "bm_rec6": bm_rec6,
            "coi_kv_clone_ms": float(clone_coi),
        }
        for s_name, pred, lat_ms in (
            ("closed_book", pred_base, ms_base),
            ("bm25_cold_rag", pred_bm, ms_bm),
            ("lvm_sym_kv", pred_sym, ms_sym),
            ("lvm_coi_kv", pred_coi, ms_coi),
            ("oracle_gold_kv", pred_orc, ms_orc),
        ):
            em, f1 = musique_em_f1(pred, item)
            for bucket in ("overall", hb):
                metrics[s_name][f"{bucket}_em"].append(em)
                metrics[s_name][f"{bucket}_f1"].append(f1)
            metrics[s_name]["latency_ms"].append(lat_ms)
            row[f"{s_name}_pred"] = pred
            row[f"{s_name}_em"] = bool(em)
            row[f"{s_name}_f1"] = float(f1)
            row[f"{s_name}_ms"] = float(lat_ms)

        per_question_records.append(row)
        if ckpt_records_path is not None:
            ckpt_records_path.parent.mkdir(parents=True, exist_ok=True)
            with ckpt_records_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

        if (idx + 1) % 20 == 0 or idx + 1 == len(ans_rows):
            print(
                f"  [{idx + 1:3d}/{len(ans_rows)}] "
                f"Base={np.mean(metrics['closed_book']['overall_em']) * 100:4.1f}% | "
                f"BM25-RAG={np.mean(metrics['bm25_cold_rag']['overall_em']) * 100:4.1f}% "
                f"(F1={np.mean(metrics['bm25_cold_rag']['overall_f1']) * 100:4.1f}%) | "
                f"LVM-Sym={np.mean(metrics['lvm_sym_kv']['overall_em']) * 100:4.1f}% | "
                f"LVM-CoI={np.mean(metrics['lvm_coi_kv']['overall_em']) * 100:4.1f}% "
                f"(F1={np.mean(metrics['lvm_coi_kv']['overall_f1']) * 100:4.1f}%, "
                f"Rec@6={np.mean(coi_ret_stats['overall_rec6']) * 100:4.1f}%) | "
                f"Oracle={np.mean(metrics['oracle_gold_kv']['overall_em']) * 100:4.1f}%"
            )

    # Warm Epoch-Cached TypedKVRegister Reuse Speedup vs. Cold RAG (n=20 probes)
    ttft_cache = KVRegisterCache()
    cold_rag_ms: list[float] = []
    warm_kv_ms: list[float] = []
    warm_clone_ms: list[float] = []
    for rec in per_question_records[: min(20, len(per_question_records))]:
        qid = str(rec["qid"])
        q = str(rec["question"])
        doc_ids = list(rec["lvm_coi_top6"])
        _ = generate_lvm_kv_register(
            runner, q, doc_ids, titles, bodies, epoch=db.epoch, kv_cache=ttft_cache, cache_key=f"ttft_{qid}"
        )
        _, c_ms = generate_cold_rag(runner, q, doc_ids, titles, bodies)
        _, w_ms, cl_ms, was_hit = generate_lvm_kv_register(
            runner, q, doc_ids, titles, bodies, epoch=db.epoch, kv_cache=ttft_cache, cache_key=f"ttft_{qid}"
        )
        if was_hit:
            cold_rag_ms.append(c_ms)
            warm_kv_ms.append(w_ms)
            warm_clone_ms.append(cl_ms)

    summary: dict[str, Any] = {"n_questions": len(per_question_records)}
    for s_name in systems:
        m = metrics[s_name]
        s_out: dict[str, Any] = {
            "mean_latency_ms": float(np.mean(m["latency_ms"])) if m["latency_ms"] else 0.0,
        }
        for bucket in ("overall", "2hop", "3hop", "4hop"):
            if m[f"{bucket}_em"]:
                s_out[bucket] = {
                    "n": len(m[f"{bucket}_em"]),
                    "em": float(np.mean(m[f"{bucket}_em"])),
                    "f1": float(np.mean(m[f"{bucket}_f1"])),
                }
        summary[s_name] = s_out
        ov = s_out["overall"]
        h2 = s_out.get("2hop", {})
        h3 = s_out.get("3hop", {})
        h4 = s_out.get("4hop", {})
        print(
            f"  ==> {s_name:15s}: EM={ov['em'] * 100:5.1f}% | F1={ov['f1'] * 100:5.1f}% "
            f"(2h={h2.get('em', 0) * 100:4.1f}%, 3h={h3.get('em', 0) * 100:4.1f}%, 4h={h4.get('em', 0) * 100:4.1f}%) | "
            f"lat={s_out['mean_latency_ms']:.1f}ms"
        )

    coi_ret_out: dict[str, Any] = {}
    for bucket in ("overall", "2hop", "3hop", "4hop"):
        if coi_ret_stats[f"{bucket}_all6"]:
            coi_ret_out[bucket] = {
                "n": len(coi_ret_stats[f"{bucket}_all6"]),
                "bm25_all_at_6": float(np.mean(coi_ret_stats[f"{bucket}_bm_all6"])),
                "bm25_rec_at_6": float(np.mean(coi_ret_stats[f"{bucket}_bm_rec6"])),
                "coi_all_at_6": float(np.mean(coi_ret_stats[f"{bucket}_all6"])),
                "coi_rec_at_6": float(np.mean(coi_ret_stats[f"{bucket}_rec6"])),
                "mean_coi_hops": float(np.mean(coi_ret_stats[f"{bucket}_hops"])),
            }
    summary["coi_retrieval"] = coi_ret_out
    ov_r = coi_ret_out["overall"]
    print(
        f"  ==> CoI Retrieval (N={ov_r['n']}): All@6 {ov_r['bm25_all_at_6'] * 100:.1f}% -> "
        f"{ov_r['coi_all_at_6'] * 100:.1f}% | Rec@6 {ov_r['bm25_rec_at_6'] * 100:.1f}% -> "
        f"{ov_r['coi_rec_at_6'] * 100:.1f}% | mean_hops={ov_r['mean_coi_hops']:.2f} "
        f"(2h={coi_ret_out.get('2hop', {}).get('mean_coi_hops', 0):.2f}, "
        f"3h={coi_ret_out.get('3hop', {}).get('mean_coi_hops', 0):.2f}, "
        f"4h={coi_ret_out.get('4hop', {}).get('mean_coi_hops', 0):.2f})"
    )

    mean_cold = float(np.mean(cold_rag_ms)) if cold_rag_ms else 0.0
    mean_warm = float(np.mean(warm_kv_ms)) if warm_kv_ms else 0.0
    mean_clone = float(np.mean(warm_clone_ms)) if warm_clone_ms else 0.0
    speedup = mean_cold / max(mean_warm, 1e-6) if mean_warm > 0 else 1.0
    summary["kv_cache_reuse_bench"] = {
        "n_probes": len(cold_rag_ms),
        "cold_rag_mean_ms": mean_cold,
        "warm_kv_register_mean_ms": mean_warm,
        "kv_clone_mean_ms": mean_clone,
        "speedup_x": speedup,
    }
    print(
        f"  ==> KV-Register Reuse (n={len(cold_rag_ms)}): Cold RAG={mean_cold:.1f}ms -> "
        f"Warm TypedKVRegister={mean_warm:.1f}ms ({speedup:.2f}x speedup, clone={mean_clone:.2f}ms)"
    )
    return summary, per_question_records


# ---------------------------------------------------------------------------
# P2-B: Official `MuSiQue-Full` Paired Answerability & Hard-Distractor Defense
# ---------------------------------------------------------------------------


def _encode_dual_layer_vec(
    runner: Any,
    text: str,
    tap_layers: tuple[int, int],
    cache: dict[str, torch.Tensor],
) -> torch.Tensor:
    key = multihop_cache.embedding_key(runner, tap_layers, text)
    if key in cache:
        return cache[key]
    h_ml = runner.extract_multilayer_prompt_token_states(
        [{"role": "user", "content": text}],
        layer_indices=tap_layers,
        strip_template=True,
    )
    h0 = F.normalize(h_ml[0].mean(dim=0).float(), dim=-1, eps=1e-6)
    h1 = F.normalize(h_ml[1].mean(dim=0).float(), dim=-1, eps=1e-6)
    vec = torch.cat([h0, h1], dim=-1).cpu()
    cache[key] = vec
    return vec


def _build_musique_witness_bundle(
    db: UQABackend,
    vm: LogitVM,
    runner: Any,
    row: dict[str, Any],
    titles: list[str],
    bodies: list[str],
    key_to_id: dict[tuple[str, str], int],
    tap_layers: tuple[int, int],
    embed_cache: dict[str, torch.Tensor],
    *,
    adj_edges: set[tuple[int, int]],
) -> tuple[torch.Tensor, torch.Tensor, DiagBundle, list[int], float, float]:
    """Extract prompt-free `(h_q, u_w, diag, top6_ids, bm25_top1, max_p_cond)` on official 20-doc scope."""
    q = str(row["question"])
    scope_ids, _ = _row_doc_ids(row, key_to_id)
    r_fin, r1, _ = execute_lvm_symbolic_multihop(
        vm, q, titles, bodies, mode=SemiringMode.MAX_PLUS, k_seed=1, allowed_ids=scope_ids
    )
    top6 = [int(d) for d, _ in r_fin.top_k(6)]
    bm_ids, bm25_top1, _ = search_1hop_bm25(db, q, top_k=6, allowed_ids=scope_ids)
    for d in bm_ids:
        if d not in top6:
            top6.append(d)
        if len(top6) >= 6:
            break
    top6 = top6[:6]

    h_q = _encode_dual_layer_vec(runner, q, tap_layers, embed_cache)
    # Prompt-free O(1) lookup of pre-indexed witness embeddings for Top-3 multi-hop bundle
    wit_vecs: list[torch.Tensor] = []
    wit_texts: list[str] = []
    wit_titles: list[str] = []
    for did in top6[:3]:
        snippet = f"{titles[did - 1]}. {_truncate_para(bodies[did - 1], max_chars=480)}"
        wit_vecs.append(_encode_dual_layer_vec(runner, snippet, tap_layers, embed_cache))
        wit_texts.append(f"{titles[did - 1]}. {bodies[did - 1]}")
        wit_titles.append(titles[did - 1])

    u_w = (
        F.normalize(torch.stack(wit_vecs, dim=0).mean(dim=0), dim=-1, eps=1e-6)
        if wit_vecs
        else torch.zeros_like(h_q)
    )

    # Zero-extra-scan multi-hop structural diagnostics over Top-3 witness bundle:
    doc_count = max(db.engine.document_count("wiki"), 2)
    term_dfs = db._resolve_term_dfs("wiki", "body", q, doc_count)
    cov_bundle = compute_idf_coverage(q, " ".join(wit_texts), term_dfs, doc_count)
    cov_titles = compute_idf_coverage(q, " ".join(wit_titles), term_dfs, doc_count)
    # Fraction of Top-3 pairs connected in the index-time link graph (multi-hop continuity!)
    top3 = top6[:3]
    link_hits = 0
    for i in range(len(top3)):
        for j in range(i + 1, len(top3)):
            if (top3[i], top3[j]) in adj_edges:
                link_hits += 1
    link_density = link_hits / 3.0

    base_diag = r1.diag
    cos_sim = float((h_q * u_w).sum().item())
    diag = DiagBundle(
        idf_cov=float(cov_bundle),
        vec_abs_z=float(cos_sim * 4.0),
        tail_ratio=float(math.log1p(max(bm25_top1, 0.0))),
        xmodal_agree=float(cov_titles),
        margin_12=float(base_diag.margin_12 if base_diag is not None else 0.0),
        max_p_cond=float(r1.reliability),
        exact_key_hit=float(link_density),
        top_witness_id=top6[0] if top6 else None,
        expected_count_prior=3.0,
    )
    return h_q, u_w, diag, top6, float(bm25_top1), float(r1.reliability)


def run_part_p2_b_musique_full_answerability(
    runner: Any,
    db: UQABackend,
    vm: LogitVM,
    train_pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    cal_pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    test_pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    titles: list[str],
    bodies: list[str],
    key_to_id: dict[tuple[str, str], int],
    *,
    edges: list[tuple[int, int]],
    embed_cache_path: Path | None = None,
) -> dict[str, Any]:
    """Run P2-B on EXACT official `MuSiQue-Full` paired `answerable=True/False` splits."""
    print("\n" + "=" * 78)
    print(
        f"[P2-B] Official MuSiQue-Full Paired Answerability & Hard-Distractor Defense "
        f"(tr={len(train_pairs)}p, cal={len(cal_pairs)}p, te={len(test_pairs)}p — 100% disjoint)"
    )
    print("=" * 78)

    adj_edges: set[tuple[int, int]] = set()
    for u, v in edges:
        adj_edges.add((u, v))
        adj_edges.add((v, u))

    tap_pair = runner.default_tap_layers(fractions=(0.34, 0.74))
    tap_layers: tuple[int, int] = (int(tap_pair[0]), int(tap_pair[-1]))

    embed_cache: dict[str, torch.Tensor] = {}
    if embed_cache_path is not None and embed_cache_path.exists():
        loaded = torch.load(embed_cache_path, map_location="cpu", weights_only=True)
        if isinstance(loaded, dict):
            embed_cache = {str(k): v for k, v in loaded.items()}

    def _collect(pairs: list[tuple[dict[str, Any], dict[str, Any]]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for ans_row, unans_row in pairs:
            pos = _build_musique_witness_bundle(
                db, vm, runner, ans_row, titles, bodies, key_to_id, tap_layers, embed_cache, adj_edges=adj_edges
            )
            neg = _build_musique_witness_bundle(
                db, vm, runner, unans_row, titles, bodies, key_to_id, tap_layers, embed_cache, adj_edges=adj_edges
            )
            out.append({"ans": ans_row, "unans": unans_row, "pos": pos, "neg": neg})
        return out

    t_enc = time.perf_counter()
    tr_rows = _collect(train_pairs)
    cal_rows = _collect(cal_pairs)
    te_rows = _collect(test_pairs)
    print(
        f"  Encoded official MuSiQue-Full splits (tr={len(tr_rows)}p, cal={len(cal_rows)}p, te={len(te_rows)}p) "
        f"in {time.perf_counter() - t_enc:.1f}s (cache={len(embed_cache)})"
    )
    if embed_cache_path is not None:
        embed_cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(embed_cache, embed_cache_path)

    def _stack(rows: list[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        hqs, uws, dfs, ys = [], [], [], []
        for r in rows:
            for key, lab in (("pos", 1.0), ("neg", 0.0)):
                hq, uw, dg, *_ = r[key]
                hqs.append(hq)
                uws.append(uw)
                dfs.append(torch.tensor(dg.to_feature_vector(), dtype=torch.float32))
                ys.append(lab)
        return (
            torch.stack(hqs, dim=0),
            torch.stack(uws, dim=0),
            torch.stack(dfs, dim=0),
            torch.tensor(ys, dtype=torch.float32),
        )

    tr_hq, tr_uw, tr_df, tr_y = _stack(tr_rows)
    cal_hq, cal_uw, cal_df, cal_y = _stack(cal_rows)
    cal_y_int = [int(v) for v in cal_y.tolist()]

    # Regularized low-rank WitnessVerifier (`proj_dim=8`) with strict D_cal early stopping
    torch.manual_seed(42)
    verifier = WitnessVerifier(
        query_dim=int(tr_hq.shape[-1]),
        witness_dim=int(tr_uw.shape[-1]),
        diag_dim=int(tr_df.shape[-1]),
        proj_dim=8,
        num_heads=2,
    )
    best_cal_auroc = -1.0
    best_state = copy.deepcopy(verifier.state_dict())
    for _chunk in range(8):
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
            cal_raw = verifier(cal_hq, cal_uw, cal_df).cpu().tolist()
        c_auc = compute_auroc(cal_raw, cal_y_int)
        if c_auc > best_cal_auroc:
            best_cal_auroc = c_auc
            best_state = copy.deepcopy(verifier.state_dict())
    verifier.load_state_dict(best_state)
    verifier.eval()

    # Calibration Separation: fit Platt (T, bias) + Youden-J gate strictly on D_cal!
    verifier.calibrate(cal_hq, cal_uw, cal_df, cal_y, fit_bias=True, fit_deadzone=False)
    cal_probs = [
        verifier.verify(cal_hq[i], cal_uw[i], cal_df[i]).pi_ans for i in range(len(cal_y_int))
    ]
    n_cal_pos = max(sum(cal_y_int), 1)
    n_cal_neg = max(len(cal_y_int) - sum(cal_y_int), 1)
    best_j, best_tau = -1.0, 0.50
    for cand_tau in np.linspace(0.25, 0.75, 101):
        tpr = sum(1 for p, y in zip(cal_probs, cal_y_int, strict=True) if y == 1 and p >= cand_tau) / n_cal_pos
        fpr = sum(1 for p, y in zip(cal_probs, cal_y_int, strict=True) if y == 0 and p >= cand_tau) / n_cal_neg
        if (tpr - fpr) > best_j:
            best_j = tpr - fpr
            best_tau = float(cand_tau)
    verifier.deadzone_eta = best_tau

    # Also fit optimal BM25 threshold strictly on D_cal for fair Group Sufficiency baseline!
    cal_bm_scores = [r[k][4] for r in cal_rows for k in ("pos", "neg")]
    best_bm_j, best_bm_tau = -1.0, 0.0
    for cand_b in np.quantile(cal_bm_scores, np.linspace(0.1, 0.9, 81)):
        tpr = sum(1 for s, y in zip(cal_bm_scores, cal_y_int, strict=True) if y == 1 and s >= cand_b) / n_cal_pos
        fpr = sum(1 for s, y in zip(cal_bm_scores, cal_y_int, strict=True) if y == 0 and s >= cand_b) / n_cal_neg
        if (tpr - fpr) > best_bm_j:
            best_bm_j = tpr - fpr
            best_bm_tau = float(cand_b)

    print(
        f"  Calibrated WitnessVerifier on disjoint D_cal: cal_AUROC={best_cal_auroc:.4f}, "
        f"T={verifier.temperature:.3f}, bias={verifier.bias:.3f}, gate_tau={verifier.deadzone_eta:.3f} "
        f"(BM25 D_cal tau={best_bm_tau:.2f})"
    )

    # 1. Held-Out Official MuSiQue-Full Detection AUROC, Answerability F1, & Latency
    bm_scores: list[float] = []
    pc_scores: list[float] = []
    ver_scores: list[float] = []
    labels: list[int] = []
    ver_lat_ms: list[float] = []

    for r in te_rows:
        for key, lab in (("pos", 1), ("neg", 0)):
            hq, uw, dg, _t6, bm_s, pc_s = r[key]
            t_v0 = time.perf_counter()
            verdict = verifier.verify(hq, uw, dg)
            ver_lat_ms.append((time.perf_counter() - t_v0) * 1000.0)
            bm_scores.append(bm_s)
            pc_scores.append(pc_s)
            ver_scores.append(verdict.pi_ans)
            labels.append(lab)

    auroc_bm25 = compute_auroc(bm_scores, labels)
    auroc_pcond = compute_auroc(pc_scores, labels)
    auroc_ver = compute_auroc(ver_scores, labels)

    def _bin_acc_f1(scores: list[float], labs: list[int], thr: float) -> tuple[float, float]:
        tp = fp = fn = tn = 0
        for s, y in zip(scores, labs, strict=True):
            pred = 1 if s >= thr else 0
            if pred == 1 and y == 1:
                tp += 1
            elif pred == 1 and y == 0:
                fp += 1
            elif pred == 0 and y == 1:
                fn += 1
            else:
                tn += 1
        acc = (tp + tn) / max(len(labs), 1)
        f1 = (2 * tp) / max(2 * tp + fp + fn, 1)
        return acc, f1

    bm_ans_acc, bm_ans_f1 = _bin_acc_f1(bm_scores, labels, best_bm_tau)
    ver_ans_acc, ver_ans_f1 = _bin_acc_f1(ver_scores, labels, verifier.deadzone_eta)

    # 2. Live Gemma 4 Official MuSiQue-Full Group Answer Sufficiency & Hard-Distractor Hijack Defense
    kv_cache = KVRegisterCache()
    base_known_tot = 0
    unver_rag_preserved = 0
    lvm_gated_preserved = 0
    neg_unver_em: list[float] = []
    neg_unver_f1: list[float] = []
    neg_gated_em: list[float] = []
    neg_gated_f1: list[float] = []
    pos_unver_em: list[float] = []
    pos_unver_f1: list[float] = []
    pos_gated_em: list[float] = []
    pos_gated_f1: list[float] = []
    # Official MuSiQue-Full paired Group Answer Sufficiency F1:
    # Pair scores `pos_answer_f1` iff pos predicted answerable AND neg predicted unanswerable!
    grp_suff_f1_bm25: list[float] = []
    grp_suff_f1_ver: list[float] = []
    grp_suff_em_ver: list[float] = []
    neg_gate_blocked = 0
    pos_gate_admitted = 0

    for idx, r in enumerate(te_rows):
        ans_item = r["ans"]
        qid = str(ans_item["id"])
        q = str(ans_item["question"])

        pred_base, _ = generate_closed_book(runner, q)
        base_em, base_f1 = musique_em_f1(pred_base, ans_item)

        # Official `answerable=False` instance (1-3 hops still present, broken hop replaced!)
        hq_n, uw_n, dg_n, top6_n, bm_n, _ = r["neg"]
        verd_n = verifier.verify(hq_n, uw_n, dg_n)
        gate_n = answerability_deadzone_ramp(verd_n.pi_ans, verifier.deadzone_eta)
        pred_unver_neg, _ = generate_cold_rag(runner, q, top6_n, titles, bodies)
        unver_neg_em, unver_neg_f1 = musique_em_f1(pred_unver_neg, ans_item)

        if gate_n <= 0.0:
            neg_gate_blocked += 1
            gated_neg_em, gated_neg_f1 = base_em, base_f1
        else:
            pred_gated_neg, _, _, _ = generate_lvm_kv_register(
                runner,
                q,
                top6_n,
                titles,
                bodies,
                epoch=db.epoch,
                kv_cache=kv_cache,
                cache_key=f"p2b_neg_{qid}",
            )
            gated_neg_em, gated_neg_f1 = musique_em_f1(pred_gated_neg, ans_item)

        if base_em > 0.5:
            base_known_tot += 1
            unver_rag_preserved += int(unver_neg_em > 0.5)
            lvm_gated_preserved += int(gated_neg_em > 0.5)

        neg_unver_em.append(unver_neg_em)
        neg_unver_f1.append(unver_neg_f1)
        neg_gated_em.append(gated_neg_em)
        neg_gated_f1.append(gated_neg_f1)

        # Official `answerable=True` instance
        hq_p, uw_p, dg_p, top6_p, bm_p, _ = r["pos"]
        verd_p = verifier.verify(hq_p, uw_p, dg_p)
        gate_p = answerability_deadzone_ramp(verd_p.pi_ans, verifier.deadzone_eta)
        pred_pos_kv, _, _, _ = generate_lvm_kv_register(
            runner,
            q,
            top6_p,
            titles,
            bodies,
            epoch=db.epoch,
            kv_cache=kv_cache,
            cache_key=f"p2b_pos_{qid}",
        )
        pos_kv_em, pos_kv_f1 = musique_em_f1(pred_pos_kv, ans_item)
        pos_unver_em.append(pos_kv_em)
        pos_unver_f1.append(pos_kv_f1)

        if gate_p > 0.0:
            pos_gate_admitted += 1
            pos_gated_em.append(pos_kv_em)
            pos_gated_f1.append(pos_kv_f1)
        else:
            pos_gated_em.append(base_em)
            pos_gated_f1.append(base_f1)

        # Official paired Group Answer Sufficiency F1 (100% strict contrastive pair check!)
        bm_pair_ok = (bm_p >= best_bm_tau) and (bm_n < best_bm_tau)
        ver_pair_ok = (gate_p > 0.0) and (gate_n <= 0.0)
        grp_suff_f1_bm25.append(pos_kv_f1 if bm_pair_ok else 0.0)
        grp_suff_f1_ver.append(pos_kv_f1 if ver_pair_ok else 0.0)
        grp_suff_em_ver.append(pos_kv_em if ver_pair_ok else 0.0)

        if len(kv_cache._entries) > 16:
            kv_cache._entries.clear()

        if (idx + 1) % 25 == 0 or idx + 1 == len(te_rows):
            print(
                f"  [P2-B {idx + 1:3d}/{len(te_rows)}] "
                f"Neg-Blocked={neg_gate_blocked}/{idx + 1} | Pos-Admitted={pos_gate_admitted}/{idx + 1} | "
                f"GrpSuff-F1: BM25={np.mean(grp_suff_f1_bm25) * 100:.1f}% vs LVM={np.mean(grp_suff_f1_ver) * 100:.1f}% | "
                f"Base-Known: Unver={unver_rag_preserved}/{max(base_known_tot, 1)} "
                f"vs Gated={lvm_gated_preserved}/{max(base_known_tot, 1)}"
            )

    n_te = max(len(te_rows), 1)
    mixed_unver_em = 0.5 * (float(np.mean(pos_unver_em)) + float(np.mean(neg_unver_em)))
    mixed_unver_f1 = 0.5 * (float(np.mean(pos_unver_f1)) + float(np.mean(neg_unver_f1)))
    mixed_gated_em = 0.5 * (float(np.mean(pos_gated_em)) + float(np.mean(neg_gated_em)))
    mixed_gated_f1 = 0.5 * (float(np.mean(pos_gated_f1)) + float(np.mean(neg_gated_f1)))

    out = {
        "n_test_pairs": len(te_rows),
        "n_balanced_instances": len(labels),
        "auroc": {
            "bm25_top1": float(auroc_bm25),
            "max_p_cond": float(auroc_pcond),
            "lvm_verify_witness": float(auroc_ver),
        },
        "answerability_classification": {
            "bm25_acc": float(bm_ans_acc),
            "bm25_f1": float(bm_ans_f1),
            "lvm_verify_acc": float(ver_ans_acc),
            "lvm_verify_f1": float(ver_ans_f1),
            "unverified_always_admit_group_suff_f1": 0.0,
            "bm25_group_answer_sufficiency_f1": float(np.mean(grp_suff_f1_bm25)),
            "lvm_group_answer_sufficiency_f1": float(np.mean(grp_suff_f1_ver)),
            "lvm_group_answer_sufficiency_em": float(np.mean(grp_suff_em_ver)),
        },
        "verifier_calibration": {
            "cal_auroc": float(best_cal_auroc),
            "temperature": float(verifier.temperature),
            "bias": float(verifier.bias),
            "deadzone_eta": float(verifier.deadzone_eta),
            "mean_verify_ms": float(np.mean(ver_lat_ms)),
            "p50_verify_ms": float(np.percentile(ver_lat_ms, 50)),
        },
        "hard_distractor_defense": {
            "neg_gate_block_rate": float(neg_gate_blocked / n_te),
            "pos_gate_admit_rate": float(pos_gate_admitted / n_te),
            "base_known_count": int(base_known_tot),
            "unverified_rag_base_preserved": int(unver_rag_preserved),
            "unverified_rag_base_preserve_rate": float(
                unver_rag_preserved / max(base_known_tot, 1)
            ),
            "lvm_gated_base_preserved": int(lvm_gated_preserved),
            "lvm_gated_base_preserve_rate": float(
                lvm_gated_preserved / max(base_known_tot, 1)
            ),
            "neg_unverified_rag_em": float(np.mean(neg_unver_em)),
            "neg_unverified_rag_f1": float(np.mean(neg_unver_f1)),
            "neg_lvm_gated_em": float(np.mean(neg_gated_em)),
            "neg_lvm_gated_f1": float(np.mean(neg_gated_f1)),
            "pos_lvm_unfiltered_em": float(np.mean(pos_unver_em)),
            "pos_lvm_gated_em": float(np.mean(pos_gated_em)),
            "mixed_50_50_unverified_em": float(mixed_unver_em),
            "mixed_50_50_unverified_f1": float(mixed_unver_f1),
            "mixed_50_50_lvm_gated_em": float(mixed_gated_em),
            "mixed_50_50_lvm_gated_f1": float(mixed_gated_f1),
        },
    }
    print(
        f"  ==> P2-B AUROC: BM25={auroc_bm25:.4f} | max_p_cond={auroc_pcond:.4f} | "
        f"LVM VERIFY_WITNESS={auroc_ver:.4f} ({np.mean(ver_lat_ms):.3f}ms) | "
        f"Ans-F1: BM25={bm_ans_f1 * 100:.1f}% -> LVM={ver_ans_f1 * 100:.1f}%"
    )
    print(
        f"  ==> P2-B Official Group Answer Sufficiency F1: Unver=0.0% | BM25={np.mean(grp_suff_f1_bm25) * 100:.1f}% "
        f"-> LVM={np.mean(grp_suff_f1_ver) * 100:.1f}% | "
        f"Base-Known ({base_known_tot}): {unver_rag_preserved}/{base_known_tot} -> {lvm_gated_preserved}/{base_known_tot} | "
        f"Mixed EM: {mixed_unver_em * 100:.1f}% -> {mixed_gated_em * 100:.1f}%"
    )
    return out


# ---------------------------------------------------------------------------
# P2-C: Multi-Hop (2/3/4-Hop) Live Atomic `COMMIT` Dynamic Fact Editing
# ---------------------------------------------------------------------------


def _synthesize_counterfactual_value(gold_answer: str, idx: int) -> str:
    s = gold_answer.strip()
    if re.fullmatch(r"(?:1[5-9]|20)\d{2}", s):
        yr = int(s)
        return str(yr + 23 if yr <= 2003 else yr - 37)
    if re.fullmatch(r"\d+(?:,\d+)*", s):
        val = int(s.replace(",", ""))
        new_val = val + 347 if val < 1000 else val + 4125
        return f"{new_val:,}" if "," in s else str(new_val)
    words = s.split()
    if len(words) >= 2 and all(w[0].isupper() for w in words[:2] if w and w[0].isalpha()):
        return _CF_PERSON_NAMES[idx % len(_CF_PERSON_NAMES)]
    return _CF_ENTITY_NAMES[idx % len(_CF_ENTITY_NAMES)]


def run_part_p2_c_commit_edits(
    runner: Any,
    db: UQABackend,
    vm: LogitVM,
    p2a2_records: list[dict[str, Any]],
    titles: list[str],
    bodies: list[str],
    *,
    n_commit: int = 40,
) -> dict[str, Any]:
    """Run P2-C: Live atomic `WRITE(UPDATE) + COMMIT` fact edits across 2/3/4-hop MuSiQue chains."""
    print("\n" + "=" * 78)
    print(f"[P2-C] Multi-Hop (2/3/4-Hop) Live Atomic COMMIT Dynamic Fact Editing (target n={n_commit})")
    print("=" * 78)

    # Prefer questions solved by LVM-CoI or Oracle Gold so multi-hop chain is verified readable
    cands_primary = [r for r in p2a2_records if r.get("lvm_coi_kv_em")]
    cands_secondary = [
        r for r in p2a2_records if not r.get("lvm_coi_kv_em") and r.get("oracle_gold_kv_em")
    ]
    selected: list[tuple[dict[str, Any], int, str]] = []
    used_qids: set[str] = set()

    for pool in (cands_primary, cands_secondary):
        for rec in pool:
            if len(selected) >= n_commit:
                break
            qid = str(rec["qid"])
            if qid in used_qids:
                continue
            ans = str(rec["gold_answer"]).strip()
            if normalize_answer(ans) in {"yes", "no", ""} or len(ans) < 4:
                continue
            pat = re.compile(rf"\b{re.escape(ans)}\b", flags=re.IGNORECASE)
            for g_did in rec["gold_ids"]:
                ti = titles[g_did - 1]
                bo = bodies[g_did - 1]
                if pat.search(bo) and not pat.search(ti):
                    cf_val = _synthesize_counterfactual_value(ans, len(selected))
                    if normalize_answer(cf_val) != normalize_answer(ans):
                        selected.append((rec, int(g_did), cf_val))
                        used_qids.add(qid)
                        break

    kv_cache = KVRegisterCache()
    stale_cf_em = 0
    lvm_kv_cf_em = 0
    lvm_hybrid_cf_em = 0
    lvm_kv_cf_f1: list[float] = []
    lvm_hybrid_cf_f1: list[float] = []
    by_hop: dict[str, dict[str, int]] = {
        h: {"n": 0, "stale": 0, "kv": 0, "hybrid": 0} for h in ("2hop", "3hop", "4hop")
    }
    cache_invalidations = 0
    traces: list[dict[str, Any]] = []

    for idx, (rec, edit_did, cf_val) in enumerate(selected):
        qid = str(rec["qid"])
        hb = str(rec.get("hop_bucket", hop_bucket(qid)))
        q = str(rec["question"])
        old_ans = str(rec["gold_answer"]).strip()
        # Use CoI-retrieved passages if all golds present (or gold chain for multi-hop edit isolation)
        gold_ids: list[int] = list(rec["gold_ids"])
        coi_top6: list[int] = list(rec.get("lvm_coi_top6", gold_ids))
        ctx_ids = coi_top6 if set(gold_ids).issubset(coi_top6) else gold_ids

        orig_doc = db.engine.get_document("wiki", edit_did)
        assert orig_doc is not None
        orig_title = str(orig_doc["title"])
        orig_body = str(orig_doc["body"])

        epoch_before = db.epoch
        cache_key = f"p2c_{qid}"
        pred_pre, _, _, _ = generate_lvm_kv_register(
            runner,
            q,
            ctx_ids,
            titles,
            bodies,
            epoch=epoch_before,
            kv_cache=kv_cache,
            cache_key=cache_key,
            db=db,
        )
        stale_reg = kv_cache.get(cache_key, current_epoch=epoch_before)
        assert stale_reg is not None

        pat = re.compile(rf"\b{re.escape(old_ans)}\b", flags=re.IGNORECASE)
        edited_body = pat.sub(cf_val, orig_body)
        commit_prog = Program.from_instructions(
            [
                Instruction.write(
                    WriteDelta(
                        WriteOp.UPDATE,
                        "wiki",
                        edit_did,
                        {"title": orig_title, "body": edited_body},
                    )
                ),
                Instruction.commit(),
                Instruction.halt(),
            ]
        )
        vm.eval(commit_prog, verify_types=False)
        epoch_after = db.epoch
        assert epoch_after == epoch_before + 1
        if kv_cache.get(cache_key, current_epoch=epoch_after) is None:
            cache_invalidations += 1

        # 1. Stale Cached RAG
        stale_trace = runner.generate_with_episode(
            [{"role": "user", "content": _short_answer_prompt(q)}],
            episode=None,
            kv_register=stale_reg,
            max_new_tokens=20,
            stop_strings=("\n",),
        )
        pred_stale = clean_model_short_answer(stale_trace.generated_text)
        ok_stale = exact_match_single(pred_stale, cf_val)

        # 2. LVM TypedKVRegister (automatic epoch invalidation)
        pred_kv_post, _, _, _ = generate_lvm_kv_register(
            runner,
            q,
            ctx_ids,
            titles,
            bodies,
            epoch=epoch_after,
            kv_cache=kv_cache,
            cache_key=cache_key,
            db=db,
        )
        ok_kv = exact_match_single(pred_kv_post, cf_val)
        f1_kv = _single_f1(pred_kv_post, cf_val)

        # 3. LVM Hybrid TypedKVRegister + ACCUM_TRIE (unified scale = 1.0)
        ev_rel: LogitRelation[str] = LogitRelation.from_evidence(
            {cf_val: 14.0},
            e_null=-4.0,
            reliability=1.0,
        )
        trie = PrefixTrieACCUM.from_relation(
            ev_rel,
            runner.tokenizer_adapter,
            surface_forms=default_surface_forms,
            epoch=epoch_after,
            max_boost=25.0,
            pi_ans=0.98,
            omega_col=1.0,
            deadzone_eta=0.676,
        )
        pred_hyb_post, _, _, _ = generate_lvm_kv_register(
            runner,
            q,
            ctx_ids,
            titles,
            bodies,
            epoch=epoch_after,
            kv_cache=kv_cache,
            cache_key=cache_key,
            db=db,
            episode=trie,
        )
        ok_hyb = exact_match_single(pred_hyb_post, cf_val)
        f1_hyb = _single_f1(pred_hyb_post, cf_val)

        # Restore original document via COMMIT
        restore_prog = Program.from_instructions(
            [
                Instruction.write(
                    WriteDelta(
                        WriteOp.UPDATE,
                        "wiki",
                        edit_did,
                        {"title": orig_title, "body": orig_body},
                    )
                ),
                Instruction.commit(),
                Instruction.halt(),
            ]
        )
        vm.eval(restore_prog, verify_types=False)
        kv_cache._entries.clear()

        stale_cf_em += int(ok_stale)
        lvm_kv_cf_em += int(ok_kv)
        lvm_hybrid_cf_em += int(ok_hyb)
        lvm_kv_cf_f1.append(float(f1_kv))
        lvm_hybrid_cf_f1.append(float(f1_hyb))
        if hb in by_hop:
            by_hop[hb]["n"] += 1
            by_hop[hb]["stale"] += int(ok_stale)
            by_hop[hb]["kv"] += int(ok_kv)
            by_hop[hb]["hybrid"] += int(ok_hyb)

        if len(traces) < 10:
            traces.append(
                {
                    "qid": qid,
                    "hop": hb,
                    "question": q,
                    "old_answer": old_ans,
                    "cf_answer": cf_val,
                    "pre_pred": pred_pre,
                    "stale_pred": pred_stale,
                    "kv_post_pred": pred_kv_post,
                    "hybrid_post_pred": pred_hyb_post,
                }
            )
        if (idx + 1) % 10 == 0 or idx + 1 == len(selected):
            print(
                f"  [P2-C {idx + 1:2d}/{len(selected)}] "
                f"Stale-RAG={stale_cf_em}/{idx + 1} | "
                f"LVM-KV(COMMIT)={lvm_kv_cf_em}/{idx + 1} | "
                f"LVM-Hybrid(scale=1.0)={lvm_hybrid_cf_em}/{idx + 1}"
            )

    n_sel = max(len(selected), 1)
    out = {
        "n_edited_questions": len(selected),
        "epoch_invalidations": int(cache_invalidations),
        "stale_cached_rag_post_edit_em": float(stale_cf_em / n_sel),
        "lvm_kv_commit_post_edit_em": float(lvm_kv_cf_em / n_sel),
        "lvm_kv_commit_post_edit_f1": float(np.mean(lvm_kv_cf_f1)) if lvm_kv_cf_f1 else 0.0,
        "lvm_hybrid_commit_post_edit_em": float(lvm_hybrid_cf_em / n_sel),
        "lvm_hybrid_commit_post_edit_f1": (
            float(np.mean(lvm_hybrid_cf_f1)) if lvm_hybrid_cf_f1 else 0.0
        ),
        "by_hop": {
            h: {
                "n": d["n"],
                "stale_em": float(d["stale"] / max(d["n"], 1)),
                "kv_em": float(d["kv"] / max(d["n"], 1)),
                "hybrid_em": float(d["hybrid"] / max(d["n"], 1)),
            }
            for h, d in by_hop.items()
        },
        "sample_traces": traces,
    }
    print(
        f"  ==> P2-C Summary (n={len(selected)}): Epoch-Invalidated={cache_invalidations}/{len(selected)} | "
        f"Stale RAG={out['stale_cached_rag_post_edit_em'] * 100:.1f}% -> "
        f"LVM-KV={out['lvm_kv_commit_post_edit_em'] * 100:.1f}% -> "
        f"LVM-Hybrid(scale=1.0)={out['lvm_hybrid_commit_post_edit_em'] * 100:.1f}% "
        f"(F1={out['lvm_hybrid_commit_post_edit_f1'] * 100:.1f}%)"
    )
    return out


# ---------------------------------------------------------------------------
# Main CLI Entry Point
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Suite P2: Official MuSiQue-Full (2/3/4-Hop) Benchmark on UQA 0.7.0 + Gemma 4"
    )
    p.add_argument(
        "--data-path",
        type=Path,
        default=Path(os.environ.get("LVM_MUSIQUE_DATA", str(DEFAULT_DATA_PATH))),
    )
    p.add_argument("--download", action="store_true", help="Download MuSiQue-Full dev JSONL if missing")
    p.add_argument("--n-retrieval", type=int, default=600, help="Stratified questions for P2-A1 (600 rec / 1000 exp)")
    p.add_argument("--n-gen", type=int, default=200, help="Stratified questions for live P2-A2 (200 rec / 400 exp)")
    p.add_argument("--n-unans-train", type=int, default=160, help="Disjoint train pairs for P2-B verifier")
    p.add_argument("--n-unans-cal", type=int, default=60, help="Disjoint calibration pairs for P2-B verifier")
    p.add_argument("--n-unans-test", type=int, default=100, help="Disjoint test pairs for P2-B (100 rec / 150 exp)")
    p.add_argument("--n-commit", type=int, default=40, help="Dynamic COMMIT edit questions for P2-C (40 rec / 60 exp)")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--ret-cache", type=Path, default=None, help="Optional JSON cache for LLM-independent P2-A1")
    p.add_argument("--ckpt-records", type=Path, default=None, help="Optional JSONL checkpoint for P2-A2 resume")
    p.add_argument("--embed-cache", type=Path, default=None, help="Optional .pt cache for P2-B embeddings")
    p.add_argument("--gguf-path", type=str, default=None, help="Optional GGUF model path (overrides HF E2B)")
    p.add_argument("--only-parts", type=str, default="all", help="Comma-separated parts (all, p2_a2, p2_b, p2_c)")
    p.add_argument("--skip-gen", action="store_true", help="Run only P2-A1 UQA retrieval without loading LLM")
    p.add_argument(
        "--out", type=Path, default=os.environ.get("LVM_OUT_PATH"),
        help="Output JSON (defaults to a separate path for each reader)",
    )
    return p.parse_args()


def main() -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    args = parse_args()
    if args.skip_gen and args.out is None:
        args.out = DEFAULT_OUT_PATH
    t0 = time.perf_counter()

    all_pairs = ensure_musique_pairs(args.data_path, allow_download=args.download)
    ordered_pairs = stratified_interleave_musique(all_pairs, seed=args.seed)

    # Disjoint slice layout supporting nested N_gen=200 -> 400 and N_test=100 -> 150!
    p2b_start = max(args.n_gen, 400)
    need_total = max(
        args.n_retrieval,
        p2b_start + args.n_unans_train + args.n_unans_cal + args.n_unans_test,
    )
    need_total = min(need_total, len(ordered_pairs))

    pool_pairs = ordered_pairs[:need_total]
    ret_ans_rows = [p[0] for p in ordered_pairs[: args.n_retrieval]]
    gen_ans_rows = [p[0] for p in ordered_pairs[: args.n_gen]]
    tr_pairs = ordered_pairs[p2b_start : p2b_start + args.n_unans_train]
    cal_pairs = ordered_pairs[
        p2b_start + args.n_unans_train : p2b_start + args.n_unans_train + args.n_unans_cal
    ]
    te_pairs = ordered_pairs[
        p2b_start + args.n_unans_train + args.n_unans_cal :
        p2b_start + args.n_unans_train + args.n_unans_cal + args.n_unans_test
    ]

    print(
        f"Loaded MuSiQue-Full dev ({len(all_pairs)} pairs) | Pooling {len(pool_pairs)} pairs -> "
        f"P2-A1={len(ret_ans_rows)}q, P2-A2={len(gen_ans_rows)}q, "
        f"P2-B=(tr={len(tr_pairs)}p, cal={len(cal_pairs)}p, te={len(te_pairs)}p), P2-C={args.n_commit}q"
    )
    titles, bodies, key_to_id, edges = build_pooled_corpus_and_link_graph(pool_pairs)
    print(
        f"Pooled {len(titles)} unique real Wikipedia paragraphs + "
        f"{len(edges)} automatic title-mention directed edges (avg deg {len(edges) / max(len(titles), 1):.2f})"
    )

    payload: dict[str, Any] = {
        "benchmark": "MuSiQue-Full v1.0 dev (Suite P2)",
        "seed": int(args.seed),
        "config": {
            "n_pooled_pairs": len(pool_pairs),
            "n_unique_paragraphs": len(titles),
            "n_auto_link_edges_directed": len(edges),
            "n_retrieval": len(ret_ans_rows),
            "n_gen": len(gen_ans_rows),
            "n_unans_train_pairs": len(tr_pairs),
            "n_unans_cal_pairs": len(cal_pairs),
            "n_unans_test_pairs": len(te_pairs),
            "n_commit": int(args.n_commit),
        },
    }

    with UQABackend() as db:
        idx_s = populate_uqa_wiki_store(db, titles, bodies, edges)
        print(f"Indexed live UQA 0.7.0 corpus + Cypher graph in {idx_s:.2f}s")
        payload["uqa_index_time_s"] = float(idx_s)
        vm = LogitVM(db)

        ret_cache_p = args.ret_cache or (
            Path(os.environ["LVM_MUSIQUE_RET_CACHE"])
            if os.environ.get("LVM_MUSIQUE_RET_CACHE")
            else None
        )
        cache_sig = {
            "implementation": multihop_cache.implementation(__file__),
            "pool": multihop_cache.signature(*pool_pairs),
            "index": multihop_cache.signature(titles, bodies, sorted(edges)),
            "n_pooled": len(pool_pairs),
            "n_ret": len(ret_ans_rows),
            "n_docs": len(titles),
            "seed": int(args.seed),
        }
        p2_a1: dict[str, Any]
        cached_ret: dict[str, dict[str, Any]]
        if ret_cache_p is not None and ret_cache_p.exists():
            raw_rc = json.loads(ret_cache_p.read_text(encoding="utf-8"))
            if raw_rc.get("sig") == cache_sig:
                print(f"[P2-A1] Loaded exact UQA retrieval cache from {ret_cache_p}")
                p2_a1 = raw_rc["p2_a1"]
                cached_ret = raw_rc["cached_ret"]
            else:
                p2_a1, cached_ret = run_part_p2_a1_retrieval(
                    db, vm, ret_ans_rows, titles, bodies, key_to_id
                )
                ret_cache_p.parent.mkdir(parents=True, exist_ok=True)
                ret_cache_p.write_text(
                    json.dumps({"sig": cache_sig, "p2_a1": p2_a1, "cached_ret": cached_ret}),
                    encoding="utf-8",
                )
        else:
            p2_a1, cached_ret = run_part_p2_a1_retrieval(
                db, vm, ret_ans_rows, titles, bodies, key_to_id
            )
            if ret_cache_p is not None:
                ret_cache_p.parent.mkdir(parents=True, exist_ok=True)
                ret_cache_p.write_text(
                    json.dumps({"sig": cache_sig, "p2_a1": p2_a1, "cached_ret": cached_ret}),
                    encoding="utf-8",
                )
        payload["p2_a1_retrieval"] = p2_a1
        payload["retrieval_signature"] = cache_sig

        if not args.skip_gen:
            gguf_path = args.gguf_path or os.environ.get("LVM_GGUF_PATH")
            runner: Any
            if gguf_path:
                model_id = Path(gguf_path).name
                print(f"\nLoading GGUF Gemma 4 model for Suite P2: {model_id} ...")
                runner = LlamaCppLVMRunner.from_gguf(gguf_path, n_ctx=3584, n_batch=1792)
            else:
                model_id = os.environ.get("LVM_GEMMA4_MODEL", DEFAULT_GEMMA4_MODEL_ID)
                print(f"\nLoading HF Gemma 4 model for Suite P2: {model_id} ...")
                runner = HFLVMRunner.from_pretrained(model_id, local_files_only=True)

            payload["model_id"] = model_id
            payload["hidden_size"] = int(runner.hidden_size)
            payload["num_layers"] = int(runner.num_layers)
            print(f"Loaded model={model_id} (hidden={runner.hidden_size}, layers={runner.num_layers})")

            try:
                reader_sig = multihop_cache.reader_signature(
                    runner, gguf_path or model_id, "gguf" if gguf_path else "hf"
                )
                runner._multihop_reader_signature = reader_sig
                if args.out is None:
                    args.out = DEFAULT_OUT_PATH.with_suffix(f".{reader_sig[:12]}.json")
                generation_sig = multihop_cache.signature(
                    reader_sig, cache_sig, len(gen_ans_rows), cached_ret
                )
                payload["reader_signature"] = reader_sig
                payload["generation_signature"] = generation_sig
                payload["run_signature"] = multihop_cache.signature(generation_sig, payload["config"])
                parts = (
                    {"p2_a2", "p2_b", "p2_c"}
                    if args.only_parts.strip().lower() == "all"
                    else {s.strip().lower() for s in args.only_parts.split(",") if s.strip()}
                )
                if args.out.exists() and parts != {"p2_a2", "p2_b", "p2_c"}:
                    prev_payload = json.loads(args.out.read_text(encoding="utf-8"))
                    if prev_payload.get("run_signature") == payload["run_signature"]:
                        for prev_k in ("p2_a2_generation", "p2_b_answerability", "p2_c_commit_edits"):
                            if prev_k in prev_payload and not any(prev_k.startswith(p + "_") for p in parts):
                                payload[prev_k] = prev_payload[prev_k]

                ckpt_rec_p = args.ckpt_records or (
                    Path(os.environ["LVM_MUSIQUE_CKPT_RECORDS"])
                    if os.environ.get("LVM_MUSIQUE_CKPT_RECORDS")
                    else args.out.with_suffix(".p2a2_records.jsonl")
                )
                p2a2_records: list[dict[str, Any]] = []
                if "p2_a2" in parts:
                    p2_a2, p2a2_records = run_part_p2_a2_generation(
                        runner,
                        db,
                        vm,
                        gen_ans_rows,
                        titles,
                        bodies,
                        cached_ret,
                        ckpt_records_path=ckpt_rec_p,
                        generation_sig=generation_sig,
                    )
                    payload["p2_a2_generation"] = p2_a2
                    args.out.parent.mkdir(parents=True, exist_ok=True)
                    args.out.write_text(
                        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
                    )
                elif "p2_c" in parts:
                    p2a2_records = multihop_cache.commit_records(
                        ckpt_rec_p,
                        generation_sig,
                        [str(q["id"]) for q in gen_ans_rows if str(q["id"]) in cached_ret],
                        "p2_a2",
                    )

                if "p2_b" in parts:
                    emb_cache_env = os.environ.get("LVM_MUSIQUE_EMBED_CACHE")
                    emb_cache_p = args.embed_cache or (Path(emb_cache_env) if emb_cache_env else None)
                    p2_b = run_part_p2_b_musique_full_answerability(
                        runner,
                        db,
                        vm,
                        tr_pairs,
                        cal_pairs,
                        te_pairs,
                        titles,
                        bodies,
                        key_to_id,
                        edges=edges,
                        embed_cache_path=emb_cache_p,
                    )
                    payload["p2_b_answerability"] = p2_b
                    args.out.parent.mkdir(parents=True, exist_ok=True)
                    args.out.write_text(
                        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
                    )

                if "p2_c" in parts:
                    p2_c = run_part_p2_c_commit_edits(
                        runner,
                        db,
                        vm,
                        p2a2_records,
                        titles,
                        bodies,
                        n_commit=args.n_commit,
                    )
                    payload["p2_c_commit_edits"] = p2_c
            finally:
                if hasattr(runner, "close"):
                    runner.close()

    total_s = time.perf_counter() - t0
    payload["total_runtime_s"] = float(total_s)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n" + "=" * 78)
    print(f"Suite P2 (MuSiQue-Full) finished in {total_s:.1f}s -> saved to {args.out}")
    print("=" * 78)


if __name__ == "__main__":
    main()
