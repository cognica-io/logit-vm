# `logit-vm`

**Logit Virtual Machines: Deterministic Database Execution over Neural Natural Parameters**

> **Paper:** Jaepil Jeong (2026), *Logit Virtual Machines: Deterministic Database Execution over Neural Natural Parameters*, Zenodo. [[PDF](docs/papers/Logit_Virtual_Machines.pdf)] [[DOI: 10.5281/zenodo.25362991](https://doi.org/10.5281/zenodo.25362991)]

`logit-vm` is a strictly typed Python implementation of **Logit Virtual Machines (LVMs)** over the embedded multimodal [**UQA Engine**](https://github.com/cognica-io/uqa-engine) (`uqa`) and **PyTorch**, with native runners for **Gemma 4** (HuggingFace Transformers and native `llama.cpp` GGUF / Metal GPU) and OpenAI API evaluation harnesses.

---

## Overview

Conventional neural–database systems treat the database as an external tool connected through procedural RAG glue: a model emits text or vectors, application code queries a store, and retrieved passages are serialized back into prompts.

**Logit Virtual Machines** treat the database as a **deterministic virtual machine inside inference**:

1. **Typed Logit Algebra & Calibrated Execution:** Separates Boolean structural support (`Rel_bool`) from calibrated evidence (`Rel_ev`) over idempotent, sign-preserving **Max-Plus** semirings, with softmax-exact sparse baseline shifting relative to non-match evidence ($e_{\mathrm{null}}$), exact vs. $\varepsilon$-approximate index contracts (`DIFFERENCE` rejects approximate subtrahends), and sound signed top-1 pruning ($m > U_{\mathrm{comp}} + L_{y_1}$).
2. **Normalized `log_softmax` A\* Compilation:** Compiles neural hidden states into well-typed database programs using exact best-first A\* search with admissible prefix bounds and deterministic `NOOP HALT` fallback.
3. **2-Pass Count Prior & Witness Verification:** Pre-execution `SET_COUNT_PRIOR` binds typed extensive-vs-intensive `CountPrior` modes (`AUTO`, `EXACT`, `RATE`, `COLLECTION_CAL`, `CATALOG_FANOUT`, `BUCKET`, `PREVALENCE_BUCKET`) to explicit `CORPUS` / `FILTERED_SCOPE` populations (handling $\omega_{\mathrm{col}} < 1$ nonlinear relevance LLRs and empty/singleton/infeasible boundary contracts). Post-seek `< 0.1 ms` prompt-free `VERIFY_WITNESS` consumes zero-extra-scan `DiagBundle` features and gates **Answerability-Coupled Tempered PoE** with continuously gated outer correlation $\gamma(u) = \frac{1}{1 + u r}$ and deadzone ramp.
4. **Dual Grounding Channels (`ACCUM_TRIE` + `TypedKVRegister`):** `ACCUM_TRIE` compiles retrieved entities into a bounded finite-state prefix-trie transducer (`ARMED -> ACTIVE(u) -> CONSUMED`, immediate off-trie consumption, zero repetition loops, zero per-entity learned parameters) for post-`COMMIT` logit overrides, while epoch-versioned `TypedKVRegister` caches structured context for multi-record reasoning and deterministically invalidates on `COMMIT`.
5. **Zero-Database-Gradient Training & Autonomous `WRITE`/`COMMIT` RL:** Combines `stop_gradient` counterfactual residual training, exact **Implicit-Function-Theorem (IFT)** Newton count backpropagation (`ImplicitCountCalibrationFn`), and **Forked-VM Counterfactual RL** (`Det-CF-PG` & `Det-CF-NPG`) with Read-Before-Write FiLM probing and zero-metadata open-schema slot extraction.

---

## Core Architecture

| Component | Module | Key Primitives |
|---|---|---|
| Typed Log Semirings & Relations | `logit_vm.semiring` | `LogitRelation`, `DiagBundle` (7 scale-invariant diagnostics + `boundary_status`), `RelationKind`, `EvaluatorKind` (`EXACT` vs. `EPS_APPROX`), Max-Plus operators (`relation_union`, `relation_project`, `relation_traverse`, `relation_difference`) |
| Count-Constrained LLR Calibration & Epoch Stats | `logit_vm.calibration` | `fit_exponential_tilt_llr` (Safeguarded Newton + exact $\omega_{\mathrm{col}} < 1$ relevance LLR), `solve_count_constrained_newton`, `CountPrior`, `CountPriorMode`, `PopulationScope`, `AnswerabilityVerdict`, `compute_idf_coverage`, `calibrate_collection_ceiling`, `calibrate_verifier_platt`, `calibrate_deadzone_threshold`, `score_relation_llr`, `score_vector_tail_llr`, `pool_evidence`, `EpochStats` |
| Baseline-Shifted `ACCUM` & Prefix-Trie FST | `logit_vm.accum` | `accum_sparse`, `accum_canonical_vector`, `PrefixTrieACCUM` (`ARMED -> ACTIVE(u) -> CONSUMED` with off-trie termination), `SimpleTokenizer` |
| Tempered PoE Fusion & Sound Signed Pruning | `logit_vm.fusion` | `fuse_logits`, `mixture_prior_tempered_log_probs`, `fuse_logits_tempered_poe`, `answerability_deadzone_ramp`, `answerability_coupled_params`, `answerability_coupled_gamma` ($\gamma(u) = 1/(1+ur)$), `fuse_logits_answerability_coupled`, `can_prune_top1_signed`, `can_prune_top1_symmetric`, `can_prune_top1_nonnegative` |
| Typed ISA & Static Type Checker | `logit_vm.isa` | `Instruction` (incl. `SET_COUNT_PRIOR`, `VERIFY_WITNESS`), `Program`, `TypeContext`, `TypeChecker`, `WriteDelta` |
| Deterministic Small-Step VM & Epoch Cache | `logit_vm.vm` | `LogitVM`, `VMState` (CoW `.fork()`), `EpisodeCache` |
| Multimodal UQA Database Backend | `logit_vm.backend` | `UQABackend` (SQL, BM25 GIN + incremental DF, exact/HNSW vector search, Cypher graphs, atomic `COMMIT` advancing epoch $\tau$) |
| Normalized `log_softmax` A\* Compiler | `logit_vm.compiler` | `AStarCompiler`, `GreedyCompiler`, `FiniteStateGrammar`, `log_softmax_masked` |
| Counterfactual Training & Exact IFT Backprop | `logit_vm.training` | `CounterfactualResidualTrainer`, `ImplicitCountCalibrationFn`, `solve_count_calibration_implicit`, `implicit_count_posteriors`, `FactoredLogSoftmaxCompiler`, `StateConditionedSlotTrigger` |
| Autonomous Multi-Turn `WRITE`/`COMMIT` RL | `logit_vm.memory_rl` | `TransactionalWritePolicy` (RBW FiLM probing), `LiveUQAMemoryStore`, `FastTransactionalSnapshot`, `ReinforceBaselineTrainer`, `GRPOTrainer`, `ForkedCounterfactualRLTrainer` (`Det-CF-PG` & `Det-CF-NPG`) |
| Zero-Metadata Open-Schema Memory Agent | `logit_vm.slot_extraction` | `NeuralSpanSlotExtractor` (Path 1 `<1–2 ms` BIO+biaffine), `OpenSchemaSlotProposer` (Path 2 commit-free proposer), `CanonicalKeyResolver`, `AutonomousMemoryAgent`, `DirectLLMCRUDMemoryBaseline` |
| Gemma 4 / HuggingFace Runner | `logit_vm.hf` | `HFLVMRunner`, `HFTokenizerAdapter`, `PrefixTrieLogitsProcessor`, `CountPriorHead`, `IntensiveCountPriorHead`, `WitnessVerifier`, `TypedKVRegister`, `KVRegisterCache`, `HiddenStateSlotTrigger`, `MultiStepAttentionCompiler` |
| Native `llama.cpp` GGUF / Metal GPU Runner | `logit_vm.llama_cpp` | `LlamaCppLVMRunner`, `LlamaCppTokenizerAdapter`, native C bridge (`_llama_bridge.c`) for zero-copy 262K logits, multi-layer hidden states, and serialized KV snapshots |

---

## Benchmark Results

All local evaluations run on **UQA Engine v0.7.0** with compact 262K-vocab **Gemma 4** models—dense `google/gemma-4-E2B-it` (`bf16`) and 4B-active MoE `gemma-4-26B-A4B-it` (`UD-Q8_K_XL` via Metal GPU)—and `all-MiniLM-L6-v2` (384d) under a single global `evidence_scale = 1.0` with zero per-benchmark retuning. All 20 Gemma 4 and API suites below were rerun from scratch on the revised core with fresh caches; Suites A–F retain the original synthetic validation runs. API evaluations (`gpt-4o-2024-08-06`, `gpt-5.4`) benchmark the retrieval and memory construction layer, while direct logit (`ACCUM_TRIE`), witness-verifier, and `TypedKVRegister` interventions run on local models.

### 1. Controlled & Local Gemma 4 Suites (`examples/`)

| Suite | Focus | Key Result (`E2B` / `26B-A4B`) |
|---|---|---|
| **Suites A–F** | Algebra, signed pruning, correlated PoE, `ACCUM_TRIE`, A\*, epoch drift *(orig. synthetic)* | `100.0%` Max-Plus + baseline-shift acc (`0%` pruning violations, `0%` trie loops, `0.00%` A\* mismatch w/ `78.8%` prune, `159x` lower post-`COMMIT` Brier) |
| **Suite G & S1** | Live grounding, post-`COMMIT` override, 10K-doc multi-hop | `25/25 (100.0%)` over 10K FTS + 10K vectors (`1.40 ms` kNN) + 1,500+ Cypher nodes (`5.02 ms` 2h / `7.38 ms` 3h); `5/5` E2B `COMMIT` overrides (`41.40 -> 43.13 ms/tok`, `+4.2%` decode overhead) |
| **Suite S2** | 4-step 129-program Layer-Routed A\* compiler (0 gold traces) | `93.8%` unseen verb paraphrase, `81.2%` double-zero-shot compositional, **`90.1%` A\* node pruning in `0.04 ms`** |
| **Suite H** | Hybrid epoch-cached `TypedKVRegister + ACCUM_TRIE` | `6/6 (100%)` on E2B (**`7.12x` TTFT speedup**, `1,673.8 -> 235.1 ms`); **`10/10 (100%)`** end-to-end on 26B-A4B (`5.46 ms` KV clone) |
| **Suite G8 & G10** | 1-doc collision safety, multi-cardinality, OOD 75%-unanswerable | G8-A: `57/60 (95.0%)` E2B / **`58/60 (96.7%)`** 26B (`20/20` famous preserved, `0/20` decoy hallucinations); G8-B: `+0.9204` / **`+0.9233`** Top-10 Skill, **`16/16`** KV reasoning (26B); G8-C: **`1.0000`** OOD AUROC at **`0.112 ms`** (26B; E2B `0.7160` at `0.090 ms`) |
| **Suite G9** | Extensive-vs-intensive `CountPrior` & exact IFT backprop | `1.50e-11` IFT finite-difference parity; `0.0%` `COMMIT` count rot across 4x–10x live UQA growth (`1.05` ratio, `+0.8266` skill); `8/8` power-of-2 A\* Pool-BCE buckets |
| **Suite M1–M3** | Autonomous multi-turn `WRITE`/`COMMIT` RL & open-schema memory | M1/M2: `+4.40 ± 0.00` 3-seed Oracle return, `8/8` live dialogue on both scales; M3 (0% slot metadata): Path 1 `13/14` in-schema E2B (`0.90 ms`) / `14/14` 26B (`3.51 ms`); Path 2 `18/21 (85.7%)` E2B / **`21/21 (100.0%)`** 26B, both with `0` invalid/spurious writes |

### 2. Official Public Multi-Hop Benchmarks: HotpotQA (P1) & MuSiQue-Full (P2)

Zero oracle hints, running strictly on top of `src/logit_vm/` over pooled UQA Wikipedia corpora with automatic index-time title-mention Cypher links.

| Benchmark & Metric | `Gemma 4 E2B-it` | `Gemma 4 26B-A4B-it` | Notes |
|---|---:|---:|---|
| **HotpotQA (`9,796` docs) — Retrieval `Both@4` (`N=1,000`)** | `44.1% -> 71.6%` | `44.1% -> 71.6%` | **`+27.5 pp`** over 1-hop BM25 (`LSE 71.9%`, `Both@8 82.6%`) |
| **HotpotQA — Live QA EM / F1 (`N=500`, BM25 $\to$ LVM 2-Hop)** | `31.8/40.5 ->` **`41.0/53.0%`** | `42.4/51.7 ->` **`52.8/66.0%`** | **`+9.2–10.4 pp` EM / `+12.5–14.3 pp` F1** (`2.63x–3.19x` warm KV) |
| **HotpotQA — Hard-Distractor `VERIFY_WITNESS` AUROC (`N=100`)** | **`0.8784`** (`0.092 ms`) | **`0.8655`** (`0.190 ms`) | Beats `BM25 (0.706)` & `max_p_cond (0.858)` |
| **HotpotQA — Live `COMMIT` Edits (`N=60`, Unassisted KV $\to$ Ctrl Trie)** | `36.7% ->` **`91.7%` EM** | `51.7% ->` **`93.3%` EM** | `97.4%–98.0%` F1 (`60/60` epoch invalidations) |
| **MuSiQue-Full (`14,355` docs) — CoI `All@6` (`N=400`, BM25 `15.8%`)** | **`35.5%`** (`2.25x`) | **`53.8%`** (`3.41x`) | 26B: 2h `71.5%`, 3h `50.0%` (`5x`), 4h `15.0%` |
| **MuSiQue-Full — Live QA EM / F1 (`N=400`, BM25 $\to$ LVM CoI)** | `17.2/23.5 ->` **`20.5/28.7%`** | `21.5/28.5 ->` **`34.0/43.7%`** | **26B: `+12.5 pp` EM / `+15.2 pp` F1** (`3.14x–3.69x` warm KV) |
| **MuSiQue-Full — Official Paired Answerability (`150` pairs)** | `0.6760` (`GS-F1 10.5%`) | `0.6821` (`GS-F1 12.8%`) | Triples Group Sufficiency F1 vs. BM25 (`3.7%–4.1%`) |
| **MuSiQue-Full — Live `COMMIT` Edits (`N=60`, Unassisted KV $\to$ Ctrl Trie)** | `61.7% ->` **`95.0%` EM** | `58.3% ->` **`93.3%` EM** | `97.7%–98.2%` F1; **`100%` on 4-hop edits** |

*In Live `COMMIT` Edits (P1-C / P2-C), `Unassisted KV` measures post-`COMMIT` epoch invalidation + retrieval with zero target injection, while `Ctrl Trie` measures controlled `ACCUM_TRIE` logit-override fidelity when the updated target value is supplied to `PrefixTrieACCUM` at unified `scale=1.0`.*

### 3. Official Public Long-Term Conversational Memory: LongMemEval-S (Suite P3, Full `500/500`)

Evaluated over all `500` ~115K-token user histories (`470` answerable + `30` official `_abs`), `0%` oracle hints. Multimodal `SCORE_TEXT + SCORE_VECTOR + POOL_EVIDENCE` (`3.2 ms/query`) reaches `Sess R@5 94.8%`, `R@10 97.9%`, `NDCG@5 92.5%`, and `Ex@10 90.2%`.

| LongMemEval-S Setting (Full `500/500`) | `Gemma 4 E2B` | **`Gemma 4 26B-A4B`** *(Local, `$0` QA)* | `GPT-4o` *(API)* | **`GPT-5.4`** *(API)* |
|---|---:|---:|---:|---:|
| **P3-A2 (`0` Ingest):** `BM25 Cold RAG` | `30.0%` (`56.8%` Orc) | `38.6%` (`48.0%` Orc) | `42.4%` (`50.6%` Orc) | — |
| **P3-A2 (`0` Ingest):** `LVM Text + CoI` (`vec=OFF`) | `51.4%` (`97.3%` Orc) | **`70.6%`** (`87.8%` Orc) | `71.4%` (`85.2%` Orc) | — |
| **P3-A2 (`0` Ingest):** **LVM Hybrid (`vec=ON` / +CoI)** | **`52.6%`** (`99.6%` Orc) | `69.6%` (`86.6%` Orc) | **`73.4%`** (`87.6%` Orc) | — |
| **P3-A2:** Truncated Gold Oracle / Warm KV Reuse | `52.8%` / **`7.25x`** | `80.4%` / **`3.89x`** | `83.8%` / — | — |
| **P3-A3 (`4.1-mini` Ingest):** Distilled Facts-Only (`Top-30`) | — | `77.8%` (`SS-A 35.7%`) | `73.0%` (`SS-A 35.7%`) | `79.6%` (`SS-A 39.3%`) |
| **P3-A3 (`4.1-mini` Ingest):** **Dual-Layer Hybrid (`28` + `5` raw)** | — | **`86.4%`** (**`94.5%` Orc**) | **`83.6%`** (**`95.0%` Orc**) | **`87.6%`** (**`95.0%` Orc**) |
| **P3-A3:** Untruncated Gold Oracle *(Official `gpt-4o` Judge)* | — | `91.4%` (`SS-A 94.6%`, `Multi 83.5%`) | `88.0%` (`SS-A 98.2%`, `KU 93.1%`) | `92.2%` (`SS-U 100.0%`, `SS-P 100.0%`) |
| **P3-C (`N=60`):** Unassisted `COMMIT` (`Stale -> KV-Only [vec=ON]`, `0%` hint) | `10.0% ->` **`71.7%`** | `13.3% ->` **`95.0%`** | — | — |
| **P3-C (`N=60`):** Controlled `ACCUM_TRIE` Override *(supplied target $\le 48$ chars)* | **`95.0%`** | **`100.0%`** | — | — |

*In P3-A2, `LVM Hybrid` shows the higher of 0-hop / +CoI (`52.6%` / `52.0%` E2B; `67.8%` / `69.6%` 26B-A4B; `73.4%` / `73.2%` GPT-4o); on 26B-A4B raw, `Text + CoI` (`70.6%`) is highest. In P3-A3, all three readers (`Gemma 4 26B-A4B-it`, `gpt-4o-2024-08-06`, and `gpt-5.4`) reuse the identical cached `111,093`-fact ledger (`18,464` deduplicated sessions, `~0.033 USD/user` one-time ingestion, `26.9–28.1 ms/q` dual-table retrieval, `94.0%` Top-30 session coverage) with model-scoped checkpoints and are graded by the exact official `gpt-4o-2024-08-06` judge (`evaluate_qa.py`). In P3-C, `Unassisted COMMIT` uses zero target injection (pure epoch invalidation + UQA retrieval; `vec=OFF` achieves `70.0%` E2B / `93.3%` 26B-A4B), while `Controlled ACCUM_TRIE Override` isolates logit-level generation override fidelity when a concise updated target value (`<= 48` chars, excluding `yes`/`no`; `54/60` edits) is supplied directly to `PrefixTrieACCUM`.*

---

## Installation

```bash
pip install -e ".[hf,dev]"
```

## Quickstart

Run the worked multi-hop example directly on embedded `uqa`:

```bash
python3 examples/worked_example_uqa.py
```

### Scoring graph paths

`Instruction.score_graph("ev", "nodes", gamma=2.0)` assigns a Boolean result
from `TRAVERSE` a gain of 2.0 per reachable node (default 1.0). It preserves
existing evidence. This form also accepts a previously materialized relation.

To score paths while traversing, provide a graph and an edge label. For example,
given a frontier of node names in `companies`, this instruction follows two
directed links and uses the sum of the signed edge logits along each path.

```python
Instruction.score_graph(
    "owners", "companies", graph="kg", edge_label="OWNED_BY",
    weight_field="llr", hops=2, mode=SemiringMode.MAX_PLUS,
)
```

The highest-scoring path wins at each destination, including parallel edges.
Use `DISJOINT_LSE` only for mutually exclusive paths. Each edge of the specified
label must have a finite numeric weight when `weight_field` is set. Weighted
paths start at the frontier score (zero for Boolean inputs). Without weights,
a Boolean frontier receives the gain once. Zero hops scores the frontier itself.
An optional `ceiling` caps the final scores (including `e_null`).

For scored documents, `PROJECT`, `TRAVERSE` and `SCORE_GRAPH` track the source
document along each winning path. If only the second-ranked document reaches
the answer, `VERIFY_WITNESS` uses that document's ID and diagnostics. The
original text ranking still determines its margin. When a `DISJOINT_LSE`
result combines multiple source documents, or the new witness can no longer
be read at the scoring epoch, the path score is preserved and the default
verifier abstains (`pi_ans=0`, `witness_id=None`).

### Execution and storage

- `eval_cached` accepts read-only programs. Use `eval` for `WRITE` or `COMMIT`.
  Each cached decode gets an independent trie cursor. Manually supplied
  `LOGIT` registers declare `logit_kind="count_prior"` or `"verdict"`.
- On disk, `UQABackend(path)` reserves `__logit_vm_catalog_v1` for the schema,
  epoch, registered fanouts and a copy of document vectors for witness lookup.
  Legacy stores recover table names and documents. The first write creates
  the catalog. Earlier epochs, FTS field lists and witness vectors cannot be
  reconstructed from legacy metadata.
- In the open-schema JSON format, setting a property to `null` targets only
  that property. A whole-entity retraction uses `"attribute": "*", "value": null`.

### Local model suites

Run local **Gemma 4 + UQA 0.7.0** suites:

```bash
# Suites G1–G7 (grounding, COMMIT override, mid-gen trigger, closed-loop, abstention, latency)
python3 examples/gemma4_uqa_experiment.py

# Suites H1–H3 & S1–S2 (Hybrid KV+Trie, 10K-doc multi-hop, 4-step 129-program A* compiler)
python3 examples/gemma4_hybrid_and_scale_experiment.py

# Suite G8 (1-doc collisions at N=10,000, multi-cardinality R_q*, 75%-unanswerable OOD)
python3 examples/gemma4_v3_nonidentifiability_experiment.py

# Suite G9 (beta_q-cancellation vs. A* Pool-BCE, 10x COMMIT extensivity, exact IFT training)
python3 examples/gemma4_v3_count_prior_and_ift_experiment.py

# Suite M1–M2 (Autonomous multi-turn WRITE/COMMIT RL via Det-CF-NPG) & M3 (open-schema memory)
python3 examples/gemma4_v3_autonomous_write_rl_experiment.py
python3 examples/gemma4_v3_open_schema_memory_experiment.py

# Cross-scale 26B-A4B MoE via native libllama GGUF / Metal GPU
LVM_GGUF_PATH=/path/to/gemma-4-26B-A4B-it-UD-Q8_K_XL.gguf python3 examples/gemma4_26b_core_and_hybrid_experiment.py
```

## Reproducing Public Benchmarks (`benchmarks/`)

Downloaded datasets and caches live under the gitignored `.benchmarks/` directory.
HotpotQA and MuSiQue generation outputs now include a reader hash by default.
Explicit output paths still work. Run A2 before a standalone part C with the
same model, data and generation settings. Results from incompatible or unsigned
checkpoints may require recomputation. For LongMemEval distillation, regenerate
legacy CoI files with the OpenAI benchmark before supplying them as inputs.

```bash
# Suite P1: Official HotpotQA dev_distractor_v1
python3 benchmarks/hotpotqa_uqa_benchmark.py --download --n-retrieval 1000 --n-gen 500 --n-commit 60
LVM_GGUF_PATH=/path/to/gemma-4-26B-A4B-it-UD-Q8_K_XL.gguf \
  python3 benchmarks/hotpotqa_uqa_benchmark.py --n-retrieval 1000 --n-gen 500 --n-commit 60

# Suite P2: Official MuSiQue-Full v1.0 dev (2/3/4-hop)
python3 benchmarks/musique_uqa_benchmark.py --download --n-retrieval 1000 --n-gen 400 --n-unans-test 150 --n-commit 60
python3 benchmarks/musique_uqa_benchmark.py --gguf-path /path/to/gemma-4-26B-A4B-it-UD-Q8_K_XL.gguf \
  --n-retrieval 1000 --n-gen 400 --n-unans-test 150 --n-commit 60

# Suite P3: Official LongMemEval-S (500/500)
python3 benchmarks/longmemeval_uqa_benchmark.py --download --skip-gen
python3 benchmarks/longmemeval_uqa_benchmark.py --n-gen 500 --n-commit 60 \
  --judge-gguf /path/to/gemma-4-26B-A4B-it-UD-Q8_K_XL.gguf
python3 benchmarks/longmemeval_uqa_benchmark.py --gguf-path /path/to/gemma-4-26B-A4B-it-UD-Q8_K_XL.gguf \
  --n-gen 500 --n-commit 60

# Suite P3 API Extension (gpt-4o raw) & P3-A3 Dual-Layer Offline Distillation (gpt-4o / gpt-5.4 / local 26B-A4B)
# Note: default --out and JSONL checkpoints auto-scope per QA/judge model with strict provenance checks.
OPENAI_API_KEY=... python3 benchmarks/longmemeval_openai_benchmark.py \
  --model gpt-4o-2024-08-06 --judge-model gpt-4o-2024-08-06 --n-gen 500 --workers 16

OPENAI_API_KEY=... python3 benchmarks/longmemeval_distilled_benchmark.py \
  --coi-subq-cache .benchmarks/results/longmemeval_openai_gpt-4o-2024-08-06__judge_gpt-4o-2024-08-06_results.coi_subqueries.json \
  --coi-ret-cache .benchmarks/results/longmemeval_openai_gpt-4o-2024-08-06__judge_gpt-4o-2024-08-06_results.coi_retrieval.json \
  --n-gen 500 --ingest-workers 48 --qa-workers 16

OPENAI_API_KEY=... python3 benchmarks/longmemeval_distilled_benchmark.py \
  --coi-subq-cache .benchmarks/results/longmemeval_openai_gpt-4o-2024-08-06__judge_gpt-4o-2024-08-06_results.coi_subqueries.json \
  --coi-ret-cache .benchmarks/results/longmemeval_openai_gpt-4o-2024-08-06__judge_gpt-4o-2024-08-06_results.coi_retrieval.json \
  --qa-model gpt-5.4 --judge-model gpt-4o-2024-08-06 --n-gen 500 --max-tokens 512 --qa-workers 16

OPENAI_API_KEY=... python3 benchmarks/longmemeval_distilled_benchmark.py \
  --coi-subq-cache .benchmarks/results/longmemeval_openai_gpt-4o-2024-08-06__judge_gpt-4o-2024-08-06_results.coi_subqueries.json \
  --coi-ret-cache .benchmarks/results/longmemeval_openai_gpt-4o-2024-08-06__judge_gpt-4o-2024-08-06_results.coi_retrieval.json \
  --qa-gguf /path/to/gemma-4-26B-A4B-it-UD-Q8_K_XL.gguf --judge-model gpt-4o-2024-08-06 --n-gen 500 --max-tokens 256
```

## Testing & Verification

```bash
pytest -v
mypy src
ruff check src tests examples benchmarks
```

## Citation

If you use this software or refer to this work, please cite the accompanying paper (also provided in [CITATION.cff](CITATION.cff)):

```bibtex
@misc{jeong2026logitvm,
  author       = {Jeong, Jaepil},
  title        = {Logit Virtual Machines: Deterministic Database Execution over Neural Natural Parameters},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25362991},
  url          = {https://doi.org/10.5281/zenodo.25362991}
}
```

## License

`logit-vm` is licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)**. See [LICENSE](LICENSE) for the full license text.

Copyright (c) 2023-2026 Cognica, Inc.
