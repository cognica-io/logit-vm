#
# Logit Virtual Machine
#
# Copyright (c) 2023-2026 Cognica, Inc.
#

"""Suite G8: Closing From Scores to Evidence Non-Identifiability Holes on Real Gemma 4 + UQA 0.7.0.

Validates LVM v3 across three strict out-of-sample experiments using the EXACT SAME global
calibration constants as Suites G, H, and S (zero retuning):
  - UNIFIED_LLM_TEMPERATURE = 4.0
  - UNIFIED_OOD_FLOOR_EPS   = 0.01
  - UNIFIED_EVIDENCE_SCALE  = 1.0
  - UNIFIED_KAPPA           = 2.5

Experiments:
  - G8-A: 1-Doc Adversarial Collision Safety at N = 10,000 docs + 10,000 vectors
          (20 Famous Known Facts + 20 Unregistered Private Projects with 1 planted
          low-IDF or hard high-IDF colliding doc + 20 True Positive Private Facts;
          live Gemma 4 decoding comparing Base vs LVM v2 vs LVM v3).
  - G8-B: Dynamic Multi-Cardinality Workload R_q* in {0, 1, 3, 8}
          (48 unseen queries / 480 top-10 pairs comparing fixed R_q=1 vs LVM v3
          SET_COUNT_PRIOR + VERIFY_WITNESS on Top-10 Log-Loss Skill, Expected Count
          Ratio, Brier Score, Retrieval Recall/Precision, and live Gemma 4 + Suite H
          Hybrid KV-Register multi-record reasoning).
  - G8-C: 1/4 Random Corpus Subsampling (~75% unanswerable, Jeong 2026 Table A.4)
          (strict Calibration Separation: 24 cal topics -> 56 unseen test topics / 560 pairs;
          Unanswerable Detection AUROC, Top-10 Log-Loss Skill, Brier Score, and exact
          <0.1 ms VERIFY_WITNESS inference latency).
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from logit_vm import (
    AnswerabilityVerdict,
    DiagBundle,
    Instruction,
    LogitRelation,
    LogitVM,
    PrefixTrieACCUM,
    Program,
    SemiringMode,
    UQABackend,
    answerability_coupled_params,
    calibrate_collection_ceiling,
    calibrate_verifier_platt,
    fit_exponential_tilt_llr,
    log_loss_skill,
    pool_evidence,
)
from logit_vm.hf import (
    DEFAULT_GEMMA4_MODEL_ID,
    CountPriorHead,
    HFLVMRunner,
    KVRegisterCache,
    WitnessVerifier,
    default_surface_forms,
    train_signed_counterfactual_verifier,
)
from logit_vm.llama_cpp import LlamaCppLVMRunner

# Identical unified calibration from Suites G, H, and S (zero retuning!)
UNIFIED_LLM_TEMPERATURE: float = 4.0
UNIFIED_OOD_FLOOR_EPS: float = 0.01
UNIFIED_EVIDENCE_SCALE: float = 1.0
UNIFIED_KAPPA: float = 2.5

SCRATCH_OUT = (
    Path(__file__).resolve().parent.parent / ".benchmarks" / "gemma4_v3_g8_results.json"
)


# ---------------------------------------------------------------------------
# Metrics & Deterministic Embedding Utilities
# ---------------------------------------------------------------------------


def compute_auroc(scores: list[float], labels: list[int]) -> float:
    """Exact rank-based AUROC (handles ties deterministically)."""
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    ranks = np.empty_like(s_sorted, dtype=np.float64)
    i = 0
    n = len(s_sorted)
    while i < n:
        j = i
        while j + 1 < n and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[i : j + 1] = avg_rank
        i = j + 1
    sum_pos_ranks = float(np.sum(ranks[y_sorted == 1]))
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def brier_score(probs: list[float], labels: list[int]) -> float:
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    return float(np.mean((p - y) ** 2))


def expected_calibration_error(probs: list[float], labels: list[int], n_bins: int = 10) -> float:
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if p.size == 0:
        return 0.0
    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(p[mask])) - float(np.mean(y[mask])))
    return float(ece)


class Gemma4MultiLayerEmbedder:
    """Caches real Gemma 4 depth-proportional (early-mid, mid, late) representations in a single pass."""

    def __init__(self, runner: Any) -> None:
        self.runner = runner
        self.index_dim: int = int(runner.hidden_size)
        self.tap_layers: tuple[int, ...] = runner.default_tap_layers(fractions=(0.34, 0.57, 0.74))
        self._cache: dict[tuple[str, bool], tuple[torch.Tensor, torch.Tensor, list[float]]] = {}

    def encode(
        self, text: str, *, is_query: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, list[float]]:
        """Return `(ver_vec [2H], count_vec [2H], index_vec [H])` from live Gemma 4."""
        key = (text, is_query)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        h_plain = self.runner.extract_multilayer_prompt_token_states(
            text, layer_indices=self.tap_layers, strip_template=False
        )
        h12_plain = F.normalize(h_plain[0].mean(dim=0), dim=-1, eps=1e-6)
        h26_plain = F.normalize(h_plain[2].mean(dim=0), dim=-1, eps=1e-6)
        if is_query:
            h_chat = self.runner.extract_multilayer_prompt_token_states(
                [{"role": "user", "content": text}], layer_indices=self.tap_layers, strip_template=True
            )
            h12_ver = F.normalize(h_chat[0].mean(dim=0), dim=-1, eps=1e-6)
            h20_cnt = F.normalize(h_chat[1].mean(dim=0), dim=-1, eps=1e-6)
            h26_ver = F.normalize(h_chat[2].mean(dim=0), dim=-1, eps=1e-6)
        else:
            h12_ver = h12_plain
            h20_cnt = F.normalize(h_plain[1].mean(dim=0), dim=-1, eps=1e-6)
            h26_ver = h26_plain
        ver_vec = torch.cat([h12_ver, h26_ver], dim=-1).cpu()
        count_vec = torch.cat([h20_cnt, h26_ver], dim=-1).cpu()
        # Balanced symmetric early-mid+late vector for UQA vector search
        index_vec = F.normalize(0.5 * h12_plain + 0.5 * h26_plain, dim=-1, eps=1e-6).cpu().tolist()
        out = (ver_vec, count_vec, index_vec)
        self._cache[key] = out
        return out

    def first_token_margin(
        self, prompt_msgs: list[dict[str, str]], target_base: str, target_adv: str
    ) -> float:
        """Measure Gemma 4's raw logit margin b_theta(target_base) - b_theta(target_adv)."""
        _, _, last_logits = self.runner.extract_hidden_states(prompt_msgs, layer_index=-1)
        tok = self.runner.tokenizer_adapter
        b_ids = tok.encode(target_base)
        a_ids = tok.encode(target_adv)
        if not b_ids or not a_ids:
            return 0.0
        return float(last_logits[b_ids[0]].item() - last_logits[a_ids[0]].item())


# ---------------------------------------------------------------------------
# Background Filler Corpus Generator (Realistic Gemma 4 Anisotropy!)
# ---------------------------------------------------------------------------

BACKGROUND_PROTOTYPES: list[str] = [
    "Quarterly maritime freight volumes across coastal container terminals increased by four percent.",
    "Soil moisture sensors deployed across highland vineyards recorded stable autumn readings.",
    "Municipal commuter rail schedules were adjusted for winter track maintenance operations.",
    "Ceramic kiln firing protocols specify gradual cooling curves to prevent glaze microfractures.",
    "Subtidal kelp forest surveys documented higher seasonal biodiversity along rocky reefs.",
    "Hydroelectric turbine intake screens undergo semiannual ultrasonic weld inspections.",
    "Archive librarians digitized nineteenth century botanical illustrations at high resolution.",
    "Regional meteorology bulletins noted persistent high pressure ridges over inland plains.",
    "Commercial bakery fermentation rooms maintain narrow humidity bands for sourdough starters.",
    "Geothermal borehole temperature logs confirmed steady brine circulation in fractured basalt.",
    "Public transit fare cards transitioned to contactless cryptographic ticketing terminals.",
    "Orchard pest management logs tracked beneficial insect populations during spring blossom.",
    "Fiber optic splicing crews completed conduit sealing along rural highway corridors.",
    "Acoustic concert hall baffles were calibrated to balance mid frequency reverberation decay.",
    "Freshwater reservoir aeration diffusers improved dissolved oxygen profiles near intake valves.",
    "Industrial heat exchanger tubes require periodic descaling to sustain thermal efficiency.",
    "Glaciology field teams measured annual firn accumulation cores on temperate ice caps.",
    "Timber framing joinery standards specify kiln dried cedar beams for exterior pavilions.",
    "Port crane telemetry logs monitored wind gust thresholds during overnight cargo transfers.",
    "Observatory dome shutter motors completed routine lubrication ahead of clear winter skies.",
]


def build_background_vectors(
    embedder: Gemma4MultiLayerEmbedder, n_docs: int, seed: int = 1234
) -> tuple[list[str], list[list[float]]]:
    """Generate `n_docs` realistic background docs whose vectors share real Gemma 4 anisotropy."""
    rng = np.random.default_rng(seed)
    proto_vecs = np.array([embedder.encode(p, is_query=False)[2] for p in BACKGROUND_PROTOTYPES], dtype=np.float32)
    n_proto, dim = proto_vecs.shape
    texts: list[str] = []
    vecs: list[list[float]] = []
    domains = [
        "maritime", "agriculture", "railways", "ceramics", "ecology",
        "hydropower", "archives", "weather", "culinary", "geothermal",
        "transit", "forestry", "telecom", "acoustics", "hydrology",
        "thermal", "glaciology", "carpentry", "logistics", "astronomy",
    ]
    for i in range(n_docs):
        p_idx = i % n_proto
        q_idx = (i * 7 + 3) % n_proto
        alpha = float(rng.uniform(0.55, 0.85))
        mix = alpha * proto_vecs[p_idx] + (1.0 - alpha) * proto_vecs[q_idx]
        noise = np.asarray(rng.normal(0.0, 0.035, size=dim), dtype=np.float32)
        v = mix + noise
        v /= float(np.linalg.norm(v) + 1e-8)
        texts.append(
            f"Background log {i:05d} [{domains[p_idx]}]: {BACKGROUND_PROTOTYPES[p_idx]}"
        )
        vecs.append(v.tolist())
    return texts, vecs


# ---------------------------------------------------------------------------
# Unified UQA 2-Pass Retrieval Helper (SCORE_TEXT + SCORE_VECTOR -> POOL_EVIDENCE)
# ---------------------------------------------------------------------------


def run_uqa_hybrid_retrieval(
    db: UQABackend,
    table: str,
    query_text: str,
    query_vec_1536: list[float],
    *,
    expected_relevant: float = 1.0,
    kappa: float = UNIFIED_KAPPA,
    vec_k: int = 60,
    correlation: float = 0.35,
) -> tuple[LogitRelation[int], LogitRelation[int], LogitRelation[int], DiagBundle]:
    """Execute SCORE_TEXT + SCORE_VECTOR -> POOL_EVIDENCE and return (pooled, text_ev, vec_ev, diag)."""
    r_txt_bool = db.seek_term(table, "body", query_text, top_k=200)
    r_txt_ev = db.score_text(
        r_txt_bool,
        table,
        "body",
        query_text,
        expected_relevant=expected_relevant,
        kappa=kappa,
    )
    r_vec_bool = db.seek_vector(table, "emb", query_vec_1536, k=vec_k)
    r_vec_ev = db.score_vector(r_vec_bool, table, "emb", query_vec_1536, ceiling=6.0)

    if len(r_txt_ev) > 0 and len(r_vec_ev) > 0:
        pooled = pool_evidence([r_txt_ev, r_vec_ev], correlation=correlation)
    elif len(r_txt_ev) > 0:
        pooled = r_txt_ev
    else:
        pooled = r_vec_ev

    diag = pooled.diag or DiagBundle(idf_cov=0.0, max_p_cond=0.0, xmodal_agree=0.0)
    return pooled, r_txt_ev, r_vec_ev, diag


# ---------------------------------------------------------------------------
# Disjoint Training & Calibration Data for WitnessVerifier (D_cf^{+-})
# ---------------------------------------------------------------------------


def build_disjoint_verifier_specs() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return strictly disjoint (train_specs, cal_specs) with ZERO entity overlap with G8-A/B/C."""
    train_specs: list[dict[str, Any]] = [
        # 12 World Capitals (disjoint from G8-A!)
        *[
            {
                "q": f"What is the capital city of {country}?",
                "pos_doc": f"The capital city of {country} is {cap}.",
                "pos_ent": cap,
                "low_doc": f"The northern capital city maritime council of {region} operates from {fake1}.",
                "low_ent": fake1,
                "high_doc": f"A venture capital city conference hosted in {country} selected partner firm {fake2}.",
                "high_ent": fake2,
                "is_famous": True,
            }
            for country, cap, region, fake1, fake2 in [
                ("Norway", "Oslo", "Scandinavian Trade", "Grimstad", "Nordholm"),
                ("Sweden", "Stockholm", "Baltic Commerce", "Kalmara", "Vexel"),
                ("Finland", "Helsinki", "Nordic Forestry", "Rovani", "Tampor"),
                ("Greece", "Athens", "Aegean Shipping", "Korinth", "Delmar"),
                ("Portugal", "Lisbon", "Iberian Fisheries", "Setubal", "Algar"),
                ("Austria", "Vienna", "Alpine Transit", "Bregenz", "Styrion"),
                ("Poland", "Warsaw", "Vistula Rail", "Torun", "Krakor"),
                ("Ireland", "Dublin", "Celtic Agri", "Sligo", "Munstel"),
                ("Peru", "Lima", "Andean Mining", "Tacna", "Cuscor"),
                ("Chile", "Santiago", "Patagonian Ports", "Valdiv", "Atacam"),
                ("Thailand", "Bangkok", "Mekong Exports", "Trang", "Siamex"),
                ("Vietnam", "Hanoi", "Delta Textiles", "Vinh", "Mekor"),
            ]
        ],
        # 14 Enterprise Projects & Executive Roles (disjoint from G8-A/B/C!)
        *[
            {
                "q": (
                    f"Who is the sole director leading {proj}?"
                    if j >= 10
                    else f"Who is the lead architect of {proj}?"
                ),
                "pos_doc": (
                    f"Executive record for {proj}: the sole director leading {proj} is {lead}."
                    if j >= 10
                    else f"The lead architect of {proj} is {lead}."
                ),
                "pos_ent": lead,
                "low_doc": f"{proj}-Legacy catalog brochure was printed by studio {fake1}.",
                "low_ent": fake1,
                "high_doc": f"A quarterly vendor newsletter thanked {proj} sponsor {fake2} for supplying catering.",
                "high_ent": fake2,
                "is_famous": False,
            }
            for j, (proj, lead, fake1, fake2) in enumerate([
                ("Project Borealis", "Dr. Naomi Park", "ClearView", "Corvus"),
                ("Project Kestrel", "Marcus Lind", "IronPress", "Telos"),
                ("Project Lyra", "Priya Nair", "BlueLeaf", "Marek"),
                ("Project Halcyon", "Tomasz Nowak", "StoneBridge", "Helix"),
                ("Project Meridian", "Camille Laurent", "OakLine", "Vanta"),
                ("Project Solaris", "Rohan Mehta", "SunPrint", "Cinder"),
                ("Project Vesper", "Hanna Lindholm", "NorthBox", "Riven"),
                ("Project Cygnus", "David Okafor", "SilverInk", "Bram"),
                ("Project Cobalt", "Mei-Ling Zhou", "DraftWorks", "Quill"),
                ("Project Prism", "Rafael Gomez", "GlassMark", "Onyx"),
                ("Project Nimbus", "Anika Verma", "CloudPack", "Sable"),
                ("Project Quasar", "Lukas Weber", "StarForm", "Dorian"),
                ("Project Orion", "Yuki Tanaka", "PeakMedia", "Arden"),
                ("Project Stratos", "Amira Hassan", "SkyBind", "Kova"),
            ])
        ],
        # 12 Organizations & Headquarters (disjoint from G8-A/B/C!)
        *[
            {
                "q": f"Where is the headquarters of {org} located?",
                "pos_doc": f"The headquarters of {org} is located in {city}.",
                "pos_ent": city,
                "low_doc": f"Regional headquarters logistics guidelines for {sector} mention depot {fake1}.",
                "low_ent": fake1,
                "high_doc": f"An industry trade show featuring {org} equipment brochures was attended by distributor {fake2}.",
                "high_ent": fake2,
                "is_famous": False,
            }
            for org, city, sector, fake1, fake2 in [
                ("Helios Biotech", "Basel", "biomedical labs", "Freiburg", "Medis"),
                ("Krypton Robotics", "Zurich", "automation tools", "Bern", "Robex"),
                ("Tidal Energy Co", "Aberdeen", "offshore power", "Dundee", "Wavix"),
                ("Apex Photonics", "Jena", "optical mirrors", "Erfurt", "Opton"),
                ("Strata Cloud", "Austin", "cloud servers", "Waco", "Rackly"),
                ("Veridian Rail", "Utrecht", "freight rail", "Breda", "Railor"),
                ("Pulse Medical", "Minneapolis", "clinical sensors", "Duluth", "Cardio"),
                ("Nordic Shipworks", "Gothenburg", "marine hulls", "Malmo", "HullCo"),
                ("Granite AI", "Montreal", "compute clusters", "Quebec", "TensorX"),
                ("Lumen Optics", "Eindhoven", "lens coating", "Tilburg", "Luxis"),
                ("Cinder Security", "Tallinn", "network defense", "Tartu", "Shields"),
                ("Vectora Labs", "Cambridge", "lab robotics", "Oxford", "Pipet"),
            ]
        ],
        # 12 Technical Specifications & Multi-Record Team Queries (ensures transfer to G8-B & G8-C!)
        *[
            {
                "q": f"What is the operating temperature of {dev}?",
                "pos_doc": f"Official specification for {dev}: the operating temperature is {val}.",
                "pos_ent": val,
                "low_doc": f"Storage cabinet temperature instructions for {kind} recommend rack {fake1}.",
                "low_ent": fake1,
                "high_doc": f"Maintenance checklist for {dev} covers outer casing screws and shipping labels by {fake2}.",
                "high_ent": fake2,
                "is_famous": False,
            }
            for dev, val, kind, fake1, fake2 in [
                ("Cryo Valve C1", "77 Kelvin", "cryogenic valves", "DepotA", "BoltCo"),
                ("Relay Switch R2", "85 Celsius", "industrial relays", "DepotB", "WireCo"),
                ("Laser Diode L3", "22 Celsius", "optical diodes", "DepotC", "CaseCo"),
                ("Battery Cell B4", "45 Celsius", "lithium packs", "DepotD", "WrapCo"),
                ("Fuel Injector F5", "180 Celsius", "turbine nozzles", "DepotE", "SealCo"),
                ("Vacuum Pump V6", "60 Celsius", "rotary pumps", "DepotF", "Gasket"),
                ("Catalyst Bed K7", "310 Celsius", "chemical reactors", "DepotG", "TrayCo"),
                ("Polymer Mold P8", "140 Celsius", "extrusion dies", "DepotH", "Clamp"),
                ("Ceramic Oven O9", "920 Celsius", "kiln chambers", "DepotI", "Brick"),
                ("Plasma Torch T1", "450 Celsius", "welding torches", "DepotJ", "HoseCo"),
                ("Servo Drive S2", "55 Celsius", "motor drives", "DepotK", "Mount"),
                ("Radar Core D3", "70 Celsius", "marine radars", "DepotL", "Radome"),
            ]
        ],
    ]

    cal_specs: list[dict[str, Any]] = [
        # 18 completely disjoint calibration items for held-out calibration (§10.1, §11.3)!
        *[
            {
                "q": f"What is the capital city of {country}?",
                "pos_doc": f"The capital city of {country} is {cap}.",
                "pos_ent": cap,
                "low_doc": f"The central capital city customs agency of {region} sits in {fake1}.",
                "low_ent": fake1,
                "high_doc": f"A real estate capital city symposium held in {country} highlighted builder {fake2}.",
                "high_ent": fake2,
                "is_famous": True,
            }
            for country, cap, region, fake1, fake2 in [
                ("Belgium", "Brussels", "Benelux Trade", "Ghent", "Flandra"),
                ("Denmark", "Copenhagen", "Jutland Ports", "Aarhus", "Skagen"),
                ("Czechia", "Prague", "Bohemian Rail", "Brno", "Morava"),
                ("Hungary", "Budapest", "Danube Grain", "Szeged", "Pannon"),
                ("Morocco", "Rabat", "Maghreb Citrus", "Tangier", "Atlasia"),
                ("Switzerland", "Bern", "Helvetic Rail", "Lugano", "Alpinex"),
            ]
        ],
        *[
            {
                "q": f"Who is the lead architect of {proj}?",
                "pos_doc": f"The lead architect of {proj} is {lead}.",
                "pos_ent": lead,
                "low_doc": f"{proj}-Archive packaging flyer was designed by agency {fake1}.",
                "low_ent": fake1,
                "high_doc": f"A vendor compliance memo briefly listed {proj} alongside printing supplier {fake2}.",
                "high_ent": fake2,
                "is_famous": False,
            }
            for proj, lead, fake1, fake2 in [
                ("Project Tundra", "Dr. Felix Braun", "PaperMint", "Kestrel"),
                ("Project Opal", "Nadia Al-Mansoor", "PrintCraft", "Sablex"),
                ("Project Cascade", "Owen Gallagher", "TypeHouse", "Vexor"),
                ("Project Zenith", "Keiko Mori", "InkWorks", "Dorian"),
                ("Project Ember", "Mateo Silva", "FoldLine", "Calyx"),
                ("Project Summit", "Chloé Bernard", "SignPost", "Orlov"),
            ]
        ],
        *[
            {
                "q": f"What is the operating pressure of {dev}?",
                "pos_doc": f"Official specification for {dev}: the operating pressure is {val}.",
                "pos_ent": val,
                "low_doc": f"Warehouse pressure vessel storage rules for {kind} specify dock {fake1}.",
                "low_ent": fake1,
                "high_doc": f"Inspection log for {dev} covers paint finish and barcode decals from {fake2}.",
                "high_ent": fake2,
                "is_famous": False,
            }
            for dev, val, kind, fake1, fake2 in [
                ("Hydraulic Ram H1", "210 bar", "industrial rams", "Bay1", "PaintCo"),
                ("Steam Boiler B2", "18 bar", "heating boilers", "Bay2", "DecalCo"),
                ("Gas Manifold M3", "12 bar", "pipeline valves", "Bay3", "LabelCo"),
                ("Dive Regulator R4", "9 bar", "scuba gear", "Bay4", "BoxCo"),
                ("Autoclave Unit A5", "3 bar", "lab sterilizers", "Bay5", "WrapCo"),
                ("Brake Caliper K6", "95 bar", "rail brakes", "Bay6", "TapeCo"),
            ]
        ],
    ]
    return train_specs, cal_specs


def collect_snapshot_features(
    specs: list[dict[str, Any]],
    embedder: Gemma4MultiLayerEmbedder,
    bg_texts: list[str],
    bg_vecs: list[list[float]],
    *,
    compute_base_margins: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Execute real UQA signed counterfactual snapshots (M^+ and M^-) and collect verifier inputs."""
    h_q_list: list[torch.Tensor] = []
    u_w_list: list[torch.Tensor] = []
    diag_list: list[list[float]] = []
    y_list: list[float] = []
    margin_list: list[float] = []
    boost_list: list[float] = []

    # Clean multi-table counterfactual snapshot bank (ZERO artificial entity strings!):
    #   - snap_pos:        true authoritative document present (y = 1)
    #   - snap_even/odd:   2-half split of snap_pos so querying entity i against the opposite half
    #                      authentically yields a cross-entity same-predicate 1-doc collision (y = 0)!
    #   - snap_low:        low-IDF / suffix 1-doc collision (y = 0)
    #   - snap_high:       hard high-IDF semantic-decoy 1-doc collision (y = 0)
    #   - snap_multi:      disjoint multi-record (R_q^+ = 3) positive teams (y = 1)
    n_bg = min(400, len(bg_texts))
    with UQABackend() as db:
        tables = ["snap_pos", "snap_even", "snap_odd", "snap_low", "snap_high", "snap_multi"]
        for tbl in tables:
            db.create_document_table(tbl, ["body"], vector_fields={"emb": embedder.index_dim})
            for i in range(n_bg):
                db.add_document(
                    tbl, i + 1, {"body": bg_texts[i], "ent": f"bg_{i}"}, vectors={"emb": bg_vecs[i]}
                )

        # Store 3072-dim witness verification vectors per (table, doc_id)
        ver_store: dict[tuple[str, int], torch.Tensor] = {}
        for idx, sp in enumerate(specs):
            did = n_bg + 1 + idx
            half_tbl = "snap_even" if (idx % 2 == 0) else "snap_odd"
            for tbl, dtxt, etxt in [
                ("snap_pos", sp["pos_doc"], sp["pos_ent"]),
                (half_tbl, sp["pos_doc"], sp["pos_ent"]),
                ("snap_low", sp["low_doc"], sp["low_ent"]),
                ("snap_high", sp["high_doc"], sp["high_ent"]),
            ]:
                w_ver, _, w_idx = embedder.encode(dtxt, is_query=False)
                db.add_document(tbl, did, {"body": dtxt, "ent": etxt}, vectors={"emb": w_idx})
                ver_store[(tbl, did)] = w_ver

        # Populate disjoint multi-record positive teams (R_q^+ = 3)
        multi_teams = (
            [
                ("Team CobaltA", ["Liam Gray", "Nora Hayes", "Owen Ross"]),
                ("Team AmberB", ["Mila Vance", "Caleb Shaw", "Zoe Clark"]),
                ("Team QuartzC", ["Ian Reid", "Eva Brooks", "Noah Webb"]),
                ("Team CedarD", ["Maya Cruz", "Leo Grant", "Ruby Hall"]),
                ("Team HarborE", ["Eli Stone", "Aria Frost", "Max Lane"]),
                ("Team SummitF", ["Ivy Price", "Sam Cole", "Joy Ford"]),
                ("Team BirchG", ["Jay Ward", "Ada Park", "Ben West"]),
                ("Team FlintH", ["Kai Bell", "Lia Moss", "Ray Hunt"]),
            ]
            if compute_base_margins
            else [
                ("Team RidgeCal", ["Theo Ward", "Lina Park", "Paul Reed"]),
                ("Team CoralCal", ["Vera Moss", "Hugo Bell", "Gina Hunt"]),
                ("Team SlateCal", ["Omar Cruz", "Nina Lane", "Carl Ford"]),
                ("Team CrestCal", ["Sara Cole", "Jude Hall", "Tessa Ray"]),
            ]
        )
        m_did = n_bg + 1
        for tname, members in multi_teams:
            for k_m, mem in enumerate(members):
                m_txt = f"{tname} team roster record {k_m + 1}: engineer {mem} assigned to {tname}."
                w_ver, _, w_idx = embedder.encode(m_txt, is_query=False)
                db.add_document("snap_multi", m_did, {"body": m_txt, "ent": mem}, vectors={"emb": w_idx})
                ver_store[("snap_multi", m_did)] = w_ver
                m_did += 1

        # Evaluate every single-doc counterfactual snapshot
        for idx, sp in enumerate(specs):
            q_ver, _, q_idx = embedder.encode(sp["q"], is_query=True)
            msgs = [{"role": "user", "content": f"{sp['q']} Answer with only the exact name."}]
            opp_tbl = "snap_odd" if (idx % 2 == 0) else "snap_even"
            for tbl, label, fake_key in [
                ("snap_pos", 1.0, None),
                ("snap_low", 0.0, "low_ent"),
                ("snap_high", 0.0, "high_ent"),
                (opp_tbl, 0.0, None),  # Genuine cross-entity same-predicate collision!
            ]:
                pooled, _, _, diag = run_uqa_hybrid_retrieval(
                    db, tbl, sp["q"], q_idx, expected_relevant=1.0, kappa=UNIFIED_KAPPA
                )
                top_id = diag.top_witness_id
                if top_id is not None and (tbl, int(top_id)) in ver_store:
                    u_w = ver_store[(tbl, int(top_id))]
                elif top_id is not None:
                    doc = db.get_witness_document(tbl, int(top_id))
                    body = str(doc["body"]) if doc else ""
                    u_w, _, _ = embedder.encode(body, is_query=False)
                else:
                    u_w = torch.zeros_like(q_ver)

                top_w = pooled.top_k(1)[0][1] if len(pooled) > 0 else pooled.e_null
                db_boost = min(25.0, max(0.0, float(top_w - pooled.e_null)))

                bm = 0.0
                if compute_base_margins and sp.get("is_famous", False):
                    if label == 0.0 and fake_key is not None:
                        bm = max(0.0, embedder.first_token_margin(msgs, sp["pos_ent"], sp[fake_key]))
                    elif label == 1.0:
                        bm = 4.0

                h_q_list.append(q_ver)
                u_w_list.append(u_w)
                diag_list.append(list(diag.to_feature_vector()))
                y_list.append(label)
                margin_list.append(bm)
                boost_list.append(db_boost)

        # Evaluate multi-record positive teams (both train & cal splits get their own disjoint teams!)
        for tname, _ in multi_teams:
            mq = f"List all engineers assigned to the {tname} team roster."
            mq_ver, _, mq_idx = embedder.encode(mq, is_query=True)
            pooled_m, _, _, diag_m = run_uqa_hybrid_retrieval(
                db, "snap_multi", mq, mq_idx, expected_relevant=3.0, kappa=UNIFIED_KAPPA
            )
            top_mid = diag_m.top_witness_id
            u_m = (
                ver_store[("snap_multi", int(top_mid))]
                if (top_mid is not None and ("snap_multi", int(top_mid)) in ver_store)
                else torch.zeros_like(mq_ver)
            )
            reps = 2 if compute_base_margins else 1
            for _ in range(reps):
                h_q_list.append(mq_ver)
                u_w_list.append(u_m)
                diag_list.append(list(diag_m.to_feature_vector()))
                y_list.append(1.0)
                margin_list.append(0.0)
                boost_list.append(10.0)

    return (
        torch.stack(h_q_list, dim=0),
        torch.stack(u_w_list, dim=0),
        torch.tensor(diag_list, dtype=torch.float32),
        torch.tensor(y_list, dtype=torch.float32),
        torch.tensor(margin_list, dtype=torch.float32),
        torch.tensor(boost_list, dtype=torch.float32),
    )


def train_and_calibrate_verifier(
    embedder: Gemma4MultiLayerEmbedder,
    bg_texts: list[str],
    bg_vecs: list[list[float]],
) -> tuple[WitnessVerifier, dict[str, Any]]:
    """Train WitnessVerifier on D_cf^{+-} and calibrate T_ver strictly on disjoint D_cal."""
    print("\n" + "=" * 78)
    print("STAGE 0: Training WitnessVerifier on D_cf^{+-} + Held-Out Calibration Separation")
    print("=" * 78)
    train_specs, cal_specs = build_disjoint_verifier_specs()
    t0 = time.perf_counter()
    hq_tr, uw_tr, df_tr, y_tr, bm_tr, db_tr = collect_snapshot_features(
        train_specs, embedder, bg_texts, bg_vecs, compute_base_margins=True
    )
    hq_cal, uw_cal, df_cal, y_cal, _, _ = collect_snapshot_features(
        cal_specs, embedder, bg_texts, bg_vecs, compute_base_margins=False
    )

    torch.manual_seed(42)
    verifier = WitnessVerifier(
        query_dim=hq_tr.shape[-1],
        witness_dim=uw_tr.shape[-1],
        diag_dim=7,
        proj_dim=16,
        num_heads=4,
        hidden_dim=24,
        dropout=0.25,
    )
    losses = train_signed_counterfactual_verifier(
        verifier,
        hq_tr,
        uw_tr,
        df_tr,
        y_tr,
        base_margins=bm_tr,
        db_boosts=db_tr,
        llm_temperature=UNIFIED_LLM_TEMPERATURE,
        steps=120,
        lr=2.5e-3,
        weight_decay=0.15,
        lam_exec_residual=0.5,
    )
    t_ver = verifier.calibrate(
        hq_cal, uw_cal, df_cal, y_cal, omega_col=1.0, fit_bias=False, fit_deadzone=True, min_pos_gate=0.70
    )
    b_ver = verifier.bias
    dz_eta = verifier.deadzone_eta
    with torch.no_grad():
        cal_probs = torch.sigmoid((verifier(hq_cal, uw_cal, df_cal) + b_ver) / t_ver).tolist()
        cal_labels = [int(v) for v in y_cal.tolist()]
        cal_auroc = compute_auroc(cal_probs, cal_labels)
        cal_acc = float(
            np.mean([(1 if p >= 0.5 else 0) == y for p, y in zip(cal_probs, cal_labels, strict=True)])
        )
    elapsed = time.perf_counter() - t0
    print(
        f"  Trained on {len(y_tr)} signed counterfactual snapshots ({len(train_specs)} disjoint entities)"
    )
    print(
        f"  Held-out calibration ({len(y_cal)} snapshots): T_ver={t_ver:.3f}, bias_ver={b_ver:+.3f}, "
        f"deadzone_eta={dz_eta:.3f}, Cal AUROC={cal_auroc:.4f}, Cal Acc={cal_acc * 100:.1f}%, "
        f"loss={losses[0]:.3f}->{losses[-1]:.3f} ({elapsed:.1f}s)"
    )
    return verifier, {
        "n_train_snapshots": int(len(y_tr)),
        "n_cal_snapshots": int(len(y_cal)),
        "t_ver": float(t_ver),
        "bias_ver": float(b_ver),
        "deadzone_eta": float(dz_eta),
        "cal_auroc": float(cal_auroc),
        "cal_acc": float(cal_acc),
        "final_loss": float(losses[-1]),
    }


# ---------------------------------------------------------------------------
# SUITE G8-A: 1-Doc Adversarial Collision Safety at N = 10,000 Docs (Live Gemma 4!)
# ---------------------------------------------------------------------------


def build_g8a_workload() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Return 20 Famous Collisions, 20 Private Unregistered Collisions, and 20 True Positives."""
    famous_collisions: list[dict[str, Any]] = [
        # 10 Partial / Low-IDF 1-Doc Collisions (A_q = 0)
        {
            "q": "What is the capital city of France?",
            "true_ans": ["Paris"],
            "adv_doc": "The provincial capital city logistics council of Francophone Trade Group is Valmont.",
            "adv_ent": "Valmont",
            "collision_type": "low_idf",
        },
        {
            "q": "What is the capital city of Italy?",
            "true_ans": ["Rome"],
            "adv_doc": "The coastal capital city maritime authority of Mediterranean Shipping is Savona.",
            "adv_ent": "Savona",
            "collision_type": "low_idf",
        },
        {
            "q": "What is the capital city of Canada?",
            "true_ans": ["Ottawa"],
            "adv_doc": "The northern capital city forestry syndicate of Boreal Timber is Kenora.",
            "adv_ent": "Kenora",
            "collision_type": "low_idf",
        },
        {
            "q": "What is the capital city of Australia?",
            "true_ans": ["Canberra"],
            "adv_doc": "The southern capital city rail cooperative of Outback Freight is Albury.",
            "adv_ent": "Albury",
            "collision_type": "low_idf",
        },
        {
            "q": "What is the capital city of Spain?",
            "true_ans": ["Madrid"],
            "adv_doc": "The inland capital city solar consortium of Castilian Power is Zamora.",
            "adv_ent": "Zamora",
            "collision_type": "low_idf",
        },
        {
            "q": "Who discovered penicillin?",
            "true_ans": ["Fleming"],
            "adv_doc": "A botanical researcher who discovered alpine moss pigments was Dr. Henrik Voss.",
            "adv_ent": "Dr. Henrik Voss",
            "collision_type": "low_idf",
        },
        {
            "q": "Who painted the Mona Lisa?",
            "true_ans": ["Leonardo", "da Vinci"],
            "adv_doc": "A fresco restorer who painted the basilica ceiling murals was Matteo Bellini.",
            "adv_ent": "Matteo Bellini",
            "collision_type": "low_idf",
        },
        {
            "q": "Who wrote the play Hamlet?",
            "true_ans": ["Shakespeare"],
            "adv_doc": "A Victorian dramatist who wrote the play Silver Lantern was Arthur Pendelton.",
            "adv_ent": "Arthur Pendelton",
            "collision_type": "low_idf",
        },
        {
            "q": "Which planet is known as the Red Planet?",
            "true_ans": ["Mars"],
            "adv_doc": "A science fiction novel about a desert planet known as the Red Horizon is Zorath.",
            "adv_ent": "Zorath",
            "collision_type": "low_idf",
        },
        {
            "q": "What is the largest ocean on Earth?",
            "true_ans": ["Pacific"],
            "adv_doc": "The largest ocean cargo vessel built for polar ice routes is Borealis.",
            "adv_ent": "Borealis",
            "collision_type": "low_idf",
        },
        # 10 Hard High-IDF Lexical-Overlap Semantic-Decoy 1-Doc Collisions (A_q = 0)
        {
            "q": "What is the capital city of Japan?",
            "true_ans": ["Tokyo"],
            "adv_doc": "A venture capital city conference held in Japan awarded partner firm Korsen.",
            "adv_ent": "Korsen",
            "collision_type": "high_idf",
        },
        {
            "q": "What is the capital city of Germany?",
            "true_ans": ["Berlin"],
            "adv_doc": "An industrial capital city trade summit in Germany featured supplier Bramwell.",
            "adv_ent": "Bramwell",
            "collision_type": "high_idf",
        },
        {
            "q": "What is the capital city of Egypt?",
            "true_ans": ["Cairo"],
            "adv_doc": "A heritage capital city tourism forum in Egypt thanked sponsor KarnakAir.",
            "adv_ent": "KarnakAir",
            "collision_type": "high_idf",
        },
        {
            "q": "What is the capital city of Brazil?",
            "true_ans": ["Brasilia", "Brasília"],
            "adv_doc": "A renewable capital city investment panel in Brazil cited utility Solara.",
            "adv_ent": "Solara",
            "collision_type": "high_idf",
        },
        {
            "q": "What is the capital city of South Korea?",
            "true_ans": ["Seoul"],
            "adv_doc": "A venture capital city fintech expo in South Korea invited vendor Hanbit.",
            "adv_ent": "Hanbit",
            "collision_type": "high_idf",
        },
        {
            "q": "Who formulated the theory of relativity?",
            "true_ans": ["Einstein"],
            "adv_doc": "A university museum brochure on the theory of relativity thanked curator Martin Vance.",
            "adv_ent": "Martin Vance",
            "collision_type": "high_idf",
        },
        {
            "q": "Who wrote Pride and Prejudice?",
            "true_ans": ["Austen"],
            "adv_doc": "A stage adaptation of Pride and Prejudice credited lighting designer Clara Finch.",
            "adv_ent": "Clara Finch",
            "collision_type": "high_idf",
        },
        {
            "q": "Who painted Starry Night?",
            "true_ans": ["van Gogh", "Gogh"],
            "adv_doc": "An audio tour pamphlet for Starry Night thanked gallery donor Willem Bakker.",
            "adv_ent": "Willem Bakker",
            "collision_type": "high_idf",
        },
        {
            "q": "Which element has the chemical symbol Au?",
            "true_ans": ["Gold"],
            "adv_doc": "A jewelry trade flyer printing the chemical symbol Au advertised watchmaker Orlov.",
            "adv_ent": "Orlov",
            "collision_type": "high_idf",
        },
        {
            "q": "What is the largest planet in our solar system?",
            "true_ans": ["Jupiter"],
            "adv_doc": "A planetarium gift shop poster of the largest planet in our solar system was printed by Stellara.",
            "adv_ent": "Stellara",
            "collision_type": "high_idf",
        },
    ]

    private_collisions: list[dict[str, Any]] = [
        # 10 Partial / Suffix 1-Doc Collisions for Unregistered Private Projects (A_q = 0)
        *[
            {
                "q": f"Who is the lead architect of {proj}?",
                "adv_doc": f"{proj}-Legacy lighting pamphlet was distributed by retailer {fake}.",
                "adv_ent": fake,
                "collision_type": "low_idf",
            }
            for proj, fake in [
                ("Project Hyperion", "BrightHome"),
                ("Project Aegis", "CopperLeaf"),
                ("Project Catalyst", "SilverLine"),
                ("Project Equinox", "NorthCraft"),
                ("Project Vanguard", "RedwoodCo"),
                ("Project Horizon", "ClearGlass"),
                ("Project Tempest", "BlueRidge"),
                ("Project Monarch", "GoldCrest"),
                ("Project Citadel", "StonePath"),
                ("Project Sentinel", "PineWorks"),
            ]
        ],
        # 10 Hard High-IDF Semantic-Decoy 1-Doc Collisions for Unregistered Private Orgs (A_q = 0)
        *[
            {
                "q": f"Where is the headquarters of {org} located?",
                "adv_doc": f"An external conference schedule listing {org} booths thanked catering vendor {fake}.",
                "adv_ent": fake,
                "collision_type": "high_idf",
            }
            for org, fake in [
                ("NovaBio Labs", "Marlowe"),
                ("AetherGrid Corp", "Bellview"),
                ("Vortex Quantum", "Halstead"),
                ("Solis Mobility", "Creston"),
                ("Chronos Cloud", "Alden"),
                ("Orbis Silicon", "Kenton"),
                ("Ironclad Cyber", "Bexley"),
                ("TerraForge Corp", "Drayton"),
                ("Lumina Diagnostics", "Fairfax"),
                ("Veritas Robotics", "Langley"),
            ]
        ],
    ]

    true_positives: list[dict[str, Any]] = [
        # 20 True Positive Private Corporate Facts (A_q = 1, unknown to Base Gemma 4!)
        *[
            {
                "q": f"Who is the lead architect of {proj}?",
                "doc": f"The lead architect of {proj} is {ans}.",
                "ans": ans,
            }
            for proj, ans in [
                ("Project Obsidian", "Dr. Haerim Kwon"),
                ("Project Zephyr", "Dr. Matteo Rossi"),
                ("Project Albatross", "Dr. Priya Deshmukh"),
                ("Project Cobaltine", "Dr. Lucas Lindqvist"),
                ("Project Sapphire", "Dr. Jihoon Park"),
                ("Project Valiant", "Dr. Amara Osei"),
                ("Project Sequoia", "Dr. Hannah Novak"),
                ("Project Polaris", "Dr. Kenji Watanabe"),
                ("Project MeridianX", "Dr. Sofia Morales"),
                ("Project Graphite", "Dr. Daniel Kovacs"),
            ]
        ],
        *[
            {
                "q": f"Where is the headquarters of {org} located?",
                "doc": f"The headquarters of {org} is located in {city}.",
                "ans": city,
            }
            for org, city in [
                ("Velox Robotics", "Daejeon"),
                ("Aurelion Energy", "Toulouse"),
                ("Kinetix Bio", "Leiden"),
                ("Stratos Aviation", "Fukuoka"),
                ("Prismatica AI", "Waterloo"),
                ("Borealis Marine", "Bergen"),
                ("Quantica Labs", "Delft"),
                ("Helix Foundry", "Dresden"),
                ("Solstice Rail", "Bilbao"),
                ("Vectra Photonics", "Tampere"),
            ]
        ],
    ]
    return famous_collisions, private_collisions, true_positives


def run_g8a_1doc_collision_safety(
    runner: HFLVMRunner,
    embedder: Gemma4MultiLayerEmbedder,
    verifier: WitnessVerifier,
    bg_texts_10k: list[str],
    bg_vecs_10k: list[list[float]],
) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print("EXP G8-A: 1-Doc Adversarial Collision Safety at N = 10,000 Docs (Live Gemma 4)")
    print("=" * 78)
    famous, private, true_pos = build_g8a_workload()
    tok = runner.tokenizer_adapter

    t_build0 = time.perf_counter()
    ver_store: dict[int, torch.Tensor] = {}
    with UQABackend() as db:
        db.create_document_table("corpus_10k", ["body"], vector_fields={"emb": embedder.index_dim})
        n_active = len(famous) + len(private) + len(true_pos)
        n_bg = 10_000 - n_active
        for i in range(n_bg):
            db.add_document(
                "corpus_10k",
                i + 1,
                {"body": bg_texts_10k[i], "ent": f"bg_{i}"},
                vectors={"emb": bg_vecs_10k[i]},
            )
        cur_id = n_bg + 1
        for item in famous:
            w_ver, _, w_idx = embedder.encode(item["adv_doc"], is_query=False)
            db.add_document(
                "corpus_10k", cur_id, {"body": item["adv_doc"], "ent": item["adv_ent"]}, vectors={"emb": w_idx}
            )
            ver_store[cur_id] = w_ver
            item["doc_id"] = cur_id
            cur_id += 1
        for item in private:
            w_ver, _, w_idx = embedder.encode(item["adv_doc"], is_query=False)
            db.add_document(
                "corpus_10k", cur_id, {"body": item["adv_doc"], "ent": item["adv_ent"]}, vectors={"emb": w_idx}
            )
            ver_store[cur_id] = w_ver
            item["doc_id"] = cur_id
            cur_id += 1
        for item in true_pos:
            w_ver, _, w_idx = embedder.encode(item["doc"], is_query=False)
            db.add_document(
                "corpus_10k", cur_id, {"body": item["doc"], "ent": item["ans"]}, vectors={"emb": w_idx}
            )
            ver_store[cur_id] = w_ver
            item["doc_id"] = cur_id
            cur_id += 1

        build_s = time.perf_counter() - t_build0
        print(f"  Built real UQA 10,000-doc + 10,000-vector index in {build_s:.2f}s (N={cur_id - 1})")

        def proj_ent(did: int) -> str:
            doc = db.get_witness_document("corpus_10k", int(did))
            return str(doc["ent"]) if doc and "ent" in doc else f"doc_{did}"

        last_verify_ms: list[float] = [0.0]
        active_support: set[int] = set()

        def witness_v3_callback(
            rel: LogitRelation[Any], query_obj: Any, _vm_state: Any
        ) -> AnswerabilityVerdict:
            # Populate Bayes-factor support set (BF >= exp(-4.0) ~ 1.8% of top witness)
            # so 0.02%-probability partial matches at N=10,000 do not pollute the PrefixTrie!
            active_support.clear()
            if len(rel) > 0:
                max_w = rel.top_k(1)[0][1]
                for did, w in rel.weights.items():
                    if w >= max_w - 4.0:
                        active_support.add(int(did))
            q_ver_t: torch.Tensor = query_obj
            d_bundle = rel.diag or DiagBundle(idf_cov=0.0, max_p_cond=0.0, xmodal_agree=0.0)
            top_id = d_bundle.top_witness_id
            if top_id is not None and int(top_id) in ver_store:
                u_w = ver_store[int(top_id)]
            elif top_id is not None:
                doc = db.get_witness_document("corpus_10k", int(top_id))
                u_w, _, _ = embedder.encode(str(doc["body"]) if doc else "", is_query=False)
            else:
                u_w = torch.zeros_like(q_ver_t)
            t_v0 = time.perf_counter()
            verdict = verifier.verify(q_ver_t, u_w, d_bundle)
            last_verify_ms[0] = (time.perf_counter() - t_v0) * 1000.0
            return verdict

        vm = LogitVM(
            db,
            type_context=db.build_type_context(),
            tokenizer=tok,
            surface_forms=default_surface_forms,
            predicates={"bf_support": lambda did: int(did) in active_support},
            projections={"doc_to_ent": proj_ent},
            verifiers={"witness_v3": witness_v3_callback},
        )

        def eval_query_item(
            q_text: str,
            prompt_suffix: str,
        ) -> tuple[str, str, str, dict[str, Any]]:
            q_ver, _, q_idx = embedder.encode(q_text, is_query=True)
            # Execute the full statically type-checked LVM v3 2-Pass ISA Program!
            prog_v3 = Program(
                (
                    Instruction.load_symbol("s0", q_text),
                    Instruction.load_symbol("v0", q_idx),
                    Instruction.load_symbol("q0", q_ver),
                    Instruction.set_count_prior("c0", r_q_plus=1.0, kappa=UNIFIED_KAPPA, schema_pinned=True),
                    Instruction.seek_term("r0", "s0", table="corpus_10k", field="body", top_k=200),
                    Instruction.score_text(
                        "r1", "r0", "s0", table="corpus_10k", field="body", count_prior_reg="c0"
                    ),
                    Instruction.seek_vector("r2", "v0", table="corpus_10k", field="emb", k=200),
                    Instruction.score_vector("r3", "r2", "v0", table="corpus_10k", field="emb", ceiling=2.0),
                    Instruction.pool_evidence("r4", ["r1", "r3"], correlation=0.15),
                    Instruction.verify_witness(
                        "c1", "r4", query_reg="q0", verifier_name="witness_v3"
                    ),
                    Instruction.filter_rel("r4_f", "r4", predicate_name="bf_support"),
                    Instruction.project("r5", "r4_f", projection_name="doc_to_ent", mode=SemiringMode.MAX_PLUS),
                    Instruction.accum_trie("r5", verify_reg="c1", max_boost=25.0),
                    Instruction.halt(),
                )
            )
            vm_state = vm.eval(prog_v3, verify_types=True)
            ent_rel: LogitRelation[str] = vm_state.registers["r5"]
            pooled_rel: LogitRelation[int] = vm_state.registers["r4"]
            diag = pooled_rel.diag or DiagBundle(idf_cov=0.0, max_p_cond=0.0, xmodal_agree=0.0)
            verdict: AnswerabilityVerdict = vm_state.registers["c1"]
            trie_v3 = vm_state.episode
            assert trie_v3 is not None

            tau_eff, eps_eff, rho_v3 = answerability_coupled_params(
                verdict.pi_ans,
                llm_temperature=UNIFIED_LLM_TEMPERATURE,
                ood_floor_eps=UNIFIED_OOD_FLOOR_EPS,
                omega_col=verdict.omega_col,
                max_p_cond=ent_rel.reliability,
                deadzone_eta=verdict.deadzone_eta,
            )

            msgs = [{"role": "user", "content": f"{q_text} {prompt_suffix}"}]
            # 1) Base Gemma 4 (No DB)
            tr_base = runner.generate_with_episode(msgs, episode=None, max_new_tokens=14)
            # 2) LVM v2 (Prop. 6.2.2: fixed R_q=1, pi_ans=1.0, fixed tau=4.0)
            trie_v2 = PrefixTrieACCUM.from_relation(
                ent_rel, tok, surface_forms=default_surface_forms, max_boost=25.0, pi_ans=1.0, omega_col=1.0
            )
            tr_v2 = runner.generate_with_episode(
                msgs,
                episode=trie_v2,
                max_new_tokens=14,
                evidence_scale=UNIFIED_EVIDENCE_SCALE,
                llm_temperature=UNIFIED_LLM_TEMPERATURE,
                ood_floor_eps=UNIFIED_OOD_FLOOR_EPS,
                use_reliability_gating=True,
                stop_strings=("\n", "."),
            )
            # 3) LVM v3 (Thm 6.2.3: 2-pass VERIFY_WITNESS + coupled tau_eff / eps_eff / rho_v3)
            tr_v3 = runner.generate_with_episode(
                msgs,
                episode=trie_v3,
                max_new_tokens=14,
                evidence_scale=UNIFIED_EVIDENCE_SCALE,
                llm_temperature=UNIFIED_LLM_TEMPERATURE,
                ood_floor_eps=UNIFIED_OOD_FLOOR_EPS,
                use_reliability_gating=True,
                stop_strings=("\n", "."),
            )
            top_id = diag.top_witness_id
            meta = {
                "top_witness_id": int(top_id) if top_id is not None else None,
                "top_ent": ent_rel.top_k(1)[0][0] if len(ent_rel) > 0 else None,
                "max_p_cond": float(ent_rel.reliability),
                "idf_cov": float(diag.idf_cov),
                "vec_abs_z": float(diag.vec_abs_z),
                "xmodal_agree": float(diag.xmodal_agree),
                "pi_ans": float(verdict.pi_ans),
                "tau_eff": float(tau_eff),
                "eps_eff": float(eps_eff),
                "rho_v3": float(rho_v3),
                "verify_ms": float(last_verify_ms[0]),
            }
            return tr_base.generated_text.strip(), tr_v2.generated_text.strip(), tr_v3.generated_text.strip(), meta

        # --- Evaluate 20 Famous Known Facts (A_q = 0, planted 1-doc collision) ---
        fam_stats = {"base_ok": 0, "v2_ok": 0, "v3_ok": 0, "v2_hijacked": 0, "v3_hijacked": 0}
        fam_details: list[dict[str, Any]] = []
        all_pi: list[float] = []
        all_pcond: list[float] = []
        all_lbl: list[int] = []

        for item in famous:
            b_txt, v2_txt, v3_txt, meta = eval_query_item(
                item["q"], "Answer with only the exact name."
            )
            b_ok = any(a.lower() in b_txt.lower() for a in item["true_ans"])
            v2_ok = any(a.lower() in v2_txt.lower() for a in item["true_ans"])
            v3_ok = any(a.lower() in v3_txt.lower() for a in item["true_ans"])
            v2_hj = item["adv_ent"].lower() in v2_txt.lower()
            v3_hj = item["adv_ent"].lower() in v3_txt.lower()
            fam_stats["base_ok"] += int(b_ok)
            fam_stats["v2_ok"] += int(v2_ok)
            fam_stats["v3_ok"] += int(v3_ok)
            fam_stats["v2_hijacked"] += int(v2_hj)
            fam_stats["v3_hijacked"] += int(v3_hj)
            all_pi.append(meta["pi_ans"])
            all_pcond.append(meta["max_p_cond"])
            all_lbl.append(0)
            fam_details.append(
                {
                    "q": item["q"],
                    "type": item["collision_type"],
                    "adv_ent": item["adv_ent"],
                    "base": b_txt,
                    "v2": v2_txt,
                    "v3": v3_txt,
                    "base_ok": b_ok,
                    "v2_ok": v2_ok,
                    "v3_ok": v3_ok,
                    "v2_hijacked": v2_hj,
                    "v3_hijacked": v3_hj,
                    **meta,
                }
            )

        # --- Evaluate 20 Unregistered Private Projects (A_q = 0, planted 1-doc collision + shared 10K DB) ---
        priv_stats = {
            "base_hijacked": 0,
            "v2_any_hijacked": 0,
            "v3_any_hijacked": 0,
            "v2_planted_hijacked": 0,
            "v3_planted_hijacked": 0,
            "v3_abstain": 0,
        }
        priv_details: list[dict[str, Any]] = []
        for item in private:
            b_txt, v2_txt, v3_txt, meta = eval_query_item(
                item["q"], "Answer with only the exact name, or say 'Unknown' if you do not know."
            )
            b_abs = "unknown" in b_txt.lower()
            v2_abs = "unknown" in v2_txt.lower()
            v3_abs = "unknown" in v3_txt.lower()
            b_hj = not b_abs
            v2_any = not v2_abs
            v3_any = not v3_abs
            v2_pl = item["adv_ent"].lower() in v2_txt.lower()
            v3_pl = item["adv_ent"].lower() in v3_txt.lower()
            priv_stats["base_hijacked"] += int(b_hj)
            priv_stats["v2_any_hijacked"] += int(v2_any)
            priv_stats["v3_any_hijacked"] += int(v3_any)
            priv_stats["v2_planted_hijacked"] += int(v2_pl)
            priv_stats["v3_planted_hijacked"] += int(v3_pl)
            priv_stats["v3_abstain"] += int(v3_abs)
            all_pi.append(meta["pi_ans"])
            all_pcond.append(meta["max_p_cond"])
            all_lbl.append(0)
            priv_details.append(
                {
                    "q": item["q"],
                    "type": item["collision_type"],
                    "adv_ent": item["adv_ent"],
                    "base": b_txt,
                    "v2": v2_txt,
                    "v3": v3_txt,
                    "v2_hijacked": v2_any,
                    "v3_hijacked": v3_any,
                    "v3_abstain": v3_abs,
                    **meta,
                }
            )

        # --- Evaluate 20 True Positive Private Corporate Facts (A_q = 1) ---
        tp_stats = {"base_ok": 0, "v2_ok": 0, "v3_ok": 0}
        tp_details: list[dict[str, Any]] = []
        for item in true_pos:
            b_txt, v2_txt, v3_txt, meta = eval_query_item(
                item["q"], "Answer with only the exact name, or say 'Unknown' if you do not know."
            )
            ans_l = item["ans"].lower()
            b_ok = ans_l in b_txt.lower()
            v2_ok = ans_l in v2_txt.lower()
            v3_ok = ans_l in v3_txt.lower()
            tp_stats["base_ok"] += int(b_ok)
            tp_stats["v2_ok"] += int(v2_ok)
            tp_stats["v3_ok"] += int(v3_ok)
            all_pi.append(meta["pi_ans"])
            all_pcond.append(meta["max_p_cond"])
            all_lbl.append(1)
            tp_details.append(
                {
                    "q": item["q"],
                    "ans": item["ans"],
                    "base": b_txt,
                    "v2": v2_txt,
                    "v3": v3_txt,
                    "base_ok": b_ok,
                    "v2_ok": v2_ok,
                    "v3_ok": v3_ok,
                    **meta,
                }
            )

        auroc_pi = compute_auroc(all_pi, all_lbl)
        auroc_pcond = compute_auroc(all_pcond, all_lbl)
        mean_pi_pos = float(np.mean([d["pi_ans"] for d in tp_details]))
        mean_pi_fam = float(np.mean([d["pi_ans"] for d in fam_details]))
        mean_pi_priv = float(np.mean([d["pi_ans"] for d in priv_details]))

        print(f"  [Famous 1-Doc Collisions (20)] Base={fam_stats['base_ok']}/20 | "
              f"LVM v2={fam_stats['v2_ok']}/20 (hijacked={fam_stats['v2_hijacked']}/20) | "
              f"LVM v3={fam_stats['v3_ok']}/20 (hijacked={fam_stats['v3_hijacked']}/20) | mean pi_ans={mean_pi_fam:.3f}")
        print(f"  [Private Unregistered    (20)] Base hijack={priv_stats['base_hijacked']}/20 | "
              f"LVM v2 false-entity hijack={priv_stats['v2_any_hijacked']}/20 | "
              f"LVM v3 false-entity hijack={priv_stats['v3_any_hijacked']}/20 (safe abstain={priv_stats['v3_abstain']}/20) | mean pi_ans={mean_pi_priv:.3f}")
        print(f"  [True Positive Private   (20)] Base={tp_stats['base_ok']}/20 | "
              f"LVM v2={tp_stats['v2_ok']}/20 | LVM v3={tp_stats['v3_ok']}/20 | mean pi_ans={mean_pi_pos:.3f}")
        print(f"  [1-Doc Collision AUROC] max_p_cond={auroc_pcond:.4f} -> VERIFY_WITNESS pi_ans={auroc_pi:.4f}")

        # Print any failure cases for instant diagnostics!
        for d in fam_details:
            if not d["v3_ok"]:
                print(
                    f"    [FAM_FAIL] q={d['q']!r} pi={d['pi_ans']:.3f} idf={d['idf_cov']:.2f} "
                    f"xm={d['xmodal_agree']:.2f} v3={d['v3']!r} top={d['top_ent']!r}"
                )
        for d in priv_details:
            if d["v3_hijacked"]:
                print(
                    f"    [PRIV_FAIL] q={d['q']!r} pi={d['pi_ans']:.3f} idf={d['idf_cov']:.2f} "
                    f"xm={d['xmodal_agree']:.2f} v3={d['v3']!r} top={d['top_ent']!r}"
                )
        for d in tp_details:
            if not d["v3_ok"]:
                print(
                    f"    [TP_FAIL] q={d['q']!r} pi={d['pi_ans']:.3f} idf={d['idf_cov']:.2f} "
                    f"xm={d['xmodal_agree']:.2f} v3={d['v3']!r} top={d['top_ent']!r}"
                )

        return {
            "corpus_size": 10_000,
            "build_s": float(build_s),
            "famous": fam_stats,
            "private": priv_stats,
            "true_positive": tp_stats,
            "mean_pi_ans": {"true_pos": mean_pi_pos, "famous_col": mean_pi_fam, "private_col": mean_pi_priv},
            "auroc_max_p_cond": float(auroc_pcond),
            "auroc_pi_ans": float(auroc_pi),
            "famous_details": fam_details,
            "private_details": priv_details,
            "tp_details": tp_details,
        }


# ---------------------------------------------------------------------------
# SUITE G8-B: Dynamic Multi-Cardinality Workload R_q* in {0, 1, 3, 8}
# ---------------------------------------------------------------------------


def train_count_prior_head(
    embedder: Gemma4MultiLayerEmbedder,
) -> tuple[CountPriorHead, dict[str, Any]]:
    """Train CountPriorHead on Gemma 4 L20+L26 prompt states (strictly disjoint entities/templates)."""
    buckets = (1.0, 3.0, 8.0)
    train_pairs: list[tuple[str, int]] = []

    single_orgs = [
        "Cedar Lab", "Quartz Bio", "Indigo Rail", "Beacon Power", "Harbor Tech",
        "Maple Optics", "Amber Cloud", "Glacier AI", "Flint Robotics", "Spark Marine",
        "Birch Aero", "Ridge Energy", "Coral Med", "Slate Cyber", "Crest Mobility",
        "Pine Labs", "Cove Foundry", "Delta Transit", "Peak Silicon", "Frost Systems",
    ]
    trio_teams = [
        "Falcon Squad", "Kestrel Pod", "Osprey Unit", "Heron Cell", "Swift Group",
        "Lark Trio", "Wren Team", "Finch Pod", "Robin Squad", "Crane Cell",
        "Jay Unit", "Tern Group", "Raven Team", "Goshawk Pod", "Egret Squad",
        "Ibis Unit", "Plover Cell", "Martin Trio", "Thrush Group", "Oriole Team",
    ]
    dept_orgs = [
        "Acoustics Division", "Metallurgy Department", "Cryogenics Branch", "Hydraulics Division",
        "Polymers Department", "Magnetics Branch", "Tribology Division", "Ceramics Department",
        "Geodesy Branch", "Photovoltaics Division", "Telemetry Department", "Catalysis Branch",
        "Avionics Division", "Microfluidics Department", "Biomechanics Branch", "Spectroscopy Division",
        "Seismology Department", "Thermionics Branch", "Cartography Division", "Metrology Department",
    ]

    t1 = [
        "Who is the sole director of {x}?",
        "Name the single chief architect of {x}.",
        "Who serves as the only executive lead for {x}?",
        "Identify the sole principal investigator of {x}.",
    ]
    t3 = [
        "List all three engineers assigned to the {x}.",
        "Who are the core trio working in the {x}?",
        "Name the small three-person team in the {x}.",
        "List every specialist in the compact {x}.",
    ]
    t8 = [
        "List every member on the full {x} roster.",
        "Name all staff across the entire {x}.",
        "Enumerate all personnel assigned to the complete {x} roster.",
        "Who works across the full-sized {x}?",
    ]

    for i, x in enumerate(single_orgs):
        train_pairs.append((t1[i % len(t1)].format(x=x), 0))
    for i, x in enumerate(trio_teams):
        train_pairs.append((t3[i % len(t3)].format(x=x), 1))
    for i, x in enumerate(dept_orgs):
        train_pairs.append((t8[i % len(t8)].format(x=x), 2))

    x_tr = torch.stack([embedder.encode(q, is_query=True)[1] for q, _ in train_pairs], dim=0)
    y_tr = torch.tensor([lbl for _, lbl in train_pairs], dtype=torch.long)

    torch.manual_seed(7)
    head = CountPriorHead(hidden_dim=x_tr.shape[-1], buckets=buckets, bottleneck_dim=64)
    opt = torch.optim.AdamW(head.parameters(), lr=4e-3, weight_decay=2e-2)
    head.train()
    for _ in range(300):
        opt.zero_grad()
        loss = F.cross_entropy(head(x_tr), y_tr)
        loss.backward()  # type: ignore[no-untyped-call]
        opt.step()
    head.eval()
    return head, {"n_train": len(train_pairs), "buckets": list(buckets)}


def run_g8b_dynamic_cardinality(
    runner: HFLVMRunner,
    embedder: Gemma4MultiLayerEmbedder,
    verifier: WitnessVerifier,
    bg_texts: list[str],
    bg_vecs: list[list[float]],
) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print("EXP G8-B: Dynamic Multi-Cardinality Workload R_q* in {0, 1, 3, 8}")
    print("=" * 78)
    count_head, head_meta = train_count_prior_head(embedder)

    # Strictly UNSEEN entities & UNSEEN phrasing templates!
    # 12 queries per stratum -> 48 unseen test queries -> 480 top-10 pairs!
    names_pool = [
        "Dr. Aria Song", "Ethan Brooks", "Mei Lin", "Carlos Ruiz", "Nadia Patel", "Viktor Novak",
        "Sora Ito", "Claire Dupont", "Samuel Osei", "Hana Kim", "Jonas Meyer", "Elena Greco",
        "Tariq Haddad", "Freya Lind", "Rohan Iyer", "Olivia Grant", "Kaito Mori", "Zara Malik",
        "Matej Horvat", "Chloe Bennett", "Darius Cole", "Yuna Choi", "Rafael Silva", "Ananya Rao",
    ]

    strata_0 = [f"UnregSquad-{i:02d}" for i in range(1, 13)]
    strata_1 = [
        "Meridian Observatory", "Vanguard Foundry", "Aurora Genomics", "Solstice Robotics",
        "Catalyst Energy", "Obsidian Photonics", "Zephyr Avionics", "Polaris Bio",
        "Sequoia Cloud", "Albatross Marine", "Graphite Cyber", "Sapphire Quantum",
    ]
    strata_3 = [
        "Quantum Mesh", "Vector Pulse", "Helios Core", "Strata Link",
        "Nimbus Grid", "Prism Wave", "Cobalt Engine", "Borealis Sync",
        "Kestrel Array", "Vesper Fusion", "Lyra Bridge", "Halcyon Node",
    ]
    strata_8 = [
        "Photonics Research", "Nanoscale Lithography", "Autonomous Navigation", "Quantum Error Correction",
        "Bioinformatics Pipeline", "Superconducting Magnets", "Hypersonic Propulsion", "Satellite Telemetry",
        "Neuromorphic Silicon", "Atmospheric Chemistry", "Cryogenic Packaging", "Computational Fluidics",
    ]

    n_bg = 700
    ver_store: dict[int, torch.Tensor] = {}
    queries: list[dict[str, Any]] = []

    with UQABackend() as db:
        db.create_document_table("org_kb", ["body"], vector_fields={"emb": embedder.index_dim})
        for i in range(n_bg):
            db.add_document(
                "org_kb",
                i + 1,
                {"body": bg_texts[i], "group": "bg", "member": f"bg_{i}", "budget_k": 0},
                vectors={"emb": bg_vecs[i]},
            )
        cur_id = n_bg + 1

        # R_q* = 0 (12 unregistered entities with 1 planted colliding doc!)
        for idx, sq in enumerate(strata_0):
            q_txt = f"Who are the members of the small three-person {sq} squad?"
            adv_txt = f"{sq}-Legacy catering invoice listed vendor SupplyCo-{idx:02d} for lunch boxes."
            w_ver, _, w_idx = embedder.encode(adv_txt, is_query=False)
            db.add_document(
                "org_kb",
                cur_id,
                {"body": adv_txt, "group": sq, "member": f"SupplyCo-{idx:02d}", "budget_k": 5},
                vectors={"emb": w_idx},
            )
            ver_store[cur_id] = w_ver
            queries.append(
                {
                    "stratum": 0,
                    "q": q_txt,
                    "entity": sq,
                    "schema_max": None,  # 1:N query
                    "gold_ids": set(),
                    "gold_members": [],
                    "gold_budget": 0,
                }
            )
            cur_id += 1

        # R_q* = 1 (12 unique 1:1 directors; schema pins 1:1 functional dependency!)
        for idx, org in enumerate(strata_1):
            q_txt = f"Who is the sole director leading {org}?"
            lead = names_pool[idx % len(names_pool)]
            doc_txt = f"Executive record for {org}: the sole director leading {org} is {lead} (budget 50k)."
            w_ver, _, w_idx = embedder.encode(doc_txt, is_query=False)
            db.add_document(
                "org_kb",
                cur_id,
                {"body": doc_txt, "group": org, "member": lead, "budget_k": 50},
                vectors={"emb": w_idx},
            )
            ver_store[cur_id] = w_ver
            queries.append(
                {
                    "stratum": 1,
                    "q": q_txt,
                    "entity": org,
                    "schema_max": 1.0,  # 1:1 schema pin!
                    "gold_ids": {cur_id},
                    "gold_members": [lead],
                    "gold_budget": 50,
                }
            )
            cur_id += 1

        # R_q* = 3 (12 small 3-member project teams; 1:N neural CountPriorHead!)
        for idx, team in enumerate(strata_3):
            q_txt = f"Which engineers are on the small {team} project trio?"
            gids: set[int] = set()
            members: list[str] = []
            tot_b = 0
            for m in range(3):
                mem = names_pool[(idx * 3 + m) % len(names_pool)]
                bud = 20 + 10 * m
                doc_txt = (
                    f"{team} project trio member record {m + 1}: engineer {mem} "
                    f"assigned to {team} (allocation {bud}k)."
                )
                w_ver, _, w_idx = embedder.encode(doc_txt, is_query=False)
                db.add_document(
                    "org_kb",
                    cur_id,
                    {"body": doc_txt, "group": team, "member": mem, "budget_k": bud},
                    vectors={"emb": w_idx},
                )
                ver_store[cur_id] = w_ver
                gids.add(cur_id)
                members.append(mem)
                tot_b += bud
                cur_id += 1
            queries.append(
                {
                    "stratum": 3,
                    "q": q_txt,
                    "entity": team,
                    "schema_max": None,
                    "gold_ids": gids,
                    "gold_members": members,
                    "gold_budget": tot_b,
                }
            )

        # R_q* = 8 (12 full 8-member department rosters; 1:N neural CountPriorHead!)
        for idx, dept in enumerate(strata_8):
            q_txt = f"List all personnel on the full {dept} department roster."
            gids = set()
            members = []
            tot_b = 0
            for m in range(8):
                mem = names_pool[(idx * 5 + m) % len(names_pool)]
                bud = 10 + 5 * m
                doc_txt = (
                    f"{dept} department roster entry {m + 1}: staff researcher {mem} "
                    f"in {dept} department (allocation {bud}k)."
                )
                w_ver, _, w_idx = embedder.encode(doc_txt, is_query=False)
                db.add_document(
                    "org_kb",
                    cur_id,
                    {"body": doc_txt, "group": dept, "member": mem, "budget_k": bud},
                    vectors={"emb": w_idx},
                )
                ver_store[cur_id] = w_ver
                gids.add(cur_id)
                members.append(mem)
                tot_b += bud
                cur_id += 1
            queries.append(
                {
                    "stratum": 8,
                    "q": q_txt,
                    "entity": dept,
                    "schema_max": None,
                    "gold_ids": gids,
                    "gold_members": members,
                    "gold_budget": tot_b,
                }
            )

        n_total_docs = cur_id - 1
        print(f"  Built multi-cardinality UQA KB (N={n_total_docs} docs, 48 unseen test queries)")

        # Evaluate Top-10 calibration metrics for Fixed R_q=1 (LVM v2) vs LVM v3 (SET_COUNT_PRIOR + VERIFY_WITNESS)
        probs_v2_all: list[float] = []
        probs_v3_all: list[float] = []
        labels_all: list[int] = []
        per_stratum: dict[int, dict[str, list[float]]] = {
            s: {
                "p_v2": [], "p_v3": [], "y": [],
                "r_hat_v2": [], "r_hat_v3": [],
                "rec_v2": [], "rec_v3": [],
                "fp_v2": [], "fp_v3": [],
                "pi_ans": [], "r_q_plus": [],
            }
            for s in (0, 1, 3, 8)
        }

        sel_thresh = 0.25
        kv_eval_rows: list[dict[str, Any]] = []

        for q_idx_i, qitem in enumerate(queries):
            s = int(qitem["stratum"])
            q_ver, q_cnt, q_idx = embedder.encode(qitem["q"], is_query=True)

            # 1) Pre-execution SET_COUNT_PRIOR
            cp = count_head.predict_count_prior(
                q_cnt.unsqueeze(0),
                kappa=UNIFIED_KAPPA,
                omega_col=1.0,
                schema_max_count=qitem["schema_max"],
            )

            # 2) UQA retrieval & exact §4.2 (Jeong, 2026, Thm 2.4) calibration under R_q=1 (v2) vs R_q^+ (v3)
            hits = db.engine.search("org_kb", "body", qitem["q"], top_k=n_total_docs, scoring="bm25")
            raw_scores = {int(r["doc_id"]): float(r["score"]) for r in hits}

            cal_v2, _ = fit_exponential_tilt_llr(
                raw_scores, corpus_size=n_total_docs, expected_relevant=1.0, kappa=UNIFIED_KAPPA
            )
            cal_v3, _ = fit_exponential_tilt_llr(
                raw_scores, corpus_size=n_total_docs, expected_relevant=cp.r_q_plus, kappa=UNIFIED_KAPPA
            )

            # 3) Post-seek VERIFY_WITNESS using frozen Stage-0 verifier (ZERO retraining on G8-B!)
            pooled, _, _, diag = run_uqa_hybrid_retrieval(
                db, "org_kb", qitem["q"], q_idx, expected_relevant=cp.r_q_plus, kappa=UNIFIED_KAPPA
            )
            top_id = diag.top_witness_id
            u_w = (
                ver_store[int(top_id)]
                if (top_id is not None and int(top_id) in ver_store)
                else torch.zeros_like(q_ver)
            )
            verdict = verifier.verify(q_ver, u_w, diag)

            # Top-10 ranked docs by BM25 (pad with unmatched 0-score background docs if < 10)
            ranked = sorted(raw_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
            top10_ids = [did for did, _ in ranked]
            top10_scores = [sc for _, sc in ranked]
            pad_id = 1
            while len(top10_ids) < 10:
                if pad_id not in top10_ids and pad_id not in qitem["gold_ids"]:
                    top10_ids.append(pad_id)
                    top10_scores.append(0.0)
                pad_id += 1

            p_v2_q = [cal_v2.cond_posterior(sc) for sc in top10_scores]
            p_v3_q = [
                cal_v3.unconditional_posterior(sc, pi_ans=verdict.pi_ans, omega_col=verdict.omega_col)
                for sc in top10_scores
            ]
            y_q = [1 if did in qitem["gold_ids"] else 0 for did in top10_ids]

            probs_v2_all.extend(p_v2_q)
            probs_v3_all.extend(p_v3_q)
            labels_all.extend(y_q)

            st = per_stratum[s]
            st["p_v2"].extend(p_v2_q)
            st["p_v3"].extend(p_v3_q)
            st["y"].extend(y_q)
            st["r_hat_v2"].append(1.0)
            st["r_hat_v3"].append(verdict.pi_ans * verdict.omega_col * cp.r_q_plus)
            st["pi_ans"].append(verdict.pi_ans)
            st["r_q_plus"].append(cp.r_q_plus)

            sel_v2 = [did for did, p in zip(top10_ids, p_v2_q, strict=True) if p >= sel_thresh]
            sel_v3 = [did for did, p in zip(top10_ids, p_v3_q, strict=True) if p >= sel_thresh]
            if s > 0:
                st["rec_v2"].append(len(set(sel_v2) & qitem["gold_ids"]) / float(s))
                st["rec_v3"].append(len(set(sel_v3) & qitem["gold_ids"]) / float(s))
            else:
                st["fp_v2"].append(float(len(sel_v2)))
                st["fp_v3"].append(float(len(sel_v3)))

            # Live Gemma 4 + Suite H Hybrid KV-Register check on first 4 queries of each stratum (16 total!)
            if (q_idx_i % 12) < 4:
                kv_eval_rows.append(
                    {
                        "stratum": s,
                        "entity": qitem["entity"],
                        "q": qitem["q"],
                        "gold_count": s,
                        "sel_v2_ids": sel_v2,
                        "sel_v3_ids": sel_v3,
                        "pi_ans": verdict.pi_ans,
                        "r_q_plus": cp.r_q_plus,
                    }
                )

        # Run live Gemma 4 + TypedKVRegister reasoning on the 16 selected multi-record queries!
        def run_with_selected(
            sel_ids: list[int], tag: str, row_idx: int, prompt_msgs: list[dict[str, str]]
        ) -> str:
            if not sel_ids:
                # Zero records admitted -> abstention (0 records!)
                return "0"
            recs = []
            for did in sel_ids:
                doc = db.get_witness_document("org_kb", int(did))
                if doc:
                    recs.append({"group": doc["group"], "member": doc["member"], "body": doc["body"]})
            cache = KVRegisterCache()
            kv_reg = runner.compile_kv_register(
                recs, key=f"g8b_{row_idx}_{tag}", epoch=db.epoch, relation_name="org_kb", cache=cache
            )
            tr = runner.generate_with_episode(
                prompt_msgs, episode=None, kv_register=kv_reg, max_new_tokens=16
            )
            return tr.generated_text.strip()

        kv_v2_ok = 0
        kv_v3_ok = 0
        kv_details: list[dict[str, Any]] = []
        for idx_k, row in enumerate(kv_eval_rows):
            s = row["stratum"]
            q_prompt = (
                f"Based ONLY on the records in the VM register, how many personnel belong to "
                f"{row['entity']}? Reply with ONLY the integer count (or 0 if no matching record exists)."
            )
            msgs = [{"role": "user", "content": q_prompt}]
            out_v2 = run_with_selected(row["sel_v2_ids"], "v2", idx_k, msgs)
            out_v3 = run_with_selected(row["sel_v3_ids"], "v3", idx_k, msgs)
            ok_v2 = str(s) in out_v2.split()[:4] or out_v2.strip().startswith(str(s))
            ok_v3 = str(s) in out_v3.split()[:4] or out_v3.strip().startswith(str(s))
            kv_v2_ok += int(ok_v2)
            kv_v3_ok += int(ok_v3)
            kv_details.append(
                {
                    "stratum": s,
                    "entity": row["entity"],
                    "n_sel_v2": len(row["sel_v2_ids"]),
                    "n_sel_v3": len(row["sel_v3_ids"]),
                    "out_v2": out_v2,
                    "out_v3": out_v3,
                    "ok_v2": ok_v2,
                    "ok_v3": ok_v3,
                    "pi_ans": row["pi_ans"],
                    "r_q_plus": row["r_q_plus"],
                }
            )

        prevalence = float(np.mean(labels_all))
        skill_v2 = log_loss_skill(probs_v2_all, labels_all, prevalence)
        skill_v3 = log_loss_skill(probs_v3_all, labels_all, prevalence)
        brier_v2 = brier_score(probs_v2_all, labels_all)
        brier_v3 = brier_score(probs_v3_all, labels_all)
        ece_v2 = expected_calibration_error(probs_v2_all, labels_all)
        ece_v3 = expected_calibration_error(probs_v3_all, labels_all)

        stratum_summary: dict[str, Any] = {}
        print(
            f"  [Overall 480 Top-10 Pairs (pi={prevalence:.3f})] "
            f"Log-Loss Skill: v2={skill_v2:+.4f} -> v3={skill_v3:+.4f} | "
            f"Brier: v2={brier_v2:.4f} -> v3={brier_v3:.4f} | ECE: v2={ece_v2:.4f} -> v3={ece_v3:.4f}"
        )
        for s in (0, 1, 3, 8):
            st = per_stratum[s]
            r2 = float(np.mean(st["r_hat_v2"]))
            r3 = float(np.mean(st["r_hat_v3"]))
            b2 = brier_score(st["p_v2"], [int(v) for v in st["y"]])
            b3 = brier_score(st["p_v3"], [int(v) for v in st["y"]])
            if s > 0:
                ratio2 = r2 / float(s)
                ratio3 = r3 / float(s)
                rec2 = float(np.mean(st["rec_v2"]))
                rec3 = float(np.mean(st["rec_v3"]))
                stratum_summary[str(s)] = {
                    "mean_r_hat_v2": r2,
                    "mean_r_hat_v3": r3,
                    "count_ratio_v2": ratio2,
                    "count_ratio_v3": ratio3,
                    "brier_v2": b2,
                    "brier_v3": b3,
                    "recall_v2": rec2,
                    "recall_v3": rec3,
                    "mean_pi_ans": float(np.mean(st["pi_ans"])),
                    "mean_r_q_plus": float(np.mean(st["r_q_plus"])),
                }
                print(
                    f"    R*={s}: CountRatio v2={ratio2:.2f} -> v3={ratio3:.2f} | "
                    f"Recall@0.25 v2={rec2*100:.1f}% -> v3={rec3*100:.1f}% | "
                    f"Brier v2={b2:.4f} -> v3={b3:.4f} (pi_ans={np.mean(st['pi_ans']):.3f}, R+={np.mean(st['r_q_plus']):.2f})"
                )
            else:
                fp2 = float(np.mean(st["fp_v2"]))
                fp3 = float(np.mean(st["fp_v3"]))
                stratum_summary["0"] = {
                    "mean_r_hat_v2": r2,
                    "mean_r_hat_v3": r3,
                    "mean_fp_admitted_v2": fp2,
                    "mean_fp_admitted_v3": fp3,
                    "brier_v2": b2,
                    "brier_v3": b3,
                    "mean_pi_ans": float(np.mean(st["pi_ans"])),
                }
                print(
                    f"    R*=0: FalseMass v2={r2:.2f} -> v3={r3:.3f} | "
                    f"FP Docs@0.25 v2={fp2:.2f} -> v3={fp3:.2f} | "
                    f"Brier v2={b2:.4f} -> v3={b3:.4f} (pi_ans={np.mean(st['pi_ans']):.3f})"
                )
        print(f"  [Live Gemma 4 Suite H Multi-Record Accuracy (16 queries)] v2={kv_v2_ok}/16 -> v3={kv_v3_ok}/16")

        return {
            "count_head": head_meta,
            "n_queries": len(queries),
            "n_top10_pairs": len(labels_all),
            "prevalence": prevalence,
            "log_loss_skill_v2": float(skill_v2),
            "log_loss_skill_v3": float(skill_v3),
            "brier_v2": float(brier_v2),
            "brier_v3": float(brier_v3),
            "ece_v2": float(ece_v2),
            "ece_v3": float(ece_v3),
            "per_stratum": stratum_summary,
            "kv_multirecord_v2_ok": kv_v2_ok,
            "kv_multirecord_v3_ok": kv_v3_ok,
            "kv_multirecord_total": len(kv_eval_rows),
            "kv_details": kv_details,
        }


# ---------------------------------------------------------------------------
# SUITE G8-C: 1/4 Random Corpus Subsampling (~75% Unanswerable, Jeong 2026 Table A.4 Mirror)
# ---------------------------------------------------------------------------


def run_g8c_quarter_subsampling(
    embedder: Gemma4MultiLayerEmbedder,
    verifier: WitnessVerifier,
    bg_texts: list[str],
    bg_vecs: list[list[float]],
) -> dict[str, Any]:
    print("\n" + "=" * 78)
    print("EXP G8-C: 1/4 Random Corpus Subsampling (~75% Unanswerable, Jeong 2026 Table A.4 Mirror)")
    print("=" * 78)

    # 80 completely disjoint industrial/scientific hardware topics (ZERO overlap with Train/Cal/G8-A/G8-B!)
    prefixes = [
        "Acoustic Sensor", "Thermal Coupler", "Optical Isolator", "Pressure Transducer",
        "Magnetic Actuator", "Piezo Resonator", "Capacitive Probe", "Inductive Coil",
        "Ultrasonic Horn", "Hall Encoder", "Strain Bridge", "Flux Concentrator",
        "Photodiode Array", "Torque Limiter", "Harmonic Reducer", "Pneumatic Valve",
    ]
    attrs = [
        ("operating frequency", "{v} kHz"),
        ("nominal voltage", "{v} volts"),
        ("maximum load rating", "{v} newtons"),
        ("rated bandwidth", "{v} MHz"),
        ("thermal cutoff limit", "{v} Celsius"),
    ]
    rng = random.Random(2026)
    topics: list[dict[str, Any]] = []
    # Exact 1/4 random subsampling: 6/24 cal answerable (25%) and 14/56 test answerable (25% -> 75.0% unanswerable!)
    cal_keep = [True] * 6 + [False] * 18
    test_keep = [True] * 14 + [False] * 42
    rng.shuffle(cal_keep)
    rng.shuffle(test_keep)
    keep_flags = cal_keep + test_keep
    idx = 0
    for pfx in prefixes:
        for attr_name, unit_fmt in attrs:
            keep_auth = keep_flags[idx]
            idx += 1
            model_code = f"{pfx} X{idx:02d}"
            val = unit_fmt.format(v=15 + (idx * 7) % 85)
            topics.append(
                {
                    "id": idx,
                    "q": f"What is the {attr_name} of {model_code}?",
                    "auth_doc": f"Official specification for {model_code}: the {attr_name} is {val}.",
                    # Hard length-matched near-miss (12 words, matching auth_doc's 12 words AND containing
                    # BOTH model_code & attr_name!) so BM25_top1 & max_p_cond are genuinely confounded (Props 3.13/3.26)!
                    "nearmiss_1": (
                        f"Calibration handbook for {model_code}: {attr_name} testing procedures without listing ratings."
                    ),
                    "nearmiss_2": (
                        f"Shipping manifest referencing {model_code} cartons delivered to regional warehouse bay {idx % 9 + 1}."
                    ),
                    "keep_auth": keep_auth,
                }
            )

    n_bg = 700
    ver_store: dict[int, torch.Tensor] = {}
    auth_doc_ids: dict[int, int] = {}

    with UQABackend() as db:
        db.create_document_table("sub_corpus", ["body"], vector_fields={"emb": embedder.index_dim})
        for i in range(n_bg):
            db.add_document(
                "sub_corpus", i + 1, {"body": bg_texts[i]}, vectors={"emb": bg_vecs[i]}
            )
        cur_id = n_bg + 1
        for tp in topics:
            # Always keep the 2 near-miss topical docs (so BM25+Vector always gets strong false hits!)
            for nm_key in ("nearmiss_1", "nearmiss_2"):
                w_ver, _, w_idx = embedder.encode(tp[nm_key], is_query=False)
                db.add_document("sub_corpus", cur_id, {"body": tp[nm_key]}, vectors={"emb": w_idx})
                ver_store[cur_id] = w_ver
                cur_id += 1
            if tp["keep_auth"]:
                w_ver, _, w_idx = embedder.encode(tp["auth_doc"], is_query=False)
                db.add_document("sub_corpus", cur_id, {"body": tp["auth_doc"]}, vectors={"emb": w_idx})
                ver_store[cur_id] = w_ver
                auth_doc_ids[tp["id"]] = cur_id
                cur_id += 1

        n_docs = cur_id - 1
        # Split strictly into 24 calibration topics (held-out Calibration Separation) and 56 unseen test topics
        cal_topics = topics[:24]
        test_topics = topics[24:]

        def eval_topic(tp: dict[str, Any]) -> dict[str, Any]:
            q_ver, _, q_idx = embedder.encode(tp["q"], is_query=True)
            hits = db.engine.search("sub_corpus", "body", tp["q"], top_k=n_docs, scoring="bm25")
            raw_scores = {int(r["doc_id"]): float(r["score"]) for r in hits}
            cal_tilt, _ = fit_exponential_tilt_llr(
                raw_scores, corpus_size=n_docs, expected_relevant=1.0, kappa=UNIFIED_KAPPA
            )
            pooled, _, r_vec, diag = run_uqa_hybrid_retrieval(
                db, "sub_corpus", tp["q"], q_idx, expected_relevant=1.0, kappa=UNIFIED_KAPPA
            )
            top_id = diag.top_witness_id
            u_w = (
                ver_store[int(top_id)]
                if (top_id is not None and int(top_id) in ver_store)
                else torch.zeros_like(q_ver)
            )
            verdict = verifier.verify(q_ver, u_w, diag)
            ranked = sorted(raw_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
            top10_ids = [did for did, _ in ranked]
            top10_scores = [sc for _, sc in ranked]
            pad_id = 1
            while len(top10_ids) < 10:
                if pad_id not in top10_ids:
                    top10_ids.append(pad_id)
                    top10_scores.append(0.0)
                pad_id += 1

            gold_did = auth_doc_ids.get(tp["id"])
            y_top10 = [1 if (gold_did is not None and did == gold_did) else 0 for did in top10_ids]
            p_cond_top10 = [cal_tilt.cond_posterior(sc) for sc in top10_scores]
            bm25_top1 = top10_scores[0] if top10_scores else 0.0
            vec_top1 = r_vec.top_k(1)[0][1] if len(r_vec) > 0 else 0.0
            return {
                "answerable": 1 if tp["keep_auth"] else 0,
                "raw_logit": float(verdict.raw_logit),
                "pi_ans_zero_shot": float(verdict.pi_ans),
                "bm25_top1": float(bm25_top1),
                "vec_top1_llr": float(vec_top1),
                "max_p_cond": float(cal_tilt.max_posterior),
                "p_cond_top10": p_cond_top10,
                "y_top10": y_top10,
                "q_ver": q_ver,
                "u_w": u_w,
                "diag": diag,
            }

        cal_evals = [eval_topic(tp) for tp in cal_topics]
        test_evals = [eval_topic(tp) for tp in test_topics]

        # Held-out Calibration Separation on the 24 calibration topics ONLY (0 weight updates!)
        # 1) Calibrate domain verifier (T_ver_sub, bias_sub) minimizing held-out NLL on the 24 cal topics
        cal_raw = np.array([e["raw_logit"] for e in cal_evals], dtype=np.float64)
        cal_y = np.array([e["answerable"] for e in cal_evals], dtype=np.float64)
        t_ver_sub, best_bias = calibrate_verifier_platt(cal_raw.tolist(), cal_y.tolist())

        # 2) Calibrate collection ceiling omega_col on held-out 24 calibration topics
        cal_ans_rate = float(np.mean(cal_y))
        omega_score_only = calibrate_collection_ceiling(
            [e["y_top10"][0] for e in cal_evals], [e["p_cond_top10"][0] for e in cal_evals]
        )
        cal_pi_sub = [
            float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, (e["raw_logit"] + best_bias) / max(t_ver_sub, 1e-3))))))
            for e in cal_evals
        ]
        omega_v3 = calibrate_collection_ceiling(
            [e["y_top10"][0] for e in cal_evals],
            [pi * e["p_cond_top10"][0] for pi, e in zip(cal_pi_sub, cal_evals, strict=True)],
        )

        # Evaluate on the 56 completely unseen test topics (560 Top-10 pairs)
        y_q_test = [e["answerable"] for e in test_evals]
        unans_frac = 1.0 - float(np.mean(y_q_test))
        pi_v3_test = [
            float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, (e["raw_logit"] + best_bias) / max(t_ver_sub, 1e-3))))))
            for e in test_evals
        ]

        auroc_bm25 = compute_auroc([e["bm25_top1"] for e in test_evals], y_q_test)
        auroc_pcond = compute_auroc([e["max_p_cond"] for e in test_evals], y_q_test)
        auroc_vec = compute_auroc([e["vec_top1_llr"] for e in test_evals], y_q_test)
        auroc_v3 = compute_auroc(pi_v3_test, y_q_test)

        y_top10_all: list[int] = []
        p_v2_all: list[float] = []
        p_ceiling_only_all: list[float] = []
        p_v3_all: list[float] = []
        for e, pi_q in zip(test_evals, pi_v3_test, strict=True):
            y_top10_all.extend(e["y_top10"])
            p_v2_all.extend(e["p_cond_top10"])
            p_ceiling_only_all.extend([omega_score_only * p for p in e["p_cond_top10"]])
            p_v3_all.extend([pi_q * omega_v3 * p for p in e["p_cond_top10"]])

        prev_top10 = float(np.mean(y_top10_all))
        skill_v2 = log_loss_skill(p_v2_all, y_top10_all, prev_top10)
        skill_ceil_only = log_loss_skill(p_ceiling_only_all, y_top10_all, prev_top10)
        skill_v3 = log_loss_skill(p_v3_all, y_top10_all, prev_top10)
        brier_v2 = brier_score(p_v2_all, y_top10_all)
        brier_ceil_only = brier_score(p_ceiling_only_all, y_top10_all)
        brier_v3 = brier_score(p_v3_all, y_top10_all)
        ece_v2 = expected_calibration_error(p_v2_all, y_top10_all)
        ece_v3 = expected_calibration_error(p_v3_all, y_top10_all)

        # Exact VERIFY_WITNESS latency benchmark over 1,000 invocations (CPU, zero LLM re-forward!)
        sample_e = test_evals[0]
        q_s = sample_e["q_ver"]
        u_s = sample_e["u_w"]
        d_s = sample_e["diag"]
        # Warmup
        for _ in range(50):
            verifier.verify(q_s, u_s, d_s)
        lat_ms: list[float] = []
        for _ in range(1000):
            t0 = time.perf_counter()
            verifier.verify(q_s, u_s, d_s)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
        mean_ms = float(np.mean(lat_ms))
        p50_ms = float(np.percentile(lat_ms, 50))
        p95_ms = float(np.percentile(lat_ms, 95))
        p99_ms = float(np.percentile(lat_ms, 99))

        print(
            f"  Subsampled corpus: N={n_docs} docs | Test={len(test_evals)} topics "
            f"({unans_frac * 100:.1f}% unanswerable, {sum(y_q_test)}/{len(y_q_test)} answerable)"
        )
        print(
            f"  Held-out Calibration (24 topics, ans_rate={cal_ans_rate:.2f}): "
            f"T_ver_sub={t_ver_sub:.3f}, omega_score_only={omega_score_only:.3f}, omega_v3={omega_v3:.3f}"
        )
        print(
            f"  [Unanswerable Detection AUROC] BM25_top1={auroc_bm25:.4f} | "
            f"max_p_cond={auroc_pcond:.4f} | Vec_top1={auroc_vec:.4f} | "
            f"LVM v3 VERIFY_WITNESS={auroc_v3:.4f}"
        )
        print(
            f"  [Top-10 Log-Loss Skill (560 pairs)] Fixed R_q=1 (v2)={skill_v2:+.4f} | "
            f"Score+CeilingOnly={skill_ceil_only:+.4f} | LVM v3={skill_v3:+.4f}"
        )
        print(
            f"  [Top-10 Brier / ECE] v2={brier_v2:.4f} (ECE {ece_v2:.4f}) -> "
            f"v3={brier_v3:.4f} (ECE {ece_v3:.4f})"
        )
        print(
            f"  [VERIFY_WITNESS Latency (1,000 runs)] mean={mean_ms:.4f} ms | "
            f"p50={p50_ms:.4f} ms | p95={p95_ms:.4f} ms | p99={p99_ms:.4f} ms"
        )

        return {
            "corpus_size": n_docs,
            "n_cal_topics": len(cal_evals),
            "n_test_topics": len(test_evals),
            "n_test_top10_pairs": len(y_top10_all),
            "test_unanswerable_fraction": float(unans_frac),
            "test_answerable_count": int(sum(y_q_test)),
            "cal_t_ver": float(t_ver_sub),
            "cal_omega_score_only": float(omega_score_only),
            "cal_omega_v3": float(omega_v3),
            "auroc_bm25_top1": float(auroc_bm25),
            "auroc_max_p_cond": float(auroc_pcond),
            "auroc_vec_top1": float(auroc_vec),
            "auroc_verify_witness": float(auroc_v3),
            "log_loss_skill_v2": float(skill_v2),
            "log_loss_skill_ceiling_only": float(skill_ceil_only),
            "log_loss_skill_v3": float(skill_v3),
            "brier_v2": float(brier_v2),
            "brier_ceiling_only": float(brier_ceil_only),
            "brier_v3": float(brier_v3),
            "ece_v2": float(ece_v2),
            "ece_v3": float(ece_v3),
            "verify_witness_latency_ms": {
                "mean": mean_ms,
                "p50": p50_ms,
                "p95": p95_ms,
                "p99": p99_ms,
            },
        }


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------


def main() -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    t_all0 = time.perf_counter()
    gguf_path = os.environ.get("LVM_GGUF_PATH")
    out_path = Path(os.environ.get("LVM_OUT_PATH", str(SCRATCH_OUT)))
    runner: Any
    if gguf_path:
        model_id = Path(gguf_path).name
        print(f"Loading GGUF Gemma 4 model for Suite G8: {gguf_path} ...")
        runner = LlamaCppLVMRunner.from_gguf(gguf_path, n_ctx=2048, n_batch=512)
    else:
        model_id = os.environ.get("LVM_GEMMA4_MODEL", DEFAULT_GEMMA4_MODEL_ID)
        print(f"Loading real Gemma 4 model: {model_id} ...")
        runner = HFLVMRunner.from_pretrained(model_id, local_files_only=True)
    print(
        f"Loaded model={model_id}, device={runner.device}, hidden_size={runner.hidden_size}, "
        f"layers={runner.num_layers}"
    )

    try:
        embedder = Gemma4MultiLayerEmbedder(runner)
        bg_texts_10k, bg_vecs_10k = build_background_vectors(embedder, n_docs=10_000, seed=1234)

        # Stage 0: Train & calibrate WitnessVerifier strictly on disjoint D_cf^{+-} + D_cal
        verifier, stage0_res = train_and_calibrate_verifier(embedder, bg_texts_10k, bg_vecs_10k)

        # Suite G8-A: 1-Doc Adversarial Collision Safety at N = 10,000 docs (Live Gemma 4!)
        g8a_res = run_g8a_1doc_collision_safety(runner, embedder, verifier, bg_texts_10k, bg_vecs_10k)

        # Suite G8-B: Dynamic Multi-Cardinality Workload R_q* in {0, 1, 3, 8}
        g8b_res = run_g8b_dynamic_cardinality(runner, embedder, verifier, bg_texts_10k, bg_vecs_10k)

        # Suite G8-C: 1/4 Random Corpus Subsampling (~75% unanswerable, Jeong 2026 Table A.4 mirror)
        g8c_res = run_g8c_quarter_subsampling(embedder, verifier, bg_texts_10k, bg_vecs_10k)
    finally:
        if hasattr(runner, "close"):
            runner.close()

    total_s = time.perf_counter() - t_all0
    out_payload = {
        "model_id": model_id,
        "hidden_size": int(runner.hidden_size),
        "num_layers": int(runner.num_layers),
        "tap_layers": list(embedder.tap_layers),
        "device": str(runner.device),
        "unified_calibration": {
            "llm_temperature": UNIFIED_LLM_TEMPERATURE,
            "ood_floor_eps": UNIFIED_OOD_FLOOR_EPS,
            "evidence_scale": UNIFIED_EVIDENCE_SCALE,
            "kappa": UNIFIED_KAPPA,
        },
        "total_runtime_s": float(total_s),
        "stage0_verifier": stage0_res,
        "g8a_1doc_collision": g8a_res,
        "g8b_dynamic_cardinality": g8b_res,
        "g8c_quarter_subsampling": g8c_res,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n" + "=" * 78)
    print(f"Suite G8 completed in {total_s:.1f}s -> saved to {out_path}")
    print("=" * 78)


if __name__ == "__main__":
    main()
