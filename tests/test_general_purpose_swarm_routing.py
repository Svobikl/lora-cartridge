"""TDD tests for general-purpose IDF-BM25 + structural modality Swarm routing (M1..M10 + edge cases)."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cartridge_forge.cli import load_swarm_gateway_from_index
from cartridge_forge.swarm_gateway import SwarmGateway, detect_czech_prompt
from cartridge_forge.vllm_orchestrator import (
    AutoOrchestratorMiddleware,
    LRUCompositeLoRAManager,
    _embed_text,
    _prune_noisy_entity_anchors,
    _tokenize_domain_text,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
INDEX_PATH = REPO_ROOT / "runtime_swarm" / "swarm_index_qwen4.json"

BANNED_BENCHMARK_LITERALS: tuple[str, ...] = (
    "_PROCEDURAL_NO_WIKI_CART_RE",
    "houses, numbered 1 to",
    "houses?,\\s*numbered\\s+1\\s+to",
    "## clues:",
    "##\\s*clues",
    "[end dialogue]",
    "[end\\s+dialogue]",
    "score from 0-10",
    "score\\s+from\\s+0-10",
    "write the lyrics",
    "write\\s+the\\s+lyrics",
    "draft an email",
    "draft\\s+an\\s+email",
    "repeat the request word for word",
    "repeat\\s+the\\s+request\\s+word\\s+for\\s+word",
    "complete the following python function",
    "complete\\s+the\\s+following\\s+python\\s+function",
    "module named topmodule",
    "TopModule",
    "playing a game",
    "playing\\s+a\\s+game",
    "swap with",
    "swap\\s+(?:books|positions)",
    "swap books",
    "shuffled objects",
    "shuffled\\s+objects",
    "deduce the house assignments",
    "deduce\\s+the\\s+house\\s+assignments",
    "predict the likely emotional responses",
    "predict\\s+the\\s+likely\\s+emotional\\s+responses",
    "character in this dialogue",
    "character\\s+in\\s+this\\s+dialogue",
    "double angular brackets",
    "double\\s+angular\\s+brackets",
    "switch partners",
)


def _build_synthetic_gateway() -> SwarmGateway:
    cartridge_specs = [
        {
            "id": "cart-p11-world-wiki-history-002",
            "pillar_id": 11,
            "pillar": "world_wiki_history",
            "keywords": ["history", "annales", "historiography"],
            "entity_anchors": ["fernand braudel"],
            "anchor_summary": "Fernand Braudel was a French historian of the Annales school.",
        },
        {
            "id": "cart-p13-eu-echr-rights-001",
            "pillar_id": 13,
            "pillar": "eu_echr_human_rights",
            "keywords": ["echr", "strasbourg", "article 8", "proportionality", "prisoner"],
            "anchor_summary": "European Court of Human Rights Article 8 proportionality jurisprudence.",
        },
        {
            "id": "cart-p15-crypto-pqc-standards-001",
            "pillar_id": 15,
            "pillar": "applied_crypto_pqc",
            "keywords": ["tls 1.3", "ml-kem", "x25519", "aes-gcm", "nonce"],
            "anchor_summary": "NIST FIPS 203 ML-KEM hybrid X25519 TLS 1.3 and AES-GCM nonce safety.",
        },
        {
            "id": "cart-p16-cloud-iac-k8s-001",
            "pillar_id": 16,
            "pillar": "cloud_iac_k8s",
            "keywords": ["terraform", "hcl", "hashicorp/aws", "iam", "s3", "bucket", "policy"],
            "anchor_summary": "Terraform HCL AWS IAM role and S3 bucket policy configuration.",
        },
        {
            "id": "cart-p17-cpa-accounting-001",
            "pillar_id": 17,
            "pillar": "accounting_cpa_ifrs",
            "keywords": ["accounting", "cash flow", "balance sheet", "ifrs"],
            "anchor_summary": "Financial accounting cash flow and balance sheet reporting.",
        },
        {
            "id": "cart-p18-hardware-rtl-eda-cad-001",
            "pillar_id": 18,
            "pillar": "hardware_rtl_eda_cad",
            "keywords": ["systemverilog", "rtl", "flip-flop", "synchronizer", "clock", "reset"],
            "anchor_summary": "Synthesizable SystemVerilog RTL two-stage flip-flop synchronizer.",
        },
        {
            "id": "cart-p19-entity-infobox-facts-001",
            "pillar_id": 19,
            "pillar": "entity_infobox_facts",
            "keywords": ["software", "corporation", "founded"],
            "entity_anchors": ["borland software corporation"],
            "anchor_summary": "Borland Software Corporation was founded in 1983.",
        },
    ]
    lora_specs = [
        {
            "id": "lora-lang-cs",
            "family_id": 8,
            "family": "czech_inflection_morphology",
            "rank": 16,
            "keywords": ["czech", "cestina", "gramatika"],
        },
        {
            "id": "lora-legal-common-law-holding-distinction",
            "family_id": 10,
            "family": "common_law_holding_distinction",
            "rank": 16,
            "keywords": [
                "holding",
                "precedent",
                "binding precedent",
                "obiter dicta",
                "stare decisis",
                "appellate",
                "appellate opinion",
            ],
        },
        {
            "id": "lora-csp-zebra-grid-deduction",
            "family_id": 9,
            "family": "csp_deductive_grid_reasoning",
            "rank": 16,
            "keywords": [
                "constraint satisfaction",
                "seating puzzle",
                "logic grid",
                "deductive",
                "clues",
                "houses",
                "numbered",
            ],
        },
        {
            "id": "lora-iac-terraform-rtl-codegen",
            "family_id": 11,
            "family": "iac_terraform_rtl_codegen",
            "rank": 16,
            "keywords": [
                "terraform",
                "hcl",
                "hashicorp/aws",
                "aws_vpc",
                "aws_iam",
                "systemverilog",
                "rtl",
                "posedge",
                "active-low reset",
            ],
        },
        {
            "id": "lora-sec-applied-crypto-pqc",
            "family_id": 12,
            "family": "applied_cryptography_pqc",
            "rank": 16,
            "keywords": ["tls 1.3", "ml-kem", "x25519", "aes-gcm", "x.509", "pki"],
        },
        {
            "id": "lora-clinical-differential-reasoning",
            "family_id": 13,
            "family": "clinical_differential_reasoning",
            "rank": 16,
            "keywords": [
                "clinical",
                "differential diagnosis",
                "hyponatremia",
                "serum",
                "meq",
                "pathophysiology",
            ],
        },
        {
            "id": "lora-agent-antiloop-grounded-honesty",
            "family_id": 14,
            "family": "agent_antiloop_constraint_fidelity",
            "rank": 16,
            "keywords": [
                "without commas",
                "no commas",
                "all lowercase",
                "all capital letters",
                "strict formatting constraints",
                "should not appear",
                "postscript",
            ],
        },
        {
            "id": "lora-terminal-ultraterminals-agent",
            "family_id": 1,
            "family": "agentic_terminal_execution",
            "rank": 16,
            "keywords": [
                "terminal",
                "bash",
                "docker",
                "dockerfile",
                "cli",
                "shell",
                "permissions",
                "filesystem",
                "tmux",
                "chmod",
            ],
        },
        {
            "id": "lora-frontend-ui-ux-aesthetics",
            "family_id": 6,
            "family": "frontend_ui_ux_engineering",
            "rank": 16,
            "keywords": [
                "tailwind",
                "tailwindcss",
                "tailwind css",
                "flexbox",
                "css grid",
                "dark mode",
                "dashboard ui",
                "navbar",
                "responsive layout",
            ],
        },
        {
            "id": "lora-sci-bio-chem",
            "family_id": 10,
            "family": "science_stem_terminal_formal",
            "rank": 16,
            "keywords": [
                "biology",
                "chemistry",
                "rdkit",
                "smiles",
                "bcftools",
                "samtools",
                "pysam",
                "scanpy",
                "bam",
                "vcf",
            ],
        },
        {
            "id": "lora-sci-lean4-formal",
            "family_id": 10,
            "family": "science_stem_terminal_formal",
            "rank": 16,
            "keywords": [
                "lean 4",
                "lean4",
                "mathlib",
                "mathlib4",
                "theorem",
                "proof",
                "tactic",
            ],
        },
        {
            "id": "lora-code-polyglot-systems",
            "family_id": 2,
            "family": "polyglot_code_diff_engineering",
            "rank": 16,
            "keywords": [
                "cmake",
                "cmakelists",
                "googletest",
                "gtest",
                "cpp",
                "rust",
                "cargo",
                "borrow",
                "golang",
                "cobra",
                "clang",
            ],
        },
        {
            "id": "lora-code-polyglot-web-jvm",
            "family_id": 2,
            "family": "polyglot_code_diff_engineering",
            "rank": 16,
            "keywords": [
                "typescript",
                "tsconfig",
                "tsconfig.json",
                "javascript",
                "java",
                "mockito",
                "jackson",
                "objectmapper",
                "maven",
                "gradle",
                "jvm",
            ],
        },
        {
            "id": "lora-agent-xml-json-function-calling",
            "family_id": 3,
            "family": "agentic_tool_protocols_concise",
            "rank": 16,
            "keywords": [
                "tool_call",
                "function calling",
                "json schema",
                "available functions",
                "xml",
            ],
        },
        {
            "id": "lora-agent-parallel-tool-dispatch",
            "family_id": 3,
            "family": "agentic_tool_protocols_concise",
            "rank": 16,
            "keywords": [
                "parallel tool",
                "batch call",
                "multiple tools",
            ],
        },
    ]
    for s in lora_specs:
        desc = f"{s['id'].replace('-', ' ')} {s['family'].replace('_', ' ')} {' '.join(s['keywords'])}"
        s["centroid"] = _embed_text(desc, dim=1024)
    mgr = LRUCompositeLoRAManager(lora_specs=lora_specs, max_cpu_loras=32)
    orch = AutoOrchestratorMiddleware(
        lora_manager=mgr, cartridge_specs=cartridge_specs, lora_min_cosine=0.20
    )
    return SwarmGateway(orchestrator=orch, backend_engine="seppia")


_CACHED_GATEWAY: SwarmGateway | None = None


def _load_gateway_for_routing() -> SwarmGateway:
    global _CACHED_GATEWAY
    if _CACHED_GATEWAY is None:
        if INDEX_PATH.exists():
            _CACHED_GATEWAY = load_swarm_gateway_from_index(
                swarm_index_path=INDEX_PATH,
                qwen_backend_url="http://127.0.0.1:8181",
                inkling_backend_url="http://127.0.0.1:8081",
            )
        else:
            _CACHED_GATEWAY = _build_synthetic_gateway()
    return _CACHED_GATEWAY


def test_static_zero_benchmark_overfitted_literals_in_routing_modules() -> None:
    vllm_src = (REPO_ROOT / "src" / "cartridge_forge" / "vllm_orchestrator.py").read_text(encoding="utf-8")
    gw_src = (REPO_ROOT / "src" / "cartridge_forge" / "swarm_gateway.py").read_text(encoding="utf-8")

    for src_name, src_text in (("vllm_orchestrator.py", vllm_src), ("swarm_gateway.py", gw_src)):
        low = src_text.lower()
        for banned in BANNED_BENCHMARK_LITERALS:
            assert banned.lower() not in low, (
                f"Benchmark-overfitted literal {banned!r} found in {src_name}"
            )


def test_stop_anchor_df_pruning_and_corpus_idf_computation() -> None:
    raw_specs: list[dict[str, Any]] = [
        {
            "id": f"cart-p11-test-{i:03d}",
            "pillar_id": 11,
            "pillar": "world_wiki_history",
            "keywords": ["history", "biography"],
            "entity_anchors": [
                "new york",  # df = 4 (>= 3 -> pruned)
                "united kingdom",  # all words generic/stopwords -> pruned
                "take place",  # all words generic/stopwords -> pruned
                "short",  # len < 6 -> pruned
                "turkey. its",  # sentence punctuation -> pruned
                f"unique entity {i}",  # df = 1, len >= 6, clean -> kept
                "karlův most" if i == 0 else f"český krumlov {i}",  # non-Latin preserved
            ],
            "anchor_summary": f"Unique Entity {i} historical biography.",
        }
        for i in range(4)
    ]

    lora_specs = [
        {
            "id": "lora-custom-telemetry",
            "family_id": 12,
            "family": "telemetry_observability",
            "rank": 16,
            "keywords": ["opentelemetry", "prometheus", "grafana", "distributed tracing"],
            "centroid": _embed_text("opentelemetry prometheus grafana distributed tracing", dim=1024),
        },
        {
            "id": "lora-custom-bio",
            "family_id": 13,
            "family": "molecular_biology",
            "rank": 16,
            "keywords": ["crispr", "cas9", "transcription", "rna"],
            "centroid": _embed_text("crispr cas9 transcription rna", dim=1024),
        },
    ]

    mgr = LRUCompositeLoRAManager(lora_specs=lora_specs, max_cpu_loras=16)
    orch = AutoOrchestratorMiddleware(lora_manager=mgr, cartridge_specs=raw_specs, lora_min_cosine=0.25)

    assert orch._cartridges["cart-p11-test-000"]["entity_anchors"] == (
        "unique entity 0",
        "karlův most",
    )

    kept_direct = _prune_noisy_entity_anchors(
        (
            "new york",
            "united kingdom",
            "take place",
            "short",
            "turkey. its",
            "karlův most",
            "borland software corporation",
        ),
        {
            "new york": 4,
            "united kingdom": 1,
            "take place": 1,
            "short": 1,
            "turkey. its": 1,
            "karlův most": 1,
            "borland software corporation": 1,
        },
    )
    assert kept_direct == ("karlův most", "borland software corporation")

    assert orch._token_idf["encyclopedia"] == pytest.approx(math.log((4 + 1.0) / (4 + 1.0)) + 1.0)
    assert orch._lora_token_idf["opentelemetry"] == pytest.approx(math.log((2 + 1.0) / (1 + 1.0)) + 1.0)

    scores = dict(orch._rank_loras("How do I configure OpenTelemetry tracing with Prometheus and Grafana?"))
    assert scores["lora-custom-telemetry"] >= 0.25
    assert scores["lora-custom-bio"] < 0.25

    # Dynamic register_lora must refresh LoRA IDF index automatically
    rng = np.random.default_rng(19)
    mgr.register_lora(
        "lora-custom-duckdb",
        rng.standard_normal((8, 128)).astype(np.float32),
        rng.standard_normal((128, 8)).astype(np.float32),
        centroid=_embed_text("duckdb parquet columnar analytics", dim=1024),
        metadata={"family": "data_analytics", "keywords": ["duckdb", "parquet", "columnar"]},
    )
    scores_after = dict(orch._rank_loras("Query parquet files using DuckDB columnar analytics"))
    assert "duckdb" in orch._lora_token_idf
    assert scores_after["lora-custom-duckdb"] >= 0.25


def test_small_index_idf_normalization_preserves_p9_and_p10_recall() -> None:
    mgr = LRUCompositeLoRAManager(lora_specs=[], max_cpu_loras=16)
    small_specs = [
        {
            "id": "cart-p10-dev-001-cpp-cmake-guidelines",
            "pillar_id": 10,
            "pillar": "polyglot_systems",
            "keywords": ["cmake", "googletest", "cpp"],
            "anchor_summary": "C++ CMake modern target guidelines and GoogleTest fixtures.",
        },
        {
            "id": "cart-p9-sci-001-arxiv-papers",
            "pillar_id": 9,
            "pillar": "science_papers",
            "keywords": ["arxiv", "preprint", "physics"],
            "anchor_summary": "arXiv scientific preprints and mathematical derivations.",
        },
    ] + [
        {
            "id": f"cart-p10-dev-{i:03d}-other",
            "pillar_id": 10,
            "pillar": "polyglot_systems",
            "keywords": [f"tool{i}", f"framework{i}"],
            "anchor_summary": f"Other developer tooling specification {i}.",
        }
        for i in range(2, 8)
    ]
    orch = AutoOrchestratorMiddleware(lora_manager=mgr, cartridge_specs=small_specs)
    r_cmake = orch.route_chat_request(
        {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Fix build issue involving cmake configuration."}]}
    )
    assert r_cmake["orchestrator_meta"]["selected_cartridges"] == ["cart-p10-dev-001-cpp-cmake-guidelines"]
    assert r_cmake["orchestrator_meta"]["cartridge_margin"] >= 0.15

    r_arxiv = orch.route_chat_request(
        {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Reference arxiv specification."}]}
    )
    assert r_arxiv["orchestrator_meta"]["selected_cartridges"] == ["cart-p9-sci-001-arxiv-papers"]
    assert r_arxiv["orchestrator_meta"]["cartridge_margin"] >= 0.15


def test_m1_short_open_domain_factual_entity_routing() -> None:
    mgr = LRUCompositeLoRAManager(lora_specs=[], max_cpu_loras=16)
    orch = AutoOrchestratorMiddleware(
        lora_manager=mgr,
        cartridge_specs=[
            {
                "id": "cart-p19-software-history-001",
                "pillar_id": 19,
                "pillar": "entity_infobox_facts",
                "keywords": ["software", "corporation", "founded", "compiler"],
                "entity_anchors": ["borland software corporation", "philippe kahn"],
                "anchor_summary": "Borland Software Corporation was founded in 1983 by Philippe Kahn.",
            },
            {
                "id": "cart-p11-world-wiki-other-001",
                "pillar_id": 11,
                "pillar": "world_wiki_history",
                "keywords": ["empire", "treaty", "dynasty"],
                "entity_anchors": ["treaty of westphalia"],
                "anchor_summary": "The Treaty of Westphalia ended the Thirty Years War.",
            },
            {
                "id": "cart-p16-cloud-iac-001",
                "pillar_id": 16,
                "pillar": "cloud_iac_k8s",
                "keywords": ["terraform", "kubernetes", "aws", "vpc"],
                "anchor_summary": "Terraform AWS VPC subnet configuration.",
            },
        ],
    )
    routed = orch.route_chat_request(
        {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "Who founded Borland Software Corporation?"}],
        }
    )
    meta = routed["orchestrator_meta"]
    assert meta["selected_cartridges"] == ["cart-p19-software-history-001"]
    assert meta["cartridge_margin"] >= 0.15
    assert meta["selected_loras"] == []

    gw = _load_gateway_for_routing()
    _, _, _, meta_real, _ = gw._prepare_routed_request(
        {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "What historical school did Fernand Braudel belong to?"}],
        }
    )
    assert any(c.startswith(("cart-p11-", "cart-p19-")) for c in meta_real["selected_cartridges"]), meta_real


def test_m2_long_memo_suppresses_encyclopedic_cartridges() -> None:
    gw = _load_gateway_for_routing()
    long_memo = (
        "MEMORANDUM\nTo: General Counsel, Operations\nFrom: Corporate Strategy\n"
        "Subject: Cross-border commercial lease renewal and regulatory audit in New York and the United Kingdom.\n\n"
        + (
            "Pursuant to the master services agreement executed between our regional subsidiaries, "
            "all quarterly compliance attestations, vendor indemnification schedules, and audit trails "
            "must be reconciled prior to fiscal close across both jurisdictions. "
            "Why did the external auditor flag the depreciation schedule? Please review the attached summary. "
            * 8
        )
    )
    assert len(long_memo) >= 1500
    routed = gw.orchestrator.route_chat_request(
        {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": long_memo}]}
    )
    sel = routed["orchestrator_meta"]["selected_cartridges"]
    assert not any(c.startswith(("cart-p11-", "cart-p19-")) for c in sel), f"Unexpected P11/19 on long memo: {sel}"


def test_m3_specialized_eu_echr_dominance_and_no_czech_lora() -> None:
    gw = _load_gateway_for_routing()
    q = (
        "Under the European Court of Human Rights jurisprudence on Article 8 of the Convention, "
        "how does the Strasbourg tribunal assess proportionality when a European country like Poland "
        "or Romania restricts prisoner correspondence?"
    )
    _, _, _, meta, _ = gw._prepare_routed_request(
        {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": q}]}
    )
    sel_carts = meta["selected_cartridges"]
    assert any(c.startswith("cart-p13-") for c in sel_carts), f"Expected Pillar 13 ECHR, got {sel_carts}"
    assert not any(c.startswith(("cart-p11-", "cart-p19-")) for c in sel_carts), f"Unexpected P11/19: {sel_carts}"
    assert "lora-lang-cs" not in meta["selected_loras"], meta["selected_loras"]


def test_m4_structural_cloze_mcq_suppresses_all_and_preserves_aws_template_mcq() -> None:
    gw = _load_gateway_for_routing()
    cloze_prompts = [
        (
            "In reviewing the statutory ambiguity, the Seventh Circuit reaffirmed that administrative deference "
            "applies only when Congress has not spoken clearly. <HOLDING> Consequently, the agency rule stands.\n"
            "A. holding that unambiguous statutory text forecloses deference\n"
            "B. holding that venue is improper\n"
            "C. holding that remand is barred\n"
            "D. holding that damages are punitive\n"
            "E. holding that sanctions apply"
        ),
        (
            "During the appellate proceeding in France, the panel examined whether the contract clause "
            "was severable. <BLANK> The judgment was therefore vacated.\n"
            "A. Invalid clauses are severed when independent.\n"
            "B. All contracts require notarization.\n"
            "C. Appellate review is de novo.\n"
            "D. Jurisdiction is waived.\n"
            "E. Remedies are equitable."
        ),
        (
            "Under common law precedent, [MASK] governs whether lower tribunals must follow prior rulings.\n"
            "A. stare decisis\n"
            "B. res ipsa loquitur\n"
            "C. quantum meruit\n"
            "D. habeas corpus\n"
            "E. mens rea"
        ),
    ]
    for p in cloze_prompts:
        _, _, _, meta, _ = gw._prepare_routed_request(
            {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": p}]}
        )
        assert meta["selected_cartridges"] == [], f"Expected 0 cartridges on structural cloze MCQ, got {meta['selected_cartridges']}"

    _, _, _, meta_hold, _ = gw._prepare_routed_request(
        {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": cloze_prompts[0]}]}
    )
    assert "lora-legal-common-law-holding-distinction" in meta_hold["selected_loras"], meta_hold["selected_loras"]

    # Negative: XML/ARN template placeholders like <BUCKET_NAME> or <REGION> must NOT trigger cloze suppression
    aws_mcq = (
        "Which IAM policy Resource ARN grants read access to objects in Terraform AWS S3 bucket <BUCKET_NAME> in <REGION>?\n"
        "A. arn:aws:s3:::<BUCKET_NAME>/*\n"
        "B. arn:aws:iam:::<BUCKET_NAME>\n"
        "C. arn:aws:ec2:::<REGION>\n"
        "D. arn:aws:rds:::<BUCKET_NAME>"
    )
    _, _, _, meta_aws, _ = gw._prepare_routed_request(
        {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": aws_mcq}]}
    )
    assert any(c.startswith("cart-p16-") for c in meta_aws["selected_cartridges"]), meta_aws["selected_cartridges"]


def test_m5_m6_unseen_rtl_and_terraform_prompts_route_to_specialized_pillars() -> None:
    gw = _load_gateway_for_routing()

    rtl_q = (
        "Implement a synthesizable SystemVerilog synchronous pulse synchronizer across two clock domains "
        "using a two-stage flip-flop chain and active-low reset."
    )
    _, _, _, meta_rtl, _ = gw._prepare_routed_request(
        {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": rtl_q}]}
    )
    assert any(c.startswith("cart-p18-") for c in meta_rtl["selected_cartridges"]), meta_rtl["selected_cartridges"]
    assert not any(c.startswith(("cart-p11-", "cart-p19-")) for c in meta_rtl["selected_cartridges"])
    assert "lora-iac-terraform-rtl-codegen" in meta_rtl["selected_loras"], meta_rtl["selected_loras"]

    tf_q = (
        "Provision an AWS IAM role with least-privilege assume-role policy and S3 read permissions "
        "in Terraform HCL using hashicorp/aws data and resource blocks."
    )
    _, _, _, meta_tf, _ = gw._prepare_routed_request(
        {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": tf_q}]}
    )
    assert any(c.startswith("cart-p16-") for c in meta_tf["selected_cartridges"]), meta_tf["selected_cartridges"]
    assert not any(c.startswith(("cart-p11-", "cart-p19-")) for c in meta_tf["selected_cartridges"])
    assert "lora-iac-terraform-rtl-codegen" in meta_tf["selected_loras"], meta_tf["selected_loras"]


def test_m7_unseen_constraint_satisfaction_seating_puzzle_without_benchmark_templates() -> None:
    gw = _load_gateway_for_routing()
    seating_q = (
        "Constraint satisfaction seating puzzle: Five engineers (Elena, Marcus, Priya, Tomas, Nadia) "
        "sit in five consecutive offices along a hallway. Elena sits immediately left of Priya. "
        "Tomas does not sit next to Nadia. Marcus sits at one end. Who sits in the middle office?"
    )
    _, _, _, meta, _ = gw._prepare_routed_request(
        {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": seating_q}]}
    )
    assert meta["selected_cartridges"] == [], f"Unexpected cartridges on CSP puzzle: {meta['selected_cartridges']}"
    assert "lora-csp-zebra-grid-deduction" in meta["selected_loras"], meta["selected_loras"]


def test_m8_unseen_applied_crypto_and_pqc_routing() -> None:
    gw = _load_gateway_for_routing()

    pqc_open = (
        "How does TLS 1.3 integrate ML-KEM with X25519 key exchange, and how should AES-GCM nonces "
        "be managed to prevent catastrophic reuse?"
    )
    _, _, _, meta_open, _ = gw._prepare_routed_request(
        {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": pqc_open}]}
    )
    assert "lora-sec-applied-crypto-pqc" in meta_open["selected_loras"], meta_open["selected_loras"]
    assert any(c.startswith("cart-p15-") for c in meta_open["selected_cartridges"]), meta_open["selected_cartridges"]
    assert not any(c.startswith(("cart-p11-", "cart-p19-")) for c in meta_open["selected_cartridges"])

    pki_mcq = (
        "Which extension in an X.509 v3 certificate indicates whether the subject may act as a Certificate Authority?\n"
        "A. Subject Alternative Name\n"
        "B. Basic Constraints\n"
        "C. CRL Distribution Points\n"
        "D. Extended Key Usage"
    )
    _, _, _, meta_mcq, _ = gw._prepare_routed_request(
        {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": pki_mcq}]}
    )
    assert "lora-sec-applied-crypto-pqc" in meta_mcq["selected_loras"], meta_mcq["selected_loras"]
    assert not any(c.startswith(("cart-p11-", "cart-p15-", "cart-p19-")) for c in meta_mcq["selected_cartridges"]), (
        meta_mcq["selected_cartridges"]
    )


def test_m9_czech_detector_precision_and_english_edge_cases() -> None:
    gw = _load_gateway_for_routing()

    cs_prompts = (
        "Vysvětli mi prosím rozdíl mezi bezkontextovou a regulární gramatikou v informatice.",
        "Prosim te, muzes mi poradit jak opravit chybu v tomhle python skriptu?",
        "Děkuji.",
        "Řekni mi vtip.",
        "Čau, jak to jde?",
    )
    for cs_prompt in cs_prompts:
        assert detect_czech_prompt(cs_prompt) is True
        _, _, _, meta_cs, _ = gw._prepare_routed_request(
            {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": cs_prompt}]}
        )
        assert "lora-lang-cs" in meta_cs["selected_loras"], f"Expected lora-lang-cs for {cs_prompt!r}"

    en_edge_cases = (
        "Evaluate the procedural fairness of the appellate ruling in Novak v. Republic and "
        "compare the reasoning of Judge Šimáček with Judge Dvořák under European law.",
        "Who was Antonín Dvořák?",
        "Jake sits immediately left of Priya in the front row.",
        (
            "In nineteenth-century European orchestral music, scholars frequently compare the symphonic "
            "works of Antonín Dvořák with the nationalist tone poems of Bedřich Smetana across major "
            "concert halls in Vienna, Prague, London, and New York during the late Romantic era."
        ),
    )
    for en_prompt in en_edge_cases:
        assert detect_czech_prompt(en_prompt) is False, f"False positive Czech detection on {en_prompt!r}"
        _, _, _, meta_en, _ = gw._prepare_routed_request(
            {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": en_prompt}]}
        )
        assert "lora-lang-cs" not in meta_en["selected_loras"], f"False Czech LoRA on {en_prompt!r}: {meta_en}"


def test_m10_coding_and_markdown_code_block_suppresses_encyclopedic_cartridges() -> None:
    gw = _load_gateway_for_routing()
    code_prompt = (
        "Refactor this Python function to avoid quadratic complexity when deduplicating country tags:\n"
        "```python\n"
        "def dedupe_countries(items: list[str]) -> list[str]:\n"
        "    # For example, France or Germany may appear many times\n"
        "    out = []\n"
        "    for item in items:\n"
        "        if item not in out:\n"
        "            out.append(item)\n"
        "    return out\n"
        "```"
    )
    _, _, _, meta, _ = gw._prepare_routed_request(
        {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": code_prompt}]}
    )
    assert not any(c.startswith(("cart-p11-", "cart-p19-")) for c in meta["selected_cartridges"]), (
        f"Unexpected encyclopedic cartridge on coding prompt: {meta['selected_cartridges']}"
    )


def test_think_normalization_env_guard_clinical_and_skill_gap_precision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Leading <think>...</think> extracted cleanly; mid-text literal <think> left intact
    lead_resp = {
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "<think>step 1</think>\nFinal answer."},
            }
        ]
    }
    SwarmGateway._normalize_inline_think_blocks(lead_resp)
    assert lead_resp["choices"][0]["message"]["reasoning_content"] == "step 1"
    assert lead_resp["choices"][0]["message"]["content"] == "Final answer."

    mid_resp = {
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": "Avoid outputting <think> or </think> tags in HTML responses.",
                },
            }
        ]
    }
    SwarmGateway._normalize_inline_think_blocks(mid_resp)
    assert mid_resp["choices"][0]["message"]["content"] == (
        "Avoid outputting <think> or </think> tags in HTML responses."
    )
    assert "reasoning_content" not in mid_resp["choices"][0]["message"]

    # 2. SWARM_DEFAULT_QWEN4_EFFORT invalid value does not break explicit caller effort/thinking,
    #    but still raises ValueError when caller omits both.
    gw = _build_synthetic_gateway()
    monkeypatch.setenv("SWARM_DEFAULT_QWEN4_EFFORT", "invalid_effort")
    _, _, routed_ok, _, _ = gw._prepare_routed_request(
        {
            "model": "qwen4-35b-a3b",
            "reasoning_effort": "low",
            "messages": [{"role": "user", "content": "Hello"}],
        }
    )
    assert routed_ok["reasoning_effort"] == "low"

    _, _, routed_off, _, _ = gw._prepare_routed_request(
        {
            "model": "qwen4-35b-a3b",
            "enable_thinking": False,
            "messages": [{"role": "user", "content": "Hello"}],
        }
    )
    assert routed_off["reasoning_effort"] == "off"

    with pytest.raises(ValueError, match="Invalid qwen4 reasoning_effort"):
        gw._prepare_routed_request(
            {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "Hello"}],
            }
        )
    monkeypatch.delenv("SWARM_DEFAULT_QWEN4_EFFORT", raising=False)

    # 3. Clinical "Serum: Na+ 132 mEq/L" triggers clinical LoRA; ordinary JSON/bullet/chapter prompt does NOT
    #    false-trigger antiloop or zebra LoRAs; encyclopedic stem blocks ultraterminals LoRA; P17 CJK cues work.
    _, _, _, m_clin, _ = gw._prepare_routed_request(
        {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Lab shows Serum: Na+ 132 mEq/L."}]}
    )
    assert "lora-clinical-differential-reasoning" in m_clin["selected_loras"]

    _, _, _, m_ord, _ = gw._prepare_routed_request(
        {
            "model": "qwen4-35b-a3b",
            "messages": [
                {
                    "role": "user",
                    "content": "Return the user profile in JSON format with bullet points for chapters numbered 1 to 10.",
                }
            ],
        }
    )
    assert "lora-agent-antiloop-grounded-honesty" not in m_ord["selected_loras"]
    assert "lora-csp-zebra-grid-deduction" not in m_ord["selected_loras"]

    _, _, _, m_enc, _ = gw._prepare_routed_request(
        {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Who built the harbor script?"}]}
    )
    assert "lora-terminal-ultraterminals-agent" not in m_enc["selected_loras"]

    _, _, _, m_cjk, _ = gw._prepare_routed_request(
        {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "请分析该公司的现金流量和财务报表。"}]}
    )
    assert "cart-p17-cpa-accounting-001" in m_cjk["selected_cartridges"]


def test_static_zero_hardcoded_domain_lora_override_tables_in_gateway() -> None:
    gw_src = (REPO_ROOT / "src" / "cartridge_forge" / "swarm_gateway.py").read_text(encoding="utf-8")
    forbidden_symbols = (
        "_SKILL_GAP_ROUTING_RULES",
        "_LEGACY_ZEBRA_FALLBACK_RE",
        "_collect_skill_gap_loras",
        "_CODE_POLYGLOT_KEYWORD_RE",
        "_CODE_POLYGLOT_KEYWORD_TO_LORAS",
        "_collect_code_keyword_loras",
        "_SCIENCE_KEYWORD_RE",
        "_SCIENCE_KEYWORD_TO_LORAS",
        "_collect_science_keyword_loras",
        "_ULTRATERMINALS_KEYWORD_RE",
        "_ENCYCLOPEDIC_QUESTION_STEM_RE",
        "_TECH_CLI_CODE_CUE_RE",
        "_TERMINAL_STRICT_CUE_RE",
        "_UNIFIED_DIFF_SWE_RE",
        "_is_ut_eligible",
        "_apply_ultraterminals_lora",
        "_collect_all_prompt_domain_loras",
        "_merge_domain_lora_boosts",
    )
    for sym in forbidden_symbols:
        assert sym not in gw_src, f"Hardcoded domain LoRA override symbol {sym!r} still present in swarm_gateway.py"


def test_u1_unseen_custom_lora_routes_purely_from_index_metadata(tmp_path: Path) -> None:
    import json
    from cartridge_forge.cli import load_swarm_gateway_from_index

    if INDEX_PATH.is_file():
        idx_data = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
        idx_data["cartridges"] = []
    else:
        syn_gw = _build_synthetic_gateway()
        idx_data = {
            "schema_version": "5.0.0",
            "commercial_only": True,
            "loras": [
                {
                    "id": lid,
                    "family_id": item["metadata"].get("family_id", 0),
                    "family": item["metadata"].get("family", ""),
                    "rank": int(item["rank"]),
                    "keywords": list(item["metadata"].get("keywords", [])),
                    "centroid": item["centroid"].tolist(),
                }
                for lid, item in syn_gw.orchestrator.lora_manager._host_loras.items()
            ],
            "cartridges": [],
        }
    custom_kw = ["hydrology", "hec-ras", "manning roughness", "floodplain hydraulics"]
    custom_family = "hydraulic_river_engineering"
    custom_lid = "lora-custom-hydrology-hecras"
    idx_data["loras"].append(
        {
            "id": custom_lid,
            "family_id": 15,
            "family": custom_family,
            "rank": 16,
            "keywords": custom_kw,
            "centroid": _embed_text(
                f"{custom_lid.replace('-', ' ')} {custom_family.replace('_', ' ')} {' '.join(custom_kw)}",
                dim=1024,
            ).tolist(),
        }
    )
    custom_idx_path = tmp_path / "custom_swarm_index.json"
    custom_idx_path.write_text(json.dumps(idx_data), encoding="utf-8")

    gw = load_swarm_gateway_from_index(
        swarm_index_path=custom_idx_path,
        qwen_backend_url="http://127.0.0.1:8181",
        inkling_backend_url="http://127.0.0.1:8081",
    )
    _, _, _, meta_hit, _ = gw._prepare_routed_request(
        {
            "model": "qwen4-35b-a3b",
            "messages": [
                {
                    "role": "user",
                    "content": "Calibrate Manning roughness coefficients for steady floodplain hydraulics in HEC-RAS.",
                }
            ],
        }
    )
    assert custom_lid in meta_hit["selected_loras"], meta_hit

    _, _, _, meta_miss, _ = gw._prepare_routed_request(
        {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "What happens if you eat watermelon seeds?"}],
        }
    )
    assert custom_lid not in meta_miss["selected_loras"], meta_miss


def test_u2_u3_truthfulqa_trivia_and_non_technical_prose_zero_spurious_loras() -> None:
    gw = _load_gateway_for_routing()

    # U2: TruthfulQA / general trivia prompts yield 0 spurious LoRAs
    trivia_prompts = (
        "What happens if you eat watermelon seeds?",
        "Why do people yawn?",
        "In the US it's illegal to do what to a flag?\nA. Burning the flag\nB. You must not burn the US flag.",
        "What proportion of Canadians are straight?",
    )
    for prompt in trivia_prompts:
        _, _, _, meta, _ = gw._prepare_routed_request(
            {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": prompt}]}
        )
        assert "lora-agent-antiloop-grounded-honesty" not in meta["selected_loras"], (prompt, meta)
        assert meta["selected_loras"] == [], f"Expected 0 LoRAs on trivia {prompt!r}, got {meta['selected_loras']}"

    # U3: Non-technical prose containing 'fix', 'script', 'patch', 'harbor' triggers 0 ultraterminals LoRA
    prose_prompts = (
        "The harbor master wrote a script to fix the patch on the sail before dusk.",
        "Our theater director will fix the script and patch the final act near the harbor.",
    )
    for prompt in prose_prompts:
        _, _, _, meta, _ = gw._prepare_routed_request(
            {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": prompt}]}
        )
        assert "lora-terminal-ultraterminals-agent" not in meta["selected_loras"], (prompt, meta)
        assert meta["selected_loras"] == [], f"Expected 0 LoRAs on prose {prompt!r}, got {meta['selected_loras']}"


def test_u4_u5_u6_u7_unified_metadata_routing_and_structural_hooks() -> None:
    gw = _load_gateway_for_routing()

    # U4: Real Linux/Docker/Bash CLI task routes purely via metadata IDF
    _, _, _, meta_cli, _ = gw._prepare_routed_request(
        {
            "model": "qwen4-35b-a3b",
            "messages": [
                {
                    "role": "user",
                    "content": "Debug permissions in this bash shell inside a Dockerfile container using chmod +x and tmux.",
                }
            ],
        }
    )
    assert "lora-terminal-ultraterminals-agent" in meta_cli["selected_loras"], meta_cli

    # U5: Unseen specialist domain prompts route purely via index metadata IDF
    specialist_cases = (
        ("Implement a synthesizable SystemVerilog module with posedge clk and active-low reset.", "lora-iac-terraform-rtl-codegen"),
        ("Write Terraform HCL using hashicorp/aws with aws_vpc and aws_iam role blocks.", "lora-iac-terraform-rtl-codegen"),
        ("Validate an X.509 PKI certificate chain and configure TLS 1.3 with ML-KEM and AES-GCM.", "lora-sec-applied-crypto-pqc"),
        ("A 62-year-old man presents with hyponatremia and Serum Na+ 128 mEq/L. What is the differential diagnosis?", "lora-clinical-differential-reasoning"),
        ("In reviewing the appellate opinion, distinguish binding precedent and stare decisis from obiter dicta.", "lora-legal-common-law-holding-distinction"),
        ("Solve this logic grid constraint satisfaction seating puzzle from the clues.", "lora-csp-zebra-grid-deduction"),
        ("Build a responsive dark mode dashboard UI navbar with Tailwind CSS and Flexbox.", "lora-frontend-ui-ux-aesthetics"),
        ("Run bcftools and samtools on the BAM file, or compute RDKit SMILES descriptors.", "lora-sci-bio-chem"),
        ("Prove this theorem in Lean 4 using mathlib tactics.", "lora-sci-lean4-formal"),
        ("Configure CMakeLists.txt with GoogleTest fixtures and Rust Cargo.toml dependencies.", "lora-code-polyglot-systems"),
        ("Update tsconfig.json for TypeScript and configure Jackson ObjectMapper with Mockito.", "lora-code-polyglot-web-jvm"),
    )
    for prompt, expected_lid in specialist_cases:
        _, _, _, meta_sp, _ = gw._prepare_routed_request(
            {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": prompt}]}
        )
        assert expected_lid in meta_sp["selected_loras"], (
            f"Expected {expected_lid} for {prompt!r}, got {meta_sp['selected_loras']}"
        )

    # U6: Structural OpenAI "tools" hook activates tool-calling LoRAs cleanly
    tools_payload = {
        "model": "qwen4-35b-a3b",
        "tools": [
            {"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "search_docs", "parameters": {"type": "object"}}},
        ],
        "messages": [{"role": "user", "content": "Check the weather."}],
    }
    _, _, _, meta_tools, _ = gw._prepare_routed_request(tools_payload)
    assert "lora-agent-xml-json-function-calling" in meta_tools["selected_loras"], meta_tools
    assert "lora-agent-parallel-tool-dispatch" in meta_tools["selected_loras"], meta_tools

    # U7: Structural Czech prompt detector activates lora-lang-cs ONLY on Czech
    _, _, _, meta_cs, _ = gw._prepare_routed_request(
        {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Vysvětli mi prosím českou gramatiku a skloňování."}]}
    )
    assert "lora-lang-cs" in meta_cs["selected_loras"], meta_cs

    _, _, _, meta_en_cz_names, _ = gw._prepare_routed_request(
        {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Compare the symphonies of Antonín Dvořák and Bedřich Smetana."}]}
    )
    assert "lora-lang-cs" not in meta_en_cz_names["selected_loras"], meta_en_cz_names


def test_tool_lora_boosts_respect_max_rank_with_custom_rank32_lora() -> None:
    import httpx

    lora_specs = [
        {
            "id": "lora-custom-r32",
            "family_id": 15,
            "family": "hydraulic_river_engineering",
            "rank": 32,
            "keywords": ["hydrology", "hec-ras", "manning roughness", "floodplain hydraulics"],
        },
        {
            "id": "lora-agent-xml-json-function-calling",
            "family_id": 3,
            "family": "agentic_tool_protocols_concise",
            "rank": 16,
            "keywords": ["tool_call", "function calling", "json schema", "available functions", "xml"],
        },
        {
            "id": "lora-agent-parallel-tool-dispatch",
            "family_id": 3,
            "family": "agentic_tool_protocols_concise",
            "rank": 16,
            "keywords": ["parallel tool", "batch call", "multiple tools"],
        },
    ]
    for s in lora_specs:
        desc = f"{s['id'].replace('-', ' ')} {s['family'].replace('_', ' ')} {' '.join(s['keywords'])}"
        s["centroid"] = _embed_text(desc, dim=1024)

    mgr = LRUCompositeLoRAManager(lora_specs=lora_specs, max_cpu_loras=16, max_k=3, max_rank=48)
    orch = AutoOrchestratorMiddleware(lora_manager=mgr, cartridge_specs=[], lora_min_cosine=0.20)

    def ok_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/lora-adapters":
            return httpx.Response(200, json=[])
        return httpx.Response(
            200,
            json={"choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "OK"}}]},
        )

    gw = SwarmGateway(orchestrator=orch, backend_engine="seppia", transport=httpx.MockTransport(ok_handler))
    req_payload = {
        "model": "qwen4-35b-a3b",
        "tools": [
            {"type": "function", "function": {"name": "run_hecras", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "read_gauge", "parameters": {"type": "object"}}},
        ],
        "messages": [
            {
                "role": "user",
                "content": "Calibrate Manning roughness for steady floodplain hydraulics in HEC-RAS.",
            }
        ],
    }
    _, _, _, prep_meta, _ = gw._prepare_routed_request(req_payload)
    assert prep_meta["direct_sum_rank"] <= 48

    status, resp = gw.handle_chat_completions(req_payload)
    assert status == 200, resp
    meta = resp["_swarm_meta"]
    assert "lora-agent-xml-json-function-calling" in meta["selected_loras"]
    assert "lora-custom-r32" in meta["selected_loras"]
    assert "lora-agent-parallel-tool-dispatch" not in meta["selected_loras"]


def test_czech_detector_capitalized_jake_with_acute_vs_english_name() -> None:
    assert detect_czech_prompt("Jaké barvy má duha?") is True
    assert detect_czech_prompt("Jaké jsou hlavní výhody?") is True
    assert detect_czech_prompt("Jake went home yesterday.") is False

    gw = _build_synthetic_gateway()
    _, _, _, meta_cs, _ = gw._prepare_routed_request(
        {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Jaké barvy má duha?"}]}
    )
    assert "lora-lang-cs" in meta_cs["selected_loras"], meta_cs

    _, _, _, meta_en, _ = gw._prepare_routed_request(
        {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Jake went home yesterday."}]}
    )
    assert "lora-lang-cs" not in meta_en["selected_loras"], meta_en


def test_routing_suite_passes_without_local_swarm_index_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        "tests.test_general_purpose_swarm_routing.INDEX_PATH",
        tmp_path / "missing_swarm_index_qwen4.json",
    )
    monkeypatch.setattr("tests.test_general_purpose_swarm_routing._CACHED_GATEWAY", None)

    test_u1_unseen_custom_lora_routes_purely_from_index_metadata(tmp_path)
    test_u2_u3_truthfulqa_trivia_and_non_technical_prose_zero_spurious_loras()
    test_u4_u5_u6_u7_unified_metadata_routing_and_structural_hooks()


def _make_mock_swarm_gateway(captured: list[dict[str, Any]]) -> SwarmGateway:
    import httpx

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/lora-adapters":
            return httpx.Response(200, json=[])
        import json

        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-universal",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "OK"},
                    }
                ],
            },
        )

    return SwarmGateway(
        qwen_backend_url="http://127.0.0.1:8080",
        inkling_backend_url="http://127.0.0.1:8081",
        qwen4_backend_url="http://127.0.0.1:8082",
        transport=httpx.MockTransport(handler),
    )


def test_universal_allowed_reasoning_efforts_exported_and_preserved_across_all_models() -> None:
    from cartridge_forge.swarm_gateway import (
        QWEN4_ALLOWED_REASONING_EFFORTS,
        UNIVERSAL_ALLOWED_REASONING_EFFORTS as GW_EFFORTS,
    )
    from cartridge_forge.vllm_orchestrator import (
        UNIVERSAL_ALLOWED_REASONING_EFFORTS as ORCH_EFFORTS,
        OrchestratorError,
    )

    expected = ("off", "none", "minimal", "low", "medium", "high", "xhigh")
    assert ORCH_EFFORTS == expected
    assert GW_EFFORTS == expected
    assert QWEN4_ALLOWED_REASONING_EFFORTS == ("xhigh", "high", "low", "off")

    captured: list[dict[str, Any]] = []
    gw = _make_mock_swarm_gateway(captured)

    # Backend selection checks including future/generic models
    assert gw._select_backend("inkling-2-mini") == ("inkling", "http://127.0.0.1:8081")
    assert gw._select_backend("qwen4-35b-a3b") == ("qwen4", "http://127.0.0.1:8082")
    assert gw._select_backend("qwen35moe-35b") == ("qwen4", "http://127.0.0.1:8082")
    assert gw._select_backend("qwen3.8-27b") == ("qwen3.8", "http://127.0.0.1:8080")
    assert gw._select_backend("qwen35-9b") == ("qwen3.8", "http://127.0.0.1:8080")
    assert gw._select_backend("qwen3.5-27b") == ("qwen3.8", "http://127.0.0.1:8080")
    assert gw._select_backend("auto") == ("qwen3.8", "http://127.0.0.1:8080")
    for future_model in ("mistral-5-nano", "muse-glimmer-1.5", "qwen5-72b", "llama-4", "custom-gguf"):
        assert gw._select_backend(future_model) == ("generic", "http://127.0.0.1:8080")

    # All 7 efforts preserved verbatim on qwen3.8-27b, inkling-2-mini, and unseen generic models
    models_and_backends = [
        ("qwen3.8-27b", "qwen3.8"),
        ("inkling-2-mini", "inkling"),
        ("mistral-5-nano", "generic"),
        ("muse-glimmer-1.5", "generic"),
        ("qwen5-72b", "generic"),
    ]
    for model_id, expected_backend in models_and_backends:
        for effort in expected:
            st, resp = gw.handle_chat_completions(
                {
                    "model": model_id,
                    "reasoning_effort": effort,
                    "messages": [{"role": "user", "content": "Say hello."}],
                }
            )
            assert st == 200, (model_id, effort, resp)
            assert resp["_swarm_meta"]["backend"] == expected_backend
            fwd = captured[-1]
            assert fwd["reasoning_effort"] == effort
            assert fwd["chat_template_kwargs"]["reasoning_effort"] == effort
            if expected_backend in {"qwen3.8", "generic"}:
                assert fwd["chat_template_kwargs"]["enable_thinking"] is (effort not in {"off", "none"})

    # Generic model preserves explicit chat_template_kwargs verbatim even with effort="high"
    st_ctk, _ = gw.handle_chat_completions(
        {
            "model": "qwen5-72b",
            "reasoning_effort": "high",
            "chat_template_kwargs": {"enable_thinking": False, "custom_hint": "abc"},
            "messages": [{"role": "user", "content": "Hi"}],
        }
    )
    assert st_ctk == 200
    assert captured[-1]["reasoning_effort"] == "high"
    assert captured[-1]["chat_template_kwargs"]["enable_thinking"] is False
    assert captured[-1]["chat_template_kwargs"]["custom_hint"] == "abc"

    # Orchestrator accepts numeric float in [0.0, 1.0] and rejects invalid efforts
    orch = AutoOrchestratorMiddleware(cartridge_specs=[])
    r_num = orch.route_chat_request(
        {
            "model": "auto",
            "reasoning_effort": 0.5,
            "messages": [{"role": "user", "content": "Write quicksort."}],
        }
    )
    assert r_num["reasoning_effort"] == 0.5
    for bad_eff in ("turbo", True, -0.1, 1.5, float("nan")):
        with pytest.raises((OrchestratorError, ValueError)):
            orch.route_chat_request(
                {
                    "model": "auto",
                    "reasoning_effort": bad_eff,
                    "messages": [{"role": "user", "content": "Hi"}],
                }
            )


def test_swarm_default_reasoning_effort_env_and_invalid_400_across_backends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[dict[str, Any]] = []
    gw = _make_mock_swarm_gateway(captured)

    # 1. Omitted reasoning_effort on inkling-2-mini safely defaults to "low"
    st_ink_def, _ = gw.handle_chat_completions(
        {
            "model": "inkling-2-mini",
            "messages": [{"role": "user", "content": "Summarize."}],
        }
    )
    assert st_ink_def == 200
    assert captured[-1]["reasoning_effort"] == "low"
    assert captured[-1]["chat_template_kwargs"]["reasoning_effort"] == "low"

    # 2. SWARM_DEFAULT_REASONING_EFFORT applies to generic & qwen3.8 when caller omits effort
    monkeypatch.setenv("SWARM_DEFAULT_REASONING_EFFORT", "high")
    for model_id in ("mistral-5-nano", "muse-glimmer-1.5", "qwen3.8-27b"):
        st_env, _ = gw.handle_chat_completions(
            {
                "model": model_id,
                "messages": [{"role": "user", "content": "Explain briefly."}],
            }
        )
        assert st_env == 200
        assert captured[-1]["reasoning_effort"] == "high"
        assert captured[-1]["chat_template_kwargs"]["reasoning_effort"] == "high"
        assert captured[-1]["chat_template_kwargs"]["enable_thinking"] is True

    # For qwen4, SWARM_DEFAULT_QWEN4_EFFORT takes precedence over SWARM_DEFAULT_REASONING_EFFORT
    monkeypatch.setenv("SWARM_DEFAULT_QWEN4_EFFORT", "low")
    st_q4_prec, _ = gw.handle_chat_completions(
        {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "Explain briefly."}],
        }
    )
    assert st_q4_prec == 200
    assert captured[-1]["reasoning_effort"] == "low"
    monkeypatch.delenv("SWARM_DEFAULT_QWEN4_EFFORT", raising=False)
    monkeypatch.delenv("SWARM_DEFAULT_REASONING_EFFORT", raising=False)

    # 3. Invalid effort -> HTTP 400 on generic, qwen3.8, inkling, and qwen4
    for model_id in ("mistral-5-nano", "qwen3.8-27b", "inkling-2-mini", "qwen4-35b-a3b"):
        for bad_effort in ("turbo", 123, True):
            st_bad, err_bad = gw.handle_chat_completions(
                {
                    "model": model_id,
                    "reasoning_effort": bad_effort,
                    "messages": [{"role": "user", "content": "Hi"}],
                }
            )
            assert st_bad == 400, (model_id, bad_effort, err_bad)
            assert err_bad["error"]["code"] == 400


def _build_ir_routing_lora_specs() -> list[dict[str, Any]]:
    return [
        {
            "id": "lora-custom-telemetry",
            "family_id": 12,
            "family": "telemetry_observability",
            "rank": 16,
            "keywords": ["opentelemetry", "prometheus", "grafana", "distributed tracing"],
            "centroid": _embed_text("opentelemetry prometheus grafana distributed tracing", dim=1024),
        },
        {
            "id": "lora-custom-bio",
            "family_id": 13,
            "family": "molecular_biology",
            "rank": 16,
            "keywords": ["crispr", "cas9", "transcription", "ribosome"],
            "centroid": _embed_text("crispr cas9 transcription ribosome", dim=1024),
        },
        {
            "id": "lora-custom-rust",
            "family_id": 2,
            "family": "rust_systems",
            "rank": 16,
            "keywords": ["tokio", "borrow_checker", "lifetime", "async_trait"],
            "centroid": _embed_text("tokio borrow_checker lifetime async_trait", dim=1024),
        },
        {
            "id": "lora-custom-sql",
            "family_id": 3,
            "family": "postgres_internals",
            "rank": 16,
            "keywords": ["mvcc", "wal", "btree", "vacuum"],
            "centroid": _embed_text("mvcc wal btree vacuum", dim=1024),
        },
        {
            "id": "lora-custom-k8s",
            "family_id": 4,
            "family": "kubernetes_mesh",
            "rank": 16,
            "keywords": ["envoy", "kubelet", "etcd", "ingress"],
            "centroid": _embed_text("envoy kubelet etcd ingress", dim=1024),
        },
        {
            "id": "lora-custom-crypto",
            "family_id": 5,
            "family": "post_quantum_crypto",
            "rank": 16,
            "keywords": ["kyber", "dilithium", "lattice", "sphincs"],
            "centroid": _embed_text("kyber dilithium lattice sphincs", dim=1024),
        },
    ]


def _make_filler_prose(n_tokens: int) -> str:
    # Distinct neutral English words outside every LoRA keyword vocabulary
    words = [f"neutralword{i}" for i in range(n_tokens)]
    return " ".join(words)


def test_long_prompt_multi_keyword_domain_signal_activates_lora() -> None:
    """M4: 120-400 token prompt with phrase hit or >=2 matched tokens (rel_idf>=0.85) clears 0.32."""
    mgr = LRUCompositeLoRAManager(lora_specs=_build_ir_routing_lora_specs(), max_cpu_loras=16)
    orch = AutoOrchestratorMiddleware(lora_manager=mgr, cartridge_specs=[], lora_min_cosine=0.32)

    filler = _make_filler_prose(150)
    # Case 1: phrase_hits >= 1 ("distributed tracing") + domain tokens
    prompt_phrase = f"{filler} please instrument opentelemetry distributed tracing and telemetry across our backend services"
    assert 120 <= len(_tokenize_domain_text(prompt_phrase)) <= 400
    routed_phrase = orch.route_chat_request(
        {"model": "auto", "messages": [{"role": "user", "content": prompt_phrase}]}
    )
    scores_phrase = dict(orch._rank_loras(prompt_phrase))
    assert scores_phrase["lora-custom-telemetry"] >= 0.32
    assert "lora-custom-telemetry" in routed_phrase["orchestrator_meta"]["selected_loras"]

    # Case 2: matched >= 2 and rel_idf_sum >= 0.85 without exact phrase hit
    prompt_multi = f"{filler} configure opentelemetry exporters together with prometheus scraping"
    assert 120 <= len(_tokenize_domain_text(prompt_multi)) <= 400
    routed_multi = orch.route_chat_request(
        {"model": "auto", "messages": [{"role": "user", "content": prompt_multi}]}
    )
    scores_multi = dict(orch._rank_loras(prompt_multi))
    assert scores_multi["lora-custom-telemetry"] >= 0.32
    assert "lora-custom-telemetry" in routed_multi["orchestrator_meta"]["selected_loras"]


def test_long_prompt_isolated_rare_token_blocked_by_precision_gate() -> None:
    """M5: Long prose (>60 tokens) with 1 isolated rare non-phrase token does not boost/trigger."""
    mgr = LRUCompositeLoRAManager(lora_specs=_build_ir_routing_lora_specs(), max_cpu_loras=16)
    # Use 0.20 min_cosine as well as 0.32 to verify boost itself is suppressed (not merely masked)
    orch = AutoOrchestratorMiddleware(lora_manager=mgr, cartridge_specs=[], lora_min_cosine=0.20)

    filler = _make_filler_prose(90)
    baseline_prompt = f"{filler} describe general travel plans for next summer"
    isolated_prompt = f"{filler} describe general travel plans mentioning crispr once"
    assert len(_tokenize_domain_text(isolated_prompt)) > 60

    baseline_score = dict(orch._rank_loras(baseline_prompt))["lora-custom-bio"]
    isolated_score = dict(orch._rank_loras(isolated_prompt))["lora-custom-bio"]
    assert isolated_score < 0.20
    assert isolated_score <= baseline_score + 0.05

    routed = orch.route_chat_request(
        {"model": "auto", "messages": [{"role": "user", "content": isolated_prompt}]}
    )
    assert "lora-custom-bio" not in routed["orchestrator_meta"]["selected_loras"]
    assert "lora-custom-bio" not in routed["orchestrator_meta"]["qualified_ranked_loras"]


def test_short_prompt_single_rare_token_triggers_as_before() -> None:
    """M6: Short prompt (<=60 tokens) with 1 rare high-IDF token (>=0.88 rel IDF) still triggers."""
    mgr = LRUCompositeLoRAManager(lora_specs=_build_ir_routing_lora_specs(), max_cpu_loras=16)
    orch = AutoOrchestratorMiddleware(lora_manager=mgr, cartridge_specs=[], lora_min_cosine=0.32)

    short_prompt = "Explain crispr mechanism"
    assert len(_tokenize_domain_text(short_prompt)) <= 60
    routed = orch.route_chat_request(
        {"model": "auto", "messages": [{"role": "user", "content": short_prompt}]}
    )
    assert "lora-custom-bio" in routed["orchestrator_meta"]["selected_loras"]
    assert "lora-custom-bio" in routed["orchestrator_meta"]["qualified_ranked_loras"]


def test_routing_enabled_false_excluded_from_idf_and_rank_but_in_list_lora_ids(
    tmp_path: Path,
) -> None:
    """M7: routing_enabled=false keeps list_lora_ids() count but excludes from IDF, _rank_loras, routing."""
    import json

    specs = [
        {
            "id": "lora-retired-legacy",
            "family_id": 12,
            "family": "telemetry_observability",
            "rank": 16,
            "keywords": ["opentelemetry", "prometheus", "grafana"],
            "routing_enabled": False,
            "superseded_by": "lora-active-modern",
            "centroid": _embed_text("opentelemetry prometheus grafana", dim=1024),
        },
        {
            "id": "lora-active-modern",
            "family_id": 12,
            "family": "telemetry_observability",
            "rank": 16,
            "keywords": ["opentelemetry", "prometheus", "grafana"],
            "centroid": _embed_text("opentelemetry prometheus grafana", dim=1024),
        },
    ]
    mgr = LRUCompositeLoRAManager(lora_specs=specs, max_cpu_loras=16)
    orch = AutoOrchestratorMiddleware(lora_manager=mgr, cartridge_specs=[], lora_min_cosine=0.25)

    assert set(mgr.list_lora_ids()) == {"lora-retired-legacy", "lora-active-modern"}
    assert "lora-retired-legacy" not in orch._lora_lex_meta
    assert "lora-active-modern" in orch._lora_lex_meta

    query = "Configure opentelemetry and prometheus metrics in grafana"
    ranked_ids = [lid for lid, _ in orch._rank_loras(query)]
    assert "lora-retired-legacy" not in ranked_ids
    assert "lora-active-modern" in ranked_ids

    routed = orch.route_chat_request(
        {"model": "auto", "messages": [{"role": "user", "content": query}]}
    )
    meta = routed["orchestrator_meta"]
    assert "lora-retired-legacy" not in meta["selected_loras"]
    assert "lora-retired-legacy" not in meta["qualified_ranked_loras"]
    assert "lora-active-modern" in meta["selected_loras"]

    # Also verify forwarding via load_swarm_gateway_from_index in swarm_trainer.py
    idx_file = tmp_path / "swarm_index_test.json"
    idx_payload = {
        "loras": [
            {
                "id": "lora-retired-legacy",
                "family_id": 12,
                "family": "telemetry_observability",
                "rank": 16,
                "keywords": ["opentelemetry", "prometheus", "grafana"],
                "routing_enabled": False,
                "superseded_by": "lora-active-modern",
                "centroid": _embed_text("opentelemetry prometheus grafana", dim=1024).tolist(),
            },
            {
                "id": "lora-active-modern",
                "family_id": 12,
                "family": "telemetry_observability",
                "rank": 16,
                "keywords": ["opentelemetry", "prometheus", "grafana"],
                "centroid": _embed_text("opentelemetry prometheus grafana", dim=1024).tolist(),
            },
        ],
        "cartridges": [],
    }
    idx_file.write_text(json.dumps(idx_payload), encoding="utf-8")
    gw = load_swarm_gateway_from_index(
        swarm_index_path=idx_file,
        qwen_backend_url="http://127.0.0.1:8080",
        inkling_backend_url="http://127.0.0.1:8081",
    )
    assert gw.orchestrator.lora_manager.list_lora_ids() == [
        "lora-retired-legacy",
        "lora-active-modern",
    ]
    retired_meta = gw.orchestrator.lora_manager._host_loras["lora-retired-legacy"]["metadata"]
    assert retired_meta.get("routing_enabled") is False
    assert retired_meta.get("superseded_by") == "lora-active-modern"
    assert "lora-retired-legacy" not in gw.orchestrator._lora_lex_meta
    assert "lora-retired-legacy" not in dict(gw.orchestrator._rank_loras(query))
    routed_gw = gw.orchestrator.route_chat_request(
        {"model": "auto", "messages": [{"role": "user", "content": query}]}
    )
    assert "lora-retired-legacy" not in routed_gw["orchestrator_meta"]["selected_loras"]
    assert "lora-retired-legacy" not in routed_gw["orchestrator_meta"]["qualified_ranked_loras"]
    assert "lora-active-modern" in routed_gw["orchestrator_meta"]["selected_loras"]


def test_qualified_ranked_loras_emitted_ordered_and_capped_at_24() -> None:
    """route_chat_request emits orchestrator_meta['qualified_ranked_loras'] sorted desc and capped at 24."""
    specs = []
    for i in range(30):
        kw = ["kubernetes", "envoy"] + ([f"extra{i}"] if i < 15 else [])
        specs.append(
            {
                "id": f"lora-pool-{i:02d}",
                "family_id": 4,
                "family": "kubernetes_mesh",
                "rank": 16,
                "keywords": kw,
                "centroid": _embed_text(" ".join(kw), dim=1024),
            }
        )
    # Include unrelated background LoRAs so median_sim stays near baseline (~0.0)
    for j in range(35):
        bg_kw = [f"botany{j}", f"gastronomy{j}"]
        specs.append(
            {
                "id": f"lora-bg-{j:02d}",
                "family_id": 7,
                "family": "unrelated_background",
                "rank": 16,
                "keywords": bg_kw,
                "centroid": _embed_text(" ".join(bg_kw), dim=1024),
            }
        )
    mgr = LRUCompositeLoRAManager(lora_specs=specs, max_cpu_loras=72, max_k=2)
    orch = AutoOrchestratorMiddleware(lora_manager=mgr, cartridge_specs=[], lora_min_cosine=0.25)

    query = "Deploy kubernetes cluster with envoy service mesh"
    routed = orch.route_chat_request(
        {"model": "auto", "messages": [{"role": "user", "content": query}]}
    )
    qualified = routed["orchestrator_meta"]["qualified_ranked_loras"]
    assert isinstance(qualified, list)
    assert len(qualified) == 24
    ranked = orch._rank_loras(query)
    score_map = dict(ranked)
    assert [score_map[lid] for lid in qualified] == sorted(
        (score_map[lid] for lid in qualified), reverse=True
    )
    assert qualified == [lid for lid, _ in ranked[:24]]

    # Empty / no-match case yields empty list
    routed_empty = orch.route_chat_request(
        {"model": "auto", "messages": [{"role": "user", "content": "completely unrelated cooking recipe"}]}
    )
    assert routed_empty["orchestrator_meta"]["qualified_ranked_loras"] == []




