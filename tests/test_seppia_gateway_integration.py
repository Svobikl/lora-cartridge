"""TDD tests for Seppia backend integration in SwarmGateway, CLI, and Windows boot wrapper."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from cartridge_forge.cli import load_swarm_gateway_from_index
from cartridge_forge.swarm_gateway import (
    SUPPORTED_GATEWAY_ENGINES,
    SwarmGateway,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_seppia_engine_supported_and_enables_runtime_lora_hotswap() -> None:
    assert "seppia" in SUPPORTED_GATEWAY_ENGINES
    assert SwarmGateway._normalize_backend_engine("seppia") == "seppia"
    assert SwarmGateway._normalize_backend_engine("SEPPIA") == "seppia"

    index_path = REPO_ROOT / "runtime_swarm" / "swarm_index_qwen4.json"
    if not index_path.exists():
        pytest.skip("swarm_index_qwen4.json not present")
    gw = load_swarm_gateway_from_index(
        swarm_index_path=index_path,
        qwen_backend_url="http://127.0.0.1:8181",
        inkling_backend_url="http://127.0.0.1:8081",
    )
    gw.configure_backend(backend_engine="seppia", qwen4_backend_url="http://127.0.0.1:8181")
    assert gw.backend_engine == "seppia"
    assert gw.supports_runtime_lora is True
    # Cartridges remain indexed and routable on Seppia
    assert gw.orchestrator.indexed_cartridge_count > 0


def test_seppia_invalid_backend_engine_negative_edge_case() -> None:
    with pytest.raises(ValueError, match="Unsupported backend_engine"):
        SwarmGateway._normalize_backend_engine("unknown_nonexistent_engine")


def test_start_local_swarm_dry_run_selects_seppia_by_default() -> None:
    if sys.platform != "win32":
        pytest.skip("Windows PowerShell boot wrapper test")
    seppia_exe = REPO_ROOT / "runtime_engines" / "seppia-win-v085-sm86" / "seppia.exe"
    if not seppia_exe.exists():
        pytest.skip("seppia.exe not built in runtime_engines/seppia-win-v085-sm86")
    script = REPO_ROOT / "scripts" / "start_local_swarm.ps1"
    proc = subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(script),
            "-Model",
            "qwen4",
            "-DryRun",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        timeout=30,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    out = proc.stdout
    assert "[DRY-RUN] BackendEngine: seppia" in out
    assert "seppia.exe" in out
    assert "--ctx 524288" in out
    assert "--kv-disk" in out
    assert "--cuda-graphs on" in out
    assert "--backend-engine seppia" in out
    assert "[DRY-RUN] SeppiaLoraOverlay:" in out
    assert "lora-lang-cs.gguf:0.0" in out


def test_swarm_orchestrator_routes_new_pillars_11_to_18_with_pack_differentiation() -> None:
    index_path = REPO_ROOT / "runtime_swarm" / "swarm_index_qwen4.json"
    if not index_path.exists():
        pytest.skip("swarm_index_qwen4.json not present")
    gw = load_swarm_gateway_from_index(
        swarm_index_path=index_path,
        qwen_backend_url="http://127.0.0.1:8181",
        inkling_backend_url="http://127.0.0.1:8081",
    )
    assert gw.orchestrator.indexed_cartridge_count >= 478

    # PQC FIPS 203 query must route to Pillar 15 PQC packs (001..010) and differentiate from classical RFC packs
    routed_pqc = gw.orchestrator.route_chat_request(
        {
            "model": "qwen4-35b-a3b",
            "messages": [
                {
                    "role": "user",
                    "content": "What is the exact encapsulation key byte size of ML-KEM-768 in NIST FIPS 203 and X25519MLKEM768?",
                }
            ],
        }
    )
    sel_pqc = routed_pqc["orchestrator_meta"]["selected_cartridges"]
    assert any(cid.startswith("cart-p15-crypto-pqc-standards-") for cid in sel_pqc), f"got {sel_pqc}"

    # SystemVerilog RTL query must route to Pillar 18 hardware RTL/CAD packs
    routed_rtl = gw.orchestrator.route_chat_request(
        {
            "model": "qwen4-35b-a3b",
            "messages": [
                {
                    "role": "user",
                    "content": "Design a synthesizable SystemVerilog RTL synchronous FIFO module with AXI4 handshake for FPGA.",
                }
            ],
        }
    )
    sel_rtl = routed_rtl["orchestrator_meta"]["selected_cartridges"]
    assert any(cid.startswith("cart-p18-hardware-rtl-eda-cad-") for cid in sel_rtl), f"got {sel_rtl}"


def test_load_swarm_gateway_preserves_p11_entity_anchors() -> None:
    index_path = REPO_ROOT / "runtime_swarm" / "swarm_index_qwen4.json"
    if not index_path.exists():
        pytest.skip("swarm_index_qwen4.json not present")
    gw = load_swarm_gateway_from_index(
        swarm_index_path=index_path,
        qwen_backend_url="http://127.0.0.1:8181",
        inkling_backend_url="http://127.0.0.1:8081",
    )
    p11_entries = [
        v for k, v in gw.orchestrator._cartridges.items() if k.startswith("cart-p11-world-wiki-")
    ]
    assert len(p11_entries) >= 60
    # Base _CARTRIDGE_PILLAR_KEYWORDS[11] has 19 generic encyclopedic tokens; with anchor_summary preserved,
    # proper-noun entity tokens from Wikipedia articles must expand domain_tokens beyond 22 tokens.
    max_p11_tokens = max(len(e["domain_tokens"]) for e in p11_entries)
    assert max_p11_tokens > 22, f"Expected proper-noun anchors from anchor_summary, got max={max_p11_tokens}"


def test_swarm_gateway_routes_6_new_orthogonal_skill_loras_and_isolates_negative_cases() -> None:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from train_multi_model_6_skill_loras import SKILL_LORA_SPECS
    from cartridge_forge.vllm_orchestrator import AutoOrchestratorMiddleware, LRUCompositeLoRAManager, _embed_text

    specs = []
    for s in SKILL_LORA_SPECS:
        desc = f"{s['id'].replace('-', ' ')} {s['family'].replace('_', ' ')} {' '.join(s['keywords'])}"
        specs.append(
            {
                "id": s["id"],
                "family_id": s["family_id"],
                "family": s["family"],
                "rank": s["rank"],
                "keywords": list(s["keywords"]),
                "centroid": _embed_text(desc, dim=1024),
            }
        )
    mgr = LRUCompositeLoRAManager(lora_specs=specs, max_cpu_loras=32)
    orch = AutoOrchestratorMiddleware(lora_manager=mgr, cartridge_specs=[], lora_min_cosine=0.20)
    gw = SwarmGateway(orchestrator=orch, backend_engine="seppia")

    # 1) Long diluted ZebraLogic puzzle must still boost lora-spatial-symbolic-state
    zebra_q = (
        "There are 6 houses, numbered 1 to 6 from left to right. "
        + ("Alice, Bob, Carol, Eric, Peter own cars and drink smoothies. " * 18)
        + "## Clues:\n1. Bob is directly left of Carol.\nQuestion: Who lives in House 5?"
    )
    _, _, _, m_zebra, _ = gw._prepare_routed_request(
        {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": zebra_q}]}
    )
    assert "lora-spatial-symbolic-state" in m_zebra["selected_loras"], m_zebra["selected_loras"]

    # 2) Long clinical vignette must boost lora-clinical-differential-reasoning
    med_q = (
        "A 56-year-old man presents to his physician with progressive fatigue and muscle cramps. "
        + ("Blood pressure is 174/111 mmHg, pulse 70/min, serum Na+ 138 mEq/L, K+ 3.3 mEq/L. " * 12)
        + "Which of the following is the most likely diagnosis in this patient?"
    )
    _, _, _, m_med, _ = gw._prepare_routed_request(
        {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": med_q}]}
    )
    assert "lora-clinical-differential-reasoning" in m_med["selected_loras"], m_med["selected_loras"]

    # 3) Strict negative formatting constraint (IFEval) must boost lora-agent-antiloop-grounded-honesty
    ifeval_q = (
        "Write the lyrics to a song about autumn trees in the mountains. "
        + ("Describe the wind, rivers, and golden leaves across three verses. " * 10)
        + "Your entire response should be in all capital letters, without commas, and the word \"rock\" should not appear."
    )
    _, _, _, m_if, _ = gw._prepare_routed_request(
        {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": ifeval_q}]}
    )
    assert "lora-agent-antiloop-grounded-honesty" in m_if["selected_loras"], m_if["selected_loras"]

    # 4) PQC / Applied Crypto query must boost lora-sec-applied-crypto-pqc
    pqc_q = "Migrate this TLS 1.3 key exchange to hybrid X25519MLKEM768 under NIST FIPS 203 and fix AES-GCM nonce reuse."
    _, _, _, m_pqc, _ = gw._prepare_routed_request(
        {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": pqc_q}]}
    )
    assert "lora-sec-applied-crypto-pqc" in m_pqc["selected_loras"], m_pqc["selected_loras"]

    # 5) Tailwind UI component query must boost lora-frontend-ui-ux-aesthetics
    ui_q = "Build a responsive HTML navigation bar component styled with Tailwind CSS utility classes and dark mode."
    _, _, _, m_ui, _ = gw._prepare_routed_request(
        {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": ui_q}]}
    )
    assert "lora-frontend-ui-ux-aesthetics" in m_ui["selected_loras"], m_ui["selected_loras"]

    # 6) EQ-Bench emotional intensity dialogue must boost lora-creative-narrative-subtext
    eq_q = (
        "Your task is to predict the likely emotional responses of a character in this dialogue:\n"
        "Robert: Let's be practical.\nClaudia: Not my world.\n[End dialogue]\n"
        "Give each of these possible emotions a score from 0-10 for the relative intensity."
    )
    _, _, _, m_eq, _ = gw._prepare_routed_request(
        {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": eq_q}]}
    )
    assert "lora-creative-narrative-subtext" in m_eq["selected_loras"], m_eq["selected_loras"]

    # 7) Negative isolation: plain Czech greeting must NOT trigger crypto, clinical, or frontend UI skill LoRAs
    _, _, _, m_neg, _ = gw._prepare_routed_request(
        {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Dobrý den, kolik je dva plus dva?"}]}
    )
    for forbidden in (
        "lora-sec-applied-crypto-pqc",
        "lora-clinical-differential-reasoning",
        "lora-frontend-ui-ux-aesthetics",
    ):
        assert forbidden not in m_neg["selected_loras"], m_neg["selected_loras"]


def test_zebralogic_proper_nouns_do_not_trigger_false_positive_p11_wiki_cartridges() -> None:
    index_path = REPO_ROOT / "runtime_swarm" / "swarm_index_qwen4.json"
    if not index_path.exists():
        pytest.skip("swarm_index_qwen4.json not present")
    gw = load_swarm_gateway_from_index(
        swarm_index_path=index_path,
        qwen_backend_url="http://127.0.0.1:8181",
        inkling_backend_url="http://127.0.0.1:8081",
    )
    zebra_puzzle = json.loads(
        (REPO_ROOT / "datasets" / "qwen4_gap_closure" / "eval" / "zebralogic_mc_100.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()[0]
    )["question"]
    routed = gw.orchestrator.route_chat_request(
        {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": zebra_puzzle}]}
    )
    sel_carts = routed["orchestrator_meta"]["selected_cartridges"]
    assert not any(c.startswith("cart-p11-") for c in sel_carts), f"False-positive Wiki cartridge on logic puzzle: {sel_carts}"

    # Meanwhile an AWS VPC + PostgreSQL + security group IaC prompt without the word 'Terraform' must route to Pillar 16
    iac_prompt = (
        "Set up a VPC with public subnets, and security groups for database access. "
        "Create a PostgreSQL database instance within the VPC secured by the security group."
    )
    routed_iac = gw.orchestrator.route_chat_request(
        {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": iac_prompt}]}
    )
    sel_iac = routed_iac["orchestrator_meta"]["selected_cartridges"]
    assert any(c.startswith("cart-p16-") for c in sel_iac), f"Expected Pillar 16 IaC cartridge, got {sel_iac}"


def test_m3_entity_anchored_encyclopedic_gate_p11_and_p19(tmp_path: Path) -> None:
    from cartridge_forge.vllm_orchestrator import AutoOrchestratorMiddleware, LRUCompositeLoRAManager

    lora_mgr = LRUCompositeLoRAManager(lora_specs=[], max_cpu_loras=16)
    orch = AutoOrchestratorMiddleware(
        lora_manager=lora_mgr,
        cartridge_specs=[
            {
                "id": "cart-p11-world-wiki-history-001",
                "pillar_id": 11,
                "pillar": "world_wiki_history",
                "keywords": ["world history", "battle", "empire"],
                "entity_anchors": ["battle of austerlitz", "napoleon bonaparte"],
                "anchor_summary": "Battle of Austerlitz fought in 1805 by Napoleon Bonaparte.",
            },
            {
                "id": "cart-p19-entity-infobox-facts-001",
                "pillar_id": 19,
                "pillar": "entity_infobox_facts",
                "keywords": ["biography", "university", "medicine"],
                "entity_anchors": ["jurgen aschoff", "university of freiburg"],
                "anchor_summary": "Jurgen Aschoff studied medicine at the University of Freiburg.",
            },
        ],
    )

    # Unrelated factual question must NOT trigger Wiki/P19 pack pollution
    routed_unrelated = orch.route_chat_request(
        {
            "model": "qwen4-35b-a3b",
            "messages": [
                {"role": "user", "content": "At which university did Karl Von Frisch study medicine?"}
            ],
        }
    )
    assert routed_unrelated["orchestrator_meta"]["selected_cartridges"] == []

    # Exact entity match selects the Pillar 19 pack cleanly
    routed_match = orch.route_chat_request(
        {
            "model": "qwen4-35b-a3b",
            "messages": [
                {"role": "user", "content": "At which university did Jurgen Aschoff study medicine?"}
            ],
        }
    )
    assert routed_match["orchestrator_meta"]["selected_cartridges"] == [
        "cart-p19-entity-infobox-facts-001"
    ]

    # Verify load_swarm_gateway_from_index forwards entity_anchors from swarm_index.json
    meta_p = tmp_path / "cart-p19-001.meta.json"
    meta_p.write_text(json.dumps({"id": "cart-p19-001", "pillar_id": 19}), encoding="utf-8")
    kvtc_p = tmp_path / "cart-p19-001.kvtc"
    kvtc_p.write_bytes(b"kvtc")
    codec_p = tmp_path / "cart-p19-001.npz"
    codec_p.write_bytes(b"npz")
    idx_p = tmp_path / "swarm_index.json"
    idx_p.write_text(
        json.dumps(
            {
                "loras": [],
                "cartridges": [
                    {
                        "id": "cart-p19-001",
                        "pillar_id": 19,
                        "pillar": "entity_infobox_facts",
                        "keywords": ["biography", "university"],
                        "entity_anchors": ["jurgen aschoff", "university of freiburg"],
                        "anchor_summary": "Jurgen Aschoff studied medicine at University of Freiburg.",
                        "meta_path": str(meta_p),
                        "kvtc_path": str(kvtc_p),
                        "codec_path": str(codec_p),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    gw = load_swarm_gateway_from_index(idx_p)
    assert gw.orchestrator._cartridges["cart-p19-001"]["entity_anchors"] == (
        "jurgen aschoff",
        "university of freiburg",
    )


def test_m5_deterministic_temperature_zero_preserved_on_effort_off_and_none() -> None:
    from cartridge_forge.vllm_orchestrator import AutoOrchestratorMiddleware, LRUCompositeLoRAManager

    lora_mgr = LRUCompositeLoRAManager(lora_specs=[], max_cpu_loras=16)
    orch = AutoOrchestratorMiddleware(lora_manager=lora_mgr, cartridge_specs=[])

    for effort in ("off", "none"):
        routed = orch.route_chat_request(
            {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "Who discovered penicillin?"}],
                "temperature": 0.0,
                "reasoning_effort": effort,
            }
        )
        assert routed["reasoning_effort"] == effort
        assert routed["temperature"] == 0.0
        assert "presence_penalty" not in routed

    # xhigh and omitted reasoning_effort with temperature=0.0 still engage the anti-loop guard
    routed_xhigh = orch.route_chat_request(
        {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "Who discovered penicillin?"}],
            "temperature": 0.0,
            "reasoning_effort": "xhigh",
        }
    )
    assert routed_xhigh["temperature"] == 0.6
    assert routed_xhigh["presence_penalty"] >= 0.4

    routed_omitted = orch.route_chat_request(
        {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "Who discovered penicillin?"}],
            "temperature": 0.0,
        }
    )
    assert routed_omitted["temperature"] == 0.6
    assert routed_omitted["presence_penalty"] >= 0.4


def test_m8_self_contained_mcq_cartridge_noise_gate_p12_p15_p16() -> None:
    index_path = REPO_ROOT / "runtime_swarm" / "swarm_index_qwen4.json"
    if not index_path.exists():
        pytest.skip("swarm_index_qwen4.json not present")
    gw = load_swarm_gateway_from_index(
        swarm_index_path=index_path,
        qwen_backend_url="http://127.0.0.1:8181",
        inkling_backend_url="http://127.0.0.1:8081",
    )

    # 1) Self-contained CaseHOLD excerpt with <HOLDING> must NOT inject cart-p12-*
    casehold_q = (
        "The appellate court noted that the plaintiff failed to preserve the constitutional claim "
        "in the district court. <HOLDING> Therefore, the judgment is affirmed.\n"
        "A. holding that unpreserved claims are forfeited\n"
        "B. holding that remand is mandatory"
    )
    routed_case = gw.orchestrator.route_chat_request(
        {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": casehold_q}]}
    )
    sel_case = routed_case["orchestrator_meta"]["selected_cartridges"]
    assert not any(c.startswith("cart-p12-") for c in sel_case), f"Unexpected P12 on <HOLDING>: {sel_case}"

    # 2) Classical textbook crypto MCQs must NOT inject cart-p16-* (K8s/IaC) or cart-p15-* (PQC)
    vernam_mcq = (
        "Which property ensures the security of a Vernam one-time pad?\n"
        "A. Diffusion\nB. Key randomness\nC. Block size\nD. Salt"
    )
    routed_vernam = gw.orchestrator.route_chat_request(
        {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": vernam_mcq}]}
    )
    sel_vernam = routed_vernam["orchestrator_meta"]["selected_cartridges"]
    assert not any(c.startswith(("cart-p15-", "cart-p16-")) for c in sel_vernam), (
        f"Unexpected P15/P16 on classical crypto MCQ: {sel_vernam}"
    )

    aes_mcq = (
        "Which block cipher security mode provides authenticated encryption using AES?\n"
        "A. ECB\nB. CBC\nC. GCM\nD. CTR"
    )
    routed_aes = gw.orchestrator.route_chat_request(
        {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": aes_mcq}]}
    )
    sel_aes = routed_aes["orchestrator_meta"]["selected_cartridges"]
    assert not any(c.startswith(("cart-p15-", "cart-p16-")) for c in sel_aes), (
        f"Unexpected P15/P16 on classical AES MCQ: {sel_aes}"
    )

    # 3) Explicit NIST FIPS 203 / ML-KEM query MUST still select cart-p15-crypto-pqc-standards-*
    routed_pqc = gw.orchestrator.route_chat_request(
        {
            "model": "qwen4-35b-a3b",
            "messages": [
                {
                    "role": "user",
                    "content": "What is the exact encapsulation key byte size of ML-KEM-768 in NIST FIPS 203?",
                }
            ],
        }
    )
    sel_pqc = routed_pqc["orchestrator_meta"]["selected_cartridges"]
    assert any(c.startswith("cart-p15-crypto-pqc-standards-") for c in sel_pqc), f"got {sel_pqc}"


def _build_9_skill_lora_gateway(*, include_ultraterminals: bool = False) -> SwarmGateway:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from train_multi_model_6_skill_loras import SKILL_LORA_SPECS
    from cartridge_forge.vllm_orchestrator import AutoOrchestratorMiddleware, LRUCompositeLoRAManager, _embed_text

    wave2_specs = [
        {
            "id": "lora-legal-common-law-holding-distinction",
            "family_id": 10,
            "family": "legal_common_law_holding_distinction",
            "rank": 16,
            "keywords": [
                "holding",
                "appellate holding",
                "appellate panel",
                "common law",
                "precedent",
                "dicta",
                "stare decisis",
                "summary judgment",
                "procedural default",
            ],
        },
        {
            "id": "lora-csp-zebra-grid-deduction",
            "family_id": 9,
            "family": "csp_zebra_grid_deduction",
            "rank": 16,
            "keywords": [
                "zebra puzzle",
                "logic grid puzzle",
                "houses",
                "numbered",
                "houses numbered",
                "clues",
                "house assignments",
                "next to house",
                "constraint satisfaction",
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
                "systemverilog",
                "synthesizable rtl",
                "topmodule",
            ],
        },
    ]

    combined_raw = list(SKILL_LORA_SPECS) + wave2_specs
    if include_ultraterminals:
        combined_raw.append(
            {
                "id": "lora-terminal-ultraterminals-agent",
                "family_id": 1,
                "family": "agentic_terminal_execution",
                "rank": 16,
                "keywords": ["terminal", "bash", "docker", "cli", "shell", "permissions", "filesystem"],
            }
        )

    specs = []
    for s in combined_raw:
        desc = f"{s['id'].replace('-', ' ')} {s['family'].replace('_', ' ')} {' '.join(s['keywords'])}"
        specs.append(
            {
                "id": s["id"],
                "family_id": s["family_id"],
                "family": s["family"],
                "rank": s["rank"],
                "keywords": list(s["keywords"]),
                "centroid": _embed_text(desc, dim=1024),
            }
        )
    mgr = LRUCompositeLoRAManager(lora_specs=specs, max_cpu_loras=32)
    orch = AutoOrchestratorMiddleware(lora_manager=mgr, cartridge_specs=[], lora_min_cosine=0.20)
    return SwarmGateway(orchestrator=orch, backend_engine="seppia")


def test_m6_classical_and_pki_crypto_routing_with_all_9_skill_loras() -> None:
    gw = _build_9_skill_lora_gateway()

    prompts = [
        "Analyze an IV attack on symmetric key CBC mode, X.509 PKI certificate validation, and Diffie-Hellman / RSA key exchange.",
        "Explain Shannon confusion and diffusion in a Vernam one-time pad vs DNSSEC and Kerberos.",
    ]
    for prompt in prompts:
        _, _, _, meta, _ = gw._prepare_routed_request(
            {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": prompt}]}
        )
        assert "lora-sec-applied-crypto-pqc" in meta["selected_loras"], (
            f"Expected lora-sec-applied-crypto-pqc for {prompt!r}, got {meta['selected_loras']}"
        )


def test_m7_wave2_3_targeted_skill_loras_and_negative_isolation() -> None:
    gw = _build_9_skill_lora_gateway(include_ultraterminals=True)

    # 1) <HOLDING> US appellate excerpt routes to lora-legal-common-law-holding-distinction
    casehold_q = (
        "In reviewing the trial court's summary judgment order, the appellate panel emphasized "
        "that procedural default bars unpreserved claims. <HOLDING> Accordingly, the appeal is dismissed."
    )
    _, _, _, m_legal, _ = gw._prepare_routed_request(
        {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": casehold_q}]}
    )
    assert "lora-legal-common-law-holding-distinction" in m_legal["selected_loras"], m_legal["selected_loras"]

    # 2) ZebraLogic 6-house clue grid routes to lora-csp-zebra-grid-deduction without double-activating spatial
    zebra_q = (
        "There are 6 houses, numbered 1 to 6 from left to right. "
        "## Clues:\n1. The person who drinks tea lives next to house 3.\n"
        "Deduce the house assignments for each resident."
    )
    _, _, _, m_zebra, _ = gw._prepare_routed_request(
        {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": zebra_q}]}
    )
    assert "lora-csp-zebra-grid-deduction" in m_zebra["selected_loras"], m_zebra["selected_loras"]
    assert "lora-spatial-symbolic-state" not in m_zebra["selected_loras"], m_zebra["selected_loras"]

    # BBH spatial/SVG prompt still routes to lora-spatial-symbolic-state
    bbh_q = "Track the swap positions in this arrow maze and <path d=\"M 10 10 L 20 20\" /> svg path element."
    _, _, _, m_bbh, _ = gw._prepare_routed_request(
        {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": bbh_q}]}
    )
    assert "lora-spatial-symbolic-state" in m_bbh["selected_loras"], m_bbh["selected_loras"]

    # 3) Terraform HCL / SystemVerilog RTL prompt routes to lora-iac-terraform-rtl-codegen
    iac_rtl_q = (
        'Write a Terraform HCL hashicorp/aws configuration with resource "aws_vpc" "main" {} '
        "and synthesizable SystemVerilog module TopModule(input logic clk);"
    )
    _, _, _, m_iac, _ = gw._prepare_routed_request(
        {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": iac_rtl_q}]}
    )
    assert "lora-iac-terraform-rtl-codegen" in m_iac["selected_loras"], m_iac["selected_loras"]

    # 4) Plain Czech greeting triggers NONE of the 3 new Wave-2 domain skill LoRAs
    _, _, _, m_cs, _ = gw._prepare_routed_request(
        {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Dobrý den, děkuji za pomoc."}]}
    )
    for forbidden in (
        "lora-legal-common-law-holding-distinction",
        "lora-csp-zebra-grid-deduction",
        "lora-iac-terraform-rtl-codegen",
    ):
        assert forbidden not in m_cs["selected_loras"], m_cs["selected_loras"]

    # 5) Encyclopedic Who/In which factual question does NOT false-trigger lora-terminal-ultraterminals-agent
    enc_q = "In which harbor was the 1898 ship anchored and who wrote the script for the play?"
    _, _, _, m_enc, _ = gw._prepare_routed_request(
        {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": enc_q}]}
    )
    assert "lora-terminal-ultraterminals-agent" not in m_enc["selected_loras"], m_enc["selected_loras"]


def test_m8_start_local_swarm_wave2_overlay_capacity_and_ps_syntax(tmp_path: Path) -> None:
    import re

    script = REPO_ROOT / "scripts" / "start_local_swarm.ps1"
    script_text = script.read_text(encoding="utf-8")

    wave2_ids = (
        "lora-legal-common-law-holding-distinction",
        "lora-csp-zebra-grid-deduction",
        "lora-iac-terraform-rtl-codegen",
    )
    for lid in wave2_ids:
        assert f'"{lid}"' in script_text, f"Missing {lid} in start_local_swarm.ps1 $candidateIds"

    seppia_branch_match = re.search(
        r'elseif\s*\(\$ResolvedBackend\s*-eq\s*"seppia"\)\s*\{(?P<body>[^\}]+)\}',
        script_text,
    )
    assert seppia_branch_match is not None, "Could not locate seppia $MaxLoraHotpool branch"
    hotpool_match = re.search(r"\$MaxLoraHotpool\s*=\s*(\d+)", seppia_branch_match.group("body"))
    assert hotpool_match is not None, "Could not locate $MaxLoraHotpool assignment in seppia branch"
    hotpool_val = int(hotpool_match.group(1))
    assert 26 <= hotpool_val <= 32, f"Expected 26 <= $MaxLoraHotpool <= 32, got {hotpool_val}"

    if sys.platform != "win32":
        pytest.skip("Windows PowerShell parser and dry-run check")

    # Verify PowerShell AST parses with zero syntax errors
    parse_cmd = (
        "$errors = $null; "
        f"[void][System.Management.Automation.Language.Parser]::ParseFile('{script}', [ref]$null, [ref]$errors); "
        "if ($errors -and $errors.Count -gt 0) { $errors | ForEach-Object { $_.Message }; exit 1 }"
    )
    parse_proc = subprocess.run(
        ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", parse_cmd],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert parse_proc.returncode == 0, f"PowerShell parse error: {parse_proc.stdout}\n{parse_proc.stderr}"

    # Verify dry-run mounts all 26 adapters (1 super-mini + 1 czech + 21 prior + 3 Wave-2) when present on disk
    cand_block_match = re.search(r"\$candidateIds\s*=\s*@\((?P<items>[^\)]+)\)", script_text)
    assert cand_block_match is not None
    cand_ids = re.findall(r'"([^"]+)"', cand_block_match.group("items"))
    assert len(cand_ids) >= 24

    fake_root = tmp_path / "swarm_repo"
    (fake_root / "runtime_swarm" / "super_mini_adapters").mkdir(parents=True, exist_ok=True)
    (fake_root / "runtime_swarm" / "super_mini_adapters" / "lora-super-mini-qwen4-35b-a3b.gguf").write_bytes(b"gguf")
    lora_dir = fake_root / "runtime_swarm" / "loras_qwen4_35b_a3b"
    lora_dir.mkdir(parents=True, exist_ok=True)
    (lora_dir / "lora-lang-cs.gguf").write_bytes(b"gguf")
    for cid in cand_ids:
        (lora_dir / f"{cid}.gguf").write_bytes(b"gguf")

    dry_proc = subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(script),
            "-Model",
            "qwen4",
            "-BackendEngine",
            "seppia",
            "-DryRun",
            "-RepoRoot",
            str(fake_root),
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        timeout=30,
    )
    assert dry_proc.returncode == 0, f"stderr={dry_proc.stderr}\nstdout={dry_proc.stdout}"
    overlay_line = next(
        (ln for ln in dry_proc.stdout.splitlines() if ln.startswith("[DRY-RUN] SeppiaLoraOverlay:")),
        "",
    )
    assert overlay_line, f"Missing SeppiaLoraOverlay line in stdout:\n{dry_proc.stdout}"
    mounted = [item.strip() for item in overlay_line.split(":", 1)[1].split(",") if item.strip()]
    assert len(mounted) == 26, f"Expected 26 mounted adapters, got {len(mounted)}: {mounted}"
    assert len(mounted) <= 32
    for lid in wave2_ids:
        assert any(f"{lid}.gguf:0.0" in entry for entry in mounted), f"Missing {lid} in {mounted}"





