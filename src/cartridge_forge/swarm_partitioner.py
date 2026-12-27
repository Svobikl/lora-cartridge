"""124-LoRA & 245+-Cartridge swarm partitioner and SVD subspace orthogonality filter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from cartridge_forge.trajectory_ir import (
    SwarmPartitionOrBenchmarkError,
    verify_dataset_license,
)


def _load_registry(registry_path: str | Path) -> dict[str, dict[str, Any]]:
    path = Path(registry_path)
    if not path.is_file():
        raise SwarmPartitionOrBenchmarkError(f"Dataset registry file not found: {path.as_posix()}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    sources = payload.get("sources")
    if not isinstance(sources, list) or not sources:
        raise SwarmPartitionOrBenchmarkError(f"Invalid or empty 'sources' list in {path.as_posix()}")

    index: dict[str, dict[str, Any]] = {}
    for entry in list(sources) + list(payload.get("gap_supplemental_sources") or []):
        mkey = entry.get("manifest_key")
        cid = entry.get("id")
        if mkey:
            index[str(mkey)] = entry
        if cid:
            index[str(cid)] = entry
    for entry in list(payload.get("science_expansion_sources") or []) + list(
        payload.get("code_polyglot_expansion_sources") or []
    ):
        mkey = entry.get("manifest_key")
        cid = entry.get("id")
        if mkey:
            index.setdefault(str(mkey), entry)
        if cid:
            index.setdefault(str(cid), entry)
    return index


def _resolve_and_verify_sources(
    dataset_keys: list[str],
    registry: dict[str, dict[str, Any]],
    target: str,
) -> tuple[list[str], list[str], list[str]]:
    resolved_ids: list[str] = []
    licenses: list[str] = []
    roles: list[str] = []
    for key in dataset_keys:
        if key not in registry:
            raise SwarmPartitionOrBenchmarkError(f"Dataset '{key}' not found in commercial dataset registry.")
        entry = registry[key]
        verify_dataset_license(entry, target=target)
        resolved_ids.append(str(entry.get("id", key)))
        licenses.append(str(entry["license"]))
        roles.append(str(entry["role"]))
    return resolved_ids, licenses, roles


def _make_lora_spec(
    lora_id: str,
    family_id: int,
    family_name: str,
    dataset_keys: list[str],
    partition_slice: str,
    keywords: list[str],
    registry: dict[str, dict[str, Any]],
    replay_ratio: float = 0.15,
    rank: int = 16,
) -> dict[str, Any]:
    if replay_ratio < 0.15:
        raise SwarmPartitionOrBenchmarkError(
            f"LoRA '{lora_id}' replay_ratio={replay_ratio} violates >= 0.15 anti-derailment floor."
        )
    resolved_ids, licenses, roles = _resolve_and_verify_sources(dataset_keys, registry, target="lora")
    return {
        "id": lora_id,
        "family_id": family_id,
        "family": family_name,
        "rank": rank,
        "replay_ratio": replay_ratio,
        "dataset_keys": dataset_keys,
        "datasets": resolved_ids,
        "licenses": licenses,
        "roles": roles,
        "disjoint_partition_key": partition_slice,
        "keywords": keywords,
    }


def build_124_lora_taxonomy(
    registry_path: str | Path = "configs/commercial_datasets_v5.json",
) -> list[dict[str, Any]]:
    """Build 124 disjoint commercial-clean skill LoRA specs across 9 behavioral families."""
    registry = _load_registry(registry_path)
    specs: list[dict[str, Any]] = []

    # Family 1: Super-NaturalInstructions & Tulu-3 Atomic NLP/Logic Skills (52 LoRAs)
    f1_domains = [
        "extractive-qa", "abstractive-summarization", "headline-generation", "paraphrase-detection",
        "textual-entailment", "sentiment-polarity", "aspect-sentiment", "coreference-resolution",
        "named-entity-tagging", "relation-extraction", "semantic-role-labeling", "commonsense-nli",
        "temporal-ordering", "causal-reasoning", "analogical-mapping", "syllogistic-deduction",
        "constraint-satisfaction", "table-to-text", "data-to-insight", "discourse-coherence",
        "claim-verification", "stance-classification", "intent-routing", "slot-filling",
        "dialogue-state-tracking", "response-rewriting", "tone-transfer", "grammatical-error-fix",
        "sentence-compression", "keyword-extraction", "topic-taxonomy", "reading-comprehension",
        "boolean-qa", "numeric-comparison", "unit-conversion", "date-normalization",
        "word-sense-disambiguation", "definition-generation", "counterfactual-reasoning", "bias-detection",
        "toxicity-triage", "instruction-decomposition", "format-strict-list", "format-strict-markdown",
        "multi-constraint-following", "persona-consistency", "explain-like-im-10", "socratic-tutoring",
        "comparative-pros-cons", "checklist-synthesis", "ambiguous-query-clarify", "general-replay-anchor",
    ]
    f1_base_sources = [
        "Muennighoff__natural-instructions",
        "allenai__tulu-3-sft-mixture",
        "Open-Orca__SlimOrca-Dedup",
        "databricks__databricks-dolly-15k",
    ]
    for idx, slug in enumerate(f1_domains, start=1):
        extra = []
        if idx % 3 == 0:
            extra.append("HuggingFaceH4__ultrachat_200k")
        elif idx % 3 == 1:
            extra.append("HuggingFaceTB__smoltalk2")
        else:
            extra.append("allenai__tulu-3-sft-personas-instruction-following")
        if idx in (17, 42, 43, 44, 45) and "nvidia__Llama-Nemotron-Post-Training-Dataset" in registry:
            extra.append("nvidia__Llama-Nemotron-Post-Training-Dataset")
        specs.append(
            _make_lora_spec(
                lora_id=f"lora-ni-f1-{idx:02d}-{slug}",
                family_id=1,
                family_name="super_ni_tulu_atomic_nlp",
                dataset_keys=f1_base_sources + extra,
                partition_slice=f"ni_svd_cluster_{idx:02d}_of_52",
                keywords=[slug.replace("-", " "), "nlp", "instruction"],
                registry=registry,
            )
        )

    def _opt(keys: list[str], extra_keys: list[str]) -> list[str]:
        return keys + [k for k in extra_keys if k in registry and k not in keys]

    # Family 2: Multi-Language Software Engineering & Code-Edit Precision (19 LoRAs)
    f2_defs = [
        ("lora-swe-python-backend", _opt(["ise-uiuc__Magicoder-OSS-Instruct-75K", "m-a-p__CodeFeedback-Filtered-Instruction", "Monster-Code__Pytorch-Code-10K"], ["Rtian__DebugBench", "bigcode__commitpackft"]), ["python", "fastapi", "pytest", "bug", "fix"]),
        ("lora-swe-rust-systems", ["ise-uiuc__Magicoder-OSS-Instruct-75K", "OpenCoder-LLM__opc-sft-stage2"], ["rust", "cargo", "borrow checker"]),
        ("lora-swe-go-services", ["bigcode__self-oss-instruct-sc2-exec-filter-50k", "OpenCoder-LLM__opc-sft-stage2"], ["golang", "goroutine", "grpc"]),
        ("lora-swe-typescript-react", ["glaiveai__glaive-code-assistant-v2", "TokenBender__code_instructions_122k_alpaca_style"], ["typescript", "react", "nextjs"]),
        ("lora-swe-cpp-embedded", ["OpenCoder-LLM__opc-sft-stage2", "nvidia__OpenCodeInstruct"], ["cpp", "cmake", "embedded"]),
        ("lora-swe-java-enterprise", ["TokenBender__code_instructions_122k_alpaca_style", "glaiveai__glaive-code-assistant-v2"], ["java", "spring", "maven"]),
        ("lora-swe-csharp-dotnet", ["glaiveai__glaive-code-assistant-v2", "bigcode__self-oss-instruct-sc2-exec-filter-50k"], ["csharp", "dotnet"]),
        ("lora-swe-sql-relational", ["b-mc2__sql-create-context", "gretelai__synthetic_text_to_sql", "xlangai__spider"], ["sql", "postgres", "query"]),
        ("lora-swe-neo4j-cypher", ["neo4j__text2cypher-2024v1"], ["cypher", "neo4j", "graph"]),
        ("lora-swe-linux-bash-cli", ["aelhalili__bash-commands-dataset", "harness-hub__termgrade-train-harbor"], ["bash", "shell", "linux", "cli"]),
        ("lora-swe-git-diff-repo-repair", _opt(["SWE-bench__SWE-smith", "m-a-p__CodeEditorBench"], ["bigcode__commitpackft"]), ["git", "diff", "patch", "repo"]),
        ("lora-code-diff-search-replace", ["cassanof__CodeEditSearch", "m-a-p__CodeEditorBench", "nvidia__OpenCodeInstruct"], ["search replace", "edit_file", "code edit", "quotes"]),
        ("lora-swe-unit-test-gen", ["bigcode__self-oss-instruct-sc2-exec-filter-50k", "SWE-bench__SWE-smith"], ["pytest", "unit test", "tdd"]),
        ("lora-swe-compiler-error-recovery", _opt(["m-a-p__CodeFeedback-Filtered-Instruction", "nvidia__OpenCodeInstruct"], ["Rtian__DebugBench", "bigcode__commitpackft"]), ["traceback", "compiler error", "debug", "bugfix"]),
        ("lora-swe-perf-optimization", ["OpenCoder-LLM__opc-sft-stage2", "m-a-p__CodeEditorBench"], ["optimize", "complexity", "profiling"]),
        ("lora-swe-refactoring", ["cassanof__CodeEditSearch", "ise-uiuc__Magicoder-OSS-Instruct-75K"], ["refactor", "clean code"]),
        ("lora-swe-regex-ast", ["TokenBender__code_instructions_122k_alpaca_style", "bigcode__self-oss-instruct-sc2-exec-filter-50k"], ["regex", "ast", "parser"]),
        ("lora-swe-async-concurrency", ["nvidia__OpenCodeInstruct", "m-a-p__CodeFeedback-Filtered-Instruction"], ["asyncio", "concurrency", "lock"]),
        ("lora-swe-api-client", ["glaiveai__glaive-code-assistant-v2", "OpenCoder-LLM__opc-sft-stage2"], ["http", "rest client", "sdk"]),
    ]
    for lid, ds_keys, kw in f2_defs:
        specs.append(
            _make_lora_spec(lid, 2, "software_engineering_code_edit", ds_keys, f"f2_{lid}", kw, registry)
        )

    # Family 3: Agentic Tool Use, Protocols & Concise Execution (13 LoRAs)
    f3_defs = [
        ("lora-agent-xml-json-function-calling", _opt(["Team-ACE__ToolACE", "Salesforce__xlam-function-calling-60k", "NousResearch__hermes-function-calling-v1"], ["DomofonResearch__Tool-Reasoning-31K", "argilla__Synth-APIGen-v0.1"]), ["tool_call", "function calling", "xml", "bfcl"]),
        ("lora-agent-parallel-tool-dispatch", _opt(["Team-ACE__ToolACE", "glaiveai__glaive-function-calling-v2"], ["argilla__Synth-APIGen-v0.1", "DomofonResearch__Tool-Reasoning-31K"]), ["parallel tool", "batch call", "multiple tools"]),
        ("lora-qwen-concise-nothink-agent", _opt(["harness-hub__termgrade-train-harbor", "dalatexcoder__CONCISE-Reasoning-405x"], ["argilla__synthetic-concise-reasoning-sft-filtered", "Michael-Kozu__Quark"]), ["concise", "nothink", "terminal", "harbor", "antiloop"]),
        ("lora-agent-when2call-clarification", _opt(["nvidia__When2Call"], ["DomofonResearch__Tool-Reasoning-31K"]), ["when2call", "clarify", "missing args", "irrelevance"]),
        ("lora-agent-mcp-protocol", ["NousResearch__Hermes-3-Dataset", "Team-ACE__ToolACE"], ["mcp", "model context protocol"]),
        ("lora-agent-rest-openapi", ["Salesforce__xlam-function-calling-60k", "glaiveai__glaive-function-calling-v2"], ["openapi", "swagger", "rest"]),
        ("lora-agent-soap-wsdl-onvif", ["onvif__specs", "NousResearch__hermes-function-calling-v1"], ["soap", "wsdl", "onvif"]),
        ("lora-agent-dual-control-guidance", ["NousResearch__Hermes-3-Dataset", "nvidia__When2Call"], ["dual control", "user guidance"]),
        ("lora-agent-multi-step-planner", _opt(["NousResearch__Hermes-3-Dataset", "HuggingFaceTB__smoltalk"], ["DomofonResearch__Tool-Reasoning-31K"]), ["planner", "multi-step", "agent"]),
        ("lora-agent-error-retry", ["harness-hub__termgrade-train-harbor", "glaiveai__glaive-function-calling-v2"], ["retry", "backoff", "recovery"]),
        ("lora-agent-state-write-guard", ["nvidia__When2Call", "HuggingFaceTB__smoltalk"], ["idempotent", "write guard", "dry run"]),
        ("lora-agent-json-mode-strict", ["ChristianAzinn__json-training", "interstellarninja__json-mode-reasoning"], ["json", "schema", "strict"]),
        ("lora-agent-yaml-xml-schema-strict", ["ChristianAzinn__json-training", "interstellarninja__json-mode-reasoning"], ["yaml", "xml", "schema"]),
    ]
    for lid, ds_keys, kw in f3_defs:
        specs.append(
            _make_lora_spec(lid, 3, "agentic_tool_protocols_concise", ds_keys, f"f3_{lid}", kw, registry)
        )

    # Family 4: Math, STEM, Concise Reasoning, Critic & Process Verification (11 LoRAs)
    f4_defs = [
        ("lora-qwen-concise-math-stem", _opt(["heyalexchoi__qwen3-math-concise-sft-v3"], ["Michael-Kozu__Quark", "argilla__synthetic-concise-reasoning-sft-filtered"]), ["concise math", "stem", "qwen3.8", "compressed cot"]),
        ("lora-math-olympiad-algebra", ["agentica-org__DeepScaleR-Preview-Dataset", "nvidia__OpenMathInstruct-2"], ["algebra", "olympiad", "equation"]),
        ("lora-math-number-theory", ["agentica-org__DeepScaleR-Preview-Dataset", "nvidia__OpenMathInstruct-2"], ["number theory", "modulo", "prime"]),
        ("lora-math-combinatorics-prob", ["nvidia__OpenMathInstruct-2", "heyalexchoi__qwen3-math-concise-sft-v3"], ["combinatorics", "probability"]),
        ("lora-math-calculus-diff-eq", ["nvidia__OpenMathInstruct-2", "simplescaling__s1K-1.1"], ["calculus", "integral", "differential"]),
        ("lora-math-linear-algebra", ["simplescaling__s1K-1.1", "heyalexchoi__qwen3-math-concise-sft-v3"], ["svd", "matrix", "eigenvalue"]),
        ("lora-stem-graduate-synthesis", ["simplescaling__s1K-1.1"], ["physics", "chemistry", "stem"]),
        ("lora-stem-physics-ee-control", ["simplescaling__s1K-1.1", "BAAI__IndustryCorpus2_artificial_intelligence_machine_learning"], ["circuit", "control", "pid"]),
        ("lora-critic-process-verifier", ["Qwen__ProcessBench"], ["processbench", "step critic", "verify"]),
        ("lora-judge-pairwise-rubric", ["Skywork__Skywork-Reward-Preference-80K-v0.2", "argilla__ultrafeedback-binarized-preferences-cleaned"], ["rubric", "judge", "preference"]),
        ("lora-ml-dl-pytorch-architectures", ["DNadia__pytorch-nn-architectures-dataset", "Monster-Code__Pytorch-Code-10K", "BAAI__IndustryCorpus2_artificial_intelligence_machine_learning"], ["pytorch", "transformer", "neural net"]),
    ]
    for lid, ds_keys, kw in f4_defs:
        specs.append(
            _make_lora_spec(lid, 4, "math_stem_critic_verification", ds_keys, f"f4_{lid}", kw, registry)
        )

    # Family 5: Grounding, Citations, Anti-Sycophancy & Anti-Slop Natural Prose (9 LoRAs)
    f5_defs = [
        ("lora-antislop-natural-prose", ["sam-paech__gutenbergs_1_2_3_4-antislop-dpo", "stindardlogic__creative-writing-sft-50k", "Crownelius__Creative-Writing-Sonnet4.6-Cleaned", "SLoonker__RL-Claude-Creative-Writing-SFT"], ["antislop", "natural prose", "writing"]),
        ("lora-grounding-longcite-sentence", ["THUDM__LongCite-45k"], ["citation", "longcite", "grounding"]),
        ("lora-grounding-multihop-qa", _opt(["hotpotqa__hotpot_qa", "google-research-datasets__natural_questions", "ibm-research__duorc"], ["zai-org__LongAlign-10k"]), ["multihop", "rag", "qa", "long context"]),
        ("lora-grounding-calibrated-abstention", _opt(["THUDM__LongCite-45k", "google-research-datasets__natural_questions"], ["wandb__RAGTruth-processed", "zai-org__LongAlign-10k"]), ["abstain", "uncertainty", "calibration", "ragtruth", "swa"]),
        ("lora-anti-sycophancy-dpo", ["DataCreatorAI__Anti-Sycophancy-DPO", "stindardlogic__sycophancy-reduction-dpo-100k"], ["anti-sycophancy", "pushback"]),
        ("lora-dialogue-capybara-concise", ["argilla__distilabel-capybara-dpo-7k-binarized"], ["multi-turn", "concise"]),
        ("lora-technical-editing-clarity", ["sam-paech__gutenbergs_1_2_3_4-antislop-dpo", "argilla__distilabel-capybara-dpo-7k-binarized"], ["technical edit", "clarity"]),
        ("lora-structured-executive-summary", ["THUDM__LongCite-45k", "ibm-research__duorc"], ["executive summary", "synthesis"]),
        ("lora-adversarial-claim-audit", ["DataCreatorAI__Anti-Sycophancy-DPO", "hotpotqa__hotpot_qa"], ["claim audit", "fact check"]),
    ]
    for lid, ds_keys, kw in f5_defs:
        specs.append(
            _make_lora_spec(lid, 5, "grounding_antislop_prose", ds_keys, f"f5_{lid}", kw, registry)
        )

    # Family 6: Cybersecurity, AppSec, CVE Patching & Privacy/GDPR (8 LoRAs)
    f6_defs = [
        ("lora-sec-prompt-injection-defense", ["allenai__wildguardmix", "deepset__prompt-injections", "xTRam1__safe-guard-prompt-injection"], ["prompt injection", "guardrail"]),
        ("lora-sec-soc-siem-triage", ["Trendyol__Trendyol-Cybersecurity-Instruction-Tuning-Dataset", "AlicanKiraz0__Cybersecurity-Dataset-Fenrir-v2.1"], ["soc", "siem", "triage"]),
        ("lora-sec-code-vulnerability-dpo", ["CyberNative__Code_Vulnerability_Security_DPO"], ["appsec", "cwe", "secure code"]),
        ("lora-sec-cve-patching", ["hitoshura25__cvefixes", "AlicanKiraz0__All-CVE-Records-Training-Dataset"], ["cve", "patch", "vulnerability"]),
        ("lora-sec-gdpr-pii-anonymization", ["ai4privacy__pii-masking-200k"], ["gdpr", "pii", "masking"]),
        ("lora-sec-owasp-asvs-audit", ["OWASP__ASVS", "OWASP__CheatSheetSeries"], ["owasp", "asvs", "auth"]),
        ("lora-sec-sigma-detection-rules", ["SigmaHQ__sigma", "AlicanKiraz0__Cybersecurity-Dataset-Fenrir-v2.1"], ["sigma", "detection", "log"]),
        ("lora-sec-mitre-attack-ics", ["mitre-attack__attack-stix-data", "Trendyol__Trendyol-Cybersecurity-Instruction-Tuning-Dataset"], ["mitre", "att&ck", "ics"]),
    ]
    for lid, ds_keys, kw in f6_defs:
        specs.append(
            _make_lora_spec(lid, 6, "cybersecurity_appsec_gdpr", ds_keys, f"f6_{lid}", kw, registry)
        )

    # Family 7: Czech Language, Legal & EU Regulatory Skills (4 LoRAs)
    f7_defs = [
        ("lora-cs-formal-administrative-drafting", ["hynky__czech_news_dataset_v2", "CohereLabs__aya_dataset", "OpenAssistant__oasst2"], ["czech", "cestina", "formal"]),
        ("lora-cs-nli-claim-verification", ["ctu-aic__csfever_nli"], ["csfever", "nli", "czech"]),
        ("lora-cs-cermat-analytic-reasoning", ["CZLC__cermat_czech_open"], ["cermat", "czech exam"]),
        ("lora-cs-eu-legal-translation", ["multi_eurlex"], ["eurlex", "eu law", "czech legal"]),
    ]
    for lid, ds_keys, kw in f7_defs:
        specs.append(
            _make_lora_spec(lid, 7, "czech_language_legal_eu", ds_keys, f"f7_{lid}", kw, registry)
        )

    # Family 8: Enterprise Legal Contracts, Quantitative Finance & BioMed (4 LoRAs)
    f8_defs = [
        ("lora-legal-commercial-contracts-cuad", ["TheAtticusProject__cuad", "Alignment-Lab-AI__Lawyer-Instruct"], ["contract", "cuad", "nda"]),
        ("lora-finance-numerical-table-finqa", ["ChanceFocus__flare-finqa"], ["finqa", "ebitda", "financial"]),
        ("lora-biomed-evidence-pubmedqa", ["qiaojin__PubMedQA"], ["pubmed", "clinical", "biomed"]),
        ("lora-enterprise-adr-rfc-authoring", ["nvidia__Llama-Nemotron-Post-Training-Dataset"], ["adr", "rfc", "architecture"]),
    ]
    for lid, ds_keys, kw in f8_defs:
        specs.append(
            _make_lora_spec(lid, 8, "enterprise_legal_finqa_biomed", ds_keys, f"f8_{lid}", kw, registry)
        )

    # Family 9: Smart Home, Home Assistant, ESPHome & IoT Automation (4 LoRAs — 100% Commercial)
    f9_defs = [
        ("lora-home-assistant-service-calls", ["acon96__Home-Assistant-Requests", "acon96__Home-Assistant-Requests-V2", "mkenfenheuer__homeassistant-tool-calling"], ["home assistant", "light.turn_on", "climate", "service call"]),
        ("lora-home-assistant-yaml-jinja", ["home-assistant__core-services"], ["automations.yaml", "jinja2", "home assistant", "blueprint"]),
        ("lora-home-assistant-intents-cs-en", ["home-assistant__intents"], ["assist", "intents", "czech", "smart home"]),
        ("lora-esphome-mqtt-matter-iot", ["home-assistant__core-services", "sunspec__models", "nielsbasjes__modbus-schema", "blakeblackshear__frigate", "onvif__specs"], ["esphome", "mqtt", "zigbee", "matter", "sunspec"]),
    ]
    for lid, ds_keys, kw in f9_defs:
        specs.append(
            _make_lora_spec(lid, 9, "home_assistant_esphome_iot", ds_keys, f"f9_{lid}", kw, registry)
        )

    if len(specs) < 120:
        raise SwarmPartitionOrBenchmarkError(
            f"124-LoRA partitioner emitted only {len(specs)} specs (< 120 minimum)."
        )
    return specs


def _make_cartridge_spec(
    cartridge_id: str,
    pillar_id: int,
    pillar_name: str,
    dataset_keys: list[str],
    scope: str,
    registry: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    target = "homelab_cartridge" if scope == "personal_homelab_cartridge_only" else "cartridge_commercial"
    resolved_ids, licenses, roles = _resolve_and_verify_sources(dataset_keys, registry, target=target)
    return {
        "id": cartridge_id,
        "pillar_id": pillar_id,
        "pillar": pillar_name,
        "scope": scope,
        "dataset_keys": dataset_keys,
        "datasets": resolved_ids,
        "licenses": licenses,
        "roles": roles,
        "replay_ratio": 0.15,
        "kvtc_enabled": True,
    }


def build_245_cartridge_taxonomy(
    registry_path: str | Path = "configs/commercial_datasets_v5.json",
    commercial_only: bool = False,
) -> list[dict[str, Any]]:
    """Build 245+ modular Cartridge specs across 8 knowledge pillars with Homelab NC isolation."""
    registry = _load_registry(registry_path)
    specs: list[dict[str, Any]] = []

    # Pillar 1: Czech & EU Legislation (70 commercial-clean Cartridges)
    p1_sources = [
        "endomorphosis__ipfs_czechia_laws",
        "justicedao__ipfs_czechia_laws_ir",
        "multi_eurlex",
    ]
    for idx in range(1, 71):
        ds = p1_sources[(idx - 1) % len(p1_sources)]
        specs.append(
            _make_cartridge_spec(
                f"cart-p1-cz-eu-law-{idx:03d}", 1, "czech_eu_legislation", [ds], "commercial_clean", registry
            )
        )

    # Pillar 2: Czech & General Reference Encyclopedia (40 commercial-clean Cartridges)
    for idx in range(1, 41):
        specs.append(
            _make_cartridge_spec(
                f"cart-p2-cs-wiki-{idx:03d}", 2, "czech_wikipedia_reference", ["wikimedia__wikipedia"], "commercial_clean", registry
            )
        )

    # Pillar 3: Cybersecurity, MITRE ATT&CK, OWASP & CVE (30 commercial-clean Cartridges)
    p3_sources = [
        "mitre-attack__attack-stix-data",
        "OWASP__CheatSheetSeries",
        "OWASP__ASVS",
        "SigmaHQ__sigma",
        "AlicanKiraz0__All-CVE-Records-Training-Dataset",
    ]
    for idx in range(1, 31):
        ds = p3_sources[(idx - 1) % len(p3_sources)]
        specs.append(
            _make_cartridge_spec(
                f"cart-p3-cybersec-{idx:03d}", 3, "cybersecurity_mitre_owasp_cve", [ds], "commercial_clean", registry
            )
        )

    # Pillar 4: Machine Learning & Data Science Ecosystem (25 commercial-clean Cartridges)
    p4_sources = [
        "catboost", "jax", "keras", "lightgbm", "numpy", "pandas",
        "pytorch", "scikit-learn", "tensorflow", "transformers", "xgboost",
        "lukasmasuch__best-of-ml-python",
        "BAAI__IndustryCorpus2_artificial_intelligence_machine_learning",
    ]
    for idx in range(1, 26):
        ds = p4_sources[(idx - 1) % len(p4_sources)]
        specs.append(
            _make_cartridge_spec(
                f"cart-p4-mlds-{idx:03d}", 4, "ml_data_science_ecosystem", [ds], "commercial_clean", registry
            )
        )

    # Pillar 5: Modern Software, AI Serving, Cloud, DB & Linux CLI (35 commercial-clean Cartridges)
    p5_sources = [
        "vllm", "modelcontextprotocol", "peft", "trl", "fastapi",
        "pydantic", "sqlalchemy", "polars", "rust-book", "react-docs",
        "nextjs-docs", "tldr-cli", "docker-docs", "kubernetes-docs", "postgresql-docs",
    ]
    for idx in range(1, 36):
        ds = p5_sources[(idx - 1) % len(p5_sources)]
        specs.append(
            _make_cartridge_spec(
                f"cart-p5-techdocs-{idx:03d}", 5, "modern_software_serving_cloud_db_cli", [ds], "commercial_clean", registry
            )
        )

    # Pillar 6: Industrial Energy, FVE, Modbus & VMS/Security Hardware (20 commercial-clean Cartridges)
    p6_sources = [
        "sunspec__models",
        "nielsbasjes__modbus-schema",
        "victronenergy__dbus_modbustcp",
        "onvif__specs",
        "bluenviron__mediamtx",
        "blakeblackshear__frigate",
    ]
    for idx in range(1, 21):
        ds = p6_sources[(idx - 1) % len(p6_sources)]
        specs.append(
            _make_cartridge_spec(
                f"cart-p6-industrial-{idx:03d}", 6, "industrial_energy_fve_modbus_vms", [ds], "commercial_clean", registry
            )
        )

    # Pillar 7: Commercial Contract Templates & Clinical/Scientific Reference (15 commercial-clean Cartridges)
    p7_sources = ["TheAtticusProject__cuad", "qiaojin__PubMedQA"]
    for idx in range(1, 16):
        ds = p7_sources[(idx - 1) % len(p7_sources)]
        specs.append(
            _make_cartridge_spec(
                f"cart-p7-legal-biomed-{idx:03d}", 7, "commercial_contracts_clinical_ref", [ds], "commercial_clean", registry
            )
        )

    # Pillar 8A: Smart Home Commercial-Clean Packs (10 Cartridges: Apache-2.0 & CC-BY-4.0)
    p8_comm_sources = ["home-assistant__core-services", "home-assistant__intents"]
    for idx in range(1, 11):
        ds = p8_comm_sources[(idx - 1) % len(p8_comm_sources)]
        specs.append(
            _make_cartridge_spec(
                f"cart-p8-ha-commercial-{idx:03d}", 8, "smart_home_ha_esphome", [ds], "commercial_clean", registry
            )
        )

    # Pillar 8B: Detachable Homelab Packs (15 Cartridges: CC-BY-NC-SA-4.0 personal_homelab_cartridge_only)
    if not commercial_only:
        p8_homelab_sources = [
            "home-assistant-docs",
            "home-assistant-dev-docs",
            "esphome-docs",
        ]
        for idx in range(1, 16):
            ds = p8_homelab_sources[(idx - 1) % len(p8_homelab_sources)]
            specs.append(
                _make_cartridge_spec(
                    f"cart-p8-homelab-nc-{idx:03d}",
                    8,
                    "smart_home_ha_esphome",
                    [ds],
                    "personal_homelab_cartridge_only",
                    registry,
                )
            )

    if not commercial_only and len(specs) < 240:
        raise SwarmPartitionOrBenchmarkError(
            f"Cartridge partitioner emitted only {len(specs)} specs (< 240 minimum)."
        )

    if commercial_only:
        for spec in specs:
            if spec["scope"] != "commercial_clean" or any(
                "cc-by-nc" in lic.lower() or "-nc-" in lic.lower() for lic in spec["licenses"]
            ):
                raise SwarmPartitionOrBenchmarkError(
                    f"Non-commercial Cartridge '{spec['id']}' leaked into commercial_only export."
                )

    return specs


def _orthonormal_subspace(matrix: np.ndarray) -> np.ndarray | None:
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2 or arr.size == 0:
        raise SwarmPartitionOrBenchmarkError(f"Expected non-empty 1D/2D array for subspace SVD, got shape {arr.shape}.")

    u, s, _ = np.linalg.svd(arr, full_matrices=False)
    if s.size == 0 or s[0] <= 1e-12:
        return None
    keep = s > (1e-8 * s[0])
    return u[:, keep]


def filter_orthogonal_subspaces(
    candidates: list[tuple[str, np.ndarray]],
    max_overlap: float = 0.70,
    max_k: int = 3,
) -> list[str]:
    """Select up to max_k candidates greedily while rejecting collinear LoRAs (overlap >= max_overlap)."""
    if max_overlap <= 0.0 or max_overlap > 1.0:
        raise SwarmPartitionOrBenchmarkError(f"max_overlap must lie in (0.0, 1.0], got {max_overlap}.")
    if max_k <= 0 or not candidates:
        return []

    selected_ids: list[str] = []
    selected_bases: list[np.ndarray] = []
    expected_dim: int | None = None

    for lora_id, mat in candidates:
        basis = _orthonormal_subspace(mat)
        if basis is None or basis.shape[1] == 0:
            continue

        if expected_dim is None:
            expected_dim = basis.shape[0]
        elif basis.shape[0] != expected_dim:
            raise SwarmPartitionOrBenchmarkError(
                f"Subspace dimension mismatch for '{lora_id}': expected {expected_dim}, got {basis.shape[0]}."
            )

        is_orthogonal = True
        for prev_basis in selected_bases:
            denom = float(min(basis.shape[1], prev_basis.shape[1]))
            overlap = float(np.sum((basis.T @ prev_basis) ** 2) / denom)
            if overlap >= max_overlap:
                is_orthogonal = False
                break

        if is_orthogonal:
            selected_ids.append(lora_id)
            selected_bases.append(basis)
            if len(selected_ids) >= max_k:
                break

    return selected_ids


def _resolve_science_dataset_keys(
    key_groups: list[list[str]],
    registry: dict[str, dict[str, Any]],
    *,
    combined_aliases: list[str] | None = None,
    cartridge_id: str | None = None,
) -> list[str]:
    """Resolve candidate manifest_key/id aliases against registry without silent fallbacks."""
    resolved: list[str] = []
    missing_primary: list[str] = []
    for group in key_groups:
        hit = next((cand for cand in group if cand in registry), None)
        if hit is not None:
            if hit not in resolved:
                resolved.append(hit)
        else:
            missing_primary.append(group[0])

    if not missing_primary and resolved:
        return resolved

    for alias in combined_aliases or []:
        if alias in registry:
            return [alias]

    if cartridge_id:
        tagged = [
            str(entry.get("manifest_key") or entry.get("id"))
            for entry in registry.values()
            if entry.get("cartridge_id") == cartridge_id
            or cartridge_id in (entry.get("cartridge_ids") or [])
        ]
        if tagged:
            return list(dict.fromkeys(tagged))

    return resolved + missing_primary


def build_science_lora_specs(
    registry_path: str | Path = "configs/commercial_datasets_v5.json",
) -> list[dict[str, Any]]:
    """Build 5 additive commercial-clean Science/Terminal/STEM LoRA specs (r=16, alpha=32)."""
    registry = _load_registry(registry_path)
    specs: list[dict[str, Any]] = []

    sci_defs: list[tuple[str, list[list[str]], list[str]]] = [
        (
            "lora-sci-terminal-agent",
            [
                ["nvidia__Nemotron-Terminal-Corpus", "nvidia/Nemotron-Terminal-Corpus"],
                ["open-thoughts__OpenThoughts-Agent-SFT-100K", "open-thoughts/OpenThoughts-Agent-SFT-100K"],
                [
                    "Kwai-Klear__SWE-smith-mini_swe_agent_plus-trajectories-66k",
                    "Kwai-Klear/SWE-smith-mini_swe_agent_plus-trajectories-66k",
                ],
                ["westenfelder__NL2SH-ALFA", "westenfelder/NL2SH-ALFA"],
            ],
            ["terminal", "bash", "shell", "linux", "cli", "docker", "nl2sh", "gdal", "gdalwarp", "rscript", "bioconductor", "manpages", "awk", "sed"],
        ),
        (
            "lora-sci-algo-vectorize",
            [
                ["nvidia__OpenCodeReasoning-2", "nvidia/OpenCodeReasoning-2"],
            ],
            ["algorithm", "vectorize", "numpy", "scipy", "xarray", "netcdf", "linalg", "svd", "optimize", "sparse", "complexity", "optimization"],
        ),
        (
            "lora-sci-stem-reasoning",
            [
                ["nvidia__Nemotron-Science-v1", "nvidia/Nemotron-Science-v1"],
                ["nvidia__OpenScienceReasoning-2", "nvidia/OpenScienceReasoning-2"],
                ["open-thoughts__OpenThoughts3-1.2M", "open-thoughts/OpenThoughts3-1.2M"],
            ],
            ["physics", "chemistry", "mathematics", "astrophysics", "astropy", "cosmology", "planck18", "thermodynamics", "quantum mechanics", "codata", "pymatgen", "stem", "science"],
        ),
        (
            "lora-sci-lean4-formal",
            [
                ["project-numina__NuminaMath-LEAN", "project-numina/NuminaMath-LEAN"],
                ["Goedel-LM__RL_dataset_V2", "Goedel-LM/RL_dataset_V2"],
                ["mathlib-initiative__mathlib-tactics", "mathlib-initiative/mathlib-tactics"],
            ],
            ["lean 4", "lean4", "mathlib", "mathlib4", "theorem", "proof", "tactic", "linarith", "omega", "ring_nf", "formal verification", "formal proof"],
        ),
        (
            "lora-sci-bio-chem",
            [
                ["jablonkagroup__chempile-instruction", "jablonkagroup/chempile-instruction"],
                ["zjunlp__Mol-Instructions", "zjunlp/Mol-Instructions"],
            ],
            ["biology", "chemistry", "bioinformatics", "smiles", "molecule", "protein", "rdkit", "biopython", "pysam", "samtools", "bcftools", "scanpy", "anndata", "scrna-seq", "vcf", "bam", "genomics"],
        ),
    ]

    for lid, key_groups, kw in sci_defs:
        ds_keys = _resolve_science_dataset_keys(key_groups, registry)
        spec = _make_lora_spec(
            lora_id=lid,
            family_id=10,
            family_name="science_stem_terminal_formal",
            dataset_keys=ds_keys,
            partition_slice=f"f10_{lid}",
            keywords=kw,
            registry=registry,
            replay_ratio=0.15,
            rank=16,
        )
        spec["alpha"] = 32
        spec["scope"] = "commercial_clean"
        if any("cc-by-nc" in lic.lower() or "-nc-" in lic.lower() for lic in spec["licenses"]):
            raise SwarmPartitionOrBenchmarkError(
                f"Non-commercial license leaked into science LoRA '{lid}': {spec['licenses']}"
            )
        specs.append(spec)

    return specs


def build_science_cartridge_specs(
    registry_path: str | Path = "configs/commercial_datasets_v5.json",
) -> list[dict[str, Any]]:
    """Build 12 additive Pillar-9 Science KVTC Cartridge specs (commercial_clean, w_t=3.0)."""
    registry = _load_registry(registry_path)
    specs: list[dict[str, Any]] = []

    p9_defs: list[tuple[str, list[list[str]], list[str], list[str]]] = [
        (
            "cart-p9-sci-001-scipy-linalg-stats",
            [["scipy", "scipy-docs", "scipy__scipy", "scipy/scipy"]],
            ["scipy-docs", "scipy_linalg_stats"],
            ["scipy", "linalg", "stats", "svd", "optimize", "integrate", "sparse"],
        ),
        (
            "cart-p9-sci-002-astropy-cosmology",
            [["astropy", "astropy-docs", "astropy__astropy", "astropy/astropy"]],
            ["astropy-docs", "astropy_cosmology"],
            ["astropy", "cosmology", "planck18", "fits", "wcs", "units", "astronomy"],
        ),
        (
            "cart-p9-sci-003-scanpy-anndata",
            [
                ["scanpy", "scanpy-docs", "scverse__scanpy", "scverse/scanpy"],
                ["anndata", "anndata-docs", "scverse__anndata", "scverse/anndata"],
            ],
            ["scanpy-anndata", "scanpy_anndata", "scanpy-anndata-docs"],
            ["scanpy", "anndata", "single-cell", "scrna", "leiden", "umap"],
        ),
        (
            "cart-p9-sci-004-biopython-rdkit",
            [
                ["biopython", "biopython-docs", "biopython__biopython", "biopython/biopython"],
                ["rdkit", "rdkit-docs", "rdkit__rdkit", "rdkit/rdkit"],
            ],
            ["biopython-rdkit", "biopython_rdkit", "biopython-rdkit-docs"],
            ["biopython", "rdkit", "smiles", "fasta", "seqio", "chem", "molwt"],
        ),
        (
            "cart-p9-sci-005-samtools-bcftools-pysam",
            [
                ["samtools", "samtools-docs", "samtools__samtools", "samtools/samtools"],
                ["bcftools", "bcftools-docs", "samtools__bcftools", "samtools/bcftools"],
                ["pysam", "pysam-docs", "pysam-developers__pysam", "pysam-developers/pysam"],
            ],
            ["samtools-bcftools-pysam", "samtools_bcftools_pysam"],
            ["samtools", "bcftools", "pysam", "bam", "sam", "vcf", "bcf", "genomics"],
        ),
        (
            "cart-p9-sci-006-gdal-rasterio-xarray",
            [
                ["gdal", "gdal-docs", "OSGeo__gdal", "OSGeo/gdal"],
                ["rasterio", "rasterio-docs", "rasterio__rasterio", "rasterio/rasterio"],
                ["xarray", "xarray-docs", "pydata__xarray", "pydata/xarray"],
            ],
            ["gdal-rasterio-xarray", "gdal_rasterio_xarray"],
            ["gdal", "rasterio", "xarray", "geotiff", "netcdf", "epsg", "geospatial"],
        ),
        (
            "cart-p9-sci-007-pymatgen-ase",
            [
                ["pymatgen", "pymatgen-docs", "materialsproject__pymatgen", "materialsproject/pymatgen"],
                ["ase", "ase-docs", "ase__ase", "ase/ase"],
            ],
            ["pymatgen-ase", "pymatgen_ase"],
            ["pymatgen", "ase", "poscar", "cif", "crystal", "lattice", "materials"],
        ),
        (
            "cart-p9-sci-008-r-bioconductor-mathlib4",
            [
                ["r-bioconductor", "bioconductor", "r-docs", "Bioconductor__Bioconductor", "Bioconductor"],
                ["mathlib4", "mathlib4-docs", "leanprover-community__mathlib4", "leanprover-community/mathlib4"],
            ],
            ["r-bioconductor-mathlib4", "r_bioconductor_mathlib4"],
            ["rscript", "bioconductor", "deseq2", "lean", "lean4", "mathlib", "mathlib4"],
        ),
        (
            "cart-p9-sci-009-nist-codata-constants",
            [["nist-codata", "nist_codata", "nist-codata-constants", "codata", "nist-codata__allascii"]],
            ["codata-constants", "nist_codata_allascii"],
            ["codata", "nist", "planck", "boltzmann", "avogadro", "constants", "si"],
        ),
        (
            "cart-p9-sci-010-openstax-libretexts-manpages",
            [
                ["crumb__openstax-text", "crumb/openstax-text"],
                ["common-pile__libretexts", "common-pile/libretexts"],
                ["dougiefresh__manpages", "dougiefresh/manpages"],
            ],
            ["openstax-libretexts-manpages"],
            ["openstax", "libretexts", "manpages", "textbook", "man", "linux", "physics"],
        ),
        (
            "cart-p9-sci-011-r2med-stackexchange13",
            [
                ["R2MED__Bioinformatics", "R2MED/Bioinformatics"],
                ["common-pile__stackexchange_filtered", "common-pile/stackexchange_filtered"],
            ],
            ["r2med-stackexchange13"],
            ["r2med", "stackexchange", "scicomp", "bioinformatics", "physics", "chemistry", "stats"],
        ),
        (
            "cart-p9-sci-012-arxiv-physics-astro-math",
            [["common-pile__arxiv_papers_filtered", "common-pile/arxiv_papers_filtered"]],
            ["arxiv-physics-astro-math"],
            ["arxiv", "physics", "astro-ph", "mathematics", "theorem", "astrophysics"],
        ),
    ]

    for cid, key_groups, combined_aliases, kw in p9_defs:
        ds_keys = _resolve_science_dataset_keys(
            key_groups,
            registry,
            combined_aliases=combined_aliases,
            cartridge_id=cid,
        )
        spec = _make_cartridge_spec(
            cartridge_id=cid,
            pillar_id=9,
            pillar_name="science_stem_reference",
            dataset_keys=ds_keys,
            scope="commercial_clean",
            registry=registry,
        )
        spec["entity_span_weight"] = 3.0
        spec["keywords"] = kw
        if any("cc-by-nc" in lic.lower() or "-nc-" in lic.lower() for lic in spec["licenses"]):
            raise SwarmPartitionOrBenchmarkError(
                f"Non-commercial license leaked into science Cartridge '{cid}': {spec['licenses']}"
            )
        specs.append(spec)

    return specs


_POLYGLOT_BANNED_RE = ("multi-swe-bench_trajs", "multi-swe-bench-trajs", "git/git", "junit5", "catch2")


def _validate_polyglot_registry_section(registry_path: str | Path) -> dict[str, dict[str, Any]]:
    path = Path(registry_path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset registry file not found: {path.as_posix()}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    poly_entries = payload.get("code_polyglot_expansion_sources") or []
    seen_ids: set[str] = set()
    for entry in poly_entries:
        ds_id = str(entry.get("id") or "").strip()
        if not ds_id:
            raise ValueError("code_polyglot_expansion_sources entry is missing 'id'.")
        if ds_id in seen_ids:
            raise ValueError(f"Duplicate dataset ID '{ds_id}' in code_polyglot_expansion_sources.")
        seen_ids.add(ds_id)
        ds_low = ds_id.lower()
        if any(b in ds_low for b in _POLYGLOT_BANNED_RE):
            raise ValueError(f"Dataset '{ds_id}' is banned by anti-contamination/license policy.")
        try:
            target = "cartridge_commercial" if entry.get("role") == "cartridge_commercial" else "lora"
            verify_dataset_license(entry, target=target)
            for extra in entry.get("extra_repos") or []:
                extra_entry = {
                    "id": extra.get("id"),
                    "license": extra.get("license"),
                    "role": entry.get("role"),
                }
                verify_dataset_license(extra_entry, target=target)
        except SwarmPartitionOrBenchmarkError as exc:
            raise ValueError(str(exc)) from exc
    return _load_registry(path)


def build_code_polyglot_lora_specs(
    registry_path: str | Path = "configs/commercial_datasets_v5.json",
) -> list[dict[str, Any]]:
    """Build 4 additive commercial-clean polyglot/diff LoRA specs (r=16, alpha=32)."""
    registry = _validate_polyglot_registry_section(registry_path)
    specs: list[dict[str, Any]] = []
    seen_lora_ids: set[str] = set()

    poly_defs: list[tuple[str, list[list[str]], list[str]]] = [
        (
            "lora-code-polyglot-systems",
            [
                ["ByteDance-Seed__Multi-SWE-RL", "ByteDance-Seed/Multi-SWE-RL"],
                ["nuprl__MultiPL-E", "nuprl/MultiPL-E"],
            ],
            ["cmake", "googletest", "gtest", "cpp", "c++", "rust", "cargo", "borrow", "golang", "cobra", "clang"],
        ),
        (
            "lora-code-polyglot-web-jvm",
            [
                ["nuprl__MultiPL-E", "nuprl/MultiPL-E"],
                ["ByteDance-Seed__Multi-SWE-RL", "ByteDance-Seed/Multi-SWE-RL"],
            ],
            ["typescript", "tsconfig", "javascript", "java", "mockito", "jackson", "maven", "gradle", "jvm"],
        ),
        (
            "lora-code-concise-diff-apply",
            [
                ["internlm__SWE-Fixer-Train-110K", "internlm/SWE-Fixer-Train-110K"],
                ["JetBrains-Research__diff-xyz", "JetBrains-Research/diff-xyz"],
            ],
            ["diff", "unified diff", "git diff", "gitdiff", "udiff", "apply", "hunk", "concise", "search replace", "diff apply"],
        ),
        (
            "lora-code-python-multihunk",
            [
                ["nebius__SWE-rebench-V2", "nebius/SWE-rebench-V2"],
                ["SWE-bench__SWE-smith-trajectories", "SWE-bench/SWE-smith-trajectories"],
                ["R2E-Gym__R2E-Gym-Subset", "R2E-Gym/R2E-Gym-Subset"],
                ["SWE-Gym__SWE-Gym", "SWE-Gym/SWE-Gym"],
            ],
            ["python", "pytest", "multihunk", "localization", "traceback", "refactor", "python function"],
        ),
    ]

    for lid, key_groups, kw in poly_defs:
        if lid in seen_lora_ids:
            raise ValueError(f"Duplicate LoRA ID '{lid}'.")
        seen_lora_ids.add(lid)
        ds_keys = _resolve_science_dataset_keys(key_groups, registry)
        try:
            spec = _make_lora_spec(
                lora_id=lid,
                family_id=2,
                family_name="polyglot_code_diff_engineering",
                dataset_keys=ds_keys,
                partition_slice=f"f2_polyglot_{lid}",
                keywords=kw,
                registry=registry,
                replay_ratio=0.15,
                rank=16,
            )
        except SwarmPartitionOrBenchmarkError as exc:
            raise ValueError(str(exc)) from exc
        spec["alpha"] = 32
        spec["scope"] = "commercial_clean"
        if any("cc-by-nc" in lic.lower() or "-nc-" in lic.lower() for lic in spec["licenses"]):
            raise ValueError(f"Non-commercial license leaked into polyglot LoRA '{lid}': {spec['licenses']}")
        specs.append(spec)

    return specs


def build_code_polyglot_cartridge_specs(
    registry_path: str | Path = "configs/commercial_datasets_v5.json",
) -> list[dict[str, Any]]:
    """Build 6 additive Pillar-10 Polyglot Systems & Dev Docs KVTC Cartridge specs (commercial_clean, w_t=3.0)."""
    registry = _validate_polyglot_registry_section(registry_path)
    specs: list[dict[str, Any]] = []
    seen_cart_ids: set[str] = set()

    p10_defs: list[tuple[str, list[list[str]], list[str]]] = [
        (
            "cart-p10-dev-001-cpp-cmake-guidelines",
            [
                ["cmake-docs", "Kitware/CMake"],
                ["cpp-guidelines-gtest", "isocpp/CppCoreGuidelines"],
            ],
            ["cmake", "googletest", "gtest", "cpp", "c++", "cmakelists", "coreguidelines", "raii"],
        ),
        (
            "cart-p10-dev-002-rust-cargo-reference",
            [
                ["rust-cargo-docs", "rust-lang/cargo"],
                ["rust-reference-docs", "rust-lang/reference"],
            ],
            ["rust", "cargo", "borrow", "lifetime", "crate", "rustc", "trait"],
        ),
        (
            "cart-p10-dev-003-go-stdlib-cobra",
            [
                ["golang-stdlib-docs", "golang/go"],
                ["cobra-cli-docs", "spf13/cobra"],
            ],
            ["go", "golang", "cobra", "go.mod", "goroutine", "interface"],
        ),
        (
            "cart-p10-dev-004-typescript-handbook",
            [
                ["typescript-handbook", "microsoft/TypeScript-Website"],
            ],
            ["typescript", "tsconfig", "tsconfig.json", "tsc", "generics", "interface"],
        ),
        (
            "cart-p10-dev-005-java-jackson-mockito",
            [
                ["java-jackson-mockito", "FasterXML/jackson-docs"],
            ],
            ["java", "jackson", "mockito", "objectmapper", "maven", "gradle"],
        ),
        (
            "cart-p10-dev-006-clang-gitdiff-diagnostics",
            [
                ["llvm-clang-docs", "llvm/llvm-project"],
                ["go-gitdiff-docs", "bluekeyes/go-gitdiff"],
            ],
            ["clang", "llvm", "diagnostics", "gitdiff", "udiff", "unified diff", "hunk", "patch"],
        ),
    ]

    for cid, key_groups, kw in p10_defs:
        if cid in seen_cart_ids:
            raise ValueError(f"Duplicate Cartridge ID '{cid}'.")
        seen_cart_ids.add(cid)
        ds_keys = _resolve_science_dataset_keys(key_groups, registry, cartridge_id=cid)
        try:
            spec = _make_cartridge_spec(
                cartridge_id=cid,
                pillar_id=10,
                pillar_name="polyglot_systems_dev",
                dataset_keys=ds_keys,
                scope="commercial_clean",
                registry=registry,
            )
        except SwarmPartitionOrBenchmarkError as exc:
            raise ValueError(str(exc)) from exc
        spec["entity_span_weight"] = 3.0
        spec["keywords"] = kw
        if any("cc-by-nc" in lic.lower() or "-nc-" in lic.lower() for lic in spec["licenses"]):
            raise ValueError(f"Non-commercial license leaked into Pillar-10 Cartridge '{cid}': {spec['licenses']}")
        specs.append(spec)

    return specs


__all__ = [
    "SwarmPartitionOrBenchmarkError",
    "build_124_lora_taxonomy",
    "build_245_cartridge_taxonomy",
    "build_code_polyglot_cartridge_specs",
    "build_code_polyglot_lora_specs",
    "build_science_cartridge_specs",
    "build_science_lora_specs",
    "filter_orthogonal_subspaces",
]
