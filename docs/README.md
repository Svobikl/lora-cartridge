# LoRA-Cartridge Documentation Index

Welcome to the documentation hub for **LoRA-Cartridge (`cartridge-forge`)**. All community-facing documentation is organized under [`docs/en/`](./en/) (English) with original Czech research & design notes preserved under [`docs/cz/`](./cz/).

## English Documentation (`docs/en/`)

### Core Guides (Start Here)
- **[Technical Architecture & Visual Math Explainer](./en/TECHNICAL_ARCHITECTURE.md)** — Complete visual guide (with animated SVG diagrams) explaining Orthogonal Multi-LoRA (`0` idle FLOPs), `r=24` Super-Mini QR-SVD, `33.8x` KVTC Compression (`SVD/PCA` + DP bit allocation + `100% APC`), and `<1 ms` Two-Stage Hybrid Routing.
- **[Train LoRA-Cartridges on ANY GGUF Model (DIY Guide + All Dataset URLs)](./en/TRAIN_YOUR_OWN_MODEL.md)** — Reproducible step-by-step training workflow and complete clickable catalog of every commercial-clean dataset.
- **[Project Summary & Key Contributions](./en/PROJECT_SUMMARY_AND_VALUE.md)** — High-level overview of architecture choices, benchmarks, and value proposition.

### Architecture & Research Deep Dives
- **[Architecture Blueprint v5 (Cartridges++ & KVTC)](./en/ARCHITECTURE_BLUEPRINT_V5_CARTRIDGES_KVTC.md)**
- **[Universal Multi-Model Architecture (Qwen4, Qwen3.8, Inkling-2-Mini)](./en/UNIVERSAL_MULTI_MODEL_ARCHITECTURE.md)**
- **[vLLM Auto-Orchestration & Multi-LoRA Composition](./en/VLLM_AUTO_ORCHESTRATION.md)**
- **[Beyond AtlasKV Research (2025–2026)](./en/BEYOND_ATLASKV_RESEARCH_2026.md)**
- **[Community Weakness & Dataset Audit](./en/COMMUNITY_WEAKNESS_AND_DATASET_AUDIT.md)**
- **[Cross-Review & Dataset Research](./en/CROSS_REVIEW_AND_DATASET_RESEARCH.md)**
- **[CPU-ARC Integration Analysis (`arXiv:2611.09891`)](./en/CPU_ARC_INTEGRATION_ANALYSIS.md)**
- **[MeMo (`arXiv:2605.15156`) vs. Cartridges++ Evaluation](./en/MEMO_VS_CARTRIDGES_EVALUATION.md)**

## Czech Documentation (`docs/cz/`)
Original Czech research notes and design audits are preserved in [`docs/cz/`](./cz/):
- [`SHRNUTI_PROJEKTU_A_PRINOSY_CS.md`](./cz/SHRNUTI_PROJEKTU_A_PRINOSY_CS.md)
- [`UNIVERSAL_MULTI_MODEL_ARCHITECTURE_CS.md`](./cz/UNIVERSAL_MULTI_MODEL_ARCHITECTURE_CS.md)
- [`VLLM_AUTO_ORCHESTRATION_CS.md`](./cz/VLLM_AUTO_ORCHESTRATION_CS.md)
- [`BEYOND_ATLASKV_RESEARCH_2026_CS.md`](./cz/BEYOND_ATLASKV_RESEARCH_2026_CS.md)
- [`COMMUNITY_WEAKNESS_AND_DATASET_AUDIT_CS.md`](./cz/COMMUNITY_WEAKNESS_AND_DATASET_AUDIT_CS.md)
- [`CROSS_REVIEW_AND_DATASET_RESEARCH_CS.md`](./cz/CROSS_REVIEW_AND_DATASET_RESEARCH_CS.md)
- [`CPU_ARC_INTEGRATION_ANALYSIS_CS.md`](./cz/CPU_ARC_INTEGRATION_ANALYSIS_CS.md)
- [`MEMO_VS_CARTRIDGES_EVALUATION_CS.md`](./cz/MEMO_VS_CARTRIDGES_EVALUATION_CS.md)

## Reference Manifests (`docs/reference_manifests/`)
- [`supported_model_profiles_v5.json`](./reference_manifests/supported_model_profiles_v5.json)
- [`qwen38_27b_hf_verified_spec.json`](./reference_manifests/qwen38_27b_hf_verified_spec.json)
- [`verified_datasets_v3_reference.json`](./reference_manifests/verified_datasets_v3_reference.json)
