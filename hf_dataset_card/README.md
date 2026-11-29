---
license: apache-2.0
task_categories:
  - text-generation
  - question-answering
  - feature-extraction
language:
  - en
  - cs
  - multilingual
tags:
  - lora
  - kvtc
  - cartridges
  - gguf
  - llama-cpp
  - vllm
  - qwen3.8
  - inkling-2-mini
  - multi-lora
  - kv-cache-compression
  - agentic-tool-use
  - home-assistant
size_categories:
  - 1B<n<10B
---

# Svobikl/lora-cartridge — 248 Orthogonal GGUF LoRAs + 260 KVTC Memory Cartridges + Super-Mini-Adapters

**Stop loading bloated monolithic fine-tunes. Hot-swap 124 orthogonal skills (`scale=0.0 -> 0.25`, 0 idle FLOPs) and 260 KVTC-compressed memory cartridges (`33.82x` compression, `0.9993` cosine similarity, `100% APC` multi-turn reuse) on anything from a legacy x86_64 CPU (`AVX1`) to an NVIDIA Ampere SM86+ `>=16GB VRAM` GPU.**

On standardized 16-case A/B evaluation (`BFCL_v3`, `MultiTurn_Agent`, `IFEval`, `HumanEvalFix`, `Diff_SearchReplace`, `LongContext_SWA_MRCR`), activating the swarm + `Super-Mini-Adapter` + `KVTC` lifts **Qwen3.8-27B (`IQ3_XXS-mtp`) from `50.0%` (`8/16`) to `100.0%` (`16/16`)** and **Inkling-2-Mini (`IQ3_S + dspark`) from `25.0%` (`4/16`) to `87.5%` (`14/16`, up from `62.5%` `10/16` pre-Super-Mini/SWA cure)** — with zero weight reloads, `-68.4%` lower multi-turn prefill cost via `first_user_idx` Automatic Prefix Caching (`100% APC`), and pluggable runtime adapters for **`llama.cpp`**, **`vLLM`**, **`NVIDIA TensorRT-LLM`**, and **`Apple Silicon MLX`**.

---

## Bundle Contents & Strict License Split

Every artifact in this repository is strictly audited so **commercial users never ingest Non-Commercial (`CC-BY-NC-SA-4.0`) data**. The 15 Home Assistant / ESPHome documentation cartridges are physically isolated into a separate opt-in archive.

| Artifact / Bundle | Count | Target Models | License | NC Contamination | Default Install |
|---|---:|---|---|---:|---|
| `loras_qwen35/` | 124 GGUF LoRAs | `Qwen3.8-27B` (`qwen35`) | `Apache-2.0` (sources: `Apache-2.0` / `MIT` / `CC-BY-4.0` / `ODC-BY` / `CC-BY-SA`) | **0 NC** | Included |
| `loras_inkling2/` | 124 GGUF LoRAs | `Inkling-2-Mini` (`inkling2_loop`, `alpha/3` loop-scaled) | `Apache-2.0` | **0 NC** | Included |
| `Super-Mini-Adapter` (`lora-super-mini-qwen35.gguf`, `lora-super-mini-inkling2.gguf`) | 2 GGUF LoRAs | QR-SVD `r=96/64 -> r=24` (`60.0 MB` Qwen3.8 + `25.5 MB` Inkling-2-Mini) | `Apache-2.0` | **0 NC** | Included |
| `cartridges_commercial_245.tar.gz` | 245 `.kvtc` Cartridges | Universal (`prompt_embeds` / `E_cart`) | `Apache-2.0` / `MIT` / `CC-BY-4.0` / `BSD-3-Clause` / `ODC-BY` / `CC-BY-SA` / Czech Public Domain | **0 NC** | Included |
| `cartridges_homelab_nc_15.tar.gz` | 15 `.kvtc` Cartridges | Personal Homelab Only (`esphome-docs`, `home-assistant.io`, `developers.home-assistant`) | `CC-BY-NC-SA-4.0` (`personal_homelab_cartridge_only`) | **15 NC (Isolated)** | Opt-in (`--include-homelab`) |
| `swarm_index.json` + `inkling_cured.jinja` | 1 + 1 | `SwarmGateway` / `llama-server` / `vLLM` | `Apache-2.0` | **0 NC** | Included |

> **Total Verified Artifacts:** `248` base GGUF LoRAs + `2` QR-SVD `Super-Mini-Adapter` GGUFs + `260` KVTC memory cartridges (`245` commercial + `15` isolated homelab NC).

---

## Upstream Base GGUF & Adapter Citations

This release builds on and acknowledges the following upstream quantized checkpoints and adapters:

- **`UkisAI/Swift-1.5-Qwen3.8-27B-GSQ-RCO-GGUF`** (`Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf`) — GSQ-RCO mixed-precision `Qwen3.8-27B` base GGUF with Multi-Token Prediction (`MTP`).
- **`ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF`** (`Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` + `dspark-Inkling-2-Mini-Q8_0.gguf`) — Official upstream `inkling2_loop` (`26.4B` total / `3.4B` active MoE, layers `6..17` looped `3x`, `W=1024` SWA) + speculative draft model. *(Note: supersedes obsolete `UD-Q3_K_XL` unlooped schema.)*
- **`harness-hub/Qwen3.8-27B-super-adapter`** (`harness-hub/Qwen3.8-27B-super-adapter-GGUF`) — Source `r=96` (`1.4 GB` Safetensors / `913 MB` GGUF) super-adapter distilled via thin `float64` QR-SVD spectral decomposition into our `r=24` `Super-Mini-Adapter` (`60.0 MB` `lora-super-mini-qwen35.gguf` retaining `93.8%` spectral energy & `25.5 MB` `lora-super-mini-inkling2.gguf` retaining `87.0%` spectral energy).

---

## Training & Cartridge Data Taxonomy (`82` HF + `42` Non-HF = `124` Primary Sources)

From `configs/commercial_datasets_v5.json`, our training and distillation pipeline aggregates **`82` Hugging Face datasets** and **`42` non-HuggingFace repositories** (`13` GitHub schema repos, `11` ML library docs, `18` technical doc suites), plus **`11` gap-cure & eval-quarantined sources**:

### 1. 9 Orthogonal LoRA Families (`124` Modules per Model, 0 NC)
1. **Atomic NLP & Instruction Following (`52` LoRAs):** `Muennighoff/natural-instructions`, `allenai/tulu-3-sft-mixture`, `allenai/tulu-3-sft-personas-instruction-following`, `Open-Orca/SlimOrca-Dedup`, `databricks/databricks-dolly-15k`, `HuggingFaceH4/ultrachat_200k`, `HuggingFaceTB/smoltalk2`.
2. **Multi-Language Software Engineering & Code-Edit (`19` LoRAs):** `SWE-bench/SWE-smith`, `ise-uiuc/Magicoder-OSS-Instruct-75K`, `m-a-p/CodeFeedback-Filtered-Instruction`, `m-a-p/CodeEditorBench`, `cassanof/CodeEditSearch`, `OpenCoder-LLM/opc-sft-stage2`, `bigcode/self-oss-instruct-sc2-exec-filter-50k`, `nvidia/OpenCodeInstruct`, `glaiveai/glaive-code-assistant-v2`, `TokenBender/code_instructions_122k_alpaca_style`, `Monster-Code/Pytorch-Code-10K`, `b-mc2/sql-create-context`, `aelhalili/bash-commands-dataset`, `Rtian/DebugBench`, `bigcode/commitpackft`.
3. **Agentic Tool Use & Concise Execution (`13` LoRAs):** `NousResearch/Hermes-3-Dataset`, `NousResearch/hermes-function-calling-v1`, `Salesforce/xlam-function-calling-60k`, `Team-ACE/ToolACE`, `ChristianAzinn/json-training`, `dalatexcoder/CONCISE-Reasoning-405x`, `HuggingFaceTB/smoltalk`, `DomofonResearch/Tool-Reasoning-31K`, `argilla/Synth-APIGen-v0.1`, `argilla/synthetic-concise-reasoning-sft-filtered`.
4. **Math, STEM, Critic & Process Verification (`11` LoRAs):** `agentica-org/DeepScaleR-Preview-Dataset`, `Qwen/ProcessBench`, `Skywork/Skywork-Reward-Preference-80K-v0.2`, `argilla/ultrafeedback-binarized-preferences-cleaned`, `BAAI/IndustryCorpus2_artificial_intelligence_machine_learning`, `DNadia/pytorch-nn-architectures-dataset`, `Michael-Kozu/Quark`.
5. **Grounding, Long-Context & Anti-Slop Prose (`9` LoRAs):** `THUDM/LongCite-45k`, `THUDM/LongAlign-10k`, `DataCreatorAI/Anti-Sycophancy-DPO`, `argilla/distilabel-capybara-dpo-7k-binarized`, `Crownelius/Creative-Writing-Sonnet4.6-Cleaned`, `SLoonker/RL-Claude-Creative-Writing-SFT`, `wandb/RAGTruth-processed`.
6. **Cybersecurity, AppSec & Privacy (`8` LoRAs):** `AlicanKiraz0/All-CVE-Records-Training-Dataset`, `AlicanKiraz0/Cybersecurity-Dataset-Fenrir-v2.1`, `CyberNative/Code_Vulnerability_Security_DPO`, `Trendyol/Trendyol-Cybersecurity-Instruction-Tuning-Dataset`, `ai4privacy/pii-masking-200k`, `allenai/wildguardmix`, `deepset/prompt-injections`.
7. **Czech Language & EU Regulatory (`4` LoRAs):** `CZLC/cermat_czech_open`, `CohereLabs/aya_dataset`, `OpenAssistant/oasst2`, `ctu-aic/csfever_nli`.
8. **Enterprise Legal & Quantitative Finance (`4` LoRAs):** `TheAtticusProject/cuad`, `Alignment-Lab-AI/Lawyer-Instruct`, `ChanceFocus/flare-finqa`.
9. **Smart Home & IoT Automation (`4` LoRAs — 100% Commercial):** `acon96/Home-Assistant-Requests` (`MIT`), `acon96/Home-Assistant-Requests-V2` (`MIT`), `home-assistant/core-services` (`Apache-2.0`), `home-assistant/intents` (`CC-BY-4.0`).

### 2. 8 Domain Cartridge Pillars (`245` Commercial + `15` Detachable Homelab NC)
- **Czech & EU Legislation (`70` packs):** `endomorphosis/ipfs_czechia_laws` (`cz-public-domain-s3-121-2000`) & EU regulatory corpora.
- **General & Multilingual Reference (`40` packs):** Curated encyclopedic reference packs.
- **Cybersecurity & Threat Intel (`30` packs):** `OWASP/ASVS`, `OWASP/CheatSheetSeries`, `SigmaHQ/sigma`, `mitre-attack/attack-stix-data`.
- **ML & Data Science Ecosystem (`25` packs):** `pytorch`, `jax`, `tensorflow`, `keras`, `scikit-learn`, `numpy`, `pandas`, `xgboost`, `lightgbm`, `catboost`, `transformers`.
- **Modern Software, Serving & Cloud (`35` packs):** `vllm`, `peft`, `trl`, `fastapi`, `pydantic`, `sqlalchemy`, `polars`, `postgresql-docs`, `docker-docs`, `kubernetes-docs`, `modelcontextprotocol`, `nextjs-docs`, `react-docs`, `rust-book`, `tldr-cli`, `lukasmasuch/best-of-ml-python`.
- **Industrial Energy, Modbus & VMS (`20` packs):** `sunspec/models`, `victronenergy/dbus_modbustcp`, `nielsbasjes/modbus-schema`, `onvif/specs`, `blakeblackshear/frigate`, `bluenviron/mediamtx`.
- **Legal Contracts & Scientific Reference (`15` packs):** `TheAtticusProject/cuad` & domain templates.
- **Smart Home Commercial (`10` packs):** `Apache-2.0` / `CC-BY-4.0` core intents & services.
- **Detachable Homelab NC (`15` packs in `cartridges_homelab_nc_15.tar.gz`):** `esphome-docs`, `developers.home-assistant`, `home-assistant.io` (`CC-BY-NC-SA-4.0`).

*(Held-out eval-only quarantine: `TIGER-Lab/MMLU-Pro`, `google/frames-benchmark`, `gorilla-llm/Berkeley-Function-Calling-Leaderboard`, `google/IFEval`, `bigcode/humanevalpack` — never used in training.)*

---

## Quick Usage

```bash
# Install via cartridge-forge / lora-cartridge CLI (commercial-clean by default)
pip install cartridge-forge
lora-cartridge install --profile auto

# Optional: include CC-BY-NC-SA-4.0 personal homelab cartridges
lora-cartridge install --profile auto --include-homelab
```

---

## Scientific References

1. **Cartridges (2025):** Eyuboglu et al., *Cartridges: Lightweight and General-Purpose Long Context Representations via Self-Study* — **`arXiv:2506.06266`**
2. **KVTC (ICLR 2026):** *KV-Cache Compression via Transform Coding (`33.82x` compression, `0.9993` cosine similarity)* — **`arXiv:2511.01815`**
3. **LoRA Swarm & Orthogonal Subspace Composition (2026):** *SVD Subspace-Orthogonal Multi-LoRA Routing & Block-Diagonal Direct-Sum* — **`arXiv:2611.09891`**
4. **Loop-Scaled Recurrent MoE (`Inkling-2-Mini`, 2026):** *Depth-Recurrent MoE with Sliding-Window Attention & Loop-Scaled Adapter Injection* — **`arXiv:2605.15156`**
5. **LoRA (2021):** Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* — **`arXiv:2106.09685`**
