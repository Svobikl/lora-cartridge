# Train LoRA-Cartridges on ANY GGUF Model

Train the full **124-skill / 130-skill orthogonal GGUF LoRA swarm**, **245+ / 257+ KVTC memory cartridges**, and a **QR-SVD Super-Mini-Adapter** on **any GGUF checkpoint** — whether it is `Qwen3.8`, `Inkling-2-Mini`, `Qwen4-35B-A3B`, or any generic transformer GGUF (`Llama`, `Mistral`, `Qwen2.5/3`, `Gemma`, `Phi`).

---

## Step 1: Install Dependencies

```bash
git clone https://github.com/Svobikl/lora-cartridge.git
cd lora-cartridge
pip install -e .
```

If you only want the pre-trained **Qwen4-35B-A3B** bundle instead of training from scratch, use the 1-command wrappers:

- **Linux / macOS:** `bash ./install_qwen4.sh --install-dir ./qwen4_runtime`
- **Windows (PowerShell):** `powershell -ExecutionPolicy Bypass -File .\install_qwen4.ps1 --install-dir .\qwen4_runtime`
- **Python CLI:** `python install.py --model qwen4 --profile scientific_full --install-dir ./qwen4_runtime`

---

## Step 2: Inspect & Fetch Commercial-Clean Datasets

Use [`scripts/fetch_all_datasets.py`](../scripts/fetch_all_datasets.py) to inspect every dataset URL, license, and role from [`configs/commercial_datasets_v5.json`](../configs/commercial_datasets_v5.json), and download the desired profile:

```bash
# 1. List all dataset URLs, licenses, and roles without downloading
python scripts/fetch_all_datasets.py --profile basic --list-urls
python scripts/fetch_all_datasets.py --profile scientific_full --list-urls

# 2. Dry-run validation (checks licenses, relative paths, and zero CC-BY-NC in LoRAs)
python scripts/fetch_all_datasets.py --profile scientific_full --dry-run --output-root .

# 3. Download basic (124 base sources) or scientific_full (124 + 36 Science + UltraTerminals)
python scripts/fetch_all_datasets.py --profile basic --output-root .
python scripts/fetch_all_datasets.py --profile scientific_full --output-root .
```

> **Strict License Quarantine:** `fetch_all_datasets.py` enforces `verify_dataset_license` on every source. Any `CC-BY-NC` / non-commercial dataset is strictly blocked from `lora_train` sources and isolated solely to optional homelab cartridges (`--include-homelab`). `eval_only` benchmarks (`MMLU-Pro`, `frames-benchmark`) are never mixed into training data.

---

## Step 3: Auto-Detect Architecture & Validate Training Plan (`--dry-run`)

Point [`scripts/train_custom_model.py`](../scripts/train_custom_model.py) at **any** single-file or shard-1 GGUF (`*-00001-of-0000N.gguf` automatically discovers all shards via `GGUFReader`):

```bash
python scripts/train_custom_model.py \
  --base-gguf ./models/my-model/MyModel-Q4_K_M.gguf \
  --datasets-root ./datasets \
  --output-dir ./artifacts/my_custom_swarm \
  --profile scientific_full \
  --distill-super-mini \
  --dry-run
```

`extract_model_summary_from_gguf()` automatically detects `general.architecture`, `embedding_length`, `block_count`, tokenizer vocabulary, and eligible LoRA target projections:

| Detected GGUF Architecture | `model_family` | LoRA Target & Scaling Policy | Output Subdir |
|---|---|---|---|
| `qwen35`, `qwen3_5`, `qwen3_5_text` | `qwen35` | Full-attention + boundary layer projections (excludes `mtp`/`visual`/`ngram`) | `loras_qwen35/` |
| `inkling2`, `inkling2_loop` | `inkling2_loop` | Includes `blk.6..17` looped core with automatic `alpha / num_loops` (`alpha / 3`) scaling | `loras_inkling2/` |
| `qwen4exp`, `qwen4_35b_a3b`, `qwen4moe`, `qwen35moe` | `qwen4exp` | QSA attention (`blk.3,7..39`) + shared expert (`blk.0,3..39`, excludes routed `_exps` & `blk.40+`) | `loras_qwen4_35b_a3b/` |
| Any generic transformer (`llama`, `mistral`, `qwen2`, `qwen3`, `gemma2`, `phi3`, etc.) | `generic` | Eligible attention/MLP projections (`attn_q/k/v/output`, `q_proj/k_proj/v_proj/o_proj`, etc.) | `loras_<arch>/` |

---

## Step 4: Train LoRAs, KVTC Cartridges & Super-Mini-Adapter

### Full Training (LoRAs + KVTC Cartridges + Super-Mini)

```bash
python scripts/train_custom_model.py \
  --base-gguf ./models/my-model/MyModel-Q4_K_M.gguf \
  --datasets-root ./datasets \
  --output-dir ./artifacts/my_custom_swarm \
  --profile scientific_full \
  --workers 16 \
  --distill-super-mini
```

### Fast Cartridge-Reuse Mode (Skip Re-Distilling Cartridges)

Because `.kvtc` memory cartridges are model-agnostic compressed knowledge packs, you can reuse already-distilled cartridges from `./swarm_runtime/cartridges` and train **only** the new model's LoRAs + Super-Mini-Adapter:

```bash
python scripts/train_custom_model.py \
  --base-gguf ./models/my-model/MyModel-Q4_K_M.gguf \
  --datasets-root ./datasets \
  --reuse-cartridges-dir ./swarm_runtime/cartridges \
  --output-dir ./artifacts/my_custom_swarm \
  --profile scientific_full \
  --workers 16 \
  --distill-super-mini
```

---

## Step 5: Serve Your Custom Swarm

Once training completes, launch `SwarmGateway` pointing at the generated `swarm_index.json`:

```bash
python -m cartridge_forge.cli serve-gateway \
  --swarm-index ./artifacts/my_custom_swarm/swarm_index.json \
  --host 127.0.0.1 \
  --port 8090
```

---

## Complete Dataset Catalog (`124` Base + `36` Science + `UltraTerminals` = `161` Sources)

Every source below is extracted directly from [`configs/commercial_datasets_v5.json`](../configs/commercial_datasets_v5.json) with clickable upstream URLs:

| # | Dataset / Source | Tier | Bucket | License | Role |
|---:|---|---|---|---|---|
| 1 | [AlicanKiraz0/All-CVE-Records-Training-Dataset](https://huggingface.co/datasets/AlicanKiraz0/All-CVE-Records-Training-Dataset) | Base (124) | `huggingface` | `apache-2.0` | `lora_train` |
| 2 | [AlicanKiraz0/Cybersecurity-Dataset-Fenrir-v2.1](https://huggingface.co/datasets/AlicanKiraz0/Cybersecurity-Dataset-Fenrir-v2.1) | Base (124) | `huggingface` | `apache-2.0` | `lora_train` |
| 3 | [Alignment-Lab-AI/Lawyer-Instruct](https://huggingface.co/datasets/Alignment-Lab-AI/Lawyer-Instruct) | Base (124) | `huggingface` | `apache-2.0` | `lora_train` |
| 4 | [BAAI/IndustryCorpus2_artificial_intelligence_machine_learning](https://huggingface.co/datasets/BAAI/IndustryCorpus2_artificial_intelligence_machine_learning) | Base (124) | `huggingface` | `apache-2.0` | `lora_train` |
| 5 | [CZLC/cermat_czech_open](https://huggingface.co/datasets/CZLC/cermat_czech_open) | Base (124) | `huggingface` | `cc-by-sa-4.0` | `lora_train` |
| 6 | [ChanceFocus/flare-finqa](https://huggingface.co/datasets/ChanceFocus/flare-finqa) | Base (124) | `huggingface` | `mit` | `lora_train` |
| 7 | [ChristianAzinn/json-training](https://huggingface.co/datasets/ChristianAzinn/json-training) | Base (124) | `huggingface` | `apache-2.0` | `lora_train` |
| 8 | [CohereLabs/aya_dataset](https://huggingface.co/datasets/CohereLabs/aya_dataset) | Base (124) | `huggingface` | `apache-2.0` | `lora_train` |
| 9 | [Crownelius/Creative-Writing-Sonnet4.6-Cleaned](https://huggingface.co/datasets/Crownelius/Creative-Writing-Sonnet4.6-Cleaned) | Base (124) | `huggingface` | `mit` | `lora_train` |
| 10 | [CyberNative/Code_Vulnerability_Security_DPO](https://huggingface.co/datasets/CyberNative/Code_Vulnerability_Security_DPO) | Base (124) | `huggingface` | `apache-2.0` | `lora_train` |
| 11 | [DNadia/pytorch-nn-architectures-dataset](https://huggingface.co/datasets/DNadia/pytorch-nn-architectures-dataset) | Base (124) | `huggingface` | `mit` | `lora_train` |
| 12 | [DataCreatorAI/Anti-Sycophancy-DPO](https://huggingface.co/datasets/DataCreatorAI/Anti-Sycophancy-DPO) | Base (124) | `huggingface` | `apache-2.0` | `lora_train` |
| 13 | [HuggingFaceH4/ultrachat_200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) | Base (124) | `huggingface` | `mit` | `lora_train` |
| 14 | [HuggingFaceTB/smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) | Base (124) | `huggingface` | `apache-2.0` | `lora_train` |
| 15 | [HuggingFaceTB/smoltalk2](https://huggingface.co/datasets/HuggingFaceTB/smoltalk2) | Base (124) | `huggingface` | `apache-2.0` | `lora_train` |
| 16 | [Monster-Code/Pytorch-Code-10K](https://huggingface.co/datasets/Monster-Code/Pytorch-Code-10K) | Base (124) | `huggingface` | `apache-2.0` | `lora_train` |
| 17 | [Muennighoff/natural-instructions](https://huggingface.co/datasets/Muennighoff/natural-instructions) | Base (124) | `huggingface` | `apache-2.0` | `lora_train` |
| 18 | [NousResearch/Hermes-3-Dataset](https://huggingface.co/datasets/NousResearch/Hermes-3-Dataset) | Base (124) | `huggingface` | `apache-2.0` | `lora_train` |
| 19 | [NousResearch/hermes-function-calling-v1](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1) | Base (124) | `huggingface` | `apache-2.0` | `lora_train` |
| 20 | [Open-Orca/SlimOrca-Dedup](https://huggingface.co/datasets/Open-Orca/SlimOrca-Dedup) | Base (124) | `huggingface` | `mit` | `lora_train` |
| 21 | [OpenAssistant/oasst2](https://huggingface.co/datasets/OpenAssistant/oasst2) | Base (124) | `huggingface` | `apache-2.0` | `lora_train` |
| 22 | [OpenCoder-LLM/opc-sft-stage2](https://huggingface.co/datasets/OpenCoder-LLM/opc-sft-stage2) | Base (124) | `huggingface` | `mit` | `lora_train` |
| 23 | [Qwen/ProcessBench](https://huggingface.co/datasets/Qwen/ProcessBench) | Base (124) | `huggingface` | `apache-2.0` | `lora_train` |
| 24 | [SLoonker/RL-Claude-Creative-Writing-SFT](https://huggingface.co/datasets/SLoonker/RL-Claude-Creative-Writing-SFT) | Base (124) | `huggingface` | `mit` | `lora_train` |
| 25 | [SWE-bench/SWE-smith](https://huggingface.co/datasets/SWE-bench/SWE-smith) | Base (124) | `huggingface` | `mit` | `lora_train` |
| 26 | [Salesforce/xlam-function-calling-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) | Base (124) | `huggingface` | `cc-by-4.0` | `lora_train` |
| 27 | [Skywork/Skywork-Reward-Preference-80K-v0.2](https://huggingface.co/datasets/Skywork/Skywork-Reward-Preference-80K-v0.2) | Base (124) | `huggingface` | `apache-2.0` | `lora_train` |
| 28 | [THUDM/LongCite-45k](https://huggingface.co/datasets/THUDM/LongCite-45k) | Base (124) | `huggingface` | `apache-2.0` | `lora_train` |
| 29 | [TIGER-Lab/MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) | Base (124) | `huggingface` | `mit` | `eval_only` |
| 30 | [Team-ACE/ToolACE](https://huggingface.co/datasets/Team-ACE/ToolACE) | Base (124) | `huggingface` | `apache-2.0` | `lora_train` |
| 31 | [TheAtticusProject/cuad](https://huggingface.co/datasets/TheAtticusProject/cuad) | Base (124) | `huggingface` | `cc-by-4.0` | `lora_train` |
| 32 | [TokenBender/code_instructions_122k_alpaca_style](https://huggingface.co/datasets/TokenBender/code_instructions_122k_alpaca_style) | Base (124) | `huggingface` | `apache-2.0` | `lora_train` |
| 33 | [Trendyol/Trendyol-Cybersecurity-Instruction-Tuning-Dataset](https://huggingface.co/datasets/Trendyol/Trendyol-Cybersecurity-Instruction-Tuning-Dataset) | Base (124) | `huggingface` | `apache-2.0` | `lora_train` |
| 34 | [acon96/Home-Assistant-Requests](https://huggingface.co/datasets/acon96/Home-Assistant-Requests) | Base (124) | `huggingface` | `mit` | `lora_train` |
| 35 | [acon96/Home-Assistant-Requests-V2](https://huggingface.co/datasets/acon96/Home-Assistant-Requests-V2) | Base (124) | `huggingface` | `mit` | `lora_train` |
| 36 | [aelhalili/bash-commands-dataset](https://huggingface.co/datasets/aelhalili/bash-commands-dataset) | Base (124) | `huggingface` | `mit` | `lora_train` |
| 37 | [agentica-org/DeepScaleR-Preview-Dataset](https://huggingface.co/datasets/agentica-org/DeepScaleR-Preview-Dataset) | Base (124) | `huggingface` | `mit` | `lora_train` |
| 38 | [ai4privacy/pii-masking-200k](https://huggingface.co/datasets/ai4privacy/pii-masking-200k) | Base (124) | `huggingface` | `apache-2.0` | `lora_train` |
| 39 | [allenai/tulu-3-sft-mixture](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture) | Base (124) | `huggingface` | `odc-by` | `lora_train` |
| 40 | [allenai/tulu-3-sft-personas-instruction-following](https://huggingface.co/datasets/allenai/tulu-3-sft-personas-instruction-following) | Base (124) | `huggingface` | `odc-by` | `lora_train` |
| 41 | [allenai/wildguardmix](https://huggingface.co/datasets/allenai/wildguardmix) | Base (124) | `huggingface` | `odc-by` | `lora_train` |
| 42 | [argilla/distilabel-capybara-dpo-7k-binarized](https://huggingface.co/datasets/argilla/distilabel-capybara-dpo-7k-binarized) | Base (124) | `huggingface` | `apache-2.0` | `lora_train` |
| 43 | [argilla/ultrafeedback-binarized-preferences-cleaned](https://huggingface.co/datasets/argilla/ultrafeedback-binarized-preferences-cleaned) | Base (124) | `huggingface` | `mit` | `lora_train` |
| 44 | [b-mc2/sql-create-context](https://huggingface.co/datasets/b-mc2/sql-create-context) | Base (124) | `huggingface` | `cc-by-4.0` | `lora_train` |
| 45 | [bigcode/self-oss-instruct-sc2-exec-filter-50k](https://huggingface.co/datasets/bigcode/self-oss-instruct-sc2-exec-filter-50k) | Base (124) | `huggingface` | `apache-2.0` | `lora_train` |
| 46 | [cassanof/CodeEditSearch](https://huggingface.co/datasets/cassanof/CodeEditSearch) | Base (124) | `huggingface` | `mit` | `lora_train` |
| 47 | [ctu-aic/csfever_nli](https://huggingface.co/datasets/ctu-aic/csfever_nli) | Base (124) | `huggingface` | `cc-by-sa-3.0` | `lora_train` |
| 48 | [dalatexcoder/CONCISE-Reasoning-405x](https://huggingface.co/datasets/dalatexcoder/CONCISE-Reasoning-405x) | Base (124) | `huggingface` | `mit` | `lora_train` |
| 49 | [databricks/databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | Base (124) | `huggingface` | `cc-by-sa-3.0` | `lora_train` |
| 50 | [deepset/prompt-injections](https://huggingface.co/datasets/deepset/prompt-injections) | Base (124) | `huggingface` | `mit` | `lora_train` |
| 51 | [endomorphosis/ipfs_czechia_laws](https://huggingface.co/datasets/endomorphosis/ipfs_czechia_laws) | Base (124) | `huggingface` | `cz-public-domain-s3-121-2000` | `cartridge_commercial` |
| 52 | [glaiveai/glaive-code-assistant-v2](https://huggingface.co/datasets/glaiveai/glaive-code-assistant-v2) | Base (124) | `huggingface` | `apache-2.0` | `lora_train` |
| 53 | [glaiveai/glaive-function-calling-v2](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2) | Base (124) | `huggingface` | `apache-2.0` | `lora_train` |
| 54 | [google-research-datasets/natural_questions](https://huggingface.co/datasets/google-research-datasets/natural_questions) | Base (124) | `huggingface` | `cc-by-sa-3.0` | `lora_train` |
| 55 | [google/frames-benchmark](https://huggingface.co/datasets/google/frames-benchmark) | Base (124) | `huggingface` | `apache-2.0` | `eval_only` |
| 56 | [gretelai/synthetic_text_to_sql](https://huggingface.co/datasets/gretelai/synthetic_text_to_sql) | Base (124) | `huggingface` | `apache-2.0` | `lora_train` |
| 57 | [harness-hub/termgrade-train-harbor](https://huggingface.co/datasets/harness-hub/termgrade-train-harbor) | Base (124) | `huggingface` | `apache-2.0` | `lora_train` |
| 58 | [heyalexchoi/qwen3-math-concise-sft-v3](https://huggingface.co/datasets/heyalexchoi/qwen3-math-concise-sft-v3) | Base (124) | `huggingface` | `apache-2.0` | `lora_train` |
| 59 | [hitoshura25/cvefixes](https://huggingface.co/datasets/hitoshura25/cvefixes) | Base (124) | `huggingface` | `cc-by-4.0` | `lora_train` |
| 60 | [hotpotqa/hotpot_qa](https://huggingface.co/datasets/hotpotqa/hotpot_qa) | Base (124) | `huggingface` | `cc-by-sa-4.0` | `lora_train` |
| 61 | [hynky/czech_news_dataset_v2](https://huggingface.co/datasets/hynky/czech_news_dataset_v2) | Base (124) | `huggingface` | `cc-by-4.0` | `lora_train` |
| 62 | [ibm-research/duorc](https://huggingface.co/datasets/ibm-research/duorc) | Base (124) | `huggingface` | `mit` | `lora_train` |
| 63 | [interstellarninja/json-mode-reasoning](https://huggingface.co/datasets/interstellarninja/json-mode-reasoning) | Base (124) | `huggingface` | `apache-2.0` | `lora_train` |
| 64 | [ise-uiuc/Magicoder-OSS-Instruct-75K](https://huggingface.co/datasets/ise-uiuc/Magicoder-OSS-Instruct-75K) | Base (124) | `huggingface` | `apache-2.0` | `lora_train` |
| 65 | [justicedao/ipfs_czechia_laws_ir](https://huggingface.co/datasets/justicedao/ipfs_czechia_laws_ir) | Base (124) | `huggingface` | `cz-public-domain-s3-121-2000` | `cartridge_commercial` |
| 66 | [m-a-p/CodeEditorBench](https://huggingface.co/datasets/m-a-p/CodeEditorBench) | Base (124) | `huggingface` | `apache-2.0` | `lora_train` |
| 67 | [m-a-p/CodeFeedback-Filtered-Instruction](https://huggingface.co/datasets/m-a-p/CodeFeedback-Filtered-Instruction) | Base (124) | `huggingface` | `apache-2.0` | `lora_train` |
| 68 | [mkenfenheuer/homeassistant-tool-calling](https://huggingface.co/datasets/mkenfenheuer/homeassistant-tool-calling) | Base (124) | `huggingface` | `cc-by-4.0` | `lora_train` |
| 69 | [multi_eurlex](https://huggingface.co/datasets/multi_eurlex) | Base (124) | `huggingface` | `cc-by-4.0` | `lora_train` |
| 70 | [neo4j/text2cypher-2024v1](https://huggingface.co/datasets/neo4j/text2cypher-2024v1) | Base (124) | `huggingface` | `apache-2.0` | `lora_train` |
| 71 | [nvidia/Llama-Nemotron-Post-Training-Dataset](https://huggingface.co/datasets/nvidia/Llama-Nemotron-Post-Training-Dataset) | Base (124) | `huggingface` | `cc-by-4.0` | `lora_train` |
| 72 | [nvidia/OpenCodeInstruct](https://huggingface.co/datasets/nvidia/OpenCodeInstruct) | Base (124) | `huggingface` | `cc-by-4.0` | `lora_train` |
| 73 | [nvidia/OpenMathInstruct-2](https://huggingface.co/datasets/nvidia/OpenMathInstruct-2) | Base (124) | `huggingface` | `cc-by-4.0` | `lora_train` |
| 74 | [nvidia/When2Call](https://huggingface.co/datasets/nvidia/When2Call) | Base (124) | `huggingface` | `cc-by-4.0` | `lora_train` |
| 75 | [qiaojin/PubMedQA](https://huggingface.co/datasets/qiaojin/PubMedQA) | Base (124) | `huggingface` | `mit` | `lora_train` |
| 76 | [sam-paech/gutenbergs_1_2_3_4-antislop-dpo](https://huggingface.co/datasets/sam-paech/gutenbergs_1_2_3_4-antislop-dpo) | Base (124) | `huggingface` | `apache-2.0` | `lora_train` |
| 77 | [simplescaling/s1K-1.1](https://huggingface.co/datasets/simplescaling/s1K-1.1) | Base (124) | `huggingface` | `apache-2.0` | `lora_train` |
| 78 | [stindardlogic/creative-writing-sft-50k](https://huggingface.co/datasets/stindardlogic/creative-writing-sft-50k) | Base (124) | `huggingface` | `apache-2.0` | `lora_train` |
| 79 | [stindardlogic/sycophancy-reduction-dpo-100k](https://huggingface.co/datasets/stindardlogic/sycophancy-reduction-dpo-100k) | Base (124) | `huggingface` | `apache-2.0` | `lora_train` |
| 80 | [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) | Base (124) | `huggingface` | `cc-by-sa-3.0` | `cartridge_commercial` |
| 81 | [xTRam1/safe-guard-prompt-injection](https://huggingface.co/datasets/xTRam1/safe-guard-prompt-injection) | Base (124) | `huggingface` | `mit` | `lora_train` |
| 82 | [xlangai/spider](https://huggingface.co/datasets/xlangai/spider) | Base (124) | `huggingface` | `cc-by-sa-4.0` | `lora_train` |
| 83 | [OWASP/ASVS](https://github.com/OWASP/ASVS) | Base (124) | `github_schemas` | `cc-by-sa-4.0` | `cartridge_commercial` |
| 84 | [OWASP/CheatSheetSeries](https://github.com/OWASP/CheatSheetSeries) | Base (124) | `github_schemas` | `cc-by-sa-4.0` | `cartridge_commercial` |
| 85 | [SigmaHQ/sigma](https://github.com/SigmaHQ/sigma) | Base (124) | `github_schemas` | `apache-2.0` | `cartridge_commercial` |
| 86 | [blakeblackshear/frigate](https://github.com/blakeblackshear/frigate) | Base (124) | `github_schemas` | `mit` | `cartridge_commercial` |
| 87 | [bluenviron/mediamtx](https://github.com/bluenviron/mediamtx) | Base (124) | `github_schemas` | `mit` | `cartridge_commercial` |
| 88 | [home-assistant/core-services](https://github.com/home-assistant/core-services) | Base (124) | `github_schemas` | `apache-2.0` | `lora_train` |
| 89 | [home-assistant/intents](https://github.com/home-assistant/intents) | Base (124) | `github_schemas` | `cc-by-4.0` | `lora_train` |
| 90 | [lukasmasuch/best-of-ml-python](https://github.com/lukasmasuch/best-of-ml-python) | Base (124) | `github_schemas` | `cc-by-sa-4.0` | `cartridge_commercial` |
| 91 | [mitre-attack/attack-stix-data](https://github.com/mitre-attack/attack-stix-data) | Base (124) | `github_schemas` | `apache-2.0` | `cartridge_commercial` |
| 92 | [nielsbasjes/modbus-schema](https://github.com/nielsbasjes/modbus-schema) | Base (124) | `github_schemas` | `apache-2.0` | `cartridge_commercial` |
| 93 | [onvif/specs](https://github.com/onvif/specs) | Base (124) | `github_schemas` | `apache-2.0` | `cartridge_commercial` |
| 94 | [sunspec/models](https://github.com/sunspec/models) | Base (124) | `github_schemas` | `apache-2.0` | `cartridge_commercial` |
| 95 | [victronenergy/dbus_modbustcp](https://github.com/victronenergy/dbus_modbustcp) | Base (124) | `github_schemas` | `mit` | `cartridge_commercial` |
| 96 | [catboost](https://github.com/catboost/catboost) | Base (124) | `ml_docs` | `apache-2.0` | `cartridge_commercial` |
| 97 | [jax](https://github.com/jax-ml/jax) | Base (124) | `ml_docs` | `apache-2.0` | `cartridge_commercial` |
| 98 | [keras](https://github.com/keras-team/keras) | Base (124) | `ml_docs` | `apache-2.0` | `cartridge_commercial` |
| 99 | [lightgbm](https://github.com/microsoft/LightGBM) | Base (124) | `ml_docs` | `mit` | `cartridge_commercial` |
| 100 | [numpy](https://github.com/numpy/numpy) | Base (124) | `ml_docs` | `bsd-3-clause` | `cartridge_commercial` |
| 101 | [pandas](https://github.com/pandas-dev/pandas) | Base (124) | `ml_docs` | `bsd-3-clause` | `cartridge_commercial` |
| 102 | [pytorch](https://github.com/pytorch/pytorch) | Base (124) | `ml_docs` | `bsd-3-clause` | `cartridge_commercial` |
| 103 | [scikit-learn](https://github.com/scikit-learn/scikit-learn) | Base (124) | `ml_docs` | `bsd-3-clause` | `cartridge_commercial` |
| 104 | [tensorflow](https://github.com/tensorflow/tensorflow) | Base (124) | `ml_docs` | `apache-2.0` | `cartridge_commercial` |
| 105 | [transformers](https://github.com/huggingface/transformers) | Base (124) | `ml_docs` | `apache-2.0` | `cartridge_commercial` |
| 106 | [xgboost](https://github.com/dmlc/xgboost) | Base (124) | `ml_docs` | `apache-2.0` | `cartridge_commercial` |
| 107 | [docker-docs](https://github.com/docker/docs) | Base (124) | `tech_docs` | `apache-2.0` | `cartridge_commercial` |
| 108 | [esphome-docs](https://github.com/esphome/esphome-docs) | Base (124) | `tech_docs` | `cc-by-nc-sa-4.0` | `personal_homelab_cartridge_only` |
| 109 | [fastapi](https://github.com/fastapi/fastapi) | Base (124) | `tech_docs` | `mit` | `cartridge_commercial` |
| 110 | [developers.home-assistant](https://github.com/home-assistant/developers.home-assistant) | Base (124) | `tech_docs` | `cc-by-nc-sa-4.0` | `personal_homelab_cartridge_only` |
| 111 | [home-assistant.io](https://github.com/home-assistant/home-assistant.io) | Base (124) | `tech_docs` | `cc-by-nc-sa-4.0` | `personal_homelab_cartridge_only` |
| 112 | [kubernetes-docs](https://github.com/kubernetes/website) | Base (124) | `tech_docs` | `cc-by-4.0` | `cartridge_commercial` |
| 113 | [modelcontextprotocol](https://github.com/modelcontextprotocol/modelcontextprotocol) | Base (124) | `tech_docs` | `mit` | `cartridge_commercial` |
| 114 | [nextjs-docs](https://github.com/vercel/next.js) | Base (124) | `tech_docs` | `mit` | `cartridge_commercial` |
| 115 | [peft](https://github.com/huggingface/peft) | Base (124) | `tech_docs` | `apache-2.0` | `cartridge_commercial` |
| 116 | [polars](https://github.com/pola-rs/polars) | Base (124) | `tech_docs` | `mit` | `cartridge_commercial` |
| 117 | [postgresql-docs](https://github.com/postgres/postgres) | Base (124) | `tech_docs` | `postgresql` | `cartridge_commercial` |
| 118 | [pydantic](https://github.com/pydantic/pydantic) | Base (124) | `tech_docs` | `mit` | `cartridge_commercial` |
| 119 | [react-docs](https://github.com/reactjs/react.dev) | Base (124) | `tech_docs` | `cc-by-4.0` | `cartridge_commercial` |
| 120 | [rust-book](https://github.com/rust-lang/book) | Base (124) | `tech_docs` | `apache-2.0` | `cartridge_commercial` |
| 121 | [sqlalchemy](https://github.com/sqlalchemy/sqlalchemy) | Base (124) | `tech_docs` | `mit` | `cartridge_commercial` |
| 122 | [tldr-cli](https://github.com/tldr-pages/tldr) | Base (124) | `tech_docs` | `mit` | `cartridge_commercial` |
| 123 | [trl](https://github.com/huggingface/trl) | Base (124) | `tech_docs` | `apache-2.0` | `cartridge_commercial` |
| 124 | [vllm](https://github.com/vllm-project/vllm) | Base (124) | `tech_docs` | `apache-2.0` | `cartridge_commercial` |
| 125 | [nvidia/Nemotron-Terminal-Corpus](https://huggingface.co/datasets/nvidia/Nemotron-Terminal-Corpus) | Science (36) | `huggingface` | `cc-by-4.0` | `lora_train` |
| 126 | [open-thoughts/OpenThoughts-Agent-SFT-100K](https://huggingface.co/datasets/open-thoughts/OpenThoughts-Agent-SFT-100K) | Science (36) | `huggingface` | `apache-2.0` | `lora_train` |
| 127 | [Kwai-Klear/SWE-smith-mini_swe_agent_plus-trajectories-66k](https://huggingface.co/datasets/Kwai-Klear/SWE-smith-mini_swe_agent_plus-trajectories-66k) | Science (36) | `huggingface` | `mit` | `lora_train` |
| 128 | [westenfelder/NL2SH-ALFA](https://huggingface.co/datasets/westenfelder/NL2SH-ALFA) | Science (36) | `huggingface` | `mit` | `lora_train` |
| 129 | [nvidia/OpenCodeReasoning-2](https://huggingface.co/datasets/nvidia/OpenCodeReasoning-2) | Science (36) | `huggingface` | `cc-by-4.0` | `lora_train` |
| 130 | [nvidia/Nemotron-Science-v1](https://huggingface.co/datasets/nvidia/Nemotron-Science-v1) | Science (36) | `huggingface` | `cc-by-4.0` | `lora_train` |
| 131 | [nvidia/OpenScienceReasoning-2](https://huggingface.co/datasets/nvidia/OpenScienceReasoning-2) | Science (36) | `huggingface` | `cc-by-4.0` | `lora_train` |
| 132 | [open-thoughts/OpenThoughts3-1.2M](https://huggingface.co/datasets/open-thoughts/OpenThoughts3-1.2M) | Science (36) | `huggingface` | `apache-2.0` | `lora_train` |
| 133 | [project-numina/NuminaMath-LEAN](https://huggingface.co/datasets/project-numina/NuminaMath-LEAN) | Science (36) | `huggingface` | `apache-2.0` | `lora_train` |
| 134 | [Goedel-LM/RL_dataset_V2](https://huggingface.co/datasets/Goedel-LM/RL_dataset_V2) | Science (36) | `huggingface` | `apache-2.0` | `lora_train` |
| 135 | [mathlib-initiative/mathlib-tactics](https://huggingface.co/datasets/mathlib-initiative/mathlib-tactics) | Science (36) | `huggingface` | `apache-2.0` | `lora_train` |
| 136 | [jablonkagroup/chempile-instruction](https://huggingface.co/datasets/jablonkagroup/chempile-instruction) | Science (36) | `huggingface` | `cc-by-4.0` | `lora_train` |
| 137 | [zjunlp/Mol-Instructions](https://huggingface.co/datasets/zjunlp/Mol-Instructions) | Science (36) | `huggingface` | `cc-by-4.0` | `lora_train` |
| 138 | [scipy](https://github.com/scipy/scipy) | Science (36) | `sci_docs` | `bsd-3-clause` | `cartridge_commercial` |
| 139 | [astropy](https://github.com/astropy/astropy) | Science (36) | `sci_docs` | `bsd-3-clause` | `cartridge_commercial` |
| 140 | [scanpy](https://github.com/scverse/scanpy) | Science (36) | `sci_docs` | `bsd-3-clause` | `cartridge_commercial` |
| 141 | [anndata](https://github.com/scverse/anndata) | Science (36) | `sci_docs` | `bsd-3-clause` | `cartridge_commercial` |
| 142 | [biopython](https://github.com/biopython/biopython) | Science (36) | `sci_docs` | `bsd-3-clause` | `cartridge_commercial` |
| 143 | [rdkit](https://github.com/rdkit/rdkit) | Science (36) | `sci_docs` | `bsd-3-clause` | `cartridge_commercial` |
| 144 | [samtools](https://github.com/samtools/samtools) | Science (36) | `sci_docs` | `mit` | `cartridge_commercial` |
| 145 | [bcftools](https://github.com/samtools/bcftools) | Science (36) | `sci_docs` | `mit` | `cartridge_commercial` |
| 146 | [pysam](https://github.com/pysam-developers/pysam) | Science (36) | `sci_docs` | `mit` | `cartridge_commercial` |
| 147 | [gdal](https://github.com/OSGeo/gdal) | Science (36) | `sci_docs` | `mit` | `cartridge_commercial` |
| 148 | [rasterio](https://github.com/rasterio/rasterio) | Science (36) | `sci_docs` | `bsd-3-clause` | `cartridge_commercial` |
| 149 | [xarray](https://github.com/pydata/xarray) | Science (36) | `sci_docs` | `apache-2.0` | `cartridge_commercial` |
| 150 | [pymatgen](https://github.com/materialsproject/pymatgen) | Science (36) | `sci_docs` | `mit` | `cartridge_commercial` |
| 151 | [ase](https://gitlab.com/ase/ase) | Science (36) | `sci_docs` | `cc-by-4.0` | `cartridge_commercial` |
| 152 | [r-bioconductor](https://github.com/Bioconductor/BiocWorkshops) | Science (36) | `sci_docs` | `cc-by-4.0` | `cartridge_commercial` |
| 153 | [mathlib4-docs](https://github.com/leanprover-community/mathlib4) | Science (36) | `sci_docs` | `apache-2.0` | `cartridge_commercial` |
| 154 | [nist-codata](https://physics.nist.gov/cuu/Constants/Table/allascii.txt) | Science (36) | `sci_docs` | `cc0-1.0` | `cartridge_commercial` |
| 155 | [crumb/openstax-text](https://huggingface.co/datasets/crumb/openstax-text) | Science (36) | `huggingface` | `cc-by-4.0` | `cartridge_commercial` |
| 156 | [common-pile/libretexts](https://huggingface.co/datasets/common-pile/libretexts) | Science (36) | `huggingface` | `cc-by-4.0` | `cartridge_commercial` |
| 157 | [dougiefresh/manpages](https://huggingface.co/datasets/dougiefresh/manpages) | Science (36) | `huggingface` | `mit` | `cartridge_commercial` |
| 158 | [R2MED/Bioinformatics](https://huggingface.co/datasets/R2MED/Bioinformatics) | Science (36) | `huggingface` | `cc-by-4.0` | `cartridge_commercial` |
| 159 | [common-pile/stackexchange_filtered](https://huggingface.co/datasets/common-pile/stackexchange_filtered) | Science (36) | `huggingface` | `cc-by-sa-4.0` | `cartridge_commercial` |
| 160 | [common-pile/arxiv_papers_filtered](https://huggingface.co/datasets/common-pile/arxiv_papers_filtered) | Science (36) | `huggingface` | `cc-by-4.0` | `cartridge_commercial` |
| 161 | [harness-hub/UltraTerminals](https://huggingface.co/datasets/harness-hub/UltraTerminals) | UltraTerminals | `huggingface` | `apache-2.0` | `lora_train` |
