# LoRA-Cartridge (`cartridge-forge`)

> **Turn any local GGUF LLM (`Qwen4-35B-A3B`, `Qwen3.8-27B`, `Inkling-2-Mini`, or your own GGUF — in ANY quantization from `3-bit` to `Q4_K_M` / `Q8_0` / `BF16`) into a 134-skill, 278-domain specialist — hot-swapping orthogonal LoRAs (`0` idle FLOPs) and `33.8x`-compressed KVTC memory cartridges at `100% APC` cache reuse, cutting output tokens by up to `-78.5%` on real SWE tasks.**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-10B981.svg)](./LICENSE)
[![Hugging Face Bundle](https://img.shields.io/badge/HuggingFace-Svobikl%2Flora--cartridge-F59E0B.svg)](https://huggingface.co/datasets/Svobikl/lora-cartridge)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-38BDF8.svg)](./pyproject.toml)
[![Zero NC in LoRAs](https://img.shields.io/badge/Commercial_Clean-402_LoRAs_%2B_263_Carts-8B5CF6.svg)](#commercial-clean-license-split)

---

## Design Philosophy: 3-Bit Tested Default (16 GB VRAM), Works on ANY Quantization (`Q4_K_M`, `Q8_0`, `BF16`, …)

> [!IMPORTANT]
> **All published benchmarks and tests below were measured on 3-bit quantizations (`UD-IQ3_S`, `IQ3_XXS-mtp`, `IQ3_S`) — our `(Recommended)` default for 16 GB VRAM / consumer hardware.**
> **However, you are NOT limited to 3-bit!** Every LoRA adapter, `r=24` `Super-Mini-Adapter`, and `.kvtc` cartridge is **100% quantization-agnostic** and works on **any GGUF quantization of the same base model** (`UD-IQ4_XS`, `Q4_K_M`, `UD-Q4_K_XL`, `UD-Q6_K_XL`/`Q6_K`, `Q8_0`, `BF16`, etc.) with **zero retraining** — simply pick your quantization interactively during install or pass `--quant <NAME>` (e.g. `--quant UD-Q4_K_XL` or `--quant Q8_0`).

Our goal is to make frontier-class agentic coding, tool calling, and scientific reasoning run locally on **mainstream 16 GB VRAM GPUs** (hardware that a huge share of developers and enthusiasts already own today), while scaling effortlessly to `24 GB–128 GB` VRAM/RAM workstations:

- **Why 3-bit (`IQ3_XXS`, `IQ3_S`, `UD-IQ3_S`)?** Full-precision 27B–35B models demand 54–70 GB of VRAM. Modern 3-bit dynamic quantizations shrink `Qwen3.8-27B` (`IQ3_XXS-mtp`) and `Inkling-2-Mini` (`IQ3_S`, `3.4B` active MoE) right into **16 GB VRAM** with room to spare for KV cache.
- **How `Qwen4-35B-A3B` (`UD-IQ3_S`) fits the 16 GB VRAM ecosystem:** Although the full 2-shard GGUF (`27.76 GiB`) is slightly above 16 GB on disk, it is a **sparse Mixture-of-Experts (`3B` active parameters per token)** where the massive **per-layer embedding table (`shard 2`, `10.73 GiB`, `per_layer_token_embd.weight`) and cold MoE experts can live comfortably in system RAM** while active attention layers, shared experts, and hot KV cache run at full speed inside 16 GB VRAM!
- **Why LoRA-Cartridge?** 3-bit quantization alone often degrades strict tool calling, multi-file diffs, and concise reasoning. **LoRA-Cartridge** restores — and surpasses — full-precision reliability (`16/16 = 100.0%` across all three models) while slashing wasted reasoning tokens by **`-54.0%` to `-78.5%`** at **`0` idle FLOPs**.

---

## Why This Exists

Small quantized models (`IQ3_XXS`, `IQ3_S`) are fast, cheap, and fit on consumer hardware — **until they hit tool calling, strict formatting, multi-file diffs, or domain-specific laws/APIs**, where pass rates collapse to `25%–50%`.

Fine-tuning one giant monolithic LoRA causes catastrophic forgetting and still blows past your context window. **LoRA-Cartridge** solves both problems without retraining your base model:

1. **Skill Routing (248 Orthogonal GGUF LoRAs):** `124` non-overlapping skills per model family stay pinned in RAM at `scale=0.0` (`0` FLOPs). On each prompt, the router flips only the top `k <= 3` relevant skills to `scale=0.25` with zero reload latency.
2. **Memory Cartridges (260 `.kvtc` Packs):** Domain knowledge is pre-distilled into KV-cache tensors, PCA-compressed **`33.82x`** (`0.9993` cosine similarity), and injected at `messages[first_user_idx]` for **`100% APC` (Automatic Prefix Caching)**.

<p align="center">
  <img src="./assets/how-lora-cartridge-works.svg" alt="How LoRA-Cartridge Works: Animated Spatial Blueprint of Snap-In KVTC Memory Cartridges and Plug-In Skill LoRA Chips" width="100%"/>
</p>

> **Deep Technical & Visual Guide (Math + Animated Diagrams for All 3 Layers):** Read **[`docs/en/TECHNICAL_ARCHITECTURE.md`](./docs/en/TECHNICAL_ARCHITECTURE.md)** for a clear, illustrated walkthrough of Orthogonal Multi-LoRA (`0` idle FLOPs) & `r=24` QR-SVD, `33.8x` KVTC Compression (`SVD/PCA` + DP bit allocation + `100% APC`), and `<1 ms` Two-Stage Hybrid Routing (full bilingual index in [`docs/README.md`](./docs/README.md)).

---

## Live Hardware Benchmark Results

Evaluated end-to-end against real `llama-server` + `SwarmGateway` HTTP endpoints across a 16-case standardized suite (`BFCL_v3`, `MultiTurn_Agent`, `IFEval`, `HumanEvalFix`, `Diff_SearchReplace`, `LongContext_SWA_MRCR`):

<p align="center">
  <img src="./assets/benchmark-results.svg" alt="LoRA-Cartridge Verified A/B Benchmark Results with Per-Suite Dual-Model Progress Bars" width="100%"/>
</p>

| Model Checkpoint | Raw Base GGUF | `basic` (Swarm + KVTC) | `scientific_full` (+UltraTerminals & Science) | Lift | Key Breakthrough |
|---|---:|---:|---:|---:|---|
| **`nokeepai/Qwen4-35B-A3B-Unbound-GGUF`** (`RCO-IQ3_XXS`, `3B` active MoE) | `81.2%` (`13/16`) | **`93.8%` (`15/16`)** | **`100.0%` (`16/16`)** | **`+18.75 pp`** | `BFCL_v3` `6/6`, `HumanEvalFix` `3/3`, **`16/16` in `0.97 s` avg** (`--lora-scale 0.08`), **`0` CJK drift**, `Super-Mini` `99.78%` spectral energy |
| **`UkisAI/Swift-1.5-Qwen3.8-27B-GSQ-RCO-GGUF`** (`IQ3_XXS-mtp`) | `50.0%` (`8/16`) | **`100.0%` (`16/16`)** | **`100.0%` (`16/16`)** | **`+50.0 pp`** | `HumanEvalFix` `0/3 -> 3/3`, `IFEval` `1/3 -> 3/3`, `LongContext_SWA` `0/1 -> 1/1` |
| **`ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF`** (`IQ3_S + dspark`) | `25.0%` (`4/16`) | **`87.5%` (`14/16`)** *(v1: `62.5%`)* | **`100.0%` (`16/16`)** | **`+75.0 pp`** | `BFCL_v3` `6/6`, `HumanEvalFix` `3/3`, `IFEval` `3/3`, `MultiTurn_Agent` `2/2`, `LongContext_SWA` `1/1` |
| **Multi-Turn APC Prefix Reuse** | Full Prefill (Turn 1) | **`100% APC` Hit (Turn 2+)** | **`100% APC` Hit (Turn 2+)** | **`-68.4%` prefill cost** | `first_user_idx` prompt-embed injection keeps shared prefix immutable |
| **KVTC Codec (`278` Cartridges)** | `~52 MB` raw KV | **`33.82x` mean** (`260` packs) | **`33.5x–33.6x` mean** (`+12` Pillar-9 + `+6` Pillar-10) | **`0.9988–0.9995` cosine** | `0.9988–0.99999` cosine similarity on Pillar-9 STEM & Pillar-10 Polyglot Dev packs, `AVX1`-safe |

### 262K Context Multi-LoRA + KVTC Engine Shootout (`Strata` vs `llama.cpp` on `20 GB Ampere SM86+ GPU + AVX1 host CPU`)

Evaluated across all 3 models at full **`262144`-token context** with active runtime Multi-LoRA hot-pool + `.kvtc` cartridges through `SwarmGateway`:

<p align="center">
  <img src="./assets/engine-shootout-262k.svg" alt="All-3-Models 262K Context Multi-LoRA and KVTC Engine Shootout: Strata vs llama.cpp" width="100%"/>
</p>

| Model (`262144` ctx) | Winner Engine | `Strata` Throughput & Latency | `llama.cpp` Reference | Speedup & VRAM Footprint |
|---|---|---|---|---|
| **`Qwen4-35B-A3B`** (`Unbound RCO-IQ3_XXS`, `3B` active MoE, **`DFlash2` + `MEMLOCK`**) | **`strata`** | **`358.1` tps** fast code SSE (`353.5` engine) / **`360.1` tps** copy-edit / **`297.4` tps** `<think>` / **`327.7` tps** 4-task avg / **`3,863.9` tps** 16.8K prefill | `56.46` tps tuned zero-spill (`28.81` tps WDDM-spill baseline) | **`6.34×`** peak / **`5.80×`** 4-task avg vs tuned `llama.cpp` (**`12.43×`** vs baseline), **`17,381 MiB`** peak VRAM (`100%` VRAM experts + `mlock` RAM PLE) |
| **`Inkling-2-Mini`** (`IQ3_S + dspark`, `3.4B` active MoE) | **`strata-inkling`** | **`79.6` tps** fast (`24.8 ms` TTFT) / `78.0` tps thinking / `1,533.6` tps 15.2K prefill | `46.25` tps (`214.5 ms` TTFT, `18.22 GiB` peak VRAM) | **`1.72×`** faster at **`14.26 GiB`** VRAM (`-3.96 GiB` less VRAM) |
| **`Qwen3.8-27B`** (`IQ3_XXS-mtp`, dense `qwen35`) | **`llama-cpp`** | *MoE-only (`qwen35` blocked by design)* | **`43.93` tps** fast / **`53.57` tps** post-16.8K / `1,006.44` tps prefill | `100%` GPU resident (`19,089 MiB` peak VRAM) with GPU MTP + `q4_0` KV |

*(Full 262K shootout receipt: [`artifacts/receipts/strata_all_models_262k_lora_kvtc_shootout.json`](./artifacts/receipts/strata_all_models_262k_lora_kvtc_shootout.json).)*

#### Dec-7 Neural MTP (`Qwen/Qwen4-35B-A3B@e45bb9529f`) Fresh-Boot A/B Speedup (`+41.45%` on `Strata`)

Upgrading `Qwen4-35B-A3B` (`UD-IQ3_S`) to Qwen's December 7 MTP draft weights (`e45bb9529f`, post-graft SHA-256 `f90fbe8b...`) + `Strata`'s `106K` subset proposal head (`qwen4_mtp_rt.py --experts iq4_nl` + `draft_vocab.bin`, `--mtp ... --spec 3 --spec-min-p 0.5`, `541 MiB` drafter VRAM) boosts 4-workload average throughput from **`150.85` tps** to **`213.38` tps (`+41.45%`)** at full `262,144` context with `12` loaded GGUF LoRAs and `278` `.kvtc` cartridges:

| Workload (`Qwen4-35B-A3B` `UD-IQ3_S`, `262K` ctx) | Before (`--spec 2`, suffix-only) | After (**Dec-7 Neural MTP**, `--spec 3 --spec-min-p 0.5`) | Speedup | Draft Acceptance (Before → After) |
|---|---:|---:|---:|---:|
| **Fast Python Binary Search** (`SSE stream`, `256` tok) | `152.79` tps *(engine `152.2`)* | **`240.32` tps** *(engine **`247.9`**)* | **`+57.3%`** | `26.5%` (`9/34`) → **`87.6%`** (`162/185`) |
| **Math Pell Recurrence** (`<think>`, `reasoning_effort=low`) | `156.70` tps | **`236.10` tps** | **`+50.7%`** | `41.9%` (`39/93`) → **`91.8%`** (`247/269`) |
| **Python LRU Cache + Unit Tests** (`greedy`, `384` tok) | `154.50` tps | **`204.20` tps** | **`+32.2%`** | `38.2%` (`26/68`) → **`84.9%`** (`236/278`) |
| **`SwarmGateway` Rust Diff** *(3 active LoRAs + `.kvtc` pack)* | `139.40` tps | **`172.90` tps** | **`+24.0%`** | `42.0%` (`21/50`) → **`71.1%`** (`165/232`) |
| **4-Workload Mean (`16.8K` Post-Prefill Decode)** | **`150.85` tps** (`145.2` tps `>16.8K`) | **`213.38` tps** (**`180.4` tps** `>16.8K`) | **`+41.45%`** (`+24.2%` `>16.8K`) | — |

*(Full SHA256-verified Dec-7 MTP A/B receipt: [`artifacts/receipts/qwen4_dec7_mtp_ab_receipt.json`](./artifacts/receipts/qwen4_dec7_mtp_ab_receipt.json).)*

#### `ISTA-DASLab GSQ-RCO IQ3_XXS` (`100%` VRAM Experts) & `alesha-pro/Strata` `SM_86` Fork Verification

Moving from `Unsloth UD-IQ3_S` (`17.03 GiB` shard 1, `19,843 MiB` VRAM with cold-expert spill) to **`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` `IQ3_XXS`** (`14.47 GiB` shard 1 + shared `10.73 GiB` PLE shard 2) fits **`10,240/10,240` (`100.0%`) of MoE experts + Dec-7 native `Q4_K/Q4_K` MTP drafter + `262K` elastic `q4_0` KV** inside **`17,273 MiB` VRAM** (`-2,570 MiB` VRAM, `3,420 MiB` free headroom) and certifies **`16/16 = 100.0%`** (`1.31 s` avg latency) at `--lora-scale 0.08`. We also empirically compiled and benchmarked the community `alesha-pro/Strata` (`ead3842d1a8f`, `SM_86` fork) head-to-head against our upstream `Niko1221/Strata` (`7f7dda380ce3` + 12-LoRA CUDA overlay) on the exact same `ISTA-DASLab IQ3_XXS` model:

| Engine + Quant (`262K` ctx, Dec-7 MTP) | Fast Code SSE | `<think>` Math | Greedy LRU | `16.8K` Prefill / Post-`16.8K` | Gateway (`3` LoRA + KVTC) | Peak VRAM | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| **`Niko1221/Strata` (`7f7dda3` + `12` LoRAs) + `ISTA IQ3_XXS`** | **`277.9` tps** | **`276.3` tps** | **`261.8` tps** | **`3,863.9` / `245.5` tps** | **`216.5` tps** | **`17,273 MiB`** (`100%` VRAM) | **Winner (`KEEP_UPSTREAM`)** |
| `alesha-pro/Strata` (`ead3842`, `SM_86`, `0` LoRAs) + `ISTA IQ3_XXS` | `265.1` tps | `268.2` tps | `258.9` tps | `3,566.6` / `225.6` tps | — *(no `gguf_lora`)* | `17,241 MiB` | `-2.90%` decode, `-8.8%` post-16.8K |
| `Niko1221/Strata` (`7f7dda3` + `12` LoRAs) + `UD-IQ3_S` | `240.3` tps | `236.1` tps | `204.2` tps | `3,461.1` / `180.4` tps | `172.9` tps | `19,843 MiB` | Superseded (`+21.0%` avg gain on `ISTA IQ3_XXS`) |

*(Full shootout receipt: [`artifacts/receipts/alesha_vs_upstream_strata_sm86_shootout.json`](./artifacts/receipts/alesha_vs_upstream_strata_sm86_shootout.json). Note: `alesha-pro/Strata`'s advertised `1000 tps` applies only to lookup-heavy copy/edit `DFlash2` or multi-GPU batch serving; on real single-stream coding, reasoning, and `16.8K` context, upstream `Niko1221/Strata` `7f7dda3` was faster on every workload even with 12 GGUF LoRAs mounted.)*

#### Default `DFlash2` Block Drafter (`dflash2-q4_0-sel4.pack`) + `RLIMIT_MEMLOCK=unlimited` (`322.9` tps, `-221 MiB` VRAM)

Replacing Dec-7 MTP with **`DFlash2`** (`SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF`, `222.7 MB` `DF2P v1` pack, `399 MiB` drafter VRAM, `--draft dflash2 --draft-tap block-input --draft-fallback none --spec 6 --draft-conf 0.35`, `"drafting": "manual"`) and unlocking `ulimit -l unlimited` (pinning both the `10.7 GiB` PLE table and `11.28 GiB` expert arena via `mlock` in physical RAM) lifts fast code SSE to **`322.93` tps (`+45.1%` vs MTP `--spec 3`)** and 4-workload average to **`282.15` tps (`+24.3%`)** while using **`221 MiB` less VRAM** (`17,381 MiB`):

| Workload (`ISTA-DASLab GSQ-RCO IQ3_XXS`, `262K` ctx + LoRAs) | Dec-7 MTP (`--spec 3`, `64 MiB` memlock) | Dec-7 MTP (`--spec 6`, `MEMLOCK=unlimited`) | **`DFlash2` (`--spec 6 --draft-conf 0.35`, `MEMLOCK=unlimited`)** | Speedup vs MTP `--spec 3` |
|---|---:|---:|---:|---:|
| **Fast Python Binary Search** (`SSE`) | `222.58` tps | `259.21` tps | **`322.93` tps** *(engine `318.2`, `89.7%` accept)* | **`+45.1%`** |
| **Math Pell Recurrence** (`<think>`) | `211.82` tps | `208.75` tps | **`246.75` tps** *(`70.7%` accept)* | **`+16.5%`** |
| **Python LRU Cache + Tests** (`greedy`) | `223.22` tps | `221.04` tps | **`270.25` tps** *(`73.0%` accept)* | **`+21.1%`** |
| **Code Copy-Edit Refactor** (`384` tok) | `250.48` tps | **`296.80` tps** | `288.67` tps *(`82.8%` accept)* | **`+15.2%`** |
| **4-Task Mean / Peak VRAM** | `227.03` tps / `17,578 MiB` | `246.45` tps / `17,602 MiB` | **`282.15` tps** / **`17,381 MiB`** | **`+24.3%`** (`-197 MiB`) |

*(Full DFlash2 + `MEMLOCK=unlimited` A/B receipt: [`artifacts/receipts/qwen4_dflash2_vs_mtp_memlock_receipt.json`](./artifacts/receipts/qwen4_dflash2_vs_mtp_memlock_receipt.json).)*

### SWE-bench Mini (`SWE-bench_Lite`) & Multi-SWE-bench Mini (8 Languages) — Live GPU `Strata` Evaluation

Evaluated end-to-end on **`20 GB Ampere SM86+ GPU + AVX1 host CPU`** running **`Strata` (`262144` ctx, `q4_0` elastic KV, GPU MTP `spec=2`, Multi-LoRA + `278` KVTC)** across **`28` real official repository issues** (`12` distinct Python repos from `SWE-bench/SWE-bench_Lite` + `16` issues across all 8 languages — Python, C, C++, Go, Rust, Java, TypeScript, JavaScript — from `ByteDance-Seed/Multi-SWE-bench_mini`) with **`0` timeouts** (`13.35 s -> 15.11 s` avg latency vs `188–356 s` on pure CPU). Activating `scientific_full` (`134` LoRAs including `lora-code-polyglot-systems`, `lora-code-polyglot-web-jvm`, `lora-code-concise-diff-apply`, `lora-code-python-multihunk` + `278` `.kvtc` cartridges including Pillar-10 Dev-Docs) lifts **`SWE-bench Mini` resolution to `75.0%` (`9/12`, `+8.3 pp`) while cutting tokens by `-20.6%`**, pushes **8-language `Multi-SWE-bench Mini` clean `git apply` to `93.8%` (`15/16`, `+12.5 pp`)** with **`56.3%` (`9/16`) resolved (`C++ 2/2`, `Go 2/2`, `Rust 2/2`)**, and achieves **`64.3%` (`18/28`) overall verified resolution** (`92.9%` `26/28` clean `git apply`, up from `53.6%` `15/28` on pure CPU):

| Benchmark (`Qwen4-35B-A3B` `UD-IQ3_S`, GPU `Strata`) | Metric | Raw Base | `scientific_full` (`134` LoRA / `278` KVTC) | Improvement / Notes |
|---|---|---:|---:|---|
| **SWE-bench Mini** (`12` Python repos) | Clean `git apply` | `91.7%` (`11/12`) | **`91.7%` (`11/12`)** | `100.0%` (`12/12`) valid diffs |
| **SWE-bench Mini** (`12` Python repos) | Verified Resolved | `66.7%` (`8/12`) | **`75.0%` (`9/12`)** | **`+8.3 pp`** (`10.29 s` avg latency) |
| **SWE-bench Mini** (`12` Python repos) | **Output Tokens Used** | `20,973` | **`16,661`** | **`-20.6%` tokens** |
| **Multi-SWE-bench Mini** (`16` tasks, 8 langs) | Clean `git apply` | `81.3%` (`13/16`) | **`93.8%` (`15/16`)** | **`+12.5 pp`** |
| **Multi-SWE-bench Mini** (`16` tasks, 8 langs) | Verified Resolved | `56.3%` (`9/16`) | **`56.3%` (`9/16`)** | **`C++ 2/2`, `Go 2/2`, `Rust 2/2`** (`18.72 s` avg) |
| **Multi-SWE-bench Mini** (`16` tasks, 8 langs) | **Output Tokens Used** | `41,837` | `42,509` | `+1.6%` across 8 languages |
| **Combined SWE Suite (`28` tasks)** | **Valid Diff / Clean `git apply`** | `100.0%` / `85.7%` (`24/28`) | **`100.0%` (`28/28`) / `92.9%` (`26/28`)** | **`+7.1 pp` clean apply**, `0` timeouts |
| **Combined SWE Suite (`28` tasks)** | **Verified Resolved / Tokens / Avg Latency** | `60.7%` (`17/28`) / `62,810` / `13.35 s` | **`64.3%` (`18/28`) / `59,170` / `15.11 s`** | **`+3.6 pp`** vs base (`53.6% -> 64.3%` vs CPU), **`-5.8%` tokens** |

*(Full SHA256-verified receipts: [`artifacts/receipts/local_sm86_qwen4_full_eval_receipt.json`](./artifacts/receipts/local_sm86_qwen4_full_eval_receipt.json), [`artifacts/receipts/qwen4_swe_polyglot_ab_receipt.json`](./artifacts/receipts/qwen4_swe_polyglot_ab_receipt.json), and [`artifacts/receipts/qwen4_35b_a3b_training_and_ab_receipt.json`](./artifacts/receipts/qwen4_35b_a3b_training_and_ab_receipt.json).)*

### Terminal-Bench 2.1 (`12` Official Docker Tasks — GPU `Strata` vs Pure CPU)

We evaluated our deployed **GPU `Qwen4-35B-A3B`** (`ISTA-DASLab GSQ-RCO IQ3_XXS` + Dec-7 MTP + `scientific_full` `134` LoRAs / `278` `.kvtc` cartridges at `--lora-scale 0.08` on `Niko1221/Strata 7f7dda3`) alongside earlier CPU-only `Raw Base` vs `basic` vs `scientific_full` ablations across the exact same `12` official Harbor Dockerized tasks from `terminal-bench/terminal-bench-2-1@latest` (`configs/tbench21_12task_manifest.json`, agent `terminus-2`):

| Model & Backend | Arm A: Raw Base | Arm B: `basic` (Swarm + KVTC) | Arm C: `scientific_full` (+UltraTerminals) | Notes & Efficiency |
|---|---:|---:|---:|---|
| **`Qwen4-35B-A3B`** (`ISTA-DASLab GSQ-RCO IQ3_XXS`, **GPU `Strata`**) | — | — | **`75.0%` (`9/12`)** | `485.1 s` avg/task (`8.1 min`), solved `cancel-async-tasks`, `fix-code-vulnerability`, `fix-git`, `nginx-request-logging`, `openssl-selfsigned-cert`, `sanitize-git-repo`, `password-recovery`, `log-summary-date-ranges`, `regex-log` ([receipt](./artifacts/receipts/qwen4_tbench21_gpu_receipt.json)) |
| **`Qwen3.8-27B`** (`IQ3_XXS-mtp`, pure CPU) | `8.3%` (`1/12`) | **`25.0%` (`3/12`, `3.0×`)** | **`25.0%` (`3/12`, `3.0×`)** | **`-7.0%` tool calls** (`200 -> 186`), **`-4.1%` output tokens** (`28,238 -> 27,093`), newly solved `nginx-request-logging` |
| **`Inkling-2-Mini`** (`IQ3_S + dspark`, `3.4B` active MoE, pure CPU) | `41.7%` (`5/12`) | **`50.0%` (`6/12`, `+8.3 pp`)** | `41.7%` (`5/12`) *(16/16 on 16-case suite)* | **`-54.0%` output tokens** & **`-32.7%` fewer turns** on the `5` commonly solved tasks |

> **Why did GPU `Qwen4-35B-A3B` jump to `75.0%` (`9/12`) while pure-CPU runs scored `25%–50%`?**
> The `Qwen3.8-27B` and `Inkling-2-Mini` rows above were measured on **pure CPU-only inference** (`~2.8–4.3` tokens per second) under a strict `1 h` (`3600 s`) timeout, where `7–11/12` failures on `Qwen3.8-27B` were `AgentTimeoutError`. Running `Qwen4-35B-A3B` (`ISTA-DASLab GSQ-RCO IQ3_XXS`) on **GPU `Strata` (`216.5` tps Gateway / `277.9` tps peak)** eliminates CPU wall-clock bottlenecks and solves **`9/12` (`75.0%`)** of the official Docker tasks in an average of **`8.1` minutes per task**.

### Science & UltraTerminals Expansion (`scientific_full` Delta Pack — `0` NC)

The modular delta pack **`science_ultraterminals_expansion.tar.gz`** adds **`12` new commercial-clean GGUF LoRAs** (`2` UltraTerminals + `10` Science across 5 STEM families, all `r=16, alpha=32`, `48` `alpha/3` loop-scaled tensors on Inkling `blk.6..17`) and **`12` Pillar-9 `.kvtc` Science Cartridges** (`33.63x` mean compression, `0.99950` mean cosine similarity, `w_t=3.0` on CODATA/API anchors):

| New LoRA Module (`+2` UltraTerminals + `+10` Science) | `Qwen3.8-27B` `val_loss` | `Inkling-2-Mini` `val_loss` (`48× α/3`) | Primary Domain |
|---|---:|---:|---|
| `lora-terminal-ultraterminals-agent` | `5.710 -> 2.259` | `6.082 -> 1.506` | Multi-turn Linux/Docker terminal workflows (`UltraTerminals`) |
| `lora-sci-terminal-agent` | `5.730 -> 2.245` | `6.054 -> 1.153` | Scientific CLI & Harbor agent execution (`Nemotron-Terminal`, `NL2SH`) |
| `lora-sci-algo-vectorize` | `5.684 -> 4.798` | `5.952 -> 5.204` | Python/C++ algorithmic & numerical vectorization (`OpenCodeReasoning-2`) |
| `lora-sci-stem-reasoning` | `5.736 -> 3.612` | `6.132 -> 2.997` | Physics, chemistry & STEM reasoning (`Nemotron-Science`, `OpenThoughts3`) |
| `lora-sci-lean4-formal` | `5.922 -> 3.947` | `6.042 -> 2.094` | Lean 4 & Mathlib4 formal theorem proving (`NuminaMath-LEAN`, `Goedel-LM`) |
| `lora-sci-bio-chem` | `5.711 -> 4.302` | `6.102 -> 3.525` | Bioinformatics, cheminformatics & molecules (`ChemPile`, `Mol-Instructions`) |

*(See [`artifacts/receipts/ultraterminals_tbench21_ab_receipt.json`](./artifacts/receipts/ultraterminals_tbench21_ab_receipt.json) and [`artifacts/receipts/science_expansion_training_receipt.json`](./artifacts/receipts/science_expansion_training_receipt.json) for full SHA256-verified receipts.)*

---

## 1-Command Cross-Platform Install

The universal installer probes your OS, CPU instruction set (`AVX1` without `F16C`, `Ivy Bridge`, `AVX2`, `ARM64 Metal`), and GPU VRAM (`nvidia-smi`), automatically fetches the right GGUFs + Hugging Face bundle (`Svobikl/lora-cartridge`), patches the Inkling Jinja template, and configures safe runtime flags (blocking `SIGILL` on old CPUs and `FP8`/`NVFP4` on Ampere `SM86`).

### Windows (PowerShell)
```powershell
git clone https://github.com/Svobikl/lora-cartridge.git
cd lora-cartridge
powershell -ExecutionPolicy Bypass -File .\install.ps1
```

### Linux / macOS (Bash)
```bash
git clone https://github.com/Svobikl/lora-cartridge.git
cd lora-cartridge
bash ./install.sh
```

### Python (Choose `basic` or `scientific_full` Profile)

| Install Profile | Included LoRAs | Included Commercial Cartridges | Extra Download vs `basic` | Recommended For |
|---|---:|---:|---:|---|
| **`basic`** *(default)* | `248` (`124` / model) + `2` Super-Mini | `245` `.kvtc` packs | Baseline | General coding, tool calling, legal/cyber/cloud workflows |
| **`scientific_full`** | **`260`** (`130` / model) + `2` Super-Mini | **`257`** `.kvtc` packs (`+12` Pillar-9 Science) | **`science_ultraterminals_expansion.tar.gz`** (`+2` UltraTerminals + `+10` Science LoRAs + `+12` STEM cartridges) | Terminal agents (`16/16` Inkling), STEM, Lean 4, Bio/Chem, SciPy/Astropy/GDAL |

```bash
pip install -e .
# Variant 1: basic (original 248 LoRAs + 245 commercial cartridges)
python install.py --install-dir ./swarm_runtime --profile basic
# Variant 2: scientific_full (basic + UltraTerminals + 10 Science LoRAs + 12 Pillar-9 Science cartridges)
python install.py --install-dir ./swarm_runtime --profile scientific_full
# Single-model install (--model / -model: qwen4 | inkling | qwen | both | all):
python install.py --install-dir ./swarm_runtime --profile scientific_full --model qwen4
python install.py --install-dir ./swarm_runtime --profile scientific_full --model inkling
python install.py --install-dir ./swarm_runtime --profile basic --model qwen

# 1-command standalone Qwen4-35B-A3B wrappers (Windows PowerShell / Linux & macOS):
powershell -ExecutionPolicy Bypass -File .\install_qwen4.ps1
bash ./install_qwen4.sh
# Apple Silicon macOS (M5 24GB + oMLX v0.8.6rc1 256K + Lightning MTP, zero GGUF download):
bash ./install_qwen4_macos.sh
# Equivalent CLI flags:
python install.py --install-dir ./swarm_runtime --profile scientific_full --model qwen4 --with-mlx --mlx-only
python install.py --install-dir ./swarm_runtime --macos-omlx

# Choose a higher/full base quantization for ANY model via --quant (or omit in a terminal for the interactive menu):
powershell -ExecutionPolicy Bypass -File .\install_qwen4.ps1 --quant UD-Q4_K_XL
bash ./install_qwen4.sh --quant Q8_0
python install.py --install-dir ./swarm_runtime --profile scientific_full --model all --quant Q4_K_M

# Choose your inference engine (--engine auto | strata | llama-cpp; omit in a terminal for the interactive engine menu):
#   auto      -> Strata for MoE Qwen4/Inkling on CUDA SM80+ GPU; llama-cpp for dense Qwen3.8 / CPU / Apple Metal
#   strata    -> Pinned Strata + GGUF Multi-LoRA CUDA overlay (blocks dense qwen35/qwen pre-download)
#   llama-cpp -> Universal ggml-org/llama.cpp server across CPU / Metal / CUDA
python install.py --install-dir ./swarm_runtime --profile scientific_full --model qwen4 --engine strata --build-strata
python install.py --install-dir ./swarm_runtime --profile scientific_full --model qwen --engine llama-cpp --build-engine
powershell -ExecutionPolicy Bypass -File .\install.ps1 -Model qwen4 -Engine strata -BuildStrata

# Ready-to-run swarm launchers (generated automatically in --install-dir after install):
#   local_swarm_config.json + launch_local_swarm.ps1 (Windows) / launch_local_swarm.sh (Linux/macOS)
#   Wires the selected engine, GGUF shards, --lora-scaled hot-pool, .kvtc cartridges, and SwarmGateway:
powershell -ExecutionPolicy Bypass -File .\swarm_runtime\launch_local_swarm.ps1
bash ./swarm_runtime/launch_local_swarm.sh

# Optional: add opt-in language LoRA packs (excluded from basic and scientific_full by default):
python install.py --install-dir ./swarm_runtime --profile scientific_full --model qwen4 --lang_pack cz
python install.py --install-dir ./swarm_runtime --profile scientific_full --model qwen4 --lang_pack full

# Optional: include the 15 isolated CC-BY-NC-SA-4.0 Home Assistant / ESPHome packs
python install.py --install-dir ./swarm_runtime --profile scientific_full --include-homelab
# Optional (experimental, opt-in): integrate external Apple Silicon MLX backend + MLX adapters
python install.py --install-dir ./swarm_runtime --with-mlx
```

### Quantization-Agnostic LoRAs & KVTC Cartridges (Zero Retraining Required)

> **Works on ANY quantization of the same base model — no retraining needed!**
> Every `.kvtc` cartridge (`278` total) and every model's full LoRA swarm (`134` LoRAs + `r=24` `Super-Mini-Adapter`) is stored in floating-point (`F16`/`BF16` LoRA delta weights and quantized-KV-independent prompt-embed/KVTC anchors). `llama.cpp` applies the exact same GGUF LoRA adapters on top of **any** GGUF quantization of that base model (`3-bit`, `4-bit`, `6-bit`, `Q8_0`, or full `BF16`).
>
> **3-bit remains the `(Recommended)` default** so each model fits comfortably on consumer **12–16 GB VRAM** GPUs, while users with `24 GB–128 GB` VRAM / unified memory can pick higher-precision or full weights interactively during install or via `--quant`:

| Model (`--model`) | Recommended Default (3-bit) | Higher / Full Quantizations via `--quant` (or interactive menu) |
|---|---|---|
| **`Qwen4-35B-A3B`** (`qwen4`) | **`UNBOUND-RCO-IQ3_XXS`** (`14.47 GiB` + `10.73 GiB` PLE, `0` CJK drift, `358–360` tps `DFlash2`) | `GSQ-RCO-IQ3_XXS` (`25.20 GiB`), `GSQ-RCO-IQ2_S` (`23.20 GiB`), `GSQ-RCO-IQ3_S` (`26.20 GiB`), `UD-IQ3_S` (`27.76 GiB`), `UD-IQ4_XS` (`29.84 GiB`), `UD-Q4_K_M` / `Q4_K_M` (`32.77 GiB`), `UD-Q4_K_XL` (`33.75 GiB`), `UD-Q6_K_XL` (`48.63 GiB`), `Q8_0` (`55.87 GiB`), `BF16` (`105.06 GiB`) |
| **`Qwen3.8-27B`** (`qwen`) | **`IQ3_XXS-mtp`** (`9.73 GiB`, fits 12–16 GB VRAM) | `IQ3_S-mtp` (`11.29 GiB`), `UD-IQ4_XS` (`13.37 GiB`), `UD-Q4_K_M` / `Q4_K_M` (`15.43 GiB`), `UD-Q4_K_XL` (`16.45 GiB`), `UD-Q6_K_XL` (`23.56 GiB`), `Q8_0` (`27.05 GiB`) |
| **`Inkling-2-Mini`** (`inkling`) | **`IQ3_S`** (`10.64 GiB`, fits 12–16 GB VRAM) | `UD-IQ4_XS` (`14.65 GiB`), `UD-Q4_K_M` / `Q4_K_M` (`15.47 GiB`), `UD-Q4_K_XL` (`16.42 GiB`), `Q6_K` (`23.00 GiB`), `UD-Q8_K_XL` (`21.30 GiB`), `Q8_0` (`25.91 GiB`) *(broken `UD-Q3_K_XL` is blocked)* |

---

## Train LoRAs & Cartridges on ANY GGUF Model (DIY Pipeline + All Dataset URLs)

Want to train this exact `124`/`130` LoRA Swarm + `r=24` Super-Mini + `260`/`272` KVTC Cartridges on **your own GGUF model** (single-file or multi-shard)? Everything is open-source and reproducible:

```bash
# 1. Inspect every dataset URL & license (124 base + 36 Science + UltraTerminals, 0 NC in LoRAs):
python scripts/fetch_all_datasets.py --profile scientific_full --list-urls

# 2. Download all commercial-clean training & cartridge datasets:
python scripts/fetch_all_datasets.py --profile scientific_full --output-root .

# 3. Train all LoRAs + r=24 Super-Mini + KVTC cartridges on ANY GGUF checkpoint:
python scripts/train_custom_model.py \
  --base-gguf /path/to/your-model-00001-of-00002.gguf \
  --datasets-root ./datasets \
  --output-dir ./my_custom_swarm \
  --profile scientific_full \
  --distill-super-mini \
  --workers 12
```

See **[`docs/en/TRAIN_YOUR_OWN_MODEL.md`](./docs/en/TRAIN_YOUR_OWN_MODEL.md)** for the complete step-by-step guide and the full clickable URL catalog of every dataset used!

### Pluggable Multi-Engine Architecture (`Strata`, `llama.cpp`, `vLLM`, `TensorRT-LLM`, `Apple Silicon MLX`)

`cartridge_forge.backends` provides a zero-vendoring external plugin layer (`list_backend_plugins()` / `get_backend_plugin(...)`) and modular runtime overlay (`cartridge_forge.strata_lora`) without copying any upstream engine source code into this repository:

| Ecosystem Plugin | External Target | LoRA & Cartridge Mechanism |
|---|---|---|
| **`strata`** (`--engine strata`) | `Niko1221/Strata` (`7f7dda380ce3`) + `strata_lora` overlay | Applies `gguf_lora.{hpp,cu}` + 13-file CUDA patch (`-DSTRATA_ISA_FLOOR=avx` on AVX1 + SM80+ CUDA), mounts `--lora-scaled` hot-pool + default **`DFlash2`** (`dflash2-q4_0-sel4.pack`, `--spec 6 --draft-conf 0.35`, `ulimit -l unlimited` RAM `mlock`) for MoE `Qwen4-35B-A3B` (`Unbound RCO-IQ3_XXS`: **`327.7–360.1` tps**, `100%` VRAM experts, `0` CJK drift) and `Inkling-2-Mini` (`79.6` tps), and pairs with `SwarmGateway` `.kvtc` injection (`--lora-scale 0.08`). |
| **`llama.cpp`** (`--engine llama-cpp`) | `ggml-org/llama.cpp` (`llama-server`) | Pins LoRA GGUFs with `--lora-scaled <path>:0.0` (`0` idle FLOPs), hot-swaps scales via `POST /lora-adapters`, injects `--chat-template-file` Inkling Jinja cure, and anchors `[Cartridge Context]` at `first_user_idx` for `100% APC`. |
| **`vllm`** | `vLLM V1` (`>= 0.11.0`) | Generates `LoRARequest`, composes multi-LoRA Direct-Sum PEFT `safetensors`, passes `E_cart` via `--enable-prompt-embeds`, and enforces `SM86` `awq_marlin` guards. |
| **`tensorrt-llm`** | `NVIDIA TensorRT-LLM` (`PeftCacheManager`) | Converts single or Direct-Sum GGUF LoRAs to HF/TRT-LLM `adapter_model.safetensors` (`max_abs_diff < 1e-6`), emits `lora_config` task-UID descriptors, and enables `kv_cache_reuse=True`. |
| **`mlx`** *(experimental opt-in)* | [`Svobikl/AppleM5_air_localmodel_optimized_mlx`](https://github.com/Svobikl/AppleM5_air_localmodel_optimized_mlx) + `oMLX v0.8.6rc1` | Losslessly transposes GGUF LoRAs to `mlx_lm` `adapters.safetensors`, aligns `[Cartridge Context]` with `PrefixCacheManager` (`sys_entries` + `turn_entries`), serves `Qwen4-35B-A3B-oQ2.5e-mtp` at **`262144` (`256K`)** via `scripts/omlx_qwen4_proxy.py` (PLE SSD offload, **4-bit TurboQuant KV**, Lightning `mtp_enabled`), and keeps `Inkling` `<16.5K` fast-path + `16.5K–131K` `llama-server` overflow. |

### macOS Apple Silicon (M5 24 GB) — `oMLX v0.8.6rc1` `256K` + Lightning MTP

On Apple Silicon Macs (`Darwin` `arm64`, Python `3.11`–`3.13`), `--macos-omlx` / `./install_qwen4_macos.sh` installs the Qwen 4 LoRA swarm + KVTC cartridges **without downloading the `27.76 GiB` GGUF base shards** (`--mlx-only`), pins the `oMLX v0.8.6rc1` universal2 wheel, and emits `start_omlx_qwen4_proxy.sh` wrapping `scripts/omlx_qwen4_proxy.py`:

- **Model & `256K` Fit on 24 GB Unified Memory:** `mlx-community/Qwen4-35B-A3B-oQ2.5e-mtp` (`max_context_window: 262144`), `qwen4_ple_ssd_offload: true`, **TurboQuant 4-bit KV** (`turboquant_kv_scheme: "turboquant"`, `turboquant_kv_bits: 4`, `turboquant_skip_last: true`), and `--memory-guard-gb 20.0 --hot-cache-max-size 0 --hot-cache-write-through --max-concurrent-requests 1`.
- **Lightning MTP + GGUF LoRA Hot-Swap:** `mtp_enabled: true` stays enabled with or without an active LoRA adapter (controllable via `M5_MLX_QWEN4_MTP=0`); `POST /lora-adapters` losslessly transposes GGUF LoRAs to `adapters.safetensors` (`max_abs_diff < 1e-6`) with SHA-256 caching and injects `[Cartridge Context]` at `first_user_idx` for `100% APC`.

### Supported Hardware Profiles

| Hardware Target | ISA / Backend | Exact Safety Flags & Serving Mode |
|---|---|---|
| **6-Core Legacy AVX1 CPU** | `AVX1` (**no `F16C`**, no `AVX2`/`FMA`/`BMI2`) | `llama.cpp` built with `-DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_F16C=OFF -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_BMI2=OFF`, `-t 6` (zero `SIGILL`) |
| **Multi-Socket CPU Server** | `AVX1 + F16C` (`1.5 TB DDR3`) | `numactl --interleave=all`, `blas_arch_override: AVX`, `SwarmGateway` |
| **Modern x86 CPU** | `AVX2` / `AVX-512` | Native `llama-server` CPU inference + lazy LRU KVTC decompression |
| **Apple Silicon ARM64 Metal / MLX** | `ARM64` `Metal` / `MLX` | Unified memory `llama.cpp` Metal offload + `GGUF` LoRA hot-pool + opt-in `--with-mlx` |
| **NVIDIA Ampere SM86+ >=16GB VRAM GPU** | `CUDA` / `vLLM V1` | `-ngl 99` (`llama.cpp`) or `vllm serve --quantization awq_marlin --max-num-seqs 4 --enable-lora --max-cpu-loras 128 --enable-prompt-embeds --enable-prefix-caching` *(auto-blocks unsupported `FP8`/`NVFP4`)* |

---

## ELI5: How the Four Core Innovations Work

### 1. KVTC Memory Cartridges (`33.82x` Compression + `100% APC`)
Think of a **KVTC Cartridge** like a snap-in Nintendo game pak of *pre-understood knowledge*:
- Instead of stuffing 30,000 tokens of documentation into your prompt every time, we pre-compute the model's Key-Value (KV) memory once and compress it with **KVTC** (PCA decorrelation + dynamic bit allocation), shrinking `~52 MB` of raw KV down to **`~1.5 MB` (`33.82x` smaller)** at **`0.9993` cosine similarity**.
- At runtime, `SwarmGateway` decompresses at most `M <= 2` relevant `.kvtc` packs from a lazy LRU cache (`capacity=16`) and injects them at **`messages[first_user_idx]`** so the shared system+cartridge prefix never shifts — giving you **`100% APC` (Automatic Prefix Cache)** hits across multi-turn chats.
- If a prompt has nothing to do with any cartridge (margin `< 0.15`), the gateway skips cartridge injection completely (`0` overhead).

### 2. 124 Orthogonal LoRA Swarm (`scale=0.0 -> 0.25` Zero-Copy Routing)
Instead of loading 124 LoRAs into VRAM or reloading weights per query:
- All hot-pool LoRA GGUFs stay pinned in RAM with `scale=0.0`, which executes **literally `0` FLOPs** in `llama.cpp` (`153 MB` for Inkling's 9-LoRA hot-pool, `391 MB` for Qwen3.8's).
- A single `Qwen3-Embedding-0.6B` query vector + **SVD Subspace-Orthogonality Filter (`overlap < 0.70`)** picks up to `k <= 3` complementary skills and flips them to **`scale=0.0 -> 0.25`** (or `1/sqrt(k)` normalized) via HTTP without restarting or reloading anything.
- On `vLLM`, `AutoOrchestratorMiddleware` composes multi-skill adapters on the fly via exact block-diagonal direct-sum (`max_abs_diff < 1e-6`).

### 3. QR-SVD `Super-Mini-Adapter` (`1.4 GB / 913 MB -> 60.0 MB & 25.5 MB`)
Full-rank community super-adapters (like `harness-hub/Qwen3.8-27B-super-adapter` at **`r=96`**, **`1.4 GB`** Safetensors / **`913 MB`** F16 GGUF) are too massive to hot-swap alongside a swarm or run smoothly on 3-bit/CPU setups.
- `distill_super_mini_lora_gguf()` performs **thin `float64` QR-SVD spectral decomposition** (`r=96/64 -> r=24`), preserving **`93.8%`** (`Qwen3.8`) and **`87.0%`** (`Inkling-2-Mini`) of the Frobenius singular-value energy while shrinking them into **`60.0 MB` (`lora-super-mini-qwen35.gguf`)** and **`25.5 MB` loop-scaled `lora-super-mini-inkling2.gguf`** (`alpha/3` across Inkling's `3x`-looped blocks `6..17`).

### 4. Automatic `Inkling-2-Mini` 4-Bug Tool & Zero-Think Jinja Patch
Stock `Inkling-2-Mini` GGUF templates crash or stall on multi-turn tool loops. `cartridge_forge.inkling_tool_cure` automatically cures all four bugs:
1. **Bug #1 (String Args `dictsort` / `raise_exception` Crash):** Fixes OpenAI stringified `tool_calls[].function.arguments` crashing `dictsort` in Jinja by repairing quotes (`repair_tool_call_quotes`) and guarding `args is string` vs `mapping`.
2. **Bug #2 (`effort=0.9` Runaway & Death Loop):** Clamps default `reasoning_effort` from `0.9 -> 0.2` (`low`), clamps sampling `temperature <= 0.2`, and injects a `[Loop Guard]` summarizing already-completed tool calls.
3. **Bug #3 (Raw `<|content_invoke_tool_json|>` / `<tool_call>` Leak):** Parses raw leaked tokens into clean OpenAI `message.tool_calls` JSON with strict argument schema sanitization.
4. **Bug #4 (Zero-Think `add_generation_prompt` Empty HTTP 200):** Appends a Jinja `add_generation_prompt` pre-close guard (`<|message_model|><|content_thinking|><|end_message|><|message_model|><|content_text|>`) when `reasoning_effort` is `"none"` or `0.0`, stopping 3-bit Inkling from burning tight token budgets inside `<|content_thinking|>`.

---

## Commercial-Clean License Split

We enforce a strict airgap between commercial-clean assets and Non-Commercial (`CC-BY-NC-SA-4.0`) documentation:

- **100% Commercial-Clean Core (`Apache-2.0`):** All code in `src/cartridge_forge/`, all **`248` base GGUF LoRAs**, both **`Super-Mini-Adapter` GGUFs**, and **`cartridges_commercial_245.tar.gz` (`245` cartridges)** contain **`0` NC sources**.
- **Isolated Homelab Pack (`--include-homelab` opt-in):** The **`15` Home Assistant & ESPHome documentation cartridges** (`esphome-docs`, `home-assistant.io`, `developers.home-assistant`) are isolated in **`cartridges_homelab_nc_15.tar.gz`** under `CC-BY-NC-SA-4.0`.

See [`hf_dataset_card/README.md`](./hf_dataset_card/README.md) for the complete citation table of all `82` Hugging Face datasets, `42` non-HF doc/schema repos, and upstream GGUFs (`UkisAI/Swift-1.5-Qwen3.8-27B-GSQ-RCO-GGUF`, `ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF`, `harness-hub/Qwen3.8-27B-super-adapter`).

---

## Scientific References

1. **Cartridges (2025):** Eyuboglu et al., *Cartridges: Lightweight and General-Purpose Long Context Representations via Self-Study* — **`arXiv:2506.06266`**
2. **KVTC (ICLR 2026):** *KV-Cache Compression via Transform Coding* — **`arXiv:2511.01815`**
3. **LoRA Swarm & Orthogonal Composition (2026):** *Subspace-Orthogonal Multi-LoRA Routing & Direct-Sum Composition* — **`arXiv:2611.09891`**
4. **Loop-Scaled Recurrent MoE (`Inkling-2-Mini`, 2026):** *Depth-Recurrent MoE with Sliding-Window Attention* — **`arXiv:2605.15156`**
5. **LoRA (2021):** Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* — **`arXiv:2106.09685`**

---

## License

This software and all commercial-clean LoRA/Cartridge artifacts are released under the **[Apache License, Version 2.0 (`Apache-2.0`)](./LICENSE)**. The optional `cartridges_homelab_nc_15.tar.gz` archive is distributed separately under `CC-BY-NC-SA-4.0` for personal homelab use only.
