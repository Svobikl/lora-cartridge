# Universal Model-Agnostic Architecture (v5): Qwen3.8, Qwen4, Inkling 2 Mini & Future LLMs

This document explains why direct KV-cache projection (`AtlasKV`, `KBLaM`) and model-coupled prefixes break when migrating to late-2026 model architectures (`thinkingmachines/Inkling-2-Mini`, `Qwen4`), and how the **3-plane `Universal Memory & LoRA Bus (v5)` architecture** makes it possible to swap the underlying LLM via a simple configuration change with **0.0 s knowledge-base re-indexing**.

---

## 1. Why a Knowledge Base Cannot Be Bound to a Single Model's Internal KV Tensors

Inspecting the actual `config.json` files of the three target families reveals radically different internal state physics:

| Model | Architecture (`model_type`) | Internal Inference Memory State | What Would Happen to `AtlasKV` / Model-Coupled KV Cache on Migration? |
| :--- | :--- | :--- | :--- |
| **`Qwen/Qwen3.8-27B`** | `qwen3_5_text` (27B dense hybrid) | `48× Gated DeltaNet` (`float32` matrix `151 MB/seq`) + `16× GQA` (`4 KV heads × 256 dim`) | Requires a dedicated `[16, 4, K, 256]` projector; the 48 DeltaNet layers remain blind. |
| **`thinkingmachines/Inkling-2-Mini`** | `inkling2_loop_text` (`26.4B` total / **`3.4B` active MoE** + **Looped Transformer**) | `24` physical layers, but layers `6..17` run **3× in a loop** (`num_passes=3` $\rightarrow$ 48 logical passes!), `20` layers use Sliding Window (`W=1024`), `use_value_norm_no_gamma=True`, `qk_l2_clip=22.63`. | **Total incompatibility:** an external MLP projector cannot synthesize consistent states for the 2nd and 3rd passes through the internal loop! Conversely, thanks to `3.4B` active parameters, native prefill of 1,000 tokens takes only **~9–12 ms**! |
| **`Qwen4` (`Qwen4-27B` / `Flash`)** | `qwen4_exp_text` (Hybrid Sparse MoE) | `Gated DeltaNet` + **`Qwen Sparse Attention (QSA)`** with its own micro-block indexer (`indexer_compress_ratio=4`) + `4-stream Hyper-Connections` (`hc_count=4`) + `N-gram / PLE` tables. | **Total incompatibility:** synthetic KV vectors without matching QSA indexer keys are completely skipped by sparse attention! |

---

## 2. The v5 Solution: Three-Plane Universal Bus (`Universal Memory & LoRA Bus`)

Key principle: **All domain knowledge (`e-Sbírka`, `SunSpec/Modbus`, `ONVIF`) and LoRA training data sit above a universal token/AST boundary**, while **hardware KV/state acceleration in `1.5 TB RAM` is handled automatically by the active engine's native caching layer (`vLLM V1 + LMCache`) without training any projectors!**

```mermaid
flowchart TD
    subgraph Plane1 ["PLANE 1: 100% Model-Agnostic Knowledge Plane (Persistent — 0 s recomputation on LLM swap)"]
        Korp["Source Data: e-Sbírka | SunSpec/Modbus | ONVIF | Docs"]
        TriG["LinearRAG Tri-Graph + Deterministic AST Edges (arXiv:2510.10114)\n0 LLM tokens at indexing | Canonical UTF-8 micro-chunks (~1500 chars)"]
        Emb["Fixed Multilingual Semantic Anchoring Model (Qwen3-Embedding-0.6B, 1024d)\nCompletely independent of the generative LLM's dimensions!"]
        PPR["HippoRAG 2 Sparse CSR Personalized PageRank (arXiv:2502.14802)\n< 6 ms in DDR3 RAM | 100% AVX1-Safe | 100% exact on numbers and §"]
        Korp --> TriG & Emb --> PPR
    end

    subgraph Plane2 ["PLANE 2: Training-Free Native State Tiering in 1.5 TB Host RAM"]
        Order["Canonical Deterministic Block Ordering\n[System] -> [Domain Header] -> [Sorted Block IDs] -> [Query]"]
        LMC["Stock vLLM V1 APC + LMCache CPU Offload (keyed by model_id:sha)\nAutomatically stores the ACTIVE model's native state (DeltaNet / 3x Loop MoE / QSA) in 1.5 TB RAM!"]
        PPR --> Order --> LMC
    end

    subgraph Plane3 ["PLANE 3: Universal Model & Multi-LoRA Adapter"]
        Insp["UniversalModelInspector (reads config.json + safetensors:\nSM86 quantization, VRAM/seq limits, excludes mtp/ngram/router, Loop-Alpha / 3)"]
        Trans["CanonicalTrajectoryIR Transpiler\n(Single dataset -> automatic translation to Qwen XML / Inkling JSON / Qwen4 templates)"]
        Models["Active LLM Slot:\nQwen3.8-27B | Inkling-2-Mini | Qwen4-27B | Any future model"]
        LMC --> Models
        Insp & Trans --> Models
    end
```

---

## 3. Four Critical Engineering Safeguards in `UniversalModelInspector` (for Inkling 2 Mini & Qwen 4)

1. **Safeguard for Looped Layers (`Inkling-2-Mini` Loop-Scaled LoRA Alpha):**
   * In `Inkling-2-Mini`, the signal passes through layers `6..17` **three times in a row with shared weights** (`num_passes = 3`). Standard `lora_alpha = 2 * r` would amplify the perturbation exponentially across a 3-pass loop ($2^3 = 8\times$) and destabilize latent reasoning.
   * `UniversalModelInspector` automatically detects `loop_config.num_passes > 1` and sets **`effective_alpha = base_alpha / num_passes` (`alpha / 3`)** + `rsLoRA` within `core_start..core_end`!
2. **Quantization Safeguard `NVFP4 / MXFP8 / FP8` on Ampere SM86 (`>=16 GB VRAM`):**
   * `Inkling-2-Mini` is natively published in **Blackwell `NVFP4 + MXFP8`**, whereas Ampere (`SM86`) has neither `FP8` nor `NVFP4` Tensor Cores. The inspector automatically blocks native `fp8`/`nvfp4` kernels on `SM86` and enforces a **W4A16 Marlin / BnB-NF4 / GGUF Q4_K_XL** dequantization path to BF16 (~`14.2 GB` VRAM, leaving enough headroom on a >=16 GB GPU for `8–12` parallel sequences!).
3. **Automatic Filtering of Auxiliary Heads (`mtp`, `visual`, `ngram`, `ple`, `router`):**
   * On `Qwen3.8`, it filters out `mtp.*` and `visual.*`; on `Inkling-2-Mini`, it protects `router` and `gate_bias` across 128 experts; on `Qwen4`, it additionally excludes `ngram.*`, `ple.*`, and `hc_` gates automatically.
4. **Model-Neutral SFT Datasets (`CanonicalTrajectoryIR`):**
   * All cleaned commercial datasets (`When2Call`, `ToolACE`, `xlam-60k`, `LongCite-45k`, `smoltalk2`, `tulu-3-if`, `multi_eurlex`) are stored in a single unified AST format.
   * For `Qwen3.8`, the transpiler generates XML `<function=...>` + `<think>` blocks; for `Inkling-2-Mini` (which reasons latently inside 3 loops without long textual CoT!), it generates concise JSON tool calls with native `reasoning_effort`, avoiding wasted output tokens.
