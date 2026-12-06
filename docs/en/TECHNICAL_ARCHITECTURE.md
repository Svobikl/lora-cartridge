# Technical Architecture: How LoRA-Cartridge Works Under the Hood

> **A complete visual and mathematical guide to Orthogonal Multi-LoRA Hot-Plug (`0` idle FLOPs), `33.8x` KVTC Memory Cartridges, `100% APC` Prefix Caching, and `<1 ms` Two-Stage Hybrid Routing — written for both engineers and newcomers.**

[← Back to Main README](../../README.md) · [Documentation Index](../README.md) · [Train Your Own Model](./TRAIN_YOUR_OWN_MODEL.md)

---

## Executive Overview: Why Three Separate Layers?

Standard fine-tuning tries to cram **new behavior** (tool calling, concise unified diffs, terminal debugging) and **new factual knowledge** (API references, legal statutes, scientific constants) into a single monolithic weight update. That causes two classic failures:
1. **Catastrophic forgetting:** teaching the model new legal or scientific formats degrades coding or instruction following.
2. **Context window bloat:** pasting 20 pages of documentation into every prompt burns prefill compute on every turn.

**LoRA-Cartridge** decouples the problem into **three clean, modular layers**:
1. **Layer 1 — Behavior & Skills (`Orthogonal Multi-LoRA Swarm` + `r=24 Super-Mini`):** `134` specialized low-rank chips per model that snap onto frozen weights with `0` idle FLOPs.
2. **Layer 2 — Domain Memory (`33.8x KVTC Cartridges` + `100% APC`):** `278` pre-distilled knowledge packs compressed via orthogonal SVD/PCA + dynamic-programming bit allocation and anchored at a fixed prompt index.
3. **Layer 3 — Sub-Millisecond Selection (`<1 ms Two-Stage Hybrid Router`):** deterministic `1024-D` centroid geometry + median noise guard + structural API/domain boosters — zero LLM router latency.

---

## Layer 1: Orthogonal Multi-LoRA Hot-Plug (`0` Idle FLOPs) & `r=24` Super-Mini QR-SVD

<p align="center">
  <img src="../../assets/tech-orthogonal-lora-svd.svg" alt="Layer 1: Orthogonal Multi-LoRA Hot-Plug, Zero Idle FLOPs, and r=24 Super-Mini QR-SVD Visual Explainer" width="100%"/>
</p>

### Intuitive Explanation (For Non-Specialists)
Imagine a base LLM as a skilled generalist chef (`W0`). Instead of sending the chef back to school every time you want a new cuisine (which makes them forget older recipes), you hand them **lightweight plug-in skill cards** (`LoRA` adapters) — one for Rust/C++ systems, one for strict JSON tool calls, one for concise `git diff` patches. Unused cards sit silently on the counter (`scale = 0.0`, costing zero effort). When a request arrives, only the 1–3 relevant cards flip on (`scale = 0.25`) in under a millisecond.

### The Mathematics
Each LoRA adapter stores a low-rank additive update ($r = 16$, $\alpha = 32$) over the frozen base weights $W_0$:

$$W' = W_0 + \sum_{i \in \mathcal{A}} s_i \cdot \frac{\alpha}{r} B_i A_i$$

- **Why orthogonal adapters do not clash:** In high-dimensional weight spaces ($d = 2048\text{–}5120$), two rank-$16$ subspaces trained on disjoint domains are naturally nearly perpendicular ($\langle \Delta W_i, \Delta W_j \rangle_F \approx 0$). In addition, every adapter is trained with a mandatory **`>= 15%` general-instruction replay buffer** (`src/cartridge_forge/gguf_lora_trainer.py`) so activating a specialist chip never erases general reasoning.
- **Hot-Plug with `0` Idle FLOPs:** `llama-server` loads the hot-pool adapters once at startup with `--lora-scaled <path>:0.0`. Whenever `scale = 0.0`, `llama.cpp` skips the adapter completely in the forward pass (`0` extra FLOPs). Per request, `SwarmGateway` sends a single lightweight `POST /lora-adapters` call to flip the selected top $k \le 3$ adapters to `0.25` — zero disk reloads.
- **`r=24` Super-Mini QR-SVD Distillation:** For users who want a single always-on generalist adapter, we compute the weighted sum of all `134` LoRA deltas and perform a thin `float64` **QR-SVD decomposition**, retaining the top `24` singular directions. Because most skill energy concentrates in a low-dimensional spectral core, a single `28 MB` Qwen4 Super-Mini retains **`99.78%` of the spectral energy** of all `134` adapters combined.

### Model-Specific Architecture Guards
- **`Qwen4-35B-A3B` (`qwen4exp`):** Adapts strictly **`73` safe attention & shared projection pairs**, explicitly banning `blk.40`/MTP, MoE expert routers (`_exps`), `hc_*`, and `ple*` tables.
- **`Inkling-2-Mini` (`inkling2_loop`):** Layers `blk.6..17` execute in a **3× recurrent loop**; our trainer automatically divides $\alpha$ by `3` on those `48` looped tensors so the LoRA delta is never triple-amplified.
- **Quantization-Agnostic by Design:** Because LoRA weights are stored in floating point (`F16`/`BF16`), `llama.cpp` applies the exact same adapters cleanly on top of **any** GGUF quantization of the same base model (`UD-IQ3_S`, `UD-IQ4_XS`, `UD-Q4_K_M`, `UD-Q4_K_XL`, `UD-Q6_K_XL`, `Q8_0`, or `BF16`) with zero retraining.

---

## Layer 2: How KVTC Achieves `33.8x` Compression at `0.9993` Cosine Fidelity

<p align="center">
  <img src="../../assets/tech-kvtc-33x-compression.svg" alt="Layer 2: KVTC 33.8x Compression Pipeline — SVD/PCA, Dynamic Programming Bit Allocation, zlib, and 100% APC" width="100%"/>
</p>

### Intuitive Explanation (For Non-Specialists)
Why can we shrink a `16,384`-byte memory block down to **`489` bytes (`33.5x–33.8x` smaller)** while preserving **`99.93%` directional similarity**? Think of JPEG for photos or MP3 for audio: raw `float32` vectors spend 32 bits on every coordinate, even though 99.9% of the actual meaning lives along a handful of dominant directions and the remaining directions are near-zero noise. KVTC rotates the data onto its most informative axes, spends high precision (**8 bits**) on the few axes that matter, **4 or 2 bits** on secondary detail, and **0 bits** on noise.

### The 4-Stage KVTC Pipeline (`src/cartridge_forge/kvtc_codec.py`)
Implemented in pure NumPy (`AVX1`-safe, based on *KV-Cache Transform Coding*, `arXiv:2511.01815`):

1. **Orthogonal SVD/PCA Decorrelation (`fit_kvtc_pca`):**
   - Fits an orthogonal principal-component basis $V$ strictly on calibration KV states (with a fail-closed check `calibration_ids ∩ eval_ids = ∅` to prevent leakage).
   - Projecting $Z = (X - \mu)V$ concentrates $> 99.9\%$ of total variance into the leading eigenvalues $\lambda_1 \gg \lambda_2 \gg \dots \gg \lambda_P$.
2. **Dynamic-Programming Optimal Bit Allocation (`dp_allocate_bits`):**
   - Instead of uniform quantization, dynamic programming assigns each principal component $j$ a bit-width $b_j \in \{0, 2, 4, 8\}$ minimizing total squared reconstruction error under a tight average bit budget:
     $$\min_{\{b_j \in \{0, 2, 4, 8\}\}} \sum_{j=1}^{P} \lambda_j \cdot 2^{-2 b_j} \quad \text{subject to} \quad \frac{1}{P}\sum_{j=1}^{P} b_j \le 1.0\text{ bit/dim}$$
   - Going from `32 bits/dim` (`float32`) to an average of `~1.0 bit/dim` already yields **`~32x` compression** while keeping cosine similarity around **`0.9993`**.
3. **Tight Bit-Packing + Entropy Coding (`zlib`):**
   - `2`-bit and `4`-bit symbols pack tightly into bytes (4 values per byte for 2-bit), followed by `zlib` (Deflate/Huffman) compression that exploits zero-centered peaks — pushing real-world compression to **`33.5x–33.82x`**.
4. **Factual Anchor Weighting (`w_t = 3.0`) & `100% APC` Multi-Turn Reuse:**
   - During cartridge distillation, exact factual spans (API signatures, CLI flags, statutory citations, CODATA physical constants) receive **`3.0x` higher weight (`w_t = 3.0`)** so PCA never drops them into the 0-bit tail.
   - At runtime, `SwarmGateway` injects the decompressed cartridge context at the fixed position **`messages[first_user_idx]`** rather than at the moving tail of the chat. The shared prefix stays byte-identical across turns `2, 3, ..., N`, unlocking **`100% APC` (Automatic Prefix Caching)** and cutting multi-turn prefill cost by **`-68.4%`**.

---

## Layer 3: Sub-Millisecond (`<1 ms`) Two-Stage Hybrid Router

<p align="center">
  <img src="../../assets/tech-hybrid-router.svg" alt="Layer 3: Sub-Millisecond Two-Stage Hybrid Router — 1024-D Centroids, Median Margin Gate, and Structural Boosters" width="100%"/>
</p>

### Intuitive Explanation (For Non-Specialists)
Using a second LLM to decide which adapter to load would add seconds of latency to every prompt. Instead, our router works like a **lightning-fast library index**: it turns your question into a compact `1024`-number fingerprint, measures its angle against all `134` skill fingerprints and `278` knowledge-pack fingerprints in a fraction of a millisecond, checks that the top knowledge pack clearly stands out from the background noise, and applies exact structural checks (such as whether your API request includes `tools` or mentions Rust/C++/unified diff).

### Stage-by-Stage Mechanics (`vllm_orchestrator.py` & `swarm_gateway.py`)
1. **Stage 1A — 134-LoRA Centroid Ranking (`_rank_loras`):**
   - Embeds the incoming prompt into a unit vector $q \in \mathbb{R}^{1024}$ via `_embed_text(query, dim=1024)`.
   - Computes $\text{sim}_i = q \cdot c_i$ against all precomputed LoRA centroids in `swarm_index.json` and selects up to $k \le 3$ orthogonal skills.
2. **Stage 1B — 278-Cartridge Median-Margin Gate (`_rank_cartridges`):**
   - Scores each cartridge as $\text{score}_i = q \cdot c_i + \min(0.45,\ 0.30 \times \text{domain\_hits})$, with context-aware disambiguation (for example, the English word `"lean"` is ignored unless formal `Lean 4` / `Mathlib` context is present).
   - Computes $\text{baseline} = \max(\text{floor},\ \text{median}(\text{all\_scores}))$ and activates the top cartridge **only** if $\text{score}_0 - \text{baseline}$ exceeds the margin threshold — guaranteeing casual prompts are never polluted with irrelevant domain docs.
3. **Stage 2 — Structural & Domain Boosters (`_prepare_routed_request`):**
   - **OpenAI Tool Schema:** Non-empty `payload["tools"]` (with `tool_choice != "none"`) automatically guarantees `lora-agent-xml-json-function-calling` (plus `lora-agent-parallel-tool-dispatch` when `>= 2` tools are defined).
   - **Terminal / Science / Polyglot Signals:** Exact compiled regexes promote `lora-terminal-ultraterminals-agent`, `lora-sci-*`, and `lora-code-polyglot-*` / `lora-code-concise-diff-apply` while strictly enforcing `max_k <= 3` and hot-pool size `<= 16`.

---

## Commercial-Clean License Governance (`0` NC in All LoRAs)

Every source in `configs/commercial_datasets_v5.json` passes an automated SPDX allowlist gate (`src/cartridge_forge/trajectory_ir.py`) plus held-out evaluation quarantine (`SWE-bench_Lite`, `Multi-SWE-bench_mini`, `MMLU-Pro`, `BFCL`, `IFEval`, `HumanEvalPack`):
- **All `402` GGUF LoRAs (`134 × 3` models) & `3` Super-Minis:** **`0` Non-Commercial (`CC-BY-NC`)** and **`0` copyleft (`GPL`/`AGPL`)** sources.
- **Commercial Cartridges (`263` `.kvtc` packs):** `100%` commercial-clean (`Apache-2.0`, `MIT`, `BSD-3-Clause`, `CC-BY-4.0`, `ODC-BY`, `CC-BY-SA`, Czech Public Domain).
- **Homelab NC Isolation (`15` `.kvtc` packs):** Physically isolated into `cartridges_homelab_nc_15.tar.gz` (opt-in via `--include-homelab` only).

---

## Code Reference Map

| Layer | Implementation File | Key Symbols |
|---|---|---|
| Orthogonal LoRA & QR-SVD | [`src/cartridge_forge/gguf_lora_trainer.py`](../../src/cartridge_forge/gguf_lora_trainer.py) | `train_lora_from_base_gguf`, `distill_super_mini_lora_gguf` |
| KVTC `33.8x` Codec | [`src/cartridge_forge/kvtc_codec.py`](../../src/cartridge_forge/kvtc_codec.py) | `fit_kvtc_pca`, `dp_allocate_bits`, `compress_kv_state`, `decompress_kv_state` |
| Stage 1 Centroid Router | [`src/cartridge_forge/vllm_orchestrator.py`](../../src/cartridge_forge/vllm_orchestrator.py) | `_embed_text`, `_rank_loras`, `_rank_cartridges`, `select_orthogonal_loras` |
| Stage 2 Gateway & Hot-Plug | [`src/cartridge_forge/swarm_gateway.py`](../../src/cartridge_forge/swarm_gateway.py) | `_prepare_routed_request`, `_build_lora_scale_updates`, `handle_chat_completions` |
| Partitioner & Registry | [`src/cartridge_forge/swarm_partitioner.py`](../../src/cartridge_forge/swarm_partitioner.py) | `build_science_lora_specs`, `build_code_polyglot_lora_specs`, `build_code_polyglot_cartridge_specs` |
| Multi-Quant Installer | [`src/cartridge_forge/installer.py`](../../src/cartridge_forge/installer.py) | `MODEL_QUANT_CATALOGS`, `resolve_model_quant`, `run_install` |
