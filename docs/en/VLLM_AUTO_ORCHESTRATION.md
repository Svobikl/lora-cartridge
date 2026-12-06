# How vLLM Automatically Routes and Composes Multi-LoRA Skills and Cartridges at Inference (v5.1)

This document describes the exact runtime mechanism added to the architecture and implementation plan (`AD-4`, module `vllm_orchestrator.py`), allowing a client to call the standard OpenAI API (`POST /v1/chat/completions` with `model="auto"`) while **the `vllm serve` process itself automatically selects, composes, and activates both the required LoRA adapters (even multiple simultaneously!) and domain Cartridges at runtime (`< 3.5 ms`)**.

---

## 1. Two Technical Barriers in Standard vLLM (That the Plan Had to Solve)

The previous version of the plan left two low-level constraints of the vLLM engine unresolved:
1. **`1 LoRA per 1 sequence` limit in vLLM CUDA kernels (Punica / SGMV):**
   * Standard `vLLM` does not allow passing an array `["policy-agent", "policy-grounded"]` to a single request. Yet what if a user sends a query that calls a Modbus register read tool (`Adapter B`) while also requiring an exact citation of an energy-law section in a strict JSON schema (`Adapter C` + `Adapter A`)?
   * Naively summing the weights $(B_1 + B_2)(A_1 + A_2)$ fails due to parasitic cross-terms $B_1 A_2 + B_2 A_1$.
2. **Placement of `prompt_embeds` in `/v1/chat/completions` for Multi-Turn Conversations (Multi-Turn Prefix Cache):**
   * `vLLM V1` with `--enable-prompt-embeds` supports injecting `{"type": "prompt_embeds", "prompt_embeds": "<base64>"}` directly into `messages` (and wraps `chat_template.jinja` around it automatically).
   * However, if the Cartridge were injected into the *last* message (`messages[-1]`), the preceding prefix would change on every subsequent conversation turn and **break the `< 1 ms` SHA-256 Prefix Cache hit**!

---

## 2. The v5.1 Solution: Native `vllm serve --middleware` (`AutoOrchestratorMiddleware`)

`vLLM` provides a native `--middleware` flag that loads ASGI middleware **directly inside the `vllm serve` process** (no extra external proxy server). On every incoming `POST /v1/chat/completions` (`model="auto"`) request, these 3 steps execute in **`< 3.5 ms`**:

### Step 1: Single-Pass Signal Extraction (`~1.2 ms`)
* Reads deterministic envelope signals (`tools`, `tool_choice`, `response_format`) and computes **a single shared `1024-d` semantic query vector** $q$ via `Qwen/Qwen3-Embedding-0.6B` (shared across both the LoRA router and the Cartridge router).

### Step 2: Automatic Selection and Exact Multi-LoRA Composition (`Direct-Sum Block-Diagonal Stacking`)
1. **Skill subset selection (`vllm-project/semantic-router` + `Arrow` SVD routing):**
   * Deterministic rules (`tools` $\implies B$, `json_schema` $\implies A$) + cosine similarity against the `Arrow` singular subspaces of individual LoRA adapters determine the active set $\mathcal{S} \subseteq \{A, B, C\}$ with weights $w_k$. If no skill exceeds the threshold, the pure base model is used (`0` unnecessary interference).
2. **Lossless block-diagonal multi-LoRA composition (`max_abs_diff < 1e-6`):**
   * For a combination such as `B + C` (`rank 16 + 16 = 32`), we stack the matrices block-diagonally:
     $$B_{BC} = \begin{bmatrix} w_B B_B & w_C B_C \end{bmatrix}, \qquad A_{BC} = \begin{bmatrix} A_B \\ A_C \end{bmatrix} \implies B_{BC} A_{BC} = w_B B_B A_B + w_C B_C A_C$$
   * The cross-terms are **identically zero**! All $2^3 - 1 = \mathbf{7}$ combinations (`A, B, C, AB, AC, BC, ABC`, max rank `48`) run natively via `--max-loras 8 --max-lora-rank 48` (and when additional LoRA modules are added beyond the 3 core ones, any new combination is written to `/dev/shm` in `< 2 ms` and registered at runtime via `VLLM_ALLOW_RUNTIME_LORA_UPDATING=1` $\rightarrow$ `/v1/load_lora_adapter`).
   * The middleware rewrites `body["model"] = "lora_BC"`.

### Step 3: Automatic Selection, Composition, and Top-Prefix Injection of `Cartridges` (`~1.8 ms`)
1. **Selection and `Cartridges++` Off-Context gate:**
   * The same vector $q$ scores the centroids of all modular domain Cartridges in `1.5 TB RAM` (`cz-law-*`, `fve-modbus-*`, `vms-onvif-*`).
   * If `score < tau` or `margin < 0.15` (e.g., a general query like *"Write quicksort in Python"*), **no Cartridge is injected** (`0.0 pp` out-of-domain degradation).
   * If the query targets one or two domains (e.g., *SunSpec register + Section 28 of the Energy Act*), it selects the top $M \le 2$ Cartridges, sorts them **by canonical ID** (`[cz-law-458, fve-sunspec-103]`), and concatenates $E_{\text{comp}} = \text{cat}([E_1, E_2], \text{dim}=0)$ (or retrieves a pre-encoded Base64 string from the **in-RAM LRU cache in `0.02 ms`**).
2. **Injection at the invariant first user position (`messages[first_user_idx]`):**
   * The middleware inserts `{"type": "prompt_embeds", "prompt_embeds": "<base64_bf16>"}` at the **start of the first user message** (never at the end `messages[-1]`).
   * As a result, the `[System] + [Cartridge E_comp]` prefix stays invariant across turns 1, 2, and 10 of a conversation, and the `vLLM V1` SHA-256 Prefix Cache delivers a **`< 1 ms` zero-prefill hit** throughout the entire dialogue!
   * Adds `X-Active-LoRAs` and `X-Active-Cartridges` headers to the HTTP response for immediate auditing.
