# Cross-Review & Dataset Research: Qwen3.8-27B Multi-LoRA & AtlasKV (v2 -> v3)

This document summarizes the findings of an in-depth technical audit (primary verification against the `Qwen/Qwen3.8-27B` repository SHA `37561816e66b5b9153b1b64c10968c18c1e6f4a0` on Hugging Face and the reference implementation `HKUST-KnowComp/AtlasKV`, *ICLR 2026, arXiv:2510.17934*) alongside a catalog of newly verified datasets added to the revised plan.

---

## 1. Critical Findings from the Cross-Review (Fixed in v3)

> [!CAUTION]
> The original v2 plan contained **7 fatal architectural and hardware collisions** that would cause immediate crashes (`ShapeMismatch`, `CUDA OOM`, `TypeError`, `ValueError` in vLLM, or `SIGILL` on CPU) when launched on an **NVIDIA Ampere SM86+ >=16 GB VRAM GPU** or a production **Multi-Socket CPU Server (1.5 TB RAM)**.

| # | Severity | Issue in Original Plan (v2) | Empirical Reality (`config.json` / `AtlasKV` / HW) | Fixed Solution in v3 |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **CRITICAL** | Sections 5.1 & 5.2 specified `8 KV heads × 128 dim` and a projector shape of `[16, 8, K, 128]`. | `Qwen/Qwen3.8-27B` has **`num_key_value_heads = 4`** and **`head_dim = 256`** (`num_attention_heads = 24`, GQA 6:1, `bfloat16`). The byte size for $K=1000$ remains `65.536 MB`, but the `[16, 8, K, 128]` shape immediately fails on tensor reshape. | Fixed to the exact shape **`[16, 4, K, 256]`** (`bfloat16`) across both the `KG2KV` projector and the vLLM injector. |
| **2** | **CRITICAL** | Section 5.2 proposed writing KV directly into `PagedAttention` blocks + shifting prompt RoPE by `offset = K`. | Reference `AtlasKV` (`llama3_model.py`) uses **positionless** keys queried by a dedicated `q_proj_kg` head and scaled by $-\ln(K) + \ln(\gamma)$. Directly injecting keys without RoPE into `PagedAttention` breaks both `k_norm` and `mrope_interleaved` (`partial_rotary_factor=0.25`). | Replaced with a **Positionless Rectangular LogSumExp Fusion** branch on the 16 `self_attn` layers (`layers[3::4]`): the prompt runs with native `MRoPE (offset=0)` in `PagedAttention` and fuses via associative `logsumexp` prior to the `swish` `attn_output_gate`. |
| **3** | **CRITICAL** | Gate G0 (Step 2) dispatched **20 parallel requests** to vLLM on 20 GB VRAM. | Each of the **48 Gated DeltaNet (`linear_attn`)** layers maintains a `48 × 128 × 128` recurrent state in `float32` (`mamba_ssm_dtype = float32`) = **`151.0 MB` per active sequence**! 20 sequences = **`3.02 GB` for DeltaNet states alone** -> immediate CUDA OOM. | Enforced a hard cap of **`--max-num-seqs 4`** (~`604 MB` state pool; vLLM smoothly queues additional requests) + **`--language-model-only`** flag (saving ~1.1 GB for `model.visual.*`). |
| **4** | **CRITICAL** | Table 2.2 listed `FP8 (~15.8 GB)` for SM86+ >=16 GB VRAM. | `Qwen/Qwen3.8-27B-FP8` consumes **~27.8 GB VRAM**, and the **Ampere (`SM86`)** architecture lacks native FP8 Tensor Cores (requires Ada `SM89+`). Furthermore, untied `embed_tokens` + `lm_head` (`vocab=248,320`) take over `5 GB` in BF16. | Removed `FP8` for SM86; pinned verified Ampere Marlin W4A16 checkpoints (`cyankiwi/Qwen3.8-27B-AWQ-INT4`) for vLLM and **Unsloth Dynamic 4-bit** (`unsloth/Qwen3.8-27B-unsloth-bnb-4bit`) for QLoRA. |
| **5** | **CRITICAL** | `target_modules = ["q_proj", ..., "down_proj"]` without a prefix filter. | The checkpoint includes `mtp.layers.0.self_attn.{q,k,v,o}_proj` and `mtp.layers.0.mlp.{gate,up,down}_proj` with **identical leaf module names**! PEFT would attach LoRA weights to `mtp.*`, crashing `vllm serve --enable-lora`. | Enforced a strict regex `^model\.language_model\.layers\.\d+\.(self_attn\|mlp)\....$` + automated `.safetensors` header audit prior to export. |
| **6** | **CRITICAL** | Training `Adapter B` directly on `ToolACE` and `Hermes` (JSON `<tool_call>`). | `chat_template.jinja` in `Qwen/Qwen3.8-27B` uses the **XML format** `<tool_call>\n<function=name>\n<parameter=k>\nv\n</parameter>\n</function>\n</tool_call>` (`--tool-call-parser qwen3_coder`). Training on raw JSON breaks both the native parser and `<think>` blocks. | Introduced a mandatory **XML Trajectory Transpiler** using a patched `chat_template.jinja` (`fromjson` filter for string `arguments` on line 138) and unified `enable_thinking` modes. |
| **7** | **CRITICAL** | Production `Multi-Socket CPU Server (1.5 TB RAM)` running a CPU bi-encoder `< 25 ms` without considering ISA and NUMA. | Server `AVX1 + F16C` CPUs **DO NOT support `AVX2` or `FMA3` instructions** (`SIGILL` crash in standard `faiss-cpu` / AVX2 binaries) and use a **4-socket QPI NUMA** topology (cross-socket transfers drop PCIe 3.0 DMA from 11.2 GB/s to ~4.5 GB/s). | Enforced `AVX1 + F16C` compilation (`-DGGML_AVX2=OFF -DGGML_FMA=OFF`), `blas_arch_override: AVX`, moved query embedding to multilingual **`Qwen/Qwen3-Embedding-0.6B`** (`< 1.8 ms`), and bound the DMA ring buffer to the GPU's NUMA node via `numactl`. |

---

## 2. Dataset Research & Additions (with Commercial License Audit)

> [!WARNING]
> **License Rescue (NC Contamination):** During an audit of Hugging Face metadata, `udold/czech-legal-sft-dataset` (`CC-BY-NC-4.0`), `overthelex/cz-court-decisions` (`CC-BY-NC-SA-4.0`), and `PatronusAI/HaluBench` (`CC-BY-NC-2.0`) were found to carry **non-commercial licenses**. In the v3 plan, they are strictly quarantined for offline evaluation only and replaced with **100% commercially clean sources** for weight training.

### 2.1 Added Datasets for Behavioral LoRA Adapters

| Adapter | Original Datasets (v2) | Newly Added High-Signal Datasets (v3) | License | Why They Substantially Boost Quality |
| :--- | :--- | :--- | :--- | :--- |
| **Adapter A** (`policy-strict`) | `HuggingFaceTB/smoltalk` | • **`HuggingFaceTB/smoltalk2`** (`smol-constraints`)<br>• **`allenai/tulu-3-sft-personas-instruction-following`**<br>• **`nvidia/Llama-Nemotron-Post-Training-Dataset`** (IFEval/JSON split) | Apache-2.0 / ODC-BY / CC-BY-4.0 | Covers complex multi-constraint combinations, strict JSON Schema Draft 2020-12 compliance, and training with empty `<think>\n\n</think>\n\n` blocks for zero-latency responses. |
| **Adapter B** (`policy-agent`) | `ToolACE`, `hermes-fc-v1`, `SWE-smith` | • **`nvidia/When2Call`**<br>• **`Salesforce/xlam-function-calling-60k`**<br>• **`NousResearch/Hermes-3-Dataset`** & `glaive-fc-v2`<br>• **`OpenCoder-LLM/opc-sft-stage2`** | CC-BY-4.0 / Apache-2.0 / MIT | **`When2Call`** teaches the model a critical discipline: *not* calling a tool blindly when a required parameter (e.g., Modbus slave ID) is missing, and asking the user instead. `xLAM` adds parallel and nested tool calls. |
| **Adapter C** (`policy-grounded`) | `natural_questions`, `hotpot_qa`, `aya_dataset` | • **`THUDM/LongCite-45k`**<br>• **`multi_eurlex`** (`cs` + `en` parallel EU legislation)<br>• **`CohereLabs/aya_collection`** (`ces` split) + `hynky/czech_news_dataset_v2`<br>• **`ibm-research/duorc`** + `ctu-aic/csfever_nli` (NLI filter) | Apache-2.0 / CC-BY-4.0 / ODC-BY / MIT | **`LongCite-45k`** teaches exact sentence- and character-level citations in long contexts; `multi_eurlex (cs)` anchors Czech legal terminology (NIS2, AI Act, energy law); 20% context-stripping trains reliable abstention. |

### 2.2 AtlasKV Knowledge Base Source Catalog (`KG2KV` + Domain Pillars)

1. **Pre-Alignment of the `KG2KV` Projector (`atlas-align-kv`):**
   * **`HKUST-KnowComp/AtlasKV`** (`ATLAS-Wiki-QKV` & `ATLAS-CC-QKV`, MIT) + **`wikimedia/wikipedia`** (`cs` + `en` dumps) + **Wikidata Truthy Triples** (CC0).
   * **Key encoder upgrade:** Replaced the original English-only `all-MiniLM-L6-v2` with multilingual **`Qwen/Qwen3-Embedding-0.6B`** (`1024` dim, Apache-2.0).
2. **Pillar 1 — Czech & EU Legislation (`cz-eu-law-kv`):**
   * **Open data from `e-Sbírka` / Ministry of the Interior of the Czech Republic** — consolidated full texts of statutes and decrees with temporal validity are official works exempt from copyright protection under **Section 3(a) of the Czech Copyright Act No. 121/2000 Coll.** (**100% commercially free**).
   * Official case-law exports from the **Constitutional Court (`NALUS`)** and **`rozhodnuti.justice.cz`** (Section 3 Copyright Act) + **`multi_eurlex` (`cs`)** + **ERÚ Price Decisions & PPDS Annex No. 4** (ČEZ Distribuce, EG.D, PREdistribuce).
3. **Pillar 2 — PV, Smart Grid & Modbus Register Maps (`fve-modbus-kv`):**
   * **`sunspec/models`** (official SunSpec Alliance GitHub, Apache-2.0 — JSON/SMDXML register definitions for `Models 1, 101–103, 120–124, 160, 701–715 IEEE 1547, 802 BESS`, including links to dynamic `ScaleFactor` registers).
   * **`nielsbasjes/modbus-schema`** (Apache-2.0) + public Modbus-TCP register tables for inverters (**Victron VenusOS CCGX**, **Fronius Gen24/Symo**, **GoodWe / Sungrow / Huawei Solar**) + **OTE** XML/XSD schemas.
4. **Pillar 3 — VMS, Camera SDKs & Security Protocols (`vms-onvif-kv`):**
   * **`onvif/specs`** (official WSDL/XSD schemas for ONVIF Profile S, G, T, M — `devicemgmt.wsdl`, `media2.wsdl`, `events.wsdl`, `ptz.wsdl`, metadata analytics).
   * `RFC 7826` (RTSP 2.0), **`bluenviron/mediamtx`**, **`blakeblackshear/frigate`** documentation, and public OpenAPI/XML interfaces of camera platforms (Axis VAPIX, Milestone MIP, Hikvision ISAPI).

---

## 3. Relative Links in the Portable Bundle

* Main blueprint (v3): [`docs/ARCHITECTURE_BLUEPRINT_V3.md`](./ARCHITECTURE_BLUEPRINT_V3.md)
* Executable ASW plan (Phase 0–1): [`.asw/plans/qwen38-multilora-atlaskv-foundation.md`](../.asw/plans/qwen38-multilora-atlaskv-foundation.md)
* Follow-up waves (Phase 2–4): [`.asw/plans/deferred-work.md`](../.asw/plans/deferred-work.md)
* Audit log: [`.asw/reviews/qwen38-multilora-atlaskv-foundation-opus-plan-review.md`](../.asw/reviews/qwen38-multilora-atlaskv-foundation-opus-plan-review.md)
