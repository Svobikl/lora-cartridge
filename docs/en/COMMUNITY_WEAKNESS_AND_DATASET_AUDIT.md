# In-Depth Community and Benchmark Audit of Weaknesses in `Inkling-2-Mini` & `Qwen3.8-27B` and Dataset Revision

This document summarizes real-world findings from the community (`r/LocalLLaMA`, Hugging Face discussions, model cards, and independent leaderboards), an audit of our local data warehouse (`datasets/`), and concrete additions of missing training and evaluation datasets.

---

## 1. Where `thinkingmachines/Inkling-2-Mini` (`UD-Q3_K_XL` & `GSQ-RCO IQ3_S`) Actually Loses Ground

**Verified Architecture:** `26.4B` total parameters (sparse MoE `8/128` experts), **`~3.4B` nominally active parameters per pass** (`~5.4B` effective activations accounting for looping). Out of `24` physical layers, the middle `12` layers (`blk.6..17`) execute **`3×` sequentially** (`48` logical passes). At the same time, **`20 of 24` layers use local Sliding-Window Attention (`W = 1024`)**, and only **`4` layers have full global attention**.

| Weakness Area | Community & Benchmark Evidence | Root Cause and How We Fix It in This Project |
| :--- | :--- | :--- |
| **1. Self-Aware Infinite Loops ("Death Loops")** | Most criticized issue on `r/LocalLLaMA`: in `85–88%` of long debugging turns, the model gets stuck inside `<|content_thinking|>` (*"Actually, I keep repeating myself. Let me actually DO it now…"*) or repeats identical `think → tool → think` cycles until hitting the token limit. | **Fix:** (a) New concise-reasoning training datasets (`Michael-Kozu/Quark`, `DomofonResearch/Tool-Reasoning-31K`, `argilla/synthetic-concise-reasoning-sft-filtered`), (b) `1/3` LoRA scaling on `blk.6..17`, (c) duplicate tool-call detector across multi-turn history in `SwarmGateway`. |
| **2. "Plan-and-Halt" Bug in Tool Calling** | Documented in HF discussions: the model plans a tool call inside `<|content_thinking|>`, writes a polite sentence to the user (*"Sure, let me check that right away…"*), and ends its turn without emitting `<|content_invoke_tool_json|>`. | **Fix:** (a) Canonicalization of OpenAI JSON-string `arguments` in `inkling_tool_cure.py` (prevents Jinja template crashes on turn 2+), (b) "Plan-and-Halt" detection in the gateway with automatic 1-shot `tool_choice="required"` enforcement, (c) enriching Family 3 with `Synth-APIGen-v0.1` and `Tool-Reasoning-31K`. |
| **3. Weak Closed-Book Factual Memory and Hallucinations** | **AA-Omniscience v1.1 = `-8.6`** (`63.4%` non-hallucination rate vs. `71.4%` on `Qwen3.8-27B`). The official model card notes that looping adds compute depth, **not memorized facts**. | **Fix:** This exact gap is filled by our **`260` `Cartridges++ / KVTC`** in `1.5 TB` RAM + adding the anti-hallucination dataset **`wandb/RAGTruth-processed`** to Family 5 (calibrated abstention and context faithfulness). |
| **4. Drop on Dense Constraints (`ComplexConstraints` / `IFEval`)** | **ComplexConstraints v1.1 = `33.4%`**; under loosely structured prompts, the model drops individual formatting rules. | **Fix:** Fixed routing of `Llama-Nemotron-Post-Training-Dataset` (`instruction_following.jsonl`) into Family 1 + added **`allenai/tulu-3-sft-personas-instruction-following`** and **`allenai/IF_multi_constraints_upto5`**. |
| **5. Decay Beyond the `W = 1024` SWA Window (`MRCR 46.4%`)** | On 8-needle `MRCR v2`, the score drops to **`46.4%`** because `20/24` layers cannot see beyond `1024` tokens and rely solely on `4` global layers. | **Fix:** Compact `Cartridges++` prefix anchors at `messages[first_user_idx]` + evaluation on a multi-needle test exceeding `W = 1024` tokens. |
| **6. Loop Sensitivity to Quantization (`UD-Q3_K_XL` vs. `GSQ-RCO IQ3_S`)** | Because layers `6..17` run `3×`, quantization noise compounds. **`ISTA-DASLab GSQ-RCO IQ3_S`** (`~3.50 bpw`) protects sensitive matrices at higher precision (`IQ4_XS`–`Q8_0`) and keeps embeddings in `BF16`, preserving **`99.2%`** of BF16 model accuracy. | **Fix:** On the server, we deploy and compare both `UD-Q3_K_XL` and `ISTA-DASLab GSQ-RCO IQ3_S` with speculative drafter `dspark-Inkling-2-Mini-Q8_0`. |

---

## 2. Where `Qwen/Qwen3.8-27B` & `Swift-1.5-Qwen3.8-27B` (`IQ3_XXS-mtp`) Actually Lose Ground

| Weakness Area | Community & Benchmark Evidence | Root Cause and How We Fix It in This Project |
| :--- | :--- | :--- |
| **1. Multi-Turn and Nested Function Calling (`BFCL-v4 = 72.4%`)** | On `BFCL-v4`, it loses accuracy on parallel and deeply nested JSON schemas; unguarded XML output also occasionally hallucinates its own `<tool_response>` and breaks on unescaped quotes in code-edit tools. | **Fix:** Stop-guard `stop=["</tool_call>"]`, deterministic nested-quote repair `repair_tool_call_quotes`, training on `Synth-APIGen-v0.1` + `Tool-Reasoning-31K` and exact diff tasks. |
| **2. Thinking Budget Dilemma (`xhigh` vs. `low` on `IFEval`)** | Default `xhigh` burns thousands of unnecessary `<think>` tokens (*"donkey of LLMs"*), while globally disabling thinking (`low`/`none`) degrades compliance with multi-constraint formatting (`IFBench = 79.5%`). | **Fix:** Task-adaptive control in `SwarmGateway` — fast `low` mode for straightforward tool calls, while preserving concise verification reasoning + activating `Family 1` LoRA for multi-constraint `IFEval` instructions. |
| **3. State Overwriting in `48/64` Gated-DeltaNet Layers and `<3 bpw` Noise (`IQ3_XXS`)** | `48` linear layers compress history into a fixed recurrent matrix (`LongBench v2 = 52.3–64.5%`); under sub-3bpw `IQ3_XXS` quantization, rounding noise accumulates over long traces. | **Fix:** Protecting `linear_attn` gates (`dt_bias`, `A_log`, `in_proj_ba`, `out_proj`) in inspectors and placing compressed `Cartridges++ / KVTC` domain anchors at the start of context. |
| **4. Licensing Notice on `ukisai/Swift-1.5`** | The `Swift-1.5` variant reduces `<think>` token consumption by `58.5%`, but is governed by **Swift Open License v1.0** (free up to `$1M USD` annual revenue; above that threshold requires a commercial license, unlike pure `Apache-2.0` on base `Qwen/Qwen3.8-27B`). | **Fix:** Documented in the license matrix; all `124` of our LoRA modules and `245` commercial Cartridges are 100% portable to pure `Apache-2.0` `Qwen/Qwen3.8-27B`. |

---

## 3. Local Dataset Audit and Gap-Filling Additions

Inspecting the actual files on disk under `datasets/huggingface/` uncovered 4 concrete gaps, which we immediately closed with commercially clean datasets (`Apache-2.0`, `MIT`, `ODC-BY` — whereas `Salesforce/APIGen-MT-5k` under `CC-BY-NC-4.0` was rejected from weight training):

### A) Added Training Datasets (Targeting Weaknesses of Both Models)
1. **Routing Fix in `commercial_datasets_v5.json`:** `nvidia/Llama-Nemotron-Post-Training-Dataset` (`instruction_following.jsonl`, `169 MB`) rerouted from Family 8 to **Family 1** (directly fixing the missing `smol-constraints` split in `smoltalk2`).
2. **`allenai/tulu-3-sft-personas-instruction-following`** (`ODC-BY`, `37.4 MB`) + **`allenai/IF_multi_constraints_upto5`** (`ODC-BY-1.0`, `72 MB`) → strengthens **Family 1** on 1–5 simultaneous verifiable constraints (`ComplexConstraints` / `IFEval`).
3. **`DomofonResearch/Tool-Reasoning-31K`** (`Apache-2.0`, `38.5 MB`) + **`argilla/Synth-APIGen-v0.1`** (`Apache-2.0`, `28.3 MB`) → strengthens **Family 3** on multi-turn and parallel tool calling with a concise `<reasoning>` block (`BFCL` + anti-Plan-and-Halt).
4. **`Michael-Kozu/Quark`** (`MIT`, `14.3 MB`) + **`argilla/synthetic-concise-reasoning-sft-filtered`** (`Apache-2.0`, `3.0 MB`) → strengthens **Family 3 & 4** against infinite thinking loops (~8× shorter CoT).
5. **`wandb/RAGTruth-processed`** (`MIT`, `train` split `21.3 MB`) → strengthens **Family 5** against hallucinations and for calibrated abstention (`AA-Omniscience`).

### B) Added Real `eval_only` Benchmarks (SHA-256 Quarantined Instead of Home Assistant Tests)
1. **`gorilla-llm/Berkeley-Function-Calling-Leaderboard` (`BFCL v3`, `Apache-2.0`):** `exec_simple`, `exec_multiple`, `exec_parallel`, `exec_parallel_multiple`, and `irrelevance` (testing rejection of inappropriate tools).
2. **`google/IFEval` (`Apache-2.0`) + `allenai/IFBench_test` (`ODC-BY-1.0`):** exact programmatically verified formatting and content constraints.
3. **`bigcode/humanevalpack` (`HumanEvalFix`, `MIT`):** fixing real code bugs verified by running unit tests.
4. **`JetBrains-Research/diff-xyz` (`Apache-2.0`, `test` split):** exact application of `SEARCH/REPLACE` diffs to source code.
5. **`wandb/RAGTruth-processed` (`MIT`, `test` split) + Multi-Needle `>1024`-Token SWA Probe:** measuring hallucination resistance and multi-fact recall beyond the `W = 1024` window on `Inkling-2-Mini` and the recurrent states of `Qwen3.8-27B`.
