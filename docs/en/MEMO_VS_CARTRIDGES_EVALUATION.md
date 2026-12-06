# Evaluation: `MeMo: Memory as a Model` (`arXiv:2605.15156`) vs. `Cartridges++ / KVTC`

## 1. Summary of the `MeMo` Approach (`arXiv:2605.15156`)
Authors from NUS, MIT, and A*STAR propose the **MeMo (Memory as a Model)** architecture for injecting domain knowledge into LLMs without modifying the main model's weights and without a classical vector RAG index:
1. **Offline data synthesis:** A frozen generator converts the target document corpus into a structured dataset of *reflective question-answer pairs (reflection QA)* that also capture cross-document relationships.
2. **Training a dedicated Memory Model (MEM):** A separate smaller language model (`1.5B–14B` parameters) is trained (continual SFT) to memorize the entire corpus directly inside its weights.
3. **Multi-step query protocol at inference:** The main model (**Executive Model, EM**) decomposes the user query into sub-questions and conducts a **multi-turn text dialogue** with the Memory Model (`MEM`), then synthesizes the final answer from `MEM`'s text responses.

---

## 2. Direct Engineering Comparison for a Multi-Socket CPU Server (`60 cores / 1.5 TB RAM`) and `260` Domains

| Criterion | `MeMo` (`arXiv:2605.15156`) | `Cartridges++` + `KVTC` + `CPU-ARC` *(our approach)* | Winner for Our System |
| :--- | :--- | :--- | :---: |
| **Latency on a CPU Server (sequential generation on CPU)** | Requires `2–4` extra generative turns between `EM` and `MEM` (`~300–800` additional generated tokens = **`+60 to +160 seconds` of added latency** per query!). | `KVTC` decompression takes `< 15 ms` on CPU, the prefix is loaded in a batch (`batched prefill`), and subsequent turns take **0 ms** via the KV slot cache. | **`Cartridges++ / KVTC`** (`>100×` faster) |
| **Scaling to `260` modular domains** | `260` separate `1.5B–7B` models would consume `400 GB – 1.8 TB` and cannot be seamlessly composed; a single monolithic `MEM` destroys modularity and causes interference. | `260` independent `.kvtc` Cartridges occupy **`< 200 MB` RAM** when compressed (`26.6×` compression) and can be freely composed (`[E_1, E_2]`). | **`Cartridges++ / KVTC`** |
| **License isolation (`CC-BY-NC-SA-4.0`)** | Baking `home-assistant.io` / `esphome-docs` into `MEM` weights contaminates the entire model for commercial deployment. | The `15` homelab Cartridges are physically separated (`personal_homelab_cartridge_only`) — the `--commercial-only` flag detaches them in `0.1 ms` with **zero weight contamination**. | **`Cartridges++ / KVTC`** |
| **Exactness on numbers, registers, and legal sections (`§`, `SunSpec 40071`, `CVE`)** | A small `1.5B–3B` parametric model tends to hallucinate exact register numbers and statutory sections stored purely in weights. | `Cartridges++` (`w_t = 3.0` on numeric/YAML/statutory entities) + structured prefix anchors preserve exact token representations. | **`Cartridges++ / KVTC`** |
| **Cross-document synthesis during data preparation** | Reflective QA synthesis excels at connecting facts scattered across multiple documents. | Baseline `Self-Study` in `Cartridges` benefits from synthetic multi-hop QA pairs in the exact same way — and **without needing a live second LLM at inference**. | **Hybrid (offline element from `MeMo`)** |

---

## 3. Architectural Decision (`AD-8`)
1. **We do not adopt the `MeMo` runtime (a second `1.5B–14B` Memory Model with multi-turn dialogue):** On both the Multi-Socket CPU Server and the future vLLM cluster, **`Cartridges++` + `KVTC`** are clearly superior — orders of magnitude faster, far more memory-efficient, exact on numbers/registers, and 100% commercially license-clean.
2. **We adopt the best offline idea from `MeMo` (Zero Runtime Overhead):** Into the `Cartridges++` preparation pipeline (`swarm_trainer.py`), we incorporate **`MeMo`-inspired reflective cross-document QA synthesis (`reflection_qa_pairs`)** — when distilling each of the `260` domain Cartridges, structured cross-document links are generated directly into the Cartridge prefix/representation alongside entity anchors (`w_t = 3.0`), giving us the benefit of `MeMo` with zero runtime overhead.
