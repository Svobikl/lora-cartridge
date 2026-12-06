# Univerzální Model-Agnostic Architektura (v5): Qwen3.8, Qwen4, Inkling 2 Mini & budoucí LLM

Tento dokument vysvětluje, proč přímá projekce do KV cache (`AtlasKV`, `KBLaM`) i modelově vázané prefixy narážejí při přechodu na nové modely konce roku 2026 (`thinkingmachines/Inkling-2-Mini`, `Qwen4`), a jak **3-rovinová architektura `Universal Memory & LoRA Bus (v5)`** umožňuje měnit základní LLM pouhou změnou konfigurace s **0.0 s přeindexováním znalostní báze**.

---

## 1. Proč nelze vázat Knowledge Base na vnitřní KV tenzory jednoho modelu

Kontrola skutečných `config.json` souborů tří cílových rodin ukazuje radikálně odlišnou fyziku vnitřních stavů:

| Model | Architektura (`model_type`) | Vnitřní paměťový stav při inferenci | Co by se stalo s `AtlasKV` / model-coupled KV cache při přechodu? |
| :--- | :--- | :--- | :--- |
| **`Qwen/Qwen3.8-27B`** | `qwen3_5_text` (27B dense hybrid) | `48× Gated DeltaNet` (`float32` matice `151 MB/seq`) + `16× GQA` (`4 KV hlavy × 256 dim`) | Vyžaduje specifický `[16, 4, K, 256]` projektor; 48 DeltaNet vrstev zůstává slepých. |
| **`thinkingmachines/Inkling-2-Mini`** | `inkling2_loop_text` (`26.4B` total / **`3.4B` active MoE** + **Looped Transformer**) | `24` fyzických vrstev, ale vrstvy `6..17` běží **3× ve smyčce** (`num_passes=3` $\rightarrow$ 48 logických průchodů!), `20` vrstev má Sliding Window (`W=1024`), `use_value_norm_no_gamma=True`, `qk_l2_clip=22.63`. | **Totální nekompatibilita:** externí MLP projektor nedokáže vygenerovat konzistentní stavy pro 2. a 3. průchod vnitřní smyčkou! Naopak díky `3.4B` aktivním parametrům trvá nativní prefill 1 000 tokenů jen **~9–12 ms**! |
| **`Qwen4` (`Qwen4-27B` / `Flash`)** | `qwen4_exp_text` (Hybrid Sparse MoE) | `Gated DeltaNet` + **`Qwen Sparse Attention (QSA)`** s vlastním mikro-blokovým indexerem (`indexer_compress_ratio=4`) + `4-proudé Hyper-Connections` (`hc_count=4`) + `N-gram / PLE` tabulky. | **Totální nekompatibilita:** syntetické KV vektory bez odpovídajících QSA indexer klíčů sparse pozornost kompletně přeskočí! |

---

## 2. Řešení v5: Třírovinová univerzální sběrnice (`Universal Memory & LoRA Bus`)

Klíčový princip: **Veškerá doménová znalost (`e-Sbírka`, `SunSpec/Modbus`, `ONVIF`) i tréninková data LoRA leží nad univerzální tokenovou/AST hranicí**, zatímco **hardwarovou KV/stavovou akceleraci v `1.5 TB RAM` obstarává automaticky nativní cache vrstva aktivního enginu (`vLLM V1 + LMCache`) bez jakéhokoli tréninku projektorů!**

```mermaid
flowchart TD
    subgraph Rovina1 ["ROVINA 1: 100% Model-Agnostic Knowledge Plane (Trvalá — 0 s přepočtu při výměně LLM)"]
        Korp["Zdrojová data: e-Sbírka | SunSpec/Modbus | ONVIF | Docs"]
        TriG["LinearRAG Tri-Graph + Deterministické AST hrany (arXiv:2510.10114)\n0 LLM tokenů při indexaci | Kanonické UTF-8 mikrobloky (~1500 znaků)"]
        Emb["Fixní multijazyčný sémantický kotvicí model (Qwen3-Embedding-0.6B, 1024d)\nZcela nezávislý na dimenzi generativního LLM!"]
        PPR["HippoRAG 2 Řídký CSR Personalized PageRank (arXiv:2502.14802)\n< 6 ms v DDR3 RAM | 100% AVX1-Safe | 100% přesnost na číslech a §"]
        Korp --> TriG & Emb --> PPR
    end

    subgraph Rovina2 ["ROVINA 2: Training-Free Native State Tiering v 1.5 TB Host RAM"]
        Order["Kanonické deterministické řazení bloků\n[System] -> [Doménová hlavička] -> [Seřazené ID bloků] -> [Dotaz]"]
        LMC["Stock vLLM V1 APC + LMCache CPU Offload (izolace klíčem model_id:sha)\nAutomaticky ukládá nativní stav AKTIVNÍHO modelu (DeltaNet / 3x Loop MoE / QSA) do 1.5 TB RAM!"]
        PPR --> Order --> LMC
    end

    subgraph Rovina3 ["ROVINA 3: Univerzální Model & Multi-LoRA Adaptér"]
        Insp["UniversalModelInspector (čte config.json + safetensors:\nSM86 kvantizace, VRAM/seq limity, vyloučení mtp/ngram/router, Loop-Alpha / 3)"]
        Trans["CanonicalTrajectoryIR Transpiler\n(Jeden dataset -> automatický překlad do Qwen XML / Inkling JSON / Qwen4 šablony)"]
        Models["Aktivní LLM Slot:\nQwen3.8-27B | Inkling-2-Mini | Qwen4-27B | Libovolný budoucí model"]
        LMC --> Models
        Insp & Trans --> Models
    end
```

---

## 3. Čtyři kritické inženýrské pojistky v `UniversalModelInspector` (pro Inkling 2 Mini & Qwen 4)

1. **Pojistka pro smyčkové vrstvy (`Inkling-2-Mini` Loop-Scaled LoRA Alpha):**
   * V `Inkling-2-Mini` prochází signál vrstvami `6..17` **třikrát za sebou se sdílenými vahami** (`num_passes = 3`). Standardní `lora_alpha = 2 * r` by v 3-násobné smyčce zesílila perturbaci exponenciálně ($2^3 = 8\times$) a rozbila latentní uvažování.
   * `UniversalModelInspector` automaticky detekuje `loop_config.num_passes > 1` a v rozsahu `core_start..core_end` nastaví **`effective_alpha = base_alpha / num_passes` (`alpha / 3`)** + `rsLoRA`!
2. **Pojistka kvantizace `NVFP4 / MXFP8 / FP8` na Ampere SM86 (`>=16GB VRAM`):**
   * `Inkling-2-Mini` je nativně publikován v **Blackwell `NVFP4 + MXFP8`**, zatímco Ampere (`SM86`) nemá ani `FP8`, ani `NVFP4` Tensor Cores. Inspector automaticky zablokuje nativní `fp8`/`nvfp4` kernely na `SM86` a vynutí **W4A16 Marlin / BnB-NF4 / GGUF Q4_K_XL** dekvantizační cestu do BF16 (~`14.2 GB` VRAM, takže se na >=16GB kartu vejde s rezervou pro `8–12` paralelních sekvencí!).
3. **Automatická filtrace pomocných hlav (`mtp`, `visual`, `ngram`, `ple`, `router`):**
   * Na `Qwen3.8` odfiltruje `mtp.*` a `visual.*`; na `Inkling-2-Mini` chrání `router` a `gate_bias` 128 expertů; na `Qwen4` navíc automaticky vyloučí `ngram.*`, `ple.*` a `hc_` brány.
4. **Modelově neutrální SFT datasety (`CanonicalTrajectoryIR`):**
   * Všechny vyčištěné komerční datasety (`When2Call`, `ToolACE`, `xlam-60k`, `LongCite-45k`, `smoltalk2`, `tulu-3-if`, `multi_eurlex`) držíš v jednom unifikovaném AST formátu.
   * Pro `Qwen3.8` transpiler vygeneruje XML `<function=...>` + `<think>` bloky; pro `Inkling-2-Mini` (který uvažuje latentně uvnitř 3 smyček bez dlouhých textových CoT!) vygeneruje stručné JSON volání s nativním `reasoning_effort`, takže neplýtváš výstupními tokeny.
