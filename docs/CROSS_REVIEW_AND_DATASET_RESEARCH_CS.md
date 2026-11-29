# Cross-Review & Dataset Research: Qwen3.8-27B Multi-LoRA & AtlasKV (v2 -> v3)

Tento dokument shrnuje výsledky hloubkového technického auditu (primární ověření proti repozitáři `Qwen/Qwen3.8-27B` SHA `37561816e66b5b9153b1b64c10968c18c1e6f4a0` na Hugging Face a referenční implementaci `HKUST-KnowComp/AtlasKV`, *ICLR 2026, arXiv:2510.17934*) a katalog nových ověřených datasetů doplněných do upraveného plánu.

---

## 1. Kritické nálezy z Cross-Review (opraveno ve v3)

> [!CAUTION]
> V původním plánu v2 bylo identifikováno **7 fatálních architektonických a hardwarových kolizí**, které by při spuštění na **NVIDIA Ampere SM86+ >=16GB VRAM GPU** nebo produkčním uzlu **Multi-Socket CPU Server (1.5 TB RAM)** vedly k okamžitému pádu (`ShapeMismatch`, `CUDA OOM`, `TypeError`, `ValueError` ve vLLM nebo `SIGILL` na CPU).

| # | Závažnost | Nález v původním plánu (v2) | Empirická realita (`config.json` / `AtlasKV` / HW) | Opravené řešení ve v3 |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **CRITICAL** | Sekce 5.1 & 5.2 uváděla `8 KV heads × 128 dim` a tvar projektoru `[16, 8, K, 128]`. | `Qwen/Qwen3.8-27B` má **`num_key_value_heads = 4`** a **`head_dim = 256`** (`num_attention_heads = 24`, GQA 6:1, `bfloat16`). Byte velikost pro $K=1000$ zůstává `65.536 MB`, ale tvar `[16, 8, K, 128]` okamžitě shodí tensor reshape. | Opraveno na přesný tvar **`[16, 4, K, 256]`** (`bfloat16`) napříč `KG2KV` projektorem i vLLM injektorem. |
| **2** | **CRITICAL** | Sekce 5.2 navrhovala přímý zápis KV do `PagedAttention` bloků + posun RoPE promptu o `offset = K`. | Referenční `AtlasKV` (`llama3_model.py`) používá **bezpoziční (positionless)** klíče dotazované dedikovanou hlavou `q_proj_kg` a škálované členem $-\ln(K) + \ln(\gamma)$. Přímé vložení bez RoPE do `PagedAttention` naruší `k_norm` i `mrope_interleaved` (`partial_rotary_factor=0.25`). | Nahrazeno **Positionless Rectangular LogSumExp Fusion** větví na 16 `self_attn` vrstvách (`layers[3::4]`): prompt běží s nativním `MRoPE (offset=0)` v `PagedAttention` a fúzuje se asociativním `logsumexp` před `swish` `attn_output_gate`. |
| **3** | **CRITICAL** | Gate G0 (Krok 2) posílal **20 paralelních requestů** do vLLM na 20 GB VRAM. | Každá z **48 Gated DeltaNet (`linear_attn`)** vrstev drží rekurentní stav `48 × 128 × 128` ve `float32` (`mamba_ssm_dtype = float32`) = **`151.0 MB` na 1 aktivní sekvenci**! 20 sekvencí = **`3.02 GB` jen pro DeltaNet stavy** -> okamžitý CUDA OOM. | Zaveden tvrdý strop **`--max-num-seqs 4`** (~`604 MB` stavového poolu; další requesty vLLM plynule řadí do fronty) + přepínač **`--language-model-only`** (úspora ~1.1 GB za `model.visual.*`). |
| **4** | **CRITICAL** | Tabulka 2.2 uváděla pro SM86+ >=16GB VRAM `FP8 (~15.8 GB)`. | `Qwen/Qwen3.8-27B-FP8` zabírá **~27.8 GB VRAM** a architektura **Ampere (`SM86`)** nemá nativní FP8 Tensor Cores (vyžaduje Ada `SM89+`). Navíc neprovázané `embed_tokens` + `lm_head` (`vocab=248,320`) berou v BF16 přes `5 GB`. | `FP8` pro SM86 odstraněno; připnuty ověřené Ampere Marlin W4A16 checkpointy (`cyankiwi/Qwen3.8-27B-AWQ-INT4`) pro vLLM a **Unsloth Dynamic 4-bit** (`unsloth/Qwen3.8-27B-unsloth-bnb-4bit`) pro QLoRA. |
| **5** | **CRITICAL** | `target_modules = ["q_proj", ..., "down_proj"]` bez prefix filtru. | Checkpoint obsahuje `mtp.layers.0.self_attn.{q,k,v,o}_proj` a `mtp.layers.0.mlp.{gate,up,down}_proj` se **shodnými názvy listových modulů**! PEFT by přidal LoRA váhy do `mtp.*`, což shodí `vllm serve --enable-lora`. | Vynucen striktní regex `^model\.language_model\.layers\.\d+\.(self_attn\|mlp)\....$` + automatický audit hlavičky `.safetensors` před exportem. |
| **6** | **CRITICAL** | Trénink `Adapter B` přímo na `ToolACE` a `Hermes` (JSON `<tool_call>`). | `chat_template.jinja` v `Qwen/Qwen3.8-27B` používá **XML formát** `<tool_call>\n<function=name>\n<parameter=k>\nv\n</parameter>\n</function>\n</tool_call>` (`--tool-call-parser qwen3_coder`). Trénink na surovém JSONu rozbije nativní parser i `<think>` bloky. | Zaveden povinný **XML Trajectory Transpiler** přes opravenou `chat_template.jinja` (`fromjson` filtr pro string `arguments` na řádku 138) a sjednocení s `enable_thinking` režimy. |
| **7** | **CRITICAL** | Produkční `Multi-Socket CPU Server (1.5 TB RAM)` s CPU bi-encoderem `< 25 ms` bez ohledu na ISA a NUMA. | Serverové `AVX1 + F16C` CPU **NEPODPORUJE instrukce `AVX2` ani `FMA3`** (`SIGILL` pád u standardních `faiss-cpu` / AVX2 binárek) a má **4-socketovou QPI NUMA** topologii (přenos přes cizí socket sráží PCIe 3.0 DMA z 11.2 GB/s na ~4.5 GB/s). | Vynucena kompilace `AVX1 + F16C` (`-DGGML_AVX2=OFF -DGGML_FMA=OFF`), `blas_arch_override: AVX`, přesun dotazového embeddingu na multijazyčný **`Qwen/Qwen3-Embedding-0.6B`** (`< 1.8 ms`) a `numactl` binding DMA ring bufferu na NUMA uzel GPU. |

---

## 2. Výzkum a doplnění datasetů (s auditem komerčních licencí)

> [!WARNING]
> **Licenční záchrana (NC kontaminace):** Během auditu Hugging Face metadat bylo zjištěno, že datasety `udold/czech-legal-sft-dataset` (`CC-BY-NC-4.0`), `overthelex/cz-court-decisions` (`CC-BY-NC-SA-4.0`) a `PatronusAI/HaluBench` (`CC-BY-NC-2.0`) mají **nekomerční licenci**. Ve v3 plánu jsou proto striktně odděleny pouze pro offline evaluaci a pro trénink vah nahrazeny **100% komerčně čistými zdroji**.

### 2.1 Doplněné datasety pro behaviorální LoRA adaptéry

| Adaptér | Původní datasety (v2) | Nově přidané vysoko-signální datasety (v3) | Licence | Proč zásadně zvednou kvalitu |
| :--- | :--- | :--- | :--- | :--- |
| **Adapter A** (`policy-strict`) | `HuggingFaceTB/smoltalk` | • **`HuggingFaceTB/smoltalk2`** (`smol-constraints`)<br>• **`allenai/tulu-3-sft-personas-instruction-following`**<br>• **`nvidia/Llama-Nemotron-Post-Training-Dataset`** (IFEval/JSON split) | Apache-2.0 / ODC-BY / CC-BY-4.0 | Pokrývá složité kombinace více omezení najednou, striktní JSON Schema Draft 2020-12 a trénink s prázdným `<think>\n\n</think>\n\n` pro nulovou latenci. |
| **Adapter B** (`policy-agent`) | `ToolACE`, `hermes-fc-v1`, `SWE-smith` | • **`nvidia/When2Call`**<br>• **`Salesforce/xlam-function-calling-60k`**<br>• **`NousResearch/Hermes-3-Dataset`** & `glaive-fc-v2`<br>• **`OpenCoder-LLM/opc-sft-stage2`** | CC-BY-4.0 / Apache-2.0 / MIT | **`When2Call`** učí model klíčovou disciplínu: *nevolat* nástroj naslepo, když chybí povinný parametr (např. Modbus slave ID), a doptat se uživatele. `xLAM` přidává paralelní a vnořené volání. |
| **Adapter C** (`policy-grounded`) | `natural_questions`, `hotpot_qa`, `aya_dataset` | • **`THUDM/LongCite-45k`**<br>• **`multi_eurlex`** (`cs` + `en` paralelní legislativa EU)<br>• **`CohereLabs/aya_collection`** (`ces` split) + `hynky/czech_news_dataset_v2`<br>• **`ibm-research/duorc`** + `ctu-aic/csfever_nli` (NLI filtr) | Apache-2.0 / CC-BY-4.0 / ODC-BY / MIT | **`LongCite-45k`** učí přesné větné a znakové citace v dlouhém kontextu; `multi_eurlex (cs)` ukotvuje českou právní terminologii (NIS2, AI Act, energetika); 20 % kontext-strip učí spolehlivou abstenci. |

### 2.2 Katalog zdrojů pro AtlasKV Knowledge Base (`KG2KV` + doménové pilíře)

1. **Pre-Alignment `KG2KV` projektoru (`atlas-align-kv`):**
   * **`HKUST-KnowComp/AtlasKV`** (`ATLAS-Wiki-QKV` & `ATLAS-CC-QKV`, MIT) + **`wikimedia/wikipedia`** (`cs` + `en` dumpy) + **Wikidata Truthy Triples** (CC0).
   * **Klíčový upgrade encoderu:** Původní anglický `all-MiniLM-L6-v2` nahrazen multijazyčným **`Qwen/Qwen3-Embedding-0.6B`** (`1024` dim, Apache-2.0).
2. **Pilíř 1 — Česká a EU legislativa (`cz-eu-law-kv`):**
   * **Otevřená data `e-Sbírka` / Ministerstvo vnitra ČR** — plná znění zákonů a vyhlášek s časovou účinností jsou dle **§ 3 písm. a) autorského zákona č. 121/2000 Sb.** úředním dílem vyňatým z autorskoprávní ochrany (**100% komerčně volné**).
   * Oficiální exporty judikatury **Ústavního soudu (`NALUS`)** a **`rozhodnuti.justice.cz`** (§ 3 AZ) + **`multi_eurlex` (`cs`)** + **Cenová rozhodnutí ERÚ & PPDS Příloha č. 4** (ČEZ Distribuce, EG.D, PREdistribuce).
3. **Pilíř 2 — FVE, Smart Grid & Modbus mapy registrů (`fve-modbus-kv`):**
   * **`sunspec/models`** (oficiální GitHub SunSpec Alliance, Apache-2.0 — JSON/SMDXML definice registrů `Models 1, 101–103, 120–124, 160, 701–715 IEEE 1547, 802 BESS` včetně vazeb na dynamické `ScaleFactor` registry).
   * **Niels Basjes `modbus-schema`** (Apache-2.0) + veřejné Modbus-TCP tabulky střídačů (**Victron VenusOS CCGX**, **Fronius Gen24/Symo**, **GoodWe / Sungrow / Huawei Solar**) + XML/XSD schémata **OTE**.
4. **Pilíř 3 — VMS, kamerové SDK a bezpečnostní protokoly (`vms-onvif-kv`):**
   * **`onvif/specs`** (oficiální WSDL/XSD schémata ONVIF Profile S, G, T, M — `devicemgmt.wsdl`, `media2.wsdl`, `events.wsdl`, `ptz.wsdl`, metadata analytics).
   * `RFC 7826` (RTSP 2.0), **`bluenviron/mediamtx`**, **`blakeblackshear/frigate`** dokumentace a veřejná OpenAPI/XML rozhraní kamerových platforem (Axis VAPIX, Milestone MIP, Hikvision ISAPI).

---

## 3. Relativní odkazy v přenosném balíčku

* Hlavní blueprint (v3): [`docs/ARCHITECTURE_BLUEPRINT_V3.md`](./ARCHITECTURE_BLUEPRINT_V3.md)
* Spustitelný ASW plán (Fáze 0–1): [`.asw/plans/qwen38-multilora-atlaskv-foundation.md`](../.asw/plans/qwen38-multilora-atlaskv-foundation.md)
* Navazující vlny (Fáze 2–4): [`.asw/plans/deferred-work.md`](../.asw/plans/deferred-work.md)
* Auditní protokol: [`.asw/reviews/qwen38-multilora-atlaskv-foundation-opus-plan-review.md`](../.asw/reviews/qwen38-multilora-atlaskv-foundation-opus-plan-review.md)
