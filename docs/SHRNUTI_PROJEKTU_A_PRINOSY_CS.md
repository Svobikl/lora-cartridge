# Universal Multi-LoRA Swarm & Cartridges++ / KVTC — Klíčové myšlenky, stav realizace a očekávané přínosy

Tento dokument shrnuje architektonickou vizi projektu **`universal-multilora-cartridges-kvtc`**, přehled již dokončených částí, cílovou podobu celého systému a hlavní technické i byznysové přínosy.

---

## 1. Klíčové myšlenky projektu (Proč vznikl a v čem je přelomový)

Tradiční nasazení velkých jazykových modelů (LLM) naráží na zásadní dilema:
* **Monolitický fine-tuning** všeho do jednoho modelu způsobuje *katastrofické zapomínání* obecných schopností, míchá nekompatibilní licence (např. nekomerční `CC-BY-NC` dokumentaci do komerčních vah) a při každé změně legislativy či API vyžaduje drahý přetrénink celého modelu.
* **Klasický vektorový RAG** zahlcuje kontextové okno šumem z rozsekaných pasáží, ničí Prefix Cache při každém dotazu a ztrácí globální souvislosti napříč dokumenty.

Náš projekt tento problém řeší **striktním oddělením kognitivních dovedností, doménových znalostí a opakovaných výpočtů** do tří komplementárních vrstev řízených automatickým orchestrátorem (`model="auto"`):

```mermaid
flowchart LR
    U["Dotaz uživatele / Agenta\n(/v1/chat/completions)"] --> GW["AutoOrchestrator & SwarmGateway"]
    GW --> T0["1. CPU-ARC (arXiv:2611.09891)\nDeterministické procedury na CPU"]
    GW --> T1["2. 260× Cartridges++ / KVTC\nDoménové znalosti v RAM (26.6× komprese)"]
    GW --> T2["3. 124× Ortogonální Skill LoRA\nDovednosti & opravy chování modelu"]
    T1 --> ENG["Inference Engine\n(llama.cpp na CPU / vLLM na GPU)"]
    T2 --> ENG
    ENG --> M1["Swift-1.5 Qwen3.8-27B\n(262K kontext + MTP)"]
    ENG --> M2["Inkling-2-Mini\n(GSQ-RCO IQ3_S + dspark / UD-Q3_K_XL)"]
```

### Pět hlavních architektonických pilířů:
1. **Dovednosti jako `124` ortogonálních LoRA adaptérů (`SVD overlap < 0.70`):**
   * Místo jednoho přeplácaného adaptéru dělíme `82` Hugging Face datasetů do **9 rodin specializovaných dovedností** (programování a exaktní code-edit diffy, agentní volání nástrojů, matematika/STEM, anti-slop přirozená próza, kyberbezpečnost/CVE, čeština a právo, finance/biomedicína a chytrá domácnost Home Assistant / ESPHome).
   * Při běhu se vyberou nejvýše `k <= 3` vzájemně ortogonální adaptéry a složí se **exaktním blokově diagonálním přímým součtem (Direct-Sum)** — tím je matematicky vyloučen parazitní křížový šum `(B1 + B2)(A1 + A2)`, kterým trpí naivní sčítání LoRA vah (`max_abs_diff < 1e-6`).
2. **Znalosti jako `260` modulárních `Cartridges++` komprimovaných přes `KVTC` (`arXiv:2506.06266`, `2511.01815`):**
   * Fakta, zákony ČR/EU, encyklopedie, CVE/MITRE databáze, ML/cloud dokumentace i průmyslové protokoly (`SunSpec`, `Modbus`, `Victron`, `ONVIF`, `Home Assistant`) jsou destilovány do kompaktních doménových balíčků se zvýšenou váhou (`w_t = 3.0`) na exaktní čísla, registry a paragrafy (`§`).
   * Pomocí transformového kódování **`KVTC` (`SVD/PCA` + dynamické programování `8/4/2/0` bitů + `zlib`)** dosahujeme **komprese `26,6×` při kosinové podobnosti `>= 0.999`**, takže stovky znalostních balíčků zabírají v RAM jen desítky megabajtů.
   * Ze studie **`MeMo` (`arXiv:2605.15156`)** jsme převzali **offline reflexivní cross-document QA syntézu** při tvorbě Cartridges (propojení faktů napříč dokumenty), ale záměrně jsme odmítli pomalý vícekolový runtime dialog druhého modelu, který by na CPU přidával `+60 až +160 s` latence.
3. **100% zachování Prefix Cache (`messages[first_user_idx]`):**
   * Znalostní kotvy a `prompt_embeds` se vkládají výhradně na začátek konverzace (`first_user_idx`), nikdy na konec (`messages[-1]`). Ve vícekolovém dialogu tak server počítá prefix pouze v 1. kole a ve 2., 3. i dalších kolech má **100% zásah do KV cache (`0 ms` režie)**.
4. **Cílená léčba slabin konkrétních modelů (`Model Cure Guards`):**
   * **Pro `Qwen3.8-27B`:** potlačení nekonečných `<think>` smyček (`xhigh -> low`), ochrana citlivých `linear_attn` hradel (`dt_bias`, `A_log`, `in_proj_ba`, `out_proj`) před 4bitovou degradací, oprava neescapovaných uvozovek v editačních nástrojích a stop-guard `</tool_call>`.
   * **Pro `Inkling-2-Mini` (`inkling2_loop`):** škálování LoRA vah `alpha / 3` na trojitě smyčkovaných vrstvách `blk.6..17`, oprava pádu vestavěné Jinja šablony na standardních OpenAI JSON-string argumentech (`arguments: "{...}"`), zkrocení výchozího `reasoning_effort=0.9` / `temp=1.0` při volání nástrojů a obousměrný překlad a schéma-validace `<|content_invoke_tool_json|>`.
5. **Přísná komerční licenční hygiena (`Zero NC Weight Contamination`):**
   * Všech `124` LoRA modulů je trénováno **výhradně na komerčně čistých datech** (`Apache-2.0`, `MIT`, `CC-BY-4.0`).
   * Nekomerční dokumentace (`CC-BY-NC-SA-4.0` z `home-assistant.io` a `esphome-docs`) je fyzicky izolována do **`15` odpojitelných Cartridges (`personal_homelab_cartridge_only`)**, které přepínač `--commercial-only` okamžitě odpojí bez jediného bitu kontaminace vah modelu.

---

## 2. Sumarizace toho, co již bylo dokončeno

### Fáze 1 — Jádro platformy `cartridge_forge` a příprava dat (100 % hotovo)
* **Kompletní datový sklad v projektu (`datasets/`):** staženo a zkatalogizováno **`82` Hugging Face datasetů + `42` GitHub/ML/technických/právních repozitářů** (`124` zdrojů celkem v `configs/commercial_datasets_v5.json`) s ověřením licencí a SHA-256 karanténou benchmarků (`MMLU-Pro`, `frames-benchmark`).
* **Modul `UniversalModelInspector` (`model_inspector.py`):** přesný výpočet KV-cache paměti, blokace nepodporovaných formátů a automatické záplaty šablon pro `Qwen3.8-27B`, `Inkling-2-Mini` a `Qwen4`.
* **Modul `Cartridges++` & `KVTC` (`cartridge_spec.py`, `kvtc_codec.py`):** čistě `AVX1`-kompatibilní `SVD/PCA` + DP bitový kodek (ověřená komprese **`26,60×`** při `cosine >= 0.9994`).
* **Modul `Swarm Partitioner` & `Benchmark Gap Suite` (`swarm_partitioner.py`, `trajectory_ir.py`, `benchmark_gap_suite.py`):** generování `124` LoRA a `260` Cartridge specifikací, SVD filtr ortogonality podprostorů, exaktní metrika `Pass^k`, 10-bin `ECE` a detekce panických smyček v terminálu.
* **Modul `AutoOrchestratorMiddleware` (`vllm_orchestrator.py`):** LRU správa Direct-Sum LoRA kompozic (`max_abs_diff = 3.55e-14`), prefix-safe injekce a off-context bypass pro běžné dotazy.
* **Výzkumné analýzy:** detailní návrh integrace **`CPU-ARC` (`arXiv:2611.09891`)** v `docs/CPU_ARC_INTEGRATION_ANALYSIS_CS.md` a zhodnocení **`MeMo` (`arXiv:2605.15156`)** v `docs/MEMO_VS_CARTRIDGES_EVALUATION_CS.md`.

### Fáze 2 — Nasazení, 60jádrový trénink a A/B verifikace na Multi-Socket CPU Serveru (100 % hotovo)
* **Prostředí multi-socket CPU serveru:** na serveru (`60` fyzických jader / `120` vláken, `1.5 TB` DDR3 RAM, `llama.cpp v1.1.0-dev` s `AVX1 + F16C + libnuma`) je plně synchronizován kód i všech `124` základních a doplňkových gap SFT datových zdrojů.
* **Komunitní audit slabin modelů a doplnění gap SFT datasetů (`docs/COMMUNITY_WEAKNESS_AND_DATASET_AUDIT_CS.md`):** provedena hloubková analýza komunitně hlášených selhání obou modelů (mimo úzké domény jako Home Assistant) a doplněno 5 komerčně čistých SFT datasetů (`DomofonResearch/Tool-Reasoning-31K`, `argilla/Synth-APIGen-v0.1`, `Michael-Kozu/Quark`, `argilla/synthetic-concise-reasoning-sft-filtered`, `wandb/RAGTruth-processed`).
* **Nativní GGUF v3 LoRA Trainer (`gguf_lora_trainer.py`):** paralelně na všech 60 jádrech dotrénováno všech **`248/248` nativních `.gguf` LoRA adaptérů** (`124` `qwen35` @ `32 MB` + `124` `inkling2_loop` @ `13 MB`, `all_loras_loss_dropped = true`, `0` nekomerčních datasetů ve vahách) a vydestilováno všech **`260/260` `.kvtc` Cartridges** (`245` komerčních + `15` izolovaných homelab, průměrná komprese **`33,91×`** při kosinové podobnosti **`0,99891`**).
* **Úsporné dynamické natahování do paměti (`swarm_gateway.py`):**
  * Celá brána `SwarmGateway` indexující všech `124` LoRA modulů a `260` líných `.kvtc` Cartridgí (s LRU cache `capacity=16`) zabírá za běhu pouze **`106,6 MB` RAM v klidu a `117,8 MB` RAM při zátěži**.
  * V `llama-server` je připojena štíhlá 9-adaptérová *Lean Hot-Pool* sada s počáteční váhou `scale=0.0` (ověřeno přímo v `llama-context.cpp`: adaptéry se `scale=0.0` se nevkládají do výpočetního grafu = **`0` FLOPs režie**), která se dynamicky přepíná přes `/lora-adapters` pouze pro vybrané ortogonální dovednosti.
* **Automatizované testy a reálné A/B benchmarky (`BFCL v3`, `MultiTurn`, `Google IFEval`, `BigCode HumanEvalFix`, `diff-xyz`, `>1024-token SWA`):**
  * **`110 / 110` testů (`pytest`) prochází** lokálně i na serveru, včetně kontroly soukromí (`PUBLIC_REPO_PRIVACY_APPROVED`).
  * **`Swift-1.5 Qwen3.8-27B (GSQ-RCO IQ3_XXS-mtp)`:** úspěšnost vzrostla z **`8/16 (50,0 %)`** u surového modelu na **`16/16 (100,0 %)` (`+50,0 p. b.`)** při zkrácení průměrné latence z `55,5 s` na `47,2 s` a 100% akceptaci `draft-mtp`.
  * **`ISTA-DASLab Inkling-2-Mini (GSQ-RCO IQ3_S + dspark / draft-dflash)`:** úspěšnost vzrostla ze **`4/16 (25,0 %)`** u surového modelu na **`10/16 (62,5 %)` (`+37,5 p. b.`, 2,5× zlepšení)** — včetně 100% úspěšnosti na vícekolovém `MultiTurn_Agent` (`2/2`), `Diff_SearchReplace` (`1/1`) a `5/6` na `BFCL v3`. (Starší Unsloth kvantizace `UD-Q3_K_XL` byla identifikována jako nekompatibilní s mainline `llama.cpp` kvůli pre-upstream schématu `inkling2` s `block_count=48` nad 24 fyzickými bloky.)

---

## 3. Co bude finálním výsledkem projektu

1. **Kompletní natrénovaná knihovna na Multi-Socket CPU Serveru (`1.5 TB RAM`):**
   * **`248` nativních `.gguf` LoRA adaptérů** (`124` pro `Qwen3.8-27B` a `124` pro `Inkling-2-Mini`) s ověřeným poklesem validační ztráty na reálných datech.
   * **`260` komprimovaných `.kvtc` Cartridges** (`245` komerčních + `15` oddělených homelab balíčků) připravených v RAM pro okamžité připojení k dotazu.
2. **Živá samo-orchestrující brána (`SwarmGateway` / `AutoOrchestratorMiddleware`) s OpenAI-kompatibilním API (`/v1/chat/completions`):**
   * Uživatel, IDE agent nebo Home Assistant posílá standardní požadavek na jediný endpoint (`model="auto"`, `"qwen3.8-27b"` nebo `"auto-inkling"`).
   * Brána v milisekundách vybere optimální ortogonální LoRA dovednosti (přepne je přes `/lora-adapters`), připojí relevantní `KVTC` znalostní Cartridge na začátek kontextu (`first_user_idx`), ohlídá spolehlivé volání nástrojů a vrátí validovanou odpověď.
3. **Empirický důkaz zlepšení (Before-vs-After A/B Benchmark):**
   * Změřené porovnání surových modelů (`Swift-1.5 Qwen3.8-27B`, `Inkling-2-Mini UD-Q3_K_XL` a `Inkling-2-Mini GSQ-RCO IQ3_S + dspark`) oproti orchestraci s natrénovanými LoRA a Cartridges — zejména na vícekolovém volání nástrojů, vnořených uvozovkách v editaci kódu, českém ovládání Home Assistantu a doménové přesnosti.
4. **Připravenost na budoucí GPU rozšíření (`vLLM` + `NVIDIA Ampere SM86+ >=16GB VRAM GPU`):**
   * Stejná taxonomie, `KVTC` kodek, `SelfStudyPackIR` i `AutoOrchestratorMiddleware` jsou již připraveny pro okamžité nasazení nad GPU `vLLM` (`--max-cpu-loras 128 --enable-prompt-embeds --enable-prefix-caching`), jakmile dorazí GPU.

---

## 4. Jaké přínosy od projektu očekáváme

| Oblast | Konkrétní přínos |
| :--- | :--- |
| **Spolehlivost agentů a tool-callingu** | Odstranění pádů na vícekolové OpenAI historii u `Inkling-2-Mini`, eliminace prázdných odpovědí způsobených vyčerpáním tokenů v `<think>` bloku a čisté JSON argumenty bez rozbitých uvozovek při editaci kódu či volání Home Assistant služeb. |
| **Maximální využití 1.5 TB RAM místo drahé VRAM** | Na Multi-Socket CPU Serveru leží stovky specializovaných dovedností a znalostních domén přímo v levné operační paměti (`< 6 GB` pro všech `248` LoRA a `< 50 MB` pro `260` komprimovaných `.kvtc` Cartridges) s nulovou nutností přetrénovávat bázový 27B model. |
| **Řádově nižší latence oproti RAG a MeMo** | Žádné vícekolové dotazování pomocného modelu (`+60..160 s` u `MeMo`) a žádné rozbíjení KV cache na konci promptu — prefixová kotva na `first_user_idx` drží 100% zásah do slot cache ve vícekolových konverzacích. |
| **Okamžitá aktualizovatelnost znalostí bez zapomínání** | Když vyjde nová novela českého zákona, nová verze `Home Assistant` / `ESPHome` nebo nové `CVE`, přegeneruje se pouze jediná `471 B` `.kvtc` Cartridge za **`~0,1 sekundy`** — bez zásahu do vah modelu a s nulovým rizikem zhoršení ostatních schopností. |
| **100% komerční a právní čistota** | Jasná, auditovatelná hranice mezi komerčně čistými váhami (`Apache-2.0` / `MIT` / `CC-BY-4.0`) a odpojitelnými homelab znalostmi (`CC-BY-NC-SA-4.0`), což umožňuje stejnou platformu bezpečně nasadit jak doma (Home Assistant, FVE/Victron/SunSpec), tak v komerčních produktech. |
| **Modelová nezávislost do budoucna** | Stejný ekosystém Cartridges, datových kanálů a orchestrátoru funguje dnes na `Qwen3.8-27B` a `Inkling-2-Mini` a zítra bez přepisování přejde na `Qwen 4` či jakýkoliv budoucí model. |
