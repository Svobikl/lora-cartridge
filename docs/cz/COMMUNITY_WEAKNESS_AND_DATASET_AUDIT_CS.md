# Hloubkový komunitní a benchmarkový audit slabin `Inkling-2-Mini` & `Qwen3.8-27B` a revize datasetů

Tento dokument shrnuje reálná zjištění komunity (`r/LocalLLaMA`, Hugging Face diskuze, model cards a nezávislé leaderboardy), audit našeho lokálního datového skladu (`datasets/`) a konkrétní doplnění chybějících trénovacích i evaluačních datasetů.

---

## 1. Kde reálně ztrácí `thinkingmachines/Inkling-2-Mini` (`UD-Q3_K_XL` & `GSQ-RCO IQ3_S`)

**Ověřená architektura:** `26,4B` celkových parametrů (sparse MoE `8/128` expertů), **`~3,4B` nominálně aktivních parametrů na průchod** (`~5,4B` efektivních aktivací se započtením smyčky). Ze `24` fyzických vrstev se středních `12` vrstev (`blk.6..17`) vykonává **`3×` za sebou** (`48` logických průchodů). Zároveň **`20 z 24` vrstev používá lokální Sliding-Window Attention (`W = 1024`)** a pouze **`4` vrstvy mají plnou globální pozornost**.

| Oblast slabiny | Důkaz z komunity a benchmarků | Příčina a jak ji v projektu řešíme |
| :--- | :--- | :--- |
| **1. Sebeuvědomělé nekonečné smyčky („Death Loops“)** | Nejčastěji kritizovaný problém na `r/LocalLLaMA`: v `85–88 %` dlouhých debugovacích kol model uvízne v interním `<|content_thinking|>` (*„Actually, I keep repeating myself. Let me actually DO it now…“*) nebo opakuje identické `think → tool → think`, dokud nevyčerpá limit tokenů. | **Řešení:** (a) Nové trénovací datasety komprimovaného uvažování (`Michael-Kozu/Quark`, `DomofonResearch/Tool-Reasoning-31K`, `argilla/synthetic-concise-reasoning-sft-filtered`), (b) `1/3` škálování LoRA na `blk.6..17`, (c) detektor duplicitních tool-callů ve vícekolové historii v `SwarmGateway`. |
| **2. „Plan-and-Halt“ bug při volání nástrojů** | Na HF diskuzích zdokumentováno, že model v `<|content_thinking|>` naplánuje volání nástroje, napíše uživateli zdvořilou větu (*„Jistě, hned to ověřím…“*) a ukončí tah bez vygenerování `<|content_invoke_tool_json|>`. | **Řešení:** (a) Kanonizace OpenAI JSON-string `arguments` v `inkling_tool_cure.py` (zabraňuje pádu Jinja šablony ve 2.+ kole), (b) detekce „Plan-and-Halt“ v bráně s automatickým 1-shot vynucením `tool_choice="required"`, (c) obohacení Family 3 o `Synth-APIGen-v0.1` a `Tool-Reasoning-31K`. |
| **3. Slabá uzavřená faktická paměť a halucinace** | **AA-Omniscience v1.1 = `-8,6`** (`63,4 %` míra nehalucinování oproti `71,4 %` u `Qwen3.8-27B`). Oficiální model card uvádí, že smyčkování přidává výpočetní hloubku, **nikoliv zapamatovaná fakta**. | **Řešení:** Přesně tuto mezeru plní našich **`260` `Cartridges++ / KVTC`** v `1.5 TB` RAM + doplnění anti-halucinačního datasetu **`wandb/RAGTruth-processed`** do Family 5 (kalibrovaná abstence a věrnost kontextu). |
| **4. Pokles na hustých omezeních (`ComplexConstraints` / `IFEval`)** | **ComplexConstraints v1.1 = `33,4 %`**; model při volně strukturovaném promptu zapomíná dílčí formátovací pravidla. | **Řešení:** Oprava směrování `Llama-Nemotron-Post-Training-Dataset` (`instruction_following.jsonl`) do Family 1 + doplnění **`allenai/tulu-3-sft-personas-instruction-following`** a **`allenai/IF_multi_constraints_upto5`**. |
| **5. Útlum za hranicí SWA okna `W = 1024` (`MRCR 46,4 %`)** | Na 8-needle `MRCR v2` padá skóre na **`46,4 %`**, protože `20/24` vrstev nevidí dál než `1024` tokenů a spoléhá čistě na `4` globální vrstvy. | **Řešení:** Kompaktní `Cartridges++` prefixové kotvy na `messages[first_user_idx]` + evaluace na více-jehlovém testu přesahujícím `W = 1024` tokenů. |
| **6. Citlivost smyčky na kvantizaci (`UD-Q3_K_XL` vs. `GSQ-RCO IQ3_S`)** | Protože vrstvy `6..17` běží `3×`, kvantizační šum se násobí. **`ISTA-DASLab GSQ-RCO IQ3_S`** (`~3,50 bpw`) chrání citlivé matice vyšší přesností (`IQ4_XS`–`Q8_0`) a drží embeddings v `BF16`, takže zachovává **`99,2 %`** přesnosti BF16 modelu. | **Řešení:** Na serveru nasazujeme a srovnáváme jak `UD-Q3_K_XL`, tak `ISTA-DASLab GSQ-RCO IQ3_S` se spekulativním drafterem `dspark-Inkling-2-Mini-Q8_0`. |

---

## 2. Kde reálně ztrácí `Qwen/Qwen3.8-27B` & `Swift-1.5-Qwen3.8-27B` (`IQ3_XXS-mtp`)

| Oblast slabiny | Důkaz z komunity a benchmarků | Příčina a jak ji v projektu řešíme |
| :--- | :--- | :--- |
| **1. Vícekolový a vnořený Function Calling (`BFCL-v4 = 72,4 %`)** | Na `BFCL-v4` ztrácí na paralelních a hluboce vnořených JSON schématech; neohlídaný XML výstup navíc občas halucinuje vlastní `<tool_response>` a padá na neescapovaných uvozovkách v code-edit nástrojích. | **Řešení:** Stop-guard `stop=["</tool_call>"]`, deterministická oprava vnořených uvozovek `repair_tool_call_quotes`, trénink na `Synth-APIGen-v0.1` + `Tool-Reasoning-31K` a exaktních diff úlohách. |
| **2. Dilema přemýšlecího rozpočtu (`xhigh` vs. `low` na `IFEval`)** | Výchozí `xhigh` pálí tisíce zbytečných `<think>` tokenů (*„donkey of LLMs“*), ale plošné vypnutí přemýšlení (`low`/`none`) zhoršuje plnění vícečetných formátovacích omezení (`IFBench = 79,5 %`). | **Řešení:** Úlohově adaptivní řízení v `SwarmGateway` — rychlý `low` režim pro přímočaré volání nástrojů, ale zachování stručného kontrolního uvažování + aktivace `Family 1` LoRA u více-omezených `IFEval` instrukcí. |
| **3. Přepisování stavu v `48/64` Gated-DeltaNet vrstvách a `<3 bpw` šum (`IQ3_XXS`)** | `48` lineárních vrstev komprimuje historii do pevné rekurentní matice (`LongBench v2 = 52,3–64,5 %`); u sub-3bpw kvantizace `IQ3_XXS` se zaokrouhlovací šum kumuluje přes dlouhé stopy. | **Řešení:** Ochrana `linear_attn` hradel (`dt_bias`, `A_log`, `in_proj_ba`, `out_proj`) v inspektorech a komprimované doménové kotvy `Cartridges++ / KVTC` na začátku kontextu. |
| **4. Licenční upozornění u `ukisai/Swift-1.5`** | Varianta `Swift-1.5` snižuje spotřebu `<think>` tokenů o `58,5 %`, ale podléhá **Swift Open License v1.0** (zdarma do obratu `$1M USD` ročně; nad tento limit vyžaduje komerční licenci, na rozdíl od čistého `Apache-2.0` u bázového `Qwen/Qwen3.8-27B`). | **Řešení:** Zdokumentováno v licenční matici; všechny naše `124` LoRA moduly i `245` komerčních Cartridges jsou 100% přenositelné na čistý `Apache-2.0` `Qwen/Qwen3.8-27B`. |

---

## 3. Audit lokálních datasetů a provedené doplnění mezer

Kontrola skutečných souborů na disku v `datasets/huggingface/` odhalila 4 konkrétní mezery, které jsme ihned uzavřeli komerčně čistými datasety (`Apache-2.0`, `MIT`, `ODC-BY` — zatímco `Salesforce/APIGen-MT-5k` s `CC-BY-NC-4.0` byl z tréninku vah zamítnut):

### A) Doplněné trénovací datasety (pro posílení slabých míst obou modelů)
1. **Oprava směrování v `commercial_datasets_v5.json`:** `nvidia/Llama-Nemotron-Post-Training-Dataset` (`instruction_following.jsonl`, `169 MB`) přesměrován z Family 8 do **Family 1** (přímá oprava chybějícího `smol-constraints` splitu v `smoltalk2`).
2. **`allenai/tulu-3-sft-personas-instruction-following`** (`ODC-BY`, `37,4 MB`) + **`allenai/IF_multi_constraints_upto5`** (`ODC-BY-1.0`, `72 MB`) → posílení **Family 1** na 1–5 současných verifikovatelných omezení (`ComplexConstraints` / `IFEval`).
3. **`DomofonResearch/Tool-Reasoning-31K`** (`Apache-2.0`, `38,5 MB`) + **`argilla/Synth-APIGen-v0.1`** (`Apache-2.0`, `28,3 MB`) → posílení **Family 3** na vícekolové a paralelní volání nástrojů se stručným `<reasoning>` blokem (`BFCL` + anti-Plan-and-Halt).
4. **`Michael-Kozu/Quark`** (`MIT`, `14,3 MB`) + **`argilla/synthetic-concise-reasoning-sft-filtered`** (`Apache-2.0`, `3,0 MB`) → posílení **Family 3 & 4** proti nekonečným přemýšlecím smyčkám (~8× kratší CoT).
5. **`wandb/RAGTruth-processed`** (`MIT`, `train` split `21,3 MB`) → posílení **Family 5** proti halucinacím a pro kalibrovanou abstenci (`AA-Omniscience`).

### B) Doplněné reálné `eval_only` benchmarky (karanténované přes SHA-256 místo Home Assistant testů)
1. **`gorilla-llm/Berkeley-Function-Calling-Leaderboard` (`BFCL v3`, `Apache-2.0`):** `exec_simple`, `exec_multiple`, `exec_parallel`, `exec_parallel_multiple` a `irrelevance` (test odmítnutí nevhodného nástroje).
2. **`google/IFEval` (`Apache-2.0`) + `allenai/IFBench_test` (`ODC-BY-1.0`):** exaktní programově kontrolovaná formátovací a obsahová omezení.
3. **`bigcode/humanevalpack` (`HumanEvalFix`, `MIT`):** oprava reálných bugů v kódu ověřená spuštěním unit testů.
4. **`JetBrains-Research/diff-xyz` (`Apache-2.0`, `test` split):** exaktní aplikace `SEARCH/REPLACE` diffů na zdrojový kód.
5. **`wandb/RAGTruth-processed` (`MIT`, `test` split) + Multi-Needle `>1024`-Token SWA Probe:** měření odolnosti vůči halucinacím a vybavení více faktů za hranicí okna `W = 1024` u `Inkling-2-Mini` i rekurentních stavů `Qwen3.8-27B`.
