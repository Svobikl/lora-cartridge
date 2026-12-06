# Jak vLLM automaticky spouští a kombinuje Multi-LoRA dovednosti i Cartridges při inferenci (v5.1)

Tento dokument popisuje přesný runtime mechanismus doplněný do architektury a implementačního plánu (`AD-4`, modul `vllm_orchestrator.py`), díky kterému klient volá běžné OpenAI API (`POST /v1/chat/completions` s `model="auto"`) a **samotný proces `vllm serve` automaticky za běhu (`< 3.5 ms`) vybere, složí a aktivuje jak potřebné LoRA adaptéry (i více najednou!), tak doménové Cartridges**.

---

## 1. Dvě technické bariéry standardního vLLM (které musel plán vyřešit)

V předchozí verzi plánu chybělo vyřešení dvou nízkoúrovňových omezení samotného vLLM enginu:
1. **Limit `1 LoRA na 1 sekvenci` v CUDA kernelech vLLM (Punica / SGMV):**
   * Standardní `vLLM` neumožňuje předat jednomu requestu pole `["policy-agent", "policy-grounded"]`. Co když ale uživatel pošle dotaz s nástrojem pro čtení Modbus registru (`Adapter B`) a zároveň požaduje přesnou citaci paragrafu energetického zákona ve striktním JSON schématu (`Adapter C` + `Adapter A`)?
   * Naivní sečtení vah $(B_1 + B_2)(A_1 + A_2)$ selže kvůli parazitním křížovým členům $B_1 A_2 + B_2 A_1$.
2. **Umístění `prompt_embeds` ve `/v1/chat/completions` při vícekolové konverzaci (Multi-Turn Prefix Cache):**
   * `vLLM V1` s `--enable-prompt-embeds` podporuje vložení `{"type": "prompt_embeds", "prompt_embeds": "<base64>"}` přímo do `messages` (a samo kolem něj zabalí `chat_template.jinja`).
   * Pokud by se ale Cartridge vložila až do *poslední* zprávy (`messages[-1]`), v každém dalším kole konverzace by se změnil prefix před ní a **rozbil by se `< 1 ms` SHA-256 Prefix Cache hit**!

---

## 2. Řešení v5.1: Nativní `vllm serve --middleware` (`AutoOrchestratorMiddleware`)

`vLLM` obsahuje nativní parametr `--middleware`, který nahrává ASGI middleware **přímo do procesu `vllm serve`** (žádný externí proxy server navíc). Při každém příchozím dotazu `POST /v1/chat/completions` (`model="auto"`) proběhnou v **`< 3.5 ms`** tyto 3 kroky:

### Krok 1: Jednoprůchodová extrakce signálů (`~1.2 ms`)
* Přečte deterministické znaky obálky (`tools`, `tool_choice`, `response_format`) a spočítá **jeden společný `1024-d` sémantický vektor dotazu** $q$ pomocí `Qwen/Qwen3-Embedding-0.6B` (sdílený pro LoRA i Cartridge router).

### Krok 2: Automatický výběr a exaktní skládání více LoRA modulů (`Direct-Sum Block-Diagonal Stacking`)
1. **Výběr podmnožiny dovedností (`vllm-project/semantic-router` + `Arrow` SVD routing):**
   * Deterministická pravidla (`tools` $\implies B$, `json_schema` $\implies A$) + kosinová shoda s `Arrow` singulárními podprostory vah jednotlivých LoRA adaptérů určí aktivní množinu $\mathcal{S} \subseteq \{A, B, C\}$ s vahami $w_k$. Pokud žádná dovednost nepřekročí práh, zůstane čistý základní model (`0` zbytečné interference).
2. **Bezztrátové blokově-diagonální složení více LoRA (`max_abs_diff < 1e-6`):**
   * Pro kombinaci např. `B + C` (`rank 16 + 16 = 32`) naskládáme matice blokově:
     $$B_{BC} = \begin{bmatrix} w_B B_B & w_C B_C \end{bmatrix}, \qquad A_{BC} = \begin{bmatrix} A_B \\ A_C \end{bmatrix} \implies B_{BC} A_{BC} = w_B B_B A_B + w_C B_C A_C$$
   * Křížové členy jsou **identicky nulové**! Všech $2^3 - 1 = \mathbf{7}$ kombinací (`A, B, C, AB, AC, BC, ABC`, max rank `48`) běží nativně přes `--max-loras 8 --max-lora-rank 48` (a při přidání dalších LoRA modulů nad rámec 3 základních se nová kombinace za `< 2 ms` zapíše do `/dev/shm` a zaregistruje za běhu přes `VLLM_ALLOW_RUNTIME_LORA_UPDATING=1` $\rightarrow$ `/v1/load_lora_adapter`).
   * Middleware přepíše `body["model"] = "lora_BC"`.

### Krok 3: Automatický výběr, skládání a Top-Prefix injekce `Cartridges` (`~1.8 ms`)
1. **Výběr a `Cartridges++` Off-Context brána:**
   * Stejný vektor $q$ ohodnotí centroidy všech modulárních doménových Cartridgí v `1.5 TB RAM` (`cz-law-*`, `fve-modbus-*`, `vms-onvif-*`).
   * Pokud `score < tau` nebo `margin < 0.15` (např. obecný dotaz *„Napiš quicksort v Pythonu“*), **nevloží se žádná Cartridge** (`0.0 pp` degradace mimo doménu).
   * Pokud dotaz míří do jedné či dvou domén (např. *SunSpec registr + § 28 energetického zákona*), vybere top $M \le 2$ Cartridgí, seřadí je **podle kanonického ID** (`[cz-law-458, fve-sunspec-103]`) a spojí $E_{\text{comp}} = \text{cat}([E_1, E_2], \text{dim}=0)$ (nebo vytáhne hotový Base64 string z **in-RAM LRU cache za `0.02 ms`**).
2. **Injekce na invariantní první uživatelskou pozici (`messages[first_user_idx]`):**
   * Middleware vloží `{"type": "prompt_embeds", "prompt_embeds": "<base64_bf16>"}` na **začátek první uživatelské zprávy** (nikdy na konec `messages[-1]`).
   * Díky tomu zůstává prefix `[System] + [Cartridge E_comp]` neměnný v 1., 2. i 10. kole konverzace a `vLLM V1` SHA-256 Prefix Cache dává **`< 1 ms` zero-prefill hit** po celou dobu dialogu!
   * Do HTTP odpovědi přidá hlavičky `X-Active-LoRAs` a `X-Active-Cartridges` pro okamžitý audit.
