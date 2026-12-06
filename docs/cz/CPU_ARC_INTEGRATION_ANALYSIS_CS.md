# Integrace CPU-ARC (`arXiv:2611.09891`) do architektury Universal Multi-LoRA + Cartridges++ / KVTC

## 1. Co přesně přináší článek `arXiv:2611.09891` (CPU-ARC)
**Název:** *CPU-ARC: Agentic Reasoning Caching for on-CPU Reasoning Reuse*  
**Autoři:** Peter Belcak, Greg Heinrich, Saurav Muralidharan, Shizhe Diao, Pavlo Molchanov (NVIDIA Research)

Hlavní myšlenka článku je radikálně jiná než běžný *prompt/semantic caching* nebo i *KV-cache Cartridges*:
* **Problém:** Současní AI agenti a reasoning LLM neustále „znovu vynalézají kolo“ — směšují **hledání postupu řešení** (*task-solving / reasoning*) s **vykonáním řešení** (*solution execution*). I když uživatel zadá strukturálně stejnou úlohu s jinými čísly nebo formulací, model znovu pálí tisíce `<think>` tokenů na GPU.
* **Řešení (Agentic Reasoning Cache — ARC):** Jakmile LLM úspěšně vyřeší netriviální úlohu, 4-fázová pipeline přeloží reasoning stopu na **deterministický, parametrizovaný program spustitelný čistě na CPU**:
  1. **Input-Output Isolation:** oddělení vstupních parametrů a formátu výstupu.
  2. **Decomposition & Planning:** extrakce logického postupu krok po kroku.
  3. **Parameter Recognition:** identifikace konstant vs. proměnných parametrů napříč instancemi.
  4. **Implementation & Compilation:** kompilace do deterministické CPU funkce (Python / symbolický solver) s validačními pre-podmínkami (*precondition & perturbation validation*).
* **Výsledek:** Při opakovaném dotazu proběhne pouze **embedding lookup + kontrola pre-podmínek + vazba parametrů + nativní běh na CPU**. Přesnost dosahuje úrovně frontier modelů, ale s **16× až 291× nižšími náklady** a nulovou spotřebou GPU tokenů.

---

## 2. Porovnání s vaším nápadem („dynamické Cartridges v RAM“) — 3-vrstvá hierarchie

Váš nápad ukládat opakované uživatelské dovednosti do volné RAM (32 GB -> 64 GB -> 1.5 TB na Multi-Socket CPU Serveru) je **skvělý**, ale v kombinaci s `CPU-ARC` získáme ještě výrazně silnější **3-vrstvou hierarchii paměti a výpočtů**, kde každá vrstva řeší to, v čem je nejlepší:

| Vrstva | Technologie | Kde běží / leží | Kdy se aktivuje | Náklady / Latence |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 0 (Fast Path)** | **CPU-ARC** (`arXiv:2611.09891`) | **Host RAM + CPU** (funguje okamžitě i na `6-Core Legacy AVX1 CPU`!) | Opakované **procedurální, výpočetní, konverzní a automatizační** úlohy (např. výpočty FVE/Modbus/SunSpec, generování HA YAML/Jinja šablon, daňové/právní lhůty, regex/AST transformace) | **~1–10 ms**, 0 GPU VRAM, **16×–291× levnější** |
| **Tier 1 (Knowledge)** | **Cartridges++ / KVTC** (`arXiv:2506.06266`, `2511.01815`) | **Host RAM** (`26.6x` komprimováno) -> `prompt_embeds` | Opakované **znalostní / kontextové** domény (zákony ČR, CVE/MITRE, Home Assistant `services.yaml`, osobní poznámky a projektová dokumentace), kde je třeba přirozená syntéza jazyka | **Nízká** (Prefix Cache hit na `messages[first_user_idx]`) |
| **Tier 2 (Novel Reasoning)** | **124 Orthogonal LoRAs** (Direct-Sum LRU) | **Host RAM** (`--max-cpu-loras 128`) -> **NVIDIA Ampere SM86+ >=16GB VRAM GPU** | Nové, dosud neviděné úlohy nebo **cache miss** z Tier 0 -> při úspěchu a opakování (`hit_count >= 2`) se trace na pozadí zkompiluje do nového **CPU-ARC** záznamu! | **Plná GPU inference** |

---

## 3. Doporučené zakomponování do `cartridge_forge` (budoucí Wave C0 / `arc_cache.py`)

Do našeho `AutoOrchestratorMiddleware` (`src/cartridge_forge/vllm_orchestrator.py`) lze přidat volitelnou předřazenou vrstvu **`CPUARCRouter`** ještě před výběrem LoRA a Cartridges:
1. **RAM Cache Index (`ARCRegistry`):**
   * Drží v RAM vektorové centroidy (`Qwen3-Embed-0.6B` / normalizované embeddingy) + zkompilované sandboxované Python funkce (`restricted exec` / subprocess s `timeout=5s`, bez síťového a zápisového přístupu).
   * Hlídá volnou RAM (`psutil` / `/proc/meminfo`): automaticky se roztahuje při volné RAM (32 GB -> 64 GB -> 1.5 TB) a LRU-eviktuje při tlaku na paměť.
2. **Precondition & Perturbation Gate (kritická bezpečnostní pojistka z článku):**
   * Nestačí jen kosinová podobnost dotazu (`cos >= 0.90`). Každý ARC záznam musí obsahovat **explicitní JSON schéma parametrů a doménové pre-podmínky**. Pokud extrahované parametry nesplňují pre-podmínky, dojde k čistému **cache miss** a dotaz pokračuje do Tier 1/2 (Cartridge + LoRA + vLLM/llama.cpp).
3. **Self-Learning Compilation Loop (na pozadí):**
   * Pokud uživatel položí strukturálně podobnou úlohu opakovaně (`>= 2` výskyty v lokální historii) nebo ji ručně označí, background worker spustí 4-fázovou CPU-ARC kompilaci, otestuje výslednou funkci proti původním trace výstupům (`exact match` / numerická parita) a po úspěšném testu ji zařadí do RAM cache.
   * **Proč je to ideální pro jakýkoliv HW:** I bez dedikovaného GPU má samotný `CPU-ARC` exekuční engine nulové nároky na VRAM a na `6-Core Legacy AVX1 CPU` poběží v milisekundách.
