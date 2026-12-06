# Zhodnocení článku `MeMo: Memory as a Model` (`arXiv:2605.15156`) vs. `Cartridges++ / KVTC`

## 1. Shrnutí přístupu `MeMo` (`arXiv:2605.15156`)
Autoři z NUS, MIT a A*STAR navrhují architekturu **MeMo (Memory as a Model)** pro vkládání doménových znalostí do LLM bez modifikace vah hlavního modelu a bez klasického vektorového RAG indexu:
1. **Offline syntéza dat:** Zmrazený generátor převede cílový korpus dokumentů na strukturovaný dataset *reflexivních otázek a odpovědí (reflection QA)* zachycujících i vztahy napříč dokumenty.
2. **Trénink dedikovaného Memory Modelu (MEM):** Samostatný menší jazykový model (`1.5B–14B` parametrů) je natrénován (continual SFT), aby si celý korpus zapamatoval přímo ve svých vahách.
3. **Vícekrokový dotazovací protokol při inferenci:** Hlavní model (**Executive Model, EM**) rozloží dotaz uživatele na podotázky a vede **vícekolový textový dialog** s Memory Modelem (`MEM`), z jehož textových odpovědí pak složí finální odpověď.

---

## 2. Přímé inženýrské srovnání pro Multi-Socket CPU Server (`60 jader / 1.5 TB RAM`) a `260` domén

| Kritérium | `MeMo` (`arXiv:2605.15156`) | `Cartridges++` + `KVTC` + `CPU-ARC` *(náš přístup)* | Vítěz pro náš systém |
| :--- | :--- | :--- | :---: |
| **Latence na CPU Serveru (`sekvenční generování na CPU`)** | Vyžaduje `2–4` extra generativní kola mezi `EM` a `MEM` (`~300–800` generovaných tokenů navíc = **`+60 až +160 sekund` zpoždění** na každý dotaz!). | `KVTC` dekomprese trvá `< 15 ms` na CPU, prefix se načte dávkově (`dávkový prefill`) a při dalším kole má **0 ms** díky KV slot cache. | **`Cartridges++ / KVTC`** (`>100×` rychlejší) |
| **Škálování na `260` modulárních domén** | `260` samostatných `1.5B–7B` modelů by zabralo `400 GB – 1.8 TB` a nešlo je plynule skládat; jeden monolitický `MEM` zase zničí modularitu a způsobí interferenci. | `260` nezávislých `.kvtc` Cartridges zabírá v komprimovaném stavu **`< 200 MB` RAM** (`26.6×` komprese) a lze je libovolně skládat (`[E_1, E_2]`). | **`Cartridges++ / KVTC`** |
| **Licenční izolace (`CC-BY-NC-SA-4.0`)** | Zapečení `home-assistant.io` / `esphome-docs` do vah `MEM` modelu kontaminuje celý model pro komerční nasazení. | `15` homelab Cartridges je fyzicky oddělených (`personal_homelab_cartridge_only`) — přepínač `--commercial-only` je odpojí v `0.1 ms` s **nulovou kontaminací vah**. | **`Cartridges++ / KVTC`** |
| **Přesnost čísel, registrů a paragrafů (`§`, `SunSpec 40071`, `CVE`)** | Malý `1.5B–3B` parametrický model má tendenci halucinovat přesné číslice registrů a paragrafů uložené čistě ve vahách. | `Cartridges++` (`w_t = 3.0` na numerické/YAML/zákonné entity) + strukturované prefixové kotvy drží exaktní tokenovou reprezentaci. | **`Cartridges++ / KVTC`** |
| **Cross-document syntéza při přípravě dat** | Reflexivní QA syntéza skvěle propojuje fakta roztroušená přes více dokumentů. | Základní `Self-Study` v `Cartridges` těží ze syntetických multi-hop QA párů úplně stejně — a **bez nutnosti živého druhého LLM při inferenci**. | **Kombinace (offline prvek z `MeMo`)** |

---

## 3. Architektonické rozhodnutí (`AD-8`)
1. **Nezařazujeme `MeMo` runtime (druhý `1.5B–14B` Memory Model s vícekolovým dialogem):** Na Multi-Socket CPU Serveru i budoucím vLLM clusteru jsou **`Cartridges++` + `KVTC`** jednoznačně lepší volbou — jsou řádově rychlejší, paměťově úspornější, exaktní na číslech/registrech a zachovávají 100% komerční licenční čistotu.
2. **Přebíráme nejlepší offline myšlenku z `MeMo` (Zero Runtime Overhead):** Do přípravy `Cartridges++` (`swarm_trainer.py`) zařazujeme **reflexivní cross-document QA syntézu (`reflection_qa_pairs`)** inspirovanou `MeMo` — při destilaci každé z `260` doménových Cartridges se kromě entitních kotev (`w_t = 3.0`) generují i strukturované cross-document vazby přímo do Cartridge prefixu/reprezentace, takže získáme výhodu `MeMo` při nulové runtime režii.
