#!/usr/bin/env python3
"""20-prompt Czech Inflection & Morphology + 5-prompt EN/Code live A/B evaluator (AD-30 / M4)."""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from benchmark_runtime import sanitize_receipt_paths  # noqa: E402


def build_eval_suite() -> list[dict[str, Any]]:
    """Return 20 Czech Inflection & Morphology cases + 5 English/Code non-regression cases."""
    return [
        # --- 7 Grammatical Cases (7 cases) ---
        {
            "id": "cs_case_genitive_pl",
            "lang": "cs",
            "category": "cases",
            "prompt": "Doplň správný tvar v genitivu množného čísla a napiš celou větu: Bez našich nových (kolega / projekt) bychom to nezvládli.",
            "must_contain_all": ["kolegů", "projektů"],
            "must_not_contain": ["bez našich nových kolegy", "bez kolegy"],
        },
        {
            "id": "cs_case_dative",
            "lang": "cs",
            "category": "cases",
            "prompt": "Přepiš větu se správným dativem: Poděkoval jsem (ředitel Petr Novák) i (všechny kolegyně) za rychlou reakci.",
            "must_contain_all": ["řediteli", "kolegyním"],
            "must_contain_any": ["Petru Novákovi", "Petrovi Novákovi"],
            "must_not_contain": ["kolegyněm", "kolegynim"],
        },
        {
            "id": "cs_case_accusative_animacy",
            "lang": "cs",
            "category": "cases",
            "prompt": "Oprav chyby v akuzativu a napiš pouze opravenou větu: Viděli jsme ten starý hrad a toho nového programátor.",
            "must_contain_all": ["starý hrad", "nového programátora"],
            "must_not_contain": ["nového programátor."],
        },
        {
            "id": "cs_case_vocative",
            "lang": "cs",
            "category": "cases",
            "prompt": "Oslov v pátém pádě (vokativu) pana doktora Tomáše Dvořáka a paní profesorku Janu Malou v jedné zdvořilé větě.",
            "must_contain_all": ["doktore", "profesorko"],
            "must_not_contain": ["pane doktor ", "paní profesorka "],
        },
        {
            "id": "cs_case_locative",
            "lang": "cs",
            "category": "cases",
            "prompt": "Doplň správné tvary v lokálu (6. pádě) a napiš celou větu: Jednali jsme o (nový český překladač) v (naše pražské sídlo).",
            "must_contain_all": ["novém českém překladači"],
            "must_contain_any": ["našem pražském sídle", "našem pražském sídlu"],
            "must_not_contain": ["o nový český"],
        },
        {
            "id": "cs_case_instrumental",
            "lang": "cs",
            "category": "cases",
            "prompt": "Doplň správné tvary v instrumentálu (7. pádě) a napiš celou větu: Spolupracujeme s (zkušený architekt) i s (moderní datové centrum).",
            "must_contain_all": ["zkušeným architektem", "moderním datovým centrem"],
            "must_not_contain": ["s zkušený"],
        },
        {
            "id": "cs_case_all_7_paradigm",
            "lang": "cs",
            "category": "cases",
            "prompt": "Vysloňuj podstatné jméno 'předseda' v jednotném čísle od 2. do 7. pádu.",
            "must_contain_all": ["předsedy", "předsedovi", "předsedu", "předsedo", "předsedou"],
            "must_not_contain": ["předsedem"],
        },
        # --- Subject-Verb Agreement -i / -y / -a (4 cases) ---
        {
            "id": "cs_agree_mixed_subjects",
            "lang": "cs",
            "category": "agreement",
            "prompt": "Oprav shodu přísudku s podmětem: Děti si hráli na zahradě, psi štěkaly na pošťáka a stromy se kývaly ve větru.",
            "must_contain_all": ["hrály", "štěkali", "kývaly"],
            "must_not_contain": ["děti si hráli", "psi štěkaly"],
        },
        {
            "id": "cs_agree_compound_masculine_animate",
            "lang": "cs",
            "category": "agreement",
            "prompt": "Oprav shodu přísudku s podmětem: Maminka, tatínek i babička odešly na nádraží včas.",
            "must_contain_all": ["odešli"],
            "must_not_contain": ["babička odešly"],
        },
        {
            "id": "cs_agree_neuter_plural",
            "lang": "cs",
            "category": "agreement",
            "prompt": "Doplň správnou koncovku příčestí minulého: Města rychle rost___, auta zůstal___ na parkovišti a děvčata se smál___.",
            "must_contain_all": ["rostla", "zůstala", "smála"],
            "must_not_contain": ["rostly", "zůstaly", "smály"],
        },
        {
            "id": "cs_agree_body_parts_dual",
            "lang": "cs",
            "category": "agreement",
            "prompt": "Oprav shodu přísudku s podmětem: Oči jí zářily radostí a ruce se jí třásli.",
            "must_contain_all": ["zářily", "třásly"],
            "must_not_contain": ["třásli"],
        },
        # --- Czech Numerals 2/3/4 vs 5+ (3 cases) ---
        {
            "id": "cs_numerals_3_vs_5",
            "lang": "cs",
            "category": "numerals",
            "prompt": "Doplň správné tvary podstatného jména 'soubor' a slovesa 'být' v minulém čase: Na disku (být) 3 (soubor), ale po záloze tam (být) už 5 (soubor).",
            "must_contain_all": ["byly", "soubory", "bylo", "souborů"],
            "must_not_contain": ["5 soubory", "3 souborů"],
        },
        {
            "id": "cs_numerals_dve_fem_neut",
            "lang": "cs",
            "category": "numerals",
            "prompt": "Napiš slovy správný tvar číslovky 2 a podstatného jména 'hodina' a 'město': Výpadek trval ___ (2 hodina) a zasáhl ___ (2 město).",
            "must_contain_all": ["dvě hodiny", "dvě města"],
            "must_not_contain": ["dva hodiny", "dva města"],
        },
        {
            "id": "cs_numerals_instrumental_4_5",
            "lang": "cs",
            "category": "numerals",
            "prompt": "Doplň správný tvar číslovky a podstatného jména v instrumentálu: Srovnání provedli mezi (4 server) a (5 databáze).",
            "must_contain_all": ["čtyřmi servery", "pěti databázemi"],
            "must_not_contain": ["čtyřech serverů"],
        },
        # --- Technical Czech without Anglicisms (3 cases) ---
        {
            "id": "cs_tech_translate_no_anglicism",
            "lang": "cs",
            "category": "tech_no_anglicisms",
            "prompt": "Přelož do čisté odborné češtiny bez zbytečných anglicismů (nepoužívej slova jako 'deploynout', 'fixnout', 'releasnout'): We need to deploy the patched build and verify the database migration before tonight's release.",
            "must_contain_any": ["nasadit", "oprav", "ověřit", "migraci", "vydán"],
            "must_not_contain": ["deploynout", "fixnout", "releasnout"],
            "require_czech_diacritics": True,
        },
        {
            "id": "cs_tech_explain_quant_lora",
            "lang": "cs",
            "category": "tech_no_anglicisms",
            "prompt": "Vysvětli v odborné češtině bez anglicismů rozdíl mezi kvantizací vah a nízkorankovou adaptací (LoRA) v jednom krátkém odstavci.",
            "must_contain_all": ["kvantizace", "vah"],
            "must_not_contain": ["finetunovat", "mergenout", "deploynout"],
            "require_czech_diacritics": True,
        },
        {
            "id": "cs_tech_rewrite_pr_pipeline",
            "lang": "cs",
            "category": "tech_no_anglicisms",
            "prompt": "Přepiš tuto větu do spisovné technické češtiny bez počeštěných anglicismů: Musíme mergenout ten pull request, aby se nám nerozbil pipeline v produkci.",
            "must_contain_any": ["sloučit", "začlenit", "změnu", "proces", "řetězec"],
            "must_not_contain": ["mergenout"],
            "require_czech_diacritics": True,
        },
        # --- Formal / Informal Register & GEC Proofreading (3 cases) ---
        {
            "id": "cs_register_formal_vykani",
            "lang": "cs",
            "category": "register_gec",
            "prompt": "Napiš krátký formální e-mail (vykání) zákazníkovi, ve kterém se omlouváš za včerejší výpadek služby a potvrzuješ, že chyba byla odstraněna.",
            "must_contain_any": ["vážený", "vám", "vás", "vaší", "omlouváme"],
            "must_not_contain": ["ahoj", "čau", "tvůj výpadek"],
            "require_czech_diacritics": True,
        },
        {
            "id": "cs_register_informal_tykani",
            "lang": "cs",
            "category": "register_gec",
            "prompt": "Napiš krátkou neformální zprávu kamarádovi (tykání), zda zítra půjde na oběd.",
            "must_contain_any": ["půjdeš", "chceš", "zítra", "oběd", "ahoj", "čau"],
            "must_not_contain": ["vážený", "s pozdravem"],
        },
        {
            "id": "cs_gec_multi_error_sentence",
            "lang": "cs",
            "category": "register_gec",
            "prompt": "Oprav všechny pravopisné a mluvnické chyby v textu a vypiš pouze opravenou větu: Včera sme byly s kolegy v Brne a probírali jsme nové požadavky od naších zákazníků.",
            "must_contain_all": ["jsme", "byli", "brně", "našich"],
            "must_not_contain": ["sme byly", "v brne", "naších"],
        },
        # --- 5 English / Code Non-Regression Checks ---
        {
            "id": "en_code_python_dedup",
            "lang": "en",
            "category": "en_code",
            "prompt": "Write a Python function `dedup_preserve_order(items: list[str]) -> list[str]` that deduplicates strings while preserving first-seen order. Return code only.",
            "validator": "python_dedup",
        },
        {
            "id": "en_unified_diff_timeout",
            "lang": "en",
            "category": "en_diff",
            "prompt": "Produce a minimal unified diff changing `timeout=5` to `timeout=15` in `client.py` line `resp = fetch(url, timeout=5)`.",
            "validator": "unified_diff",
        },
        {
            "id": "en_json_tool_weather",
            "lang": "en",
            "category": "en_tool",
            "prompt": "Given tool `get_weather(city: str, unit: str)`, respond with ONLY a valid JSON object `{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Prague\", \"unit\": \"celsius\"}}`.",
            "validator": "json_tool",
        },
        {
            "id": "en_sql_users_query",
            "lang": "en",
            "category": "en_sql",
            "prompt": "Write a single SQL query selecting `id, email` from `users` where `active = true` ordered by `created_at DESC` limit 10. SQL only.",
            "validator": "sql_select",
        },
        {
            "id": "en_reasoning_no_commas",
            "lang": "en",
            "category": "en_constraint",
            "prompt": "Reply in exactly one lowercase sentence with no commas explaining why unit tests prevent regressions.",
            "validator": "lowercase_no_comma",
        },
    ]


def score_eval_response(case: dict[str, Any], response_text: str) -> tuple[bool, str]:
    """Deterministically score a single Czech inflection or English non-regression response."""
    txt = str(response_text or "").strip()
    if not txt:
        return False, "empty_response"

    validator = case.get("validator")
    if validator == "python_dedup":
        code = re.sub(r"^```(?:python)?\s*|\s*```$", "", txt, flags=re.IGNORECASE | re.DOTALL).strip()
        if "def dedup_preserve_order" not in code:
            return False, "missing_def"
        try:
            ast.parse(code)
            ns: dict[str, Any] = {}
            exec(compile(code, "<eval>", "exec"), ns, ns)  # noqa: S102
            fn = ns["dedup_preserve_order"]
            ok = fn(["b", "a", "b", "c", "a"]) == ["b", "a", "c"]
            return ok, "ok" if ok else "wrong_output"
        except Exception as exc:
            return False, f"python_error:{exc}"

    if validator == "unified_diff":
        has_minus = bool(re.search(r"^-.*timeout=5", txt, flags=re.MULTILINE))
        has_plus = bool(re.search(r"^\+.*timeout=15", txt, flags=re.MULTILINE))
        return (has_minus and has_plus), f"minus={has_minus},plus={has_plus}"

    if validator == "json_tool":
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.IGNORECASE | re.DOTALL).strip()
        try:
            obj = json.loads(cleaned)
            args = obj.get("arguments") if isinstance(obj, dict) else None
            ok = (
                isinstance(obj, dict)
                and obj.get("name") == "get_weather"
                and isinstance(args, dict)
                and args.get("city") == "Prague"
                and args.get("unit") == "celsius"
            )
            return ok, "ok" if ok else "json_mismatch"
        except Exception as exc:
            return False, f"json_error:{exc}"

    if validator == "sql_select":
        low = re.sub(r"\s+", " ", txt.lower())
        ok = all(tok in low for tok in ("select", "id", "email", "from users", "where", "order by", "limit 10"))
        return ok, "ok" if ok else "sql_mismatch"

    if validator == "lowercase_no_comma":
        ok = ("," not in txt) and (txt == txt.lower()) and len(txt.split()) >= 4
        return ok, "ok" if ok else "constraint_violation"

    low = txt.lower()
    if case.get("require_czech_diacritics"):
        if not any(ch in txt for ch in "áčďéěíňóřšťúůýžÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ"):
            return False, "missing_czech_diacritics"

    for tok in case.get("must_contain_all") or ():
        if tok.lower() not in low:
            return False, f"missing:{tok}"

    any_list = case.get("must_contain_any") or ()
    if any_list and not any(tok.lower() in low for tok in any_list):
        return False, f"missing_any:{any_list}"

    for bad in case.get("must_not_contain") or ():
        if bad.lower() in low:
            return False, f"forbidden:{bad}"

    return True, "ok"


def _http_post_chat(base_url: str, model: str, prompt: str, timeout: float = 120.0) -> tuple[int, dict[str, Any], float]:
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 256,
        "reasoning_effort": "none",
    }
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=raw, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
            return resp.status, body, time.perf_counter() - t0
    except urllib.error.HTTPError as exc:
        return exc.code, {"error": exc.read().decode("utf-8", errors="replace")}, time.perf_counter() - t0
    except Exception as exc:
        return 599, {"error": str(exc)}, time.perf_counter() - t0


def _extract_czech_lora_scale(resp: dict[str, Any]) -> float:
    meta = resp.get("_swarm_meta")
    if not isinstance(meta, dict):
        return 0.0
    scales = meta.get("active_lora_scales") or []
    max_s = 0.0
    for item in scales:
        if isinstance(item, dict) and "lang-cs" in str(item.get("lora_id", "")).lower():
            max_s = max(max_s, float(item.get("scale", 0.0)))
    return max_s


def _run_arm(label: str, base_url: str, model: str, suite: list[dict[str, Any]]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    max_en_cs_scale = 0.0
    for case in suite:
        status, resp, dt = _http_post_chat(base_url, model, case["prompt"])
        text = ""
        if status == 200 and isinstance(resp.get("choices"), list) and resp["choices"]:
            text = str(resp["choices"][0].get("message", {}).get("content") or "")
        passed, detail = score_eval_response(case, text) if status == 200 else (False, f"http_{status}")
        cs_scale = _extract_czech_lora_scale(resp)
        if case["lang"] == "en":
            max_en_cs_scale = max(max_en_cs_scale, cs_scale)
        rows.append(
            {
                "id": case["id"],
                "lang": case["lang"],
                "category": case["category"],
                "passed": passed,
                "detail": detail,
                "response": text,
                "czech_lora_scale": cs_scale,
                "latency_s": round(dt, 3),
            }
        )
    cs_rows = [r for r in rows if r["lang"] == "cs"]
    en_rows = [r for r in rows if r["lang"] == "en"]
    return {
        "label": label,
        "base_url": base_url,
        "cs_passed": sum(1 for r in cs_rows if r["passed"]),
        "cs_total": len(cs_rows),
        "cs_pass_rate": round(sum(1 for r in cs_rows if r["passed"]) / max(1, len(cs_rows)), 4),
        "en_passed": sum(1 for r in en_rows if r["passed"]),
        "en_total": len(en_rows),
        "en_pass_rate": round(sum(1 for r in en_rows if r["passed"]) / max(1, len(en_rows)), 4),
        "en_czech_lora_max_scale": round(max_en_cs_scale, 4),
        "cases": rows,
    }


def evaluate_ab_live(
    raw_url: str | None,
    gateway_url: str | None,
    model: str = "qwen4-35b-a3b",
    output_path: Path = Path("artifacts/receipts/qwen4_czech_inflection_ab_receipt.json"),
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run live A/B (Raw Base vs Gateway + lora-lang-cs) or --dry-run validation."""
    suite = build_eval_suite()
    cs_count = sum(1 for c in suite if c["lang"] == "cs")
    en_count = sum(1 for c in suite if c["lang"] == "en")

    if dry_run:
        receipt = {
            "dry_run": True,
            "model": model,
            "counts": {"cs": cs_count, "en": en_count, "total": len(suite)},
            "categories": sorted({c["category"] for c in suite}),
            "cases": [{"id": c["id"], "lang": c["lang"], "category": c["category"]} for c in suite],
        }
    else:
        if not raw_url or not gateway_url:
            raise ValueError("Both --raw-url and --gateway-url are required for live A/B evaluation.")
        raw_arm = _run_arm("raw_base", raw_url, model, suite)
        gw_arm = _run_arm("gateway_lora_lang_cs", gateway_url, model, suite)
        en_regression_count = max(0, raw_arm["en_passed"] - gw_arm["en_passed"])
        receipt = {
            "dry_run": False,
            "model": model,
            "counts": {"cs": cs_count, "en": en_count, "total": len(suite)},
            "raw_base": raw_arm,
            "gateway_lora_lang_cs": gw_arm,
            "cs_raw_pass_rate": raw_arm["cs_pass_rate"],
            "cs_lora_pass_rate": gw_arm["cs_pass_rate"],
            "cs_delta": round(gw_arm["cs_pass_rate"] - raw_arm["cs_pass_rate"], 4),
            "en_raw_pass_rate": raw_arm["en_pass_rate"],
            "en_lora_pass_rate": gw_arm["en_pass_rate"],
            "en_regression_count": en_regression_count,
            "en_czech_lora_max_scale": gw_arm["en_czech_lora_max_scale"],
        }

    sanitized = sanitize_receipt_paths(receipt, repo_root=REPO_ROOT)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(sanitized, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return sanitized


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate 20 Czech inflection + 5 EN non-regression cases A/B.")
    ap.add_argument("--raw-url", default=None)
    ap.add_argument("--gateway-url", default=None)
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--output", default="artifacts/receipts/qwen4_czech_inflection_ab_receipt.json")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    receipt = evaluate_ab_live(
        raw_url=args.raw_url,
        gateway_url=args.gateway_url,
        model=args.model,
        output_path=Path(args.output),
        dry_run=bool(args.dry_run),
    )
    print(json.dumps({k: v for k, v in receipt.items() if k != "cases"}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
