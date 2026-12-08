#!/usr/bin/env python3
"""Build commercial-clean Czech Inflection & Morphology SFT + GEC + 15% EN replay ChatML corpus (AD-29 / M1)."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import random
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any, Iterator

import pyarrow.parquet as pq

REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from cartridge_forge.trajectory_ir import COMMERCIAL_LICENSE_ALLOWLIST

_BANNED_DATASET_TOKENS: tuple[str, ...] = (
    "akces_gec",
    "czechproductreviewsentimentclassification",
)
_DISALLOWED_LICENSE_TOKENS: tuple[str, ...] = (
    "-nc",
    "nc-",
    "non-commercial",
    "noncommercial",
    "gpl",
    "agpl",
    "lgpl",
    "proprietary",
)
_CZECH_DIACRITIC_CHARS: frozenset[str] = frozenset("áčďéěíňóřšťúůýžÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ")
_STRIP_DIACRITIC_MAP: dict[str, str] = {
    "á": "a", "č": "c", "ď": "d", "é": "e", "ě": "e", "í": "i", "ň": "n",
    "ó": "o", "ř": "r", "š": "s", "ť": "t", "ú": "u", "ů": "u", "ý": "y", "ž": "z",
    "Á": "A", "Č": "C", "Ď": "D", "É": "E", "Ě": "E", "Í": "I", "Ň": "N",
    "Ó": "O", "Ř": "R", "Š": "S", "Ť": "T", "Ú": "U", "Ů": "U", "Ý": "Y", "Ž": "Z",
}

_GEC_PROMPTS: tuple[str, ...] = (
    "Oprav gramatiku a skloňování v následujícím textu:",
    "Oprav pravopisné, pádové a mluvnické chyby v této české větě (vypiš pouze opravený text):",
    "Uprav následující text do spisovné češtiny se správnou shodou podmětu s přísudkem a diakritikou:",
)

_AGREEMENT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bpřišli\b"), "přišly"),
    (re.compile(r"\bpřišly\b"), "přišli"),
    (re.compile(r"\bviděli\b"), "viděly"),
    (re.compile(r"\bviděly\b"), "viděli"),
    (re.compile(r"\bbyli\b"), "byly"),
    (re.compile(r"\bbyly\b"), "byli"),
    (re.compile(r"\bměli\b"), "měly"),
    (re.compile(r"\bměly\b"), "měli"),
    (re.compile(r"\bmohli\b"), "mohly"),
    (re.compile(r"\bmohly\b"), "mohli"),
    (re.compile(r"\bchtěli\b"), "chtěly"),
    (re.compile(r"\bchtěly\b"), "chtěli"),
    (re.compile(r"\břešili\b"), "řešily"),
    (re.compile(r"\břešily\b"), "řešili"),
    (re.compile(r"\bjsme\b"), "sme"),
    (re.compile(r"\b([a-záčďéěíňóřšťúůýž]{3,})li\b"), r"\1ly"),
    (re.compile(r"\b([a-záčďéěíňóřšťúůýž]{3,})ly\b"), r"\1li"),
    (re.compile(r"\b([a-záčďéěíňóřšťúůýž]{3,})la\b"), r"\1ly"),
)

_CASE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b([a-záčďéěíňóřšťúůýž]{3,})ého\b"), r"\1ý"),
    (re.compile(r"\b([a-záčďéěíňóřšťúůýž]{3,})ému\b"), r"\1ým"),
    (re.compile(r"\b([a-záčďéěíňóřšťúůýž]{3,})ými\b"), r"\1ým"),
    (re.compile(r"\b([a-záčďéěíňóřšťúůýž]{3,})ých\b"), r"\1ý"),
    (re.compile(r"\b([a-záčďéěíňóřšťúůýž]{3,})ům\b"), r"\1ech"),
    (re.compile(r"\bkolegy\b"), "kolegů"),
    (re.compile(r"\bměsta\b"), "městu"),
    (re.compile(r"\btři\b"), "třech"),
    (re.compile(r"\bdvě\b"), "dva"),
)


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", str(text or "")).strip()


def verify_commercial_clean_source(entry: dict[str, Any]) -> bool:
    """Fail-closed license and blocklist verification (0 NC/GPL/eval_only)."""
    ds_id = str(entry.get("id") or entry.get("manifest_key") or entry.get("local_path") or "").strip()
    ds_low = ds_id.lower()
    for banned in _BANNED_DATASET_TOKENS:
        if banned in ds_low:
            raise ValueError(f"Banned non-commercial/quarantined Czech dataset rejected: '{ds_id}'")

    role = str(entry.get("role", "")).strip().lower()
    scope = str(entry.get("scope", "")).strip().lower()
    if role == "eval_only" or scope.startswith(("eval_only", "personal_homelab")):
        raise ValueError(f"Dataset '{ds_id}' has disallowed role/scope '{role or scope}'.")

    lic = str(entry.get("license", "")).strip().lower()
    if not lic:
        raise ValueError(f"Dataset '{ds_id}' is missing a license tag (fail-closed).")
    if any(tok in lic for tok in _DISALLOWED_LICENSE_TOKENS):
        raise ValueError(f"Dataset '{ds_id}' has disallowed NC/GPL license '{lic}'.")
    if lic not in COMMERCIAL_LICENSE_ALLOWLIST:
        raise ValueError(f"Dataset '{ds_id}' license '{lic}' is not in COMMERCIAL_LICENSE_ALLOWLIST.")
    return True


def perturb_czech_inflection(text: str, rng: random.Random) -> str:
    """Programmatically corrupt Czech case endings, -i/-y/-a agreement, and diacritics."""
    clean = _nfc(text)
    if not clean:
        return clean

    out = clean
    applied = False

    # 1. Subject-verb agreement / past participle -i/-y/-a swaps
    agree_cands = [pat for pat in _AGREEMENT_PATTERNS if pat[0].search(out)]
    if agree_cands:
        rng.shuffle(agree_cands)
        for rx, repl in agree_cands[:2]:
            new_out = rx.sub(repl, out, count=1)
            if new_out != out:
                out = new_out
                applied = True

    # 2. Case ending mutations
    case_cands = [pat for pat in _CASE_PATTERNS if pat[0].search(out)]
    if case_cands:
        rng.shuffle(case_cands)
        for rx, repl in case_cands[:2]:
            new_out = rx.sub(repl, out, count=1)
            if new_out != out:
                out = new_out
                applied = True

    # 3. Diacritic drops / i-y swaps on 15-30% of accented positions (guaranteed fallback)
    chars = list(out)
    diacritic_positions = [i for i, ch in enumerate(chars) if ch in _STRIP_DIACRITIC_MAP]
    if diacritic_positions and (not applied or rng.random() < 0.75):
        n_mut = max(1, min(len(diacritic_positions), round(len(diacritic_positions) * rng.uniform(0.15, 0.35))))
        for pos in rng.sample(diacritic_positions, k=n_mut):
            chars[pos] = _STRIP_DIACRITIC_MAP[chars[pos]]
        out = "".join(chars)
        applied = out != clean

    # 4. Fallback i/y mutation if text had ASCII-only Czech tokens
    if not applied and "i" in out:
        out = out.replace("i", "y", 1)

    return _nfc(out)


def make_synthetic_gec_pair(
    clean_text: str,
    rng: random.Random,
    source_id: str = "synthetic_gec",
) -> dict[str, Any] | None:
    """Create a synthetic Czech GEC ChatML example from a clean standard Czech sentence/paragraph."""
    clean = _nfc(clean_text)
    if len(clean) < 25 or len(clean) > 1200:
        return None
    if not any(ch in _CZECH_DIACRITIC_CHARS for ch in clean):
        return None
    perturbed = perturb_czech_inflection(clean, rng)
    if not perturbed or perturbed == clean:
        return None
    instruction = rng.choice(_GEC_PROMPTS)
    return {
        "messages": [
            {"role": "user", "content": f"{instruction}\n{perturbed}"},
            {"role": "assistant", "content": clean},
        ],
        "bucket": "gec_synthetic",
        "lang": "cs",
        "source": source_id,
    }


def _make_chat_row(
    user_text: str,
    assistant_text: str,
    bucket: str,
    lang: str,
    source: str,
) -> dict[str, Any] | None:
    u = _nfc(user_text)
    a = _nfc(assistant_text)
    if len(u) < 4 or len(a) < 2:
        return None
    if len(u) + len(a) > 5200:
        u = u[:3600].rstrip()
        a = a[:1600].rstrip()
    return {
        "messages": [
            {"role": "user", "content": u},
            {"role": "assistant", "content": a},
        ],
        "bucket": bucket,
        "lang": lang,
        "source": source,
    }


def _iter_jsonl_rows(path: Path, limit: int) -> Iterator[dict[str, Any]]:
    if not path.is_file():
        return
    opener = gzip.open if path.suffix == ".gz" else open
    count = 0
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                yield obj
                count += 1
                if count >= limit:
                    return


def _resolve_local_path(raw_path: str, datasets_root: Path) -> Path:
    p = Path(raw_path)
    if p.exists():
        return p
    if raw_path.startswith("datasets/"):
        rel = raw_path[len("datasets/") :]
        cand = datasets_root / rel
        if cand.exists():
            return cand
    return datasets_root / raw_path


def _load_czech_cited_summarization(path: Path, limit: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for fname in ("validation.jsonl", "train.jsonl"):
        fp = path / fname
        for obj in _iter_jsonl_rows(fp, limit=max(0, limit - len(out))):
            row = _make_chat_row(
                str(obj.get("prompt") or ""),
                str(obj.get("response") or ""),
                bucket="cs_sft",
                lang="cs",
                source="BUT-FIT/CzechCitedSummarization",
            )
            if row is not None:
                out.append(row)
        if len(out) >= limit:
            break
    return out


def _load_cus_qa(path: Path, limit: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for cand in sorted(path.glob("json/*_CZ_*.jsonl")):
        for obj in _iter_jsonl_rows(cand, limit=max(0, limit - len(out))):
            q = str(obj.get("question_orig") or "").strip()
            a = str(obj.get("answer_orig") or "").strip()
            row = _make_chat_row(q, a, bucket="cs_qa_grammar", lang="cs", source="ufal/cus-qa")
            if row is not None:
                out.append(row)
        if len(out) >= limit:
            break
    return out


def _load_cs_naturalquestions(path: Path, limit: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for fp in sorted(path.glob("*.jsonl")):
        for obj in _iter_jsonl_rows(fp, limit=max(0, limit - len(out))):
            q = str(obj.get("question") or "").strip()
            answers = obj.get("answers") or []
            ans = str(answers[0]).strip() if isinstance(answers, list) and answers else str(answers or "").strip()
            if q and not q.endswith("?"):
                q = q + "?"
            row = _make_chat_row(q, ans, bucket="cs_qa_grammar", lang="cs", source="CZLC/cs_naturalquestions")
            if row is not None:
                out.append(row)
        if len(out) >= limit:
            break
    return out


def _load_cermat(path: Path, ds_id: str, limit: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for fp in sorted(path.glob("*.jsonl")):
        for obj in _iter_jsonl_rows(fp, limit=max(0, limit - len(out))):
            ctx = str(obj.get("context") or "").strip()
            query = str(obj.get("query") or "").strip()
            choices = obj.get("choices")
            answers = obj.get("answers")
            gold = obj.get("gold")

            prompt_parts = [p for p in (f"Výchozí text:\n{ctx}" if ctx else "", query) if p]
            ans_text = ""
            if isinstance(choices, list) and choices:
                labels = ["A", "B", "C", "D", "E", "F"]
                formatted = [f"{labels[i] if i < len(labels) else i}) {c}" for i, c in enumerate(choices)]
                prompt_parts.append("Možnosti:\n" + "\n".join(formatted))
                try:
                    g_idx = int(gold)
                    if 0 <= g_idx < len(choices):
                        ans_text = f"{labels[g_idx]}) {choices[g_idx]}"
                except (TypeError, ValueError):
                    pass
            elif isinstance(answers, list) and answers:
                ans_text = "; ".join(str(x).strip() for x in answers if str(x).strip())

            row = _make_chat_row("\n\n".join(prompt_parts), ans_text, bucket="cs_qa_grammar", lang="cs", source=ds_id)
            if row is not None:
                out.append(row)
        if len(out) >= limit:
            break
    return out


def _load_csfever_nli(path: Path, limit: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    label_map = {
        "SUPPORTS": "Podporováno (výchozí kontext tvrzení potvrzuje).",
        "REFUTES": "Vyvráceno (výchozí kontext je s tvrzením v rozporu).",
        "NOT ENOUGH INFO": "Nedostatek informací (z kontextu nelze tvrzení ověřit).",
    }
    for fp in sorted((path / "data").glob("*.jsonl")):
        for obj in _iter_jsonl_rows(fp, limit=max(0, limit - len(out))):
            query = str(obj.get("query") or "").strip()
            ctx = str(obj.get("context") or "").strip()
            lbl = str(obj.get("label") or "").strip().upper()
            ans = label_map.get(lbl)
            if not (query and ctx and ans):
                continue
            prompt = f"Ověř pravdivost následujícího tvrzení na základě kontextu.\n\nKontext: {ctx[:1800]}\nTvrzení: {query}"
            row = _make_chat_row(prompt, ans, bucket="cs_qa_grammar", lang="cs", source="ctu-aic/csfever_nli")
            if row is not None:
                out.append(row)
        if len(out) >= limit:
            break
    return out


def _load_aya_cs(path: Path, limit: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for fp in sorted(path.rglob("*.parquet")):
        pf = pq.ParquetFile(fp)
        cols = set(pf.schema_arrow.names)
        if not {"inputs", "targets"}.issubset(cols):
            continue
        read_cols = [c for c in ("inputs", "targets", "language_code", "language") if c in cols]
        tbl = pf.read(columns=read_cols)
        for rec in tbl.to_pylist():
            lc = str(rec.get("language_code") or "").lower()
            ln = str(rec.get("language") or "").lower()
            if lc in {"ces", "cs"} or "czech" in ln:
                row = _make_chat_row(str(rec.get("inputs") or ""), str(rec.get("targets") or ""), "cs_sft", "cs", "CohereLabs/aya_dataset")
                if row is not None:
                    out.append(row)
                    if len(out) >= limit:
                        return out
    return out


def _load_oasst2_cs(path: Path, limit: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    trees_fp = path / "2023-11-05_oasst2_all.trees.jsonl.gz"
    if not trees_fp.is_file():
        return out
    with gzip.open(trees_fp, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if '"cs"' not in line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            prompt = obj.get("prompt") or {}
            if prompt.get("lang") != "cs":
                continue
            u_txt = str(prompt.get("text") or "").strip()
            for rep in prompt.get("replies") or []:
                if isinstance(rep, dict) and rep.get("lang") == "cs" and not rep.get("deleted"):
                    a_txt = str(rep.get("text") or "").strip()
                    row = _make_chat_row(u_txt, a_txt, "cs_sft", "cs", "OpenAssistant/oasst2")
                    if row is not None:
                        out.append(row)
                        if len(out) >= limit:
                            return out
    return out


def _load_but_lcc_instruct(path: Path, limit: int) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for fp in sorted(path.rglob("*.jsonl")):
        for obj in _iter_jsonl_rows(fp, limit=max(0, limit - len(out))):
            msgs = obj.get("messages")
            if isinstance(msgs, list) and len(msgs) >= 2:
                row = _make_chat_row(
                    str(msgs[0].get("content") or ""),
                    str(msgs[1].get("content") or ""),
                    "cs_sft",
                    "cs",
                    "BUT-FIT/BUT-LCC-Instruct",
                )
            else:
                row = _make_chat_row(
                    str(obj.get("instruction") or obj.get("prompt") or ""),
                    str(obj.get("output") or obj.get("response") or ""),
                    "cs_sft",
                    "cs",
                    "BUT-FIT/BUT-LCC-Instruct",
                )
            if row is not None:
                out.append(row)
        if len(out) >= limit:
            break
    return out


def _load_wikipedia_cs(path: Path, sft_limit: int, prose_limit: int) -> tuple[list[dict[str, Any]], list[str]]:
    sft_out: list[dict[str, Any]] = []
    prose_out: list[str] = []
    cs_dir = path / "20231101.cs"
    if not cs_dir.is_dir():
        return sft_out, prose_out
    for fp in sorted(cs_dir.glob("*.parquet")):
        pf = pq.ParquetFile(fp)
        for rg_idx in range(pf.num_row_groups):
            rows = pf.read_row_group(rg_idx, columns=["title", "text"]).to_pylist()
            for r in rows:
                title = str(r.get("title") or "").strip()
                text = str(r.get("text") or "").strip()
                if not title or len(text) < 120:
                    continue
                intro = text.split("\n\n")[0].strip()
                if len(sft_out) < sft_limit and 80 <= len(intro) <= 1400:
                    row = _make_chat_row(
                        f"Stručně a spisovně vysvětli v češtině pojem: {title}",
                        intro,
                        bucket="cs_sft",
                        lang="cs",
                        source="wikimedia/wikipedia",
                    )
                    if row is not None:
                        sft_out.append(row)
                if len(prose_out) < prose_limit:
                    for sent in re.split(r"(?<=[.!?])\s+", intro):
                        sent = sent.strip()
                        if 40 <= len(sent) <= 450:
                            prose_out.append(sent)
                            if len(prose_out) >= prose_limit:
                                break
            if len(sft_out) >= sft_limit and len(prose_out) >= prose_limit:
                return sft_out, prose_out
    return sft_out, prose_out


def _load_czech_news_sentences(path: Path, limit: int) -> list[str]:
    sentences: list[str] = []
    for fp in sorted((path / "data").glob("train-*.parquet")):
        pf = pq.ParquetFile(fp)
        for rg_idx in range(pf.num_row_groups):
            rows = pf.read_row_group(rg_idx, columns=["brief", "content"]).to_pylist()
            for r in rows:
                txt = str(r.get("brief") or "").strip() or str(r.get("content") or "").strip()[:500]
                for sent in re.split(r"(?<=[.!?])\s+", txt):
                    sent = sent.strip()
                    if 40 <= len(sent) <= 420 and any(ch in _CZECH_DIACRITIC_CHARS for ch in sent):
                        sentences.append(sent)
                        if len(sentences) >= limit:
                            return sentences
    return sentences


def _load_mu_nlpc_sentences(path: Path, limit: int) -> list[str]:
    sentences: list[str] = []
    clean_dir = path / "clean"
    if not clean_dir.is_dir():
        return sentences
    for root, _, files in os.walk(clean_dir):
        for fn in sorted(files):
            if not fn.endswith(".txt"):
                continue
            txt = (Path(root) / fn).read_text(encoding="utf-8", errors="replace")
            for sent in re.split(r"(?<=[.!?])\s+", txt[:1200]):
                sent = sent.strip()
                if 40 <= len(sent) <= 420 and any(ch in _CZECH_DIACRITIC_CHARS for ch in sent):
                    sentences.append(sent)
                    if len(sentences) >= limit:
                        return sentences
    return sentences


def _load_en_replay_rows(datasets_root: Path, limit: int) -> list[dict[str, Any]]:
    """Load real EN coding, diff, and tool-calling replay samples from local commercial-clean corpora."""
    out: list[dict[str, Any]] = []
    hf_root = datasets_root / "huggingface"
    if not hf_root.is_dir():
        return out

    per_src = max(1, (limit // 4) + 20)

    # 1. Team-ACE/ToolACE (apache-2.0) — streaming array parse up to per_src items
    toolace_fp = hf_root / "Team-ACE__ToolACE" / "data.json"
    if toolace_fp.is_file():
        verify_commercial_clean_source({"id": "Team-ACE/ToolACE", "license": "apache-2.0"})
        with open(toolace_fp, "r", encoding="utf-8", errors="replace") as fh:
            buf = fh.read(max(4_000_000, per_src * 4000))
        dec = json.JSONDecoder()
        pos = buf.find("{")
        cnt = 0
        while pos != -1 and cnt < per_src and len(out) < limit:
            try:
                obj, end = dec.raw_decode(buf, pos)
            except json.JSONDecodeError:
                break
            convs = obj.get("conversations") or []
            sys_txt = str(obj.get("system") or "").strip()
            if len(convs) >= 2 and convs[0].get("from") == "user" and convs[1].get("from") == "assistant":
                u_val = str(convs[0].get("value") or "").strip()
                if sys_txt:
                    u_val = f"{sys_txt[:1000]}\n\n{u_val}"
                row = _make_chat_row(u_val, str(convs[1].get("value") or ""), "en_replay", "en", "Team-ACE/ToolACE")
                if row is not None:
                    out.append(row)
                    cnt += 1
            pos = buf.find("{", end)

    # 2. SWE-bench/SWE-smith (mit) — unified diff patches
    swe_dir = hf_root / "SWE-bench__SWE-smith" / "data"
    if swe_dir.is_dir() and len(out) < limit:
        verify_commercial_clean_source({"id": "SWE-bench/SWE-smith", "license": "mit"})
        cnt = 0
        for fp in sorted(swe_dir.glob("*.parquet")):
            pf = pq.ParquetFile(fp)
            rows = pf.read_row_group(0, columns=["problem_statement", "patch"]).to_pylist()
            for r in rows:
                ps = str(r.get("problem_statement") or "").strip()
                patch = str(r.get("patch") or "").strip()
                if ps and patch:
                    row = _make_chat_row(
                        f"Fix the following issue and output a unified diff patch:\n\n{ps[:2000]}",
                        patch[:2200],
                        "en_replay",
                        "en",
                        "SWE-bench/SWE-smith",
                    )
                    if row is not None:
                        out.append(row)
                        cnt += 1
                        if cnt >= per_src or len(out) >= limit:
                            break
            if cnt >= per_src or len(out) >= limit:
                break

    # 3. cassanof/CodeEditSearch (mit) — search/diff edits
    ces_dir = hf_root / "cassanof__CodeEditSearch"
    if ces_dir.is_dir() and len(out) < limit:
        verify_commercial_clean_source({"id": "cassanof/CodeEditSearch", "license": "mit"})
        cnt = 0
        for fp in sorted(ces_dir.rglob("*.parquet")):
            pf = pq.ParquetFile(fp)
            cols = set(pf.schema_arrow.names)
            if not {"instruction", "before", "diff"}.issubset(cols):
                continue
            rows = pf.read_row_group(0, columns=["instruction", "before", "diff"]).to_pylist()
            for r in rows:
                inst = str(r.get("instruction") or "").strip()
                before = str(r.get("before") or "").strip()
                diff = str(r.get("diff") or "").strip()
                if inst and before and diff:
                    row = _make_chat_row(
                        f"{inst}\n\n```code\n{before[:1800]}\n```",
                        f"```diff\n{diff[:1800]}\n```",
                        "en_replay",
                        "en",
                        "cassanof/CodeEditSearch",
                    )
                    if row is not None:
                        out.append(row)
                        cnt += 1
                        if cnt >= per_src or len(out) >= limit:
                            break
            if cnt >= per_src or len(out) >= limit:
                break

    # 4. NousResearch/Hermes-3-Dataset (apache-2.0) & CodeFeedback (apache-2.0)
    hermes_fp = hf_root / "NousResearch__Hermes-3-Dataset" / "hermes-3-dataset.jsonl"
    if hermes_fp.is_file() and len(out) < limit:
        verify_commercial_clean_source({"id": "NousResearch/Hermes-3-Dataset", "license": "apache-2.0"})
        for obj in _iter_jsonl_rows(hermes_fp, limit=per_src * 2):
            convs = obj.get("conversations") or []
            u_parts = [c.get("value", "") for c in convs if isinstance(c, dict) and c.get("from") == "human"]
            a_parts = [c.get("value", "") for c in convs if isinstance(c, dict) and c.get("from") == "gpt"]
            if u_parts and a_parts:
                row = _make_chat_row(str(u_parts[0]), str(a_parts[0]), "en_replay", "en", "NousResearch/Hermes-3-Dataset")
                if row is not None:
                    out.append(row)
                    if len(out) >= limit:
                        break

    cf_fp = hf_root / "m-a-p__CodeFeedback-Filtered-Instruction" / "CodeFeedback-Filtered-Instruction.jsonl"
    if cf_fp.is_file() and len(out) < limit:
        verify_commercial_clean_source({"id": "m-a-p/CodeFeedback-Filtered-Instruction", "license": "apache-2.0"})
        for obj in _iter_jsonl_rows(cf_fp, limit=per_src):
            row = _make_chat_row(
                str(obj.get("query") or ""),
                str(obj.get("answer") or ""),
                "en_replay",
                "en",
                "m-a-p/CodeFeedback-Filtered-Instruction",
            )
            if row is not None:
                out.append(row)
                if len(out) >= limit:
                    break

    return out[:limit]


def _dedup_nfc_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for row in rows:
        msgs = row.get("messages") or []
        if len(msgs) < 2:
            continue
        u = _nfc(msgs[0].get("content", ""))
        a = _nfc(msgs[1].get("content", ""))
        if not u or not a:
            continue
        digest = hashlib.sha256(f"{u}\x00{a}".encode("utf-8")).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        row["messages"] = [
            {"role": "user", "content": u},
            {"role": "assistant", "content": a},
        ]
        unique.append(row)
    return unique


def build_czech_sft_corpus(
    manifest_path: Path,
    datasets_root: Path,
    out_dir: Path,
    target_rows: int = 30_000,
    min_rows: int = 10_000,
    val_ratio: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Assemble commercial-clean Czech SFT + QA + synthetic GEC + 15% EN replay JSONL splits."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if manifest.get("nc_count", 0) != 0:
        raise ValueError(f"Manifest '{manifest_path}' reports non-zero nc_count={manifest.get('nc_count')}.")

    sources = list(manifest.get("datasets") or []) + list(manifest.get("existing_local_czech_sources") or [])
    verified_sources: list[dict[str, Any]] = []
    for entry in sources:
        verify_commercial_clean_source(entry)
        verified_sources.append(entry)

    rng = random.Random(seed)

    # Target bucket budgets (40% SFT, 25% QA/Grammar, 20% Synthetic GEC, 15% EN Replay)
    n_sft_target = round(target_rows * 0.40)
    n_qa_target = round(target_rows * 0.25)
    n_gec_target = round(target_rows * 0.20)
    n_en_target = max(1, target_rows - n_sft_target - n_qa_target - n_gec_target)

    sft_rows: list[dict[str, Any]] = []
    qa_rows: list[dict[str, Any]] = []
    prose_pool: list[str] = []

    for entry in verified_sources:
        ds_id = str(entry.get("id", ""))
        local_dir = _resolve_local_path(str(entry.get("local_path", "")), datasets_root)
        if not local_dir.exists():
            continue
        if ds_id == "BUT-FIT/BUT-LCC-Instruct":
            sft_rows.extend(_load_but_lcc_instruct(local_dir, n_sft_target))
        elif ds_id == "CohereLabs/aya_dataset":
            sft_rows.extend(_load_aya_cs(local_dir, n_sft_target))
        elif ds_id == "OpenAssistant/oasst2":
            sft_rows.extend(_load_oasst2_cs(local_dir, n_sft_target))
        elif ds_id == "BUT-FIT/CzechCitedSummarization":
            cited = _load_czech_cited_summarization(local_dir, max(n_sft_target, 15_000))
            sft_rows.extend(cited)
            for r in cited[: n_gec_target * 2]:
                for sent in re.split(r"(?<=[.!?])\s+", r["messages"][1]["content"]):
                    sent = sent.strip()
                    if 40 <= len(sent) <= 420:
                        prose_pool.append(sent)
        elif ds_id == "ufal/cus-qa":
            qa_rows.extend(_load_cus_qa(local_dir, n_qa_target))
        elif ds_id == "CZLC/cs_naturalquestions":
            qa_rows.extend(_load_cs_naturalquestions(local_dir, n_qa_target))
        elif ds_id in {"CZLC/cermat_czech_mc", "CZLC/cermat_czech_tf", "CZLC/cermat_czech_open"}:
            qa_rows.extend(_load_cermat(local_dir, ds_id, n_qa_target))
        elif ds_id == "ctu-aic/csfever_nli":
            qa_rows.extend(_load_csfever_nli(local_dir, n_qa_target))
        elif ds_id == "wikimedia/wikipedia":
            wiki_sft, wiki_prose = _load_wikipedia_cs(local_dir, n_sft_target, n_gec_target)
            sft_rows.extend(wiki_sft)
            prose_pool.extend(wiki_prose)
        elif ds_id == "hynky/czech_news_dataset_v2":
            prose_pool.extend(_load_czech_news_sentences(local_dir, n_gec_target * 2))
        elif ds_id == "MU-NLPC/czech_corpus_authorship_recognition":
            prose_pool.extend(_load_mu_nlpc_sentences(local_dir, n_gec_target * 2))

    # Synthesize GEC inflection & agreement pairs (~20%)
    rng.shuffle(prose_pool)
    gec_rows: list[dict[str, Any]] = []
    for sent in prose_pool:
        pair = make_synthetic_gec_pair(sent, rng)
        if pair is not None:
            gec_rows.append(pair)
            if len(gec_rows) >= n_gec_target * 2:
                break

    # Load 15% EN anti-forgetting replay
    en_rows = _load_en_replay_rows(datasets_root, n_en_target * 2)

    # Deduplicate each bucket cleanly before final stratified assembly
    sft_rows = _dedup_nfc_rows(sft_rows)
    qa_rows = _dedup_nfc_rows(qa_rows)
    gec_rows = _dedup_nfc_rows(gec_rows)
    en_rows = _dedup_nfc_rows(en_rows)

    rng.shuffle(sft_rows)
    rng.shuffle(qa_rows)
    rng.shuffle(gec_rows)
    rng.shuffle(en_rows)

    cs_selected = sft_rows[:n_sft_target] + qa_rows[:n_qa_target] + gec_rows[:n_gec_target]
    # Backfill CS shortfalls if any sub-corpus was smaller than target
    if len(cs_selected) < (target_rows - n_en_target):
        need = (target_rows - n_en_target) - len(cs_selected)
        overflow = sft_rows[n_sft_target:] + qa_rows[n_qa_target:] + gec_rows[n_gec_target:]
        cs_selected.extend(overflow[:need])

    # Maintain ~15% EN replay ratio relative to actual corpus size
    actual_en_quota = min(len(en_rows), max(1, round((len(cs_selected) * 0.15) / 0.85))) if en_rows else 0
    combined = _dedup_nfc_rows(cs_selected + en_rows[:actual_en_quota])

    if len(combined) < min_rows:
        raise ValueError(
            f"Built only {len(combined)} deduplicated rows, which is fewer than min_rows={min_rows} (fail-closed M1)."
        )

    rng.shuffle(combined)
    val_count = max(1, round(len(combined) * val_ratio))
    val_rows = combined[:val_count]
    train_rows = combined[val_count:]

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train_cs_sft.jsonl"
    val_path = out_dir / "val_cs_sft.jsonl"

    for fp, subset in ((train_path, train_rows), (val_path, val_rows)):
        with open(fp, "w", encoding="utf-8", newline="\n") as fh:
            for row in subset:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    bucket_counts: dict[str, int] = {}
    for row in combined:
        b = str(row.get("bucket", "unknown"))
        bucket_counts[b] = bucket_counts.get(b, 0) + 1

    en_final = sum(1 for r in combined if r.get("lang") == "en")
    stats = {
        "total_rows": len(combined),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "en_replay_rows": en_final,
        "en_replay_ratio": round(en_final / max(1, len(combined)), 4),
        "bucket_counts": bucket_counts,
        "nc_rejected_count": 0,
        "commercial_clean": True,
        "train_jsonl": train_path.as_posix(),
        "val_jsonl": val_path.as_posix(),
    }
    (out_dir / "corpus_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description="Build commercial-clean Czech Inflection & Morphology SFT corpus.")
    ap.add_argument("--manifest", default="datasets/czech_sft/manifest.json")
    ap.add_argument("--datasets-root", default="datasets")
    ap.add_argument("--out-dir", default="datasets/czech_sft")
    ap.add_argument("--target-rows", type=int, default=30_000)
    ap.add_argument("--min-rows", type=int, default=10_000)
    ap.add_argument("--val-ratio", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    stats = build_czech_sft_corpus(
        manifest_path=Path(args.manifest),
        datasets_root=Path(args.datasets_root),
        out_dir=Path(args.out_dir),
        target_rows=args.target_rows,
        min_rows=args.min_rows,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
