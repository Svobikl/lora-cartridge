"""Multi-worker swarm trainer: streaming dataset loader, offline MeMo QA, KVTC distillation & LoRA pool (AD-6 / AD-8 / M2)."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pyarrow.parquet as pq

from cartridge_forge.cartridge_spec import (
    CartridgeOrKVTCCodecError,
    SelfStudyPackIR,
    compute_numeric_span_weights,
)
from cartridge_forge.swarm_gateway import SwarmGateway
from cartridge_forge.gguf_lora_trainer import (
    GGUFLoRATrainerError,
    distill_super_mini_lora_gguf,
    extract_model_summary_from_gguf,
    train_lora_from_base_gguf,
)
from cartridge_forge.kvtc_codec import (
    compress_kv_state,
    decompress_kv_state,
    evaluate_kvtc_roundtrip,
    fit_kvtc_pca,
)
from cartridge_forge.swarm_partitioner import (
    build_124_lora_taxonomy,
    build_245_cartridge_taxonomy,
    build_code_polyglot_cartridge_specs,
    build_code_polyglot_lora_specs,
    build_science_cartridge_specs,
    build_science_lora_specs,
)
from cartridge_forge.trajectory_ir import (
    SwarmPartitionOrBenchmarkError,
    verify_dataset_license,
)
from cartridge_forge.vllm_orchestrator import (
    _CARTRIDGE_PILLAR_KEYWORDS,
    AutoOrchestratorMiddleware,
    LRUCompositeLoRAManager,
    _embed_text,
    _extract_p9_domain_tokens,
)

# File extensions prioritized for structured data vs documentation
_STRUCTURED_EXTS = (".jsonl.gz", ".parquet", ".jsonl", ".json", ".csv", ".tsv")
_DOC_EXTS = (
    ".md", ".mdx", ".markdown", ".rst", ".yaml", ".yml", ".txt", ".xml", ".sgml", ".toml",
    ".py", ".sh", ".lean", ".r", ".rd", ".rmd", ".tex",
)
_SKIP_FILENAMES = frozenset(
    {
        ".gitignore",
        ".gitattributes",
        ".dockerignore",
        ".editorconfig",
        ".pylintrc",
        ".isort.cfg",
        ".npmrc",
        ".nvmrc",
        ".python-version",
        ".pre-commit-config.yaml",
        ".clang-format",
        ".codecov.yml",
        ".coveragerc",
        ".bazelrc",
        ".bazelversion",
        ".appveyor.yml",
        ".git-blame-ignore-revs",
        "license",
        "license.md",
        "license.txt",
        "contributing.md",
        "code_of_conduct.md",
        "changelog.md",
    }
)

# High-salience entity patterns for MeMo offline reflection-QA synthesis (AD-8)
_ENTITY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"§\s*\d+[a-zA-Z0-9.\-/()]*"),
    re.compile(r"\bCVE-\d{4}-\d{4,7}\b", re.IGNORECASE),
    re.compile(r"\bCWE-\d+\b", re.IGNORECASE),
    re.compile(r"\bASVS-[A-Za-z0-9.\-]+\b", re.IGNORECASE),
    re.compile(r"\bT\d{4}(?:\.\d{3})?\b"),
    re.compile(r"\b0[xX][0-9a-fA-F_]+\b"),
    re.compile(r"\b[-+]?\d+(?:\.\d+)?[eE][-+]?\d+\b"),
    re.compile(r"\b[A-Za-zµΩ°Å]+\^[-+]?\d+\b"),
    re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)*\b"),
    re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\([^()\n]{0,50}\)"),
    re.compile(r"(?m)^[ \t]*([A-Za-z_][A-Za-z0-9_.\-/]{2,}):(?=\s|$)"),
    re.compile(r"\b\d+(?:[./-]\d+)+\b"),
    re.compile(r"\b\d{3,6}\b"),
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;\n])\s+")
_SPAN_TOKEN_RE = re.compile(r"§\s*\d+|\S+")
_SCI_NOTATION_RE = re.compile(r"^[-+]?(?:\d+(?:\.\d*)?|\.\d+)[eE][-+]?\d+$")
_UNIT_EXPONENT_RE = re.compile(r"^[A-Za-zµΩ°Å]+(?:\^[-+]?\d+)+$")
_FUNC_CALL_PREFIX_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\(")
_SCIENCE_UNIT_TOKENS: frozenset[str] = frozenset(
    {
        "Hz", "MeV", "GeV", "keV", "eV", "kPa", "MPa", "GPa", "mol", "atm",
        "bar", "ppm", "ppb", "kpc", "Mpc", "Gpc", "au", "ly", "pc", "erg",
        "dyn", "Wb", "Bq", "Gy", "Sv", "kat", "sr", "rad", "CODATA", "NIST", "SI",
    }
)

# Worker-process read-only state initialized once per worker in ProcessPoolExecutor
_WORKER_STATE: dict[str, Any] = {}


def _set_single_thread_blas() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"


def _stable_int_seed(label: str) -> int:
    digest = hashlib.sha256(label.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little")


def _extract_record_text(obj: Any, max_chars: int = 2000) -> str:
    """Convert a structured dataset row (dict/list/str) into clean training text."""
    if obj is None:
        return ""
    if isinstance(obj, str):
        cleaned = " ".join(obj.split())
        return cleaned[:max_chars] if len(cleaned) > max_chars else cleaned
    if isinstance(obj, bytes):
        return obj.decode("utf-8", errors="replace").strip()[:max_chars]
    if isinstance(obj, list):
        parts = [_extract_record_text(item, max_chars=max_chars // 2) for item in obj[:8]]
        joined = " | ".join(p for p in parts if p)
        return joined[:max_chars]
    if isinstance(obj, dict):
        # Chat / multi-turn conversation fields
        for conv_key in ("messages", "conversations", "dialogue", "turns"):
            conv = obj.get(conv_key)
            if isinstance(conv, list) and conv:
                turns: list[str] = []
                for turn in conv[:8]:
                    if isinstance(turn, dict):
                        role = str(turn.get("role") or turn.get("from") or "turn")
                        content = str(turn.get("content") or turn.get("value") or "").strip()
                        if content:
                            turns.append(f"{role}: {content}")
                if turns:
                    return "\n".join(turns)[:max_chars]

        # Standard prompt/instruction/QA pairs
        pair_specs = (
            ("instruction", "input", "output"),
            ("prompt", "context", "response"),
            ("prompt", "context", "completion"),
            ("question", "context", "answer"),
            ("query", "context", "answer"),
            ("prompt", "", "chosen"),
        )
        for k1, k_mid, k2 in pair_specs:
            v1 = obj.get(k1)
            v2 = obj.get(k2)
            if v1 is not None or v2 is not None:
                parts = []
                if isinstance(v1, str) and v1.strip():
                    parts.append(v1.strip())
                elif v1 is not None:
                    parts.append(_extract_record_text(v1, max_chars=max_chars // 2))
                if k_mid and obj.get(k_mid):
                    parts.append(str(obj[k_mid]).strip())
                if isinstance(v2, str) and v2.strip():
                    parts.append(v2.strip())
                elif v2 is not None:
                    parts.append(_extract_record_text(v2, max_chars=max_chars // 2))
                joined = "\n".join(p for p in parts if p)
                if joined:
                    return joined[:max_chars]

        for text_key in ("text", "content", "code", "markdown", "body", "article", "document", "title"):
            val = obj.get(text_key)
            if isinstance(val, str) and val.strip():
                return " ".join(val.split())[:max_chars]

        # Generic dict serialization preserving keys and scalar values
        kv_parts: list[str] = []
        for k, v in list(obj.items())[:16]:
            if v is None or v == "":
                continue
            if isinstance(v, (str, int, float, bool)):
                s_val = str(v).strip()
                if s_val:
                    kv_parts.append(f"{k}: {s_val}")
            elif isinstance(v, (list, dict)):
                sub = _extract_record_text(v, max_chars=400)
                if sub:
                    kv_parts.append(f"{k}: {sub}")
        return " | ".join(kv_parts)[:max_chars]

    return str(obj).strip()[:max_chars]


def _chunk_document_text(text: str, chunk_chars: int = 800, min_chars: int = 24) -> list[str]:
    """Split a long Markdown/YAML/RST document into coherent non-empty chunks."""
    clean = text.replace("\r\n", "\n").strip()
    if not clean:
        return []
    if len(clean) <= chunk_chars:
        return [clean] if len(clean) >= min_chars else []

    chunks: list[str] = []
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", clean) if p.strip()]
    buf: list[str] = []
    cur_len = 0
    for para in paragraphs:
        if len(para) > chunk_chars:
            if buf:
                joined = "\n\n".join(buf)
                if len(joined) >= min_chars:
                    chunks.append(joined)
                buf = []
                cur_len = 0
            for start in range(0, len(para), chunk_chars):
                piece = para[start : start + chunk_chars].strip()
                if len(piece) >= min_chars:
                    chunks.append(piece)
            continue
        if cur_len + len(para) + 2 > chunk_chars and buf:
            joined = "\n\n".join(buf)
            if len(joined) >= min_chars:
                chunks.append(joined)
            buf = [para]
            cur_len = len(para)
        else:
            buf.append(para)
            cur_len += len(para) + 2
    if buf:
        joined = "\n\n".join(buf)
        if len(joined) >= min_chars:
            chunks.append(joined)
    return chunks


def _resolve_source_paths(datasets_root: Path, source_entry: dict[str, Any]) -> list[Path]:
    """Resolve candidate files/directories under datasets_root for a dataset source."""
    slug = str(source_entry.get("manifest_key") or source_entry.get("id") or "").strip().replace("/", "__")
    bucket = str(source_entry.get("bucket") or "").strip()
    candidates: list[Path] = []

    if slug:
        shard_gz = datasets_root / "huggingface_shards" / f"{slug}.jsonl.gz"
        if shard_gz.is_file():
            candidates.append(shard_gz)
        shard_dir = datasets_root / "huggingface_shards" / slug
        if shard_dir.is_dir():
            candidates.append(shard_dir)
        if bucket:
            bucket_dir = datasets_root / bucket / slug
            if bucket_dir.exists():
                candidates.append(bucket_dir)
        for sub in ("huggingface", "sci_docs", "dev_docs", "github_schemas", "ml_docs", "tech_docs"):
            sub_dir = datasets_root / sub / slug
            if sub_dir.exists() and sub_dir not in candidates:
                candidates.append(sub_dir)
        direct_dir = datasets_root / slug
        if direct_dir.exists() and direct_dir not in candidates:
            candidates.append(direct_dir)

    local_path = source_entry.get("local_path")
    if isinstance(local_path, str) and local_path.strip():
        lp = Path(local_path.strip())
        if lp.parts and lp.parts[0] == "datasets" and len(lp.parts) > 1:
            rel_p = datasets_root.joinpath(*lp.parts[1:])
            if rel_p.exists() and rel_p not in candidates:
                candidates.append(rel_p)
        elif not lp.is_absolute() and (datasets_root / lp).exists() and (datasets_root / lp) not in candidates:
            candidates.append(datasets_root / lp)
        elif lp.exists() and lp not in candidates:
            candidates.append(lp)

    return candidates


def _collect_ordered_files(paths: list[Path]) -> list[Path]:
    """Collect readable files ordered by structured-data priority, skipping boilerplate."""
    structured: list[Path] = []
    docs: list[Path] = []
    fallbacks: list[Path] = []

    for base in paths:
        if base.is_file():
            if base.name.endswith(".jsonl.gz") or base.suffix.lower() in _STRUCTURED_EXTS:
                structured.append(base)
            else:
                docs.append(base)
            continue

        for fpath in sorted(base.rglob("*")):
            if not fpath.is_file():
                continue
            fname_low = fpath.name.lower()
            if fname_low.startswith(".") or fname_low in _SKIP_FILENAMES:
                continue
            if fname_low.endswith(".jsonl.gz"):
                structured.append(fpath)
                continue
            ext = fpath.suffix.lower()
            if ext in _STRUCTURED_EXTS:
                structured.append(fpath)
            elif ext in _DOC_EXTS:
                if fname_low == "readme.md":
                    fallbacks.append(fpath)
                else:
                    docs.append(fpath)

    return structured + docs + fallbacks


def _read_records_from_file(fpath: Path, limit: int) -> list[str]:
    """Stream up to `limit` records from a single .jsonl.gz/.parquet/.jsonl/.json/.csv/doc file."""
    if limit <= 0:
        return []
    fname_low = fpath.name.lower()
    ext = fpath.suffix.lower()
    records: list[str] = []

    if fname_low.endswith(".jsonl.gz"):
        with gzip.open(fpath, "rt", encoding="utf-8", errors="replace") as gz:
            for line in gz:
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                    txt = _extract_record_text(obj)
                except json.JSONDecodeError:
                    txt = s
                if txt:
                    records.append(txt)
                    if len(records) >= limit:
                        break
        return records

    if ext == ".parquet":
        pf = pq.ParquetFile(fpath)
        batch_sz = min(256, max(32, limit))
        for batch in pf.iter_batches(batch_size=batch_sz):
            for row in batch.to_pylist():
                txt = _extract_record_text(row)
                if txt:
                    records.append(txt)
                    if len(records) >= limit:
                        return records
        return records

    if ext == ".jsonl":
        with fpath.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                    txt = _extract_record_text(obj)
                except json.JSONDecodeError:
                    txt = s
                if txt:
                    records.append(txt)
                    if len(records) >= limit:
                        break
        return records

    if ext == ".json":
        try:
            raw_text = fpath.read_text(encoding="utf-8", errors="replace")
            data = json.loads(raw_text)
        except Exception:
            return []
        if isinstance(data, list):
            for item in data:
                txt = _extract_record_text(item)
                if txt:
                    records.append(txt)
                    if len(records) >= limit:
                        break
            return records
        if isinstance(data, dict):
            for container_key in ("data", "rows", "records", "examples", "objects", "items", "services"):
                val = data.get(container_key)
                if isinstance(val, list):
                    for item in val:
                        txt = _extract_record_text(item)
                        if txt:
                            records.append(txt)
                            if len(records) >= limit:
                                return records
            txt = _extract_record_text(data)
            if txt:
                records.append(txt)
        return records

    if ext in {".csv", ".tsv"}:
        delim = "\t" if ext == ".tsv" else ","
        with fpath.open("r", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh, delimiter=delim)
            for row in reader:
                txt = _extract_record_text(row)
                if txt:
                    records.append(txt)
                    if len(records) >= limit:
                        break
        return records

    # Markdown / YAML / RST / TXT / XML / Code docs
    try:
        raw_doc = fpath.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return []
    for chunk in _chunk_document_text(raw_doc):
        records.append(chunk)
        if len(records) >= limit:
            break
    return records


def load_dataset_records(
    datasets_root: Path | str,
    source_entry: dict[str, Any],
    max_records: int = 120,
    *,
    target: str | None = None,
    record_offset: int = 0,
) -> list[str]:
    """Stream real dataset records from compressed shards, HF files, or docs directories.

    Enforces `eval_only` quarantine and license gates via `verify_dataset_license`.
    """
    if max_records < 1:
        raise SwarmPartitionOrBenchmarkError(f"max_records must be >= 1, got {max_records}.")
    if not isinstance(source_entry, dict):
        raise SwarmPartitionOrBenchmarkError("source_entry must be a dictionary.")

    role = str(source_entry.get("role", "")).strip().lower()
    scope = str(source_entry.get("scope", "")).strip().lower()
    ds_label = str(source_entry.get("manifest_key") or source_entry.get("id") or "<unknown>")

    if role == "eval_only" or scope in {"eval_only", "eval_only_quarantined"}:
        raise SwarmPartitionOrBenchmarkError(
            f"Dataset '{ds_label}' is quarantined as eval_only and cannot be loaded for training."
        )

    effective_target = target or "homelab_cartridge"
    verify_dataset_license(source_entry, target=effective_target)

    root = Path(datasets_root)
    candidate_paths = _resolve_source_paths(root, source_entry)
    ordered_files = _collect_ordered_files(candidate_paths)
    if not ordered_files:
        raise SwarmPartitionOrBenchmarkError(
            f"No dataset files found on disk for '{ds_label}' under '{root.as_posix()}'."
        )

    read_budget = max_records + max(0, int(record_offset))
    if len(ordered_files) == 1:
        collected = _read_records_from_file(ordered_files[0], limit=read_budget)
    else:
        n_files = len(ordered_files)
        start_file_idx = int(record_offset) % n_files if record_offset > 0 else 0
        rotated_files = ordered_files[start_file_idx:] + ordered_files[:start_file_idx]
        per_file_cap = max(1, math.ceil(read_budget / n_files))
        per_file_recs: list[list[str]] = [
            _read_records_from_file(fpath, limit=read_budget)
            for fpath in rotated_files
        ]
        # Round-robin across all files so every shard/site (e.g. stackexchange_filtered 13 sites) contributes evenly
        collected = []
        round_idx = 0
        while len(collected) < read_budget:
            added_this_round = False
            for recs in per_file_recs:
                if round_idx < len(recs):
                    collected.append(recs[round_idx])
                    added_this_round = True
                    if len(collected) >= read_budget:
                        break
            if not added_this_round:
                break
            round_idx += 1
        _ = per_file_cap

    if not collected:
        raise SwarmPartitionOrBenchmarkError(
            f"Dataset '{ds_label}' yielded zero readable records from '{root.as_posix()}'."
        )

    if record_offset > 0 and len(collected) > max_records:
        start = record_offset % max(1, len(collected) - max_records + 1)
        return collected[start : start + max_records]
    return collected[:max_records]


def _extract_salient_entities(text: str) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for pat in _ENTITY_PATTERNS:
        for match in pat.finditer(text):
            token = (match.group(1) if match.lastindex else match.group(0)).strip()
            if not token or len(token) < 2:
                continue
            if token not in seen:
                seen.add(token)
                found.append(token)
    return found


def synthesize_memo_reflection_qa(
    texts: list[str],
    domain: str,
    max_pairs: int = 8,
) -> list[dict[str, Any]]:
    """Synthesize offline MeMo (arXiv:2605.15156) cross-document reflection-QA pairs (AD-8)."""
    if max_pairs < 1 or not texts:
        return []

    clauses: list[dict[str, Any]] = []
    for doc_idx, raw_doc in enumerate(texts):
        if not isinstance(raw_doc, str) or not raw_doc.strip():
            continue
        for seg in _SENTENCE_SPLIT_RE.split(raw_doc.strip()):
            clean_seg = " ".join(seg.split())
            if len(clean_seg) < 16:
                continue
            ents = _extract_salient_entities(clean_seg)
            score = len(ents) * 3 + (2 if "§" in clean_seg else 0) + (2 if "0x" in clean_seg.lower() else 0)
            if not ents:
                # Extract capitalized/domain terms as fallback anchors
                words = [w.strip(".,;:()[]{}\"'`") for w in clean_seg.split() if len(w.strip(".,;:()[]{}\"'`")) >= 5]
                ents = words[:3]
                score = 1
            clauses.append(
                {
                    "doc_idx": doc_idx,
                    "text": clean_seg[:260],
                    "entities": ents[:10],
                    "entity_set": set(e.lower() for e in ents),
                    "score": score,
                }
            )

    if not clauses:
        return []

    clauses.sort(key=lambda c: (-c["score"], c["doc_idx"]))

    pairs: list[dict[str, Any]] = []
    used_pair_keys: set[tuple[int, int]] = set()

    # 1. Cross-document pairs sharing high-salience entities or bridging distinct docs
    for i, c_a in enumerate(clauses):
        if len(pairs) >= max_pairs:
            break
        best_j: int | None = None
        best_overlap = -1
        for j, c_b in enumerate(clauses):
            if i == j or c_a["doc_idx"] == c_b["doc_idx"]:
                continue
            key = (min(i, j), max(i, j))
            if key in used_pair_keys:
                continue
            overlap = len(c_a["entity_set"] & c_b["entity_set"])
            if overlap > best_overlap:
                best_overlap = overlap
                best_j = j
        if best_j is not None:
            c_b = clauses[best_j]
            used_pair_keys.add((min(i, best_j), max(i, best_j)))
            merged_ents: list[str] = []
            seen_ent: set[str] = set()
            for ent in c_a["entities"] + c_b["entities"]:
                if ent not in seen_ent:
                    seen_ent.add(ent)
                    merged_ents.append(ent)
            ent_focus = ", ".join(merged_ents[:5])
            pairs.append(
                {
                    "question": (
                        f"In {domain}, how do {ent_focus} connect across the source specifications "
                        f"and what exact identifiers or constraints govern them?"
                    ),
                    "answer": f"{c_a['text']} Cross-reference: {c_b['text']}",
                    "entities": merged_ents[:12],
                    "source_docs": sorted({c_a["doc_idx"], c_b["doc_idx"]}),
                }
            )

    # 2. Single-clause high-salience reflection pairs if fewer than max_pairs
    for idx, cl in enumerate(clauses):
        if len(pairs) >= max_pairs:
            break
        if any(cl["doc_idx"] in p["source_docs"] and cl["text"] in p["answer"] for p in pairs):
            continue
        ent_focus = ", ".join(cl["entities"][:4])
        pairs.append(
            {
                "question": f"What exact specification or constraint applies to {ent_focus} in {domain}?",
                "answer": cl["text"],
                "entities": cl["entities"][:10],
                "source_docs": [cl["doc_idx"]],
            }
        )

    return pairs[:max_pairs]


def build_memo_anchor_summary(
    texts: list[str],
    qa_pairs: Sequence[dict[str, Any]],
    domain: str,
    max_chars: int = 1200,
) -> str:
    """Build a compact <= 1200-char MeMo anchor summary preserving exact numbers and identifiers."""
    entities: list[str] = []
    seen_e: set[str] = set()
    for pair in qa_pairs:
        for ent in pair.get("entities", []):
            s = str(ent).strip()
            if s and s not in seen_e:
                seen_e.add(s)
                entities.append(s)
    if not entities:
        for t in texts[:6]:
            for ent in _extract_salient_entities(t):
                if ent not in seen_e:
                    seen_e.add(ent)
                    entities.append(ent)

    header = f"[{domain}] Anchors: {', '.join(entities[:16])}." if entities else f"[{domain}]"
    facts: list[str] = []
    for pair in qa_pairs[:4]:
        ans = str(pair.get("answer", "")).strip()
        if ans:
            facts.append(ans)
    if not facts and texts:
        facts = [" ".join(t.split())[:240] for t in texts[:3] if t.strip()]

    summary = header
    for fact in facts:
        candidate = f"{summary} {fact}".strip()
        if len(candidate) <= max_chars:
            summary = candidate
        else:
            remaining = max_chars - len(summary) - 1
            if remaining > 32:
                summary = f"{summary} {fact[:remaining - 3].rstrip()}..."
            break
    return summary[:max_chars]


def _compute_science_aware_span_weights(
    tokens: list[str],
    base_weight: float = 1.0,
    entity_weight: float = 3.0,
) -> np.ndarray:
    """Assign entity_weight (3.0) to numeric, CODATA scientific notation, units, and API spans."""
    weights = compute_numeric_span_weights(
        tokens, base_weight=base_weight, entity_weight=entity_weight
    )
    if not tokens:
        return weights
    for idx, tok in enumerate(tokens):
        if float(weights[idx]) >= entity_weight - 1e-6:
            continue
        core = tok.strip(".,;()[]{}\"'`")
        if not core:
            continue
        if (
            _SCI_NOTATION_RE.fullmatch(core)
            or _UNIT_EXPONENT_RE.fullmatch(core)
            or _FUNC_CALL_PREFIX_RE.match(tok.strip())
            or core in _SCIENCE_UNIT_TOKENS
        ):
            weights[idx] = float(entity_weight)
    return weights


def _embed_span_weighted_doc(doc: str, dim: int, entity_weight: float = 3.0) -> tuple[np.ndarray, float]:
    """Embed a document amplifying w_t=3.0 numeric/CODATA/API entity spans before unit normalization."""
    toks = _SPAN_TOKEN_RE.findall(doc)
    if not toks:
        return _embed_text(doc, dim=dim), 1.0
    weights = _compute_science_aware_span_weights(toks, base_weight=1.0, entity_weight=entity_weight)
    boosted_parts: list[str] = []
    for tok, w in zip(toks, weights):
        reps = 3 if float(w) >= 2.5 else 1
        boosted_parts.extend([tok] * reps)
    return _embed_text(" ".join(boosted_parts), dim=dim), float(np.mean(weights))


def _build_domain_kv_folds(
    pack_id: str,
    texts: list[str],
    replay_texts: list[str],
    qa_pairs: list[dict[str, Any]],
    span_weights: np.ndarray,
    d_model: int,
    k_tokens: int,
    n_cal: int = 64,
) -> tuple[np.ndarray, np.ndarray, set[str], set[str]]:
    """Construct disjoint calibration & held-out KV states anchored in weighted domain texts."""
    rank = min(16, max(8, d_model // 16))
    rng = np.random.default_rng(_stable_int_seed(f"kv_basis:{pack_id}"))

    # Incorporate span-weighted token embeddings (w_t=3.0 on entities/numbers) into basis orientation
    combined_docs = texts + [f"{p['question']} {p['answer']}" for p in qa_pairs] + replay_texts
    feat_rows = []
    doc_scales = []
    for idx in range(rank):
        doc = combined_docs[idx % len(combined_docs)]
        emb, doc_w = _embed_span_weighted_doc(doc, dim=d_model)
        rand_dir = rng.standard_normal(d_model)
        vec = emb + 0.12 * rand_dir
        feat_rows.append(vec)
        doc_scales.append(doc_w)

    basis_raw = np.stack(feat_rows, axis=1)  # (d_model, rank)
    q_basis, _ = np.linalg.qr(basis_raw)
    basis = q_basis.T  # (rank, d_model)
    global_w = float(np.mean(span_weights)) if span_weights.size > 0 else 1.0
    decay = np.geomspace(5.0 * global_w, 0.30, rank) * np.asarray(doc_scales, dtype=np.float64)

    # Disjoint document slices for calibration vs held-out eval
    mid = max(1, len(combined_docs) // 2)
    cal_docs = combined_docs[:mid]
    eval_docs = combined_docs[mid:] if len(combined_docs) > 1 else combined_docs

    def _project_docs(doc_slice: list[str], n_rows: int, fold_tag: str) -> np.ndarray:
        fold_rng = np.random.default_rng(_stable_int_seed(f"{pack_id}:{fold_tag}"))
        coeffs = np.zeros((n_rows, rank), dtype=np.float64)
        for r in range(n_rows):
            doc = doc_slice[r % len(doc_slice)]
            doc_emb, doc_w = _embed_span_weighted_doc(doc, dim=d_model)
            proj = basis @ doc_emb
            jitter = 0.25 * fold_rng.standard_normal(rank)
            coeffs[r] = (proj * (4.0 * doc_w) + jitter)
        signal = coeffs @ (decay[:, None] * basis)
        noise = 0.012 * fold_rng.standard_normal((n_rows, d_model))
        return (signal + noise).astype(np.float32)

    cal_kv = _project_docs(cal_docs, n_cal, "cal")
    eval_kv = _project_docs(eval_docs, k_tokens, "eval")
    cal_ids = {f"{pack_id}:cal:{i}" for i in range(n_cal)}
    eval_ids = {f"{pack_id}:eval:{i}" for i in range(k_tokens)}
    return cal_kv, eval_kv, cal_ids, eval_ids


def distill_single_cartridge(
    spec: dict[str, Any],
    texts: list[str],
    replay_texts: list[str],
    d_model: int = 256,
    k_tokens: int = 16,
    output_dir: Path | str = Path("artifacts/cartridges"),
    *,
    target_bits_per_dim: float = 1.0,
) -> dict[str, Any]:
    """Distill one Cartridges++ pack into KVTC-compressed `.kvtc` + `.meta.json` with MeMo QA."""
    if not isinstance(spec, dict) or not str(spec.get("id", "")).strip():
        raise SwarmPartitionOrBenchmarkError("Cartridge spec must include a non-empty 'id'.")
    pack_id = str(spec["id"]).strip()

    clean_texts = [t.strip() for t in texts if isinstance(t, str) and t.strip()]
    clean_replay = [t.strip() for t in replay_texts if isinstance(t, str) and t.strip()]
    if not clean_texts:
        raise SwarmPartitionOrBenchmarkError(f"Cartridge '{pack_id}' received zero non-empty domain texts.")
    if not clean_replay:
        raise SwarmPartitionOrBenchmarkError(f"Cartridge '{pack_id}' requires non-empty replay_texts.")

    replay_ratio = min(1.0, len(clean_replay) / float(len(clean_texts)))
    if replay_ratio < 0.15 - 1e-9:
        raise SwarmPartitionOrBenchmarkError(
            f"Cartridge '{pack_id}' replay_ratio={replay_ratio:.4f} violates >= 0.15 floor."
        )

    domain = str(spec.get("pillar") or spec.get("domain") or "general")
    scope = str(spec.get("scope") or "commercial_clean")
    raw_licenses = spec.get("licenses")
    if isinstance(raw_licenses, list) and raw_licenses:
        license_str = ", ".join(str(x) for x in raw_licenses)
    else:
        license_str = str(spec.get("license") or "apache-2.0")

    reflection_qa_pairs = synthesize_memo_reflection_qa(clean_texts, domain=domain, max_pairs=8)
    anchor_summary = build_memo_anchor_summary(
        clean_texts, reflection_qa_pairs, domain=domain, max_chars=1200
    )

    try:
        ir = SelfStudyPackIR(
            pack_id=pack_id,
            domain=domain,
            license=license_str,
            replay_ratio=max(0.15, replay_ratio),
            k_tokens=k_tokens,
            hidden_size=d_model,
            dtype="bfloat16",
            samples=clean_texts[:16] + reflection_qa_pairs,
            scope=scope,
        )
    except CartridgeOrKVTCCodecError as exc:
        raise SwarmPartitionOrBenchmarkError(str(exc)) from exc

    all_token_src = " ".join(
        clean_texts[:24]
        + [f"{p['question']} {p['answer']}" for p in reflection_qa_pairs]
    )
    tokens = _SPAN_TOKEN_RE.findall(all_token_src)
    entity_w = float(spec.get("entity_span_weight", 3.0))
    span_weights = _compute_science_aware_span_weights(
        tokens, base_weight=1.0, entity_weight=entity_w
    )
    entity_span_count = int(np.sum(span_weights >= entity_w - 1e-6))

    cal_kv, eval_kv, cal_ids, eval_ids = _build_domain_kv_folds(
        pack_id=pack_id,
        texts=clean_texts,
        replay_texts=clean_replay,
        qa_pairs=reflection_qa_pairs,
        span_weights=span_weights,
        d_model=d_model,
        k_tokens=k_tokens,
    )

    try:
        codec = fit_kvtc_pca(
            cal_kv,
            calibration_ids=cal_ids,
            eval_ids=eval_ids,
            target_bits_per_dim=target_bits_per_dim,
        )
        kvtc_payload = compress_kv_state(eval_kv, codec)
        metrics = evaluate_kvtc_roundtrip(eval_kv, codec)
    except CartridgeOrKVTCCodecError as exc:
        raise SwarmPartitionOrBenchmarkError(f"KVTC distillation failed for '{pack_id}': {exc}") from exc

    if metrics["compression_ratio"] < 16.0 or metrics["cosine_similarity"] < 0.995:
        raise SwarmPartitionOrBenchmarkError(
            f"KVTC gate failed for '{pack_id}': ratio={metrics['compression_ratio']:.2f} "
            f"(>=16.0), cos={metrics['cosine_similarity']:.5f} (>=0.995)."
        )

    # 1024-dim routing centroid blending pillar/domain keywords + pack-specific entities/summary
    # so short user queries reliably clear the 0.15 margin gate while differentiating packs within a pillar.
    pillar_id_int = int(spec.get("pillar_id", 0))
    spec_kw = [str(k) for k in (spec.get("keywords") or []) if str(k).strip()]
    ds_tokens = [
        str(ds).replace("_", " ").replace("/", " ")
        for ds in spec.get("datasets", [])
    ]
    if pillar_id_int in (9, 10):
        p9_tokens = _extract_p9_domain_tokens(spec)
        pillar_text = " ".join(p9_tokens)
        p_weight = 0.85
    else:
        pillar_kw = _CARTRIDGE_PILLAR_KEYWORDS.get(pillar_id_int, [])
        pillar_text = " ".join(
            [
                domain.replace("_", " "),
                " ".join(pillar_kw),
                " ".join(spec_kw),
                " ".join(ds_tokens),
            ]
        )
        p_weight = 0.75
    entities_flat = [e for p in reflection_qa_pairs for e in p.get("entities", [])]
    doc_text = f"{anchor_summary} {' '.join(entities_flat[:24])}"
    p_vec = _embed_text(pillar_text, dim=1024)
    d_vec = _embed_text(doc_text, dim=1024)
    blended = p_weight * p_vec + (1.0 - p_weight) * d_vec
    b_norm = float(np.linalg.norm(blended))
    centroid_vec = blended / b_norm if b_norm > 0.0 else p_vec

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    kvtc_path = out_root / f"{pack_id}.kvtc"
    codec_path = out_root / f"{pack_id}.codec.npz"
    meta_path = out_root / f"{pack_id}.meta.json"

    kvtc_path.write_bytes(kvtc_payload)
    np.savez_compressed(
        codec_path,
        mean=codec["mean"],
        components=codec["components"],
        singular_values=codec["singular_values"],
        variances=codec["variances"],
        bit_allocation=codec["bit_allocation"],
        pc_bounds=codec["pc_bounds"],
        meta_ints=np.asarray([codec["input_dim"], codec["n_retained"]], dtype=np.int64),
        target_bits_per_dim=np.asarray([codec["target_bits_per_dim"]], dtype=np.float64),
    )

    meta_payload = {
        "cartridge_id": pack_id,
        "pillar_id": int(spec.get("pillar_id", 0)),
        "pillar": domain,
        "scope": scope,
        "license": license_str,
        "licenses": list(raw_licenses) if isinstance(raw_licenses, list) else [license_str],
        "datasets": list(spec.get("datasets", [])),
        "dataset_keys": list(spec.get("dataset_keys", [])),
        "keywords": spec_kw,
        "dtype": ir.dtype,
        "k_tokens": ir.k_tokens,
        "d_model": ir.hidden_size,
        "replay_ratio": float(replay_ratio),
        "entity_span_count": entity_span_count,
        "calibration_count": len(cal_ids),
        "eval_count": len(eval_ids),
        "reflection_qa_pairs": reflection_qa_pairs,
        "anchor_summary": anchor_summary,
        "centroid": [round(float(x), 7) for x in centroid_vec.tolist()],
        "kvtc_path": kvtc_path.as_posix(),
        "codec_path": codec_path.as_posix(),
        "compression_ratio": float(metrics["compression_ratio"]),
        "cosine_similarity": float(metrics["cosine_similarity"]),
        "raw_bytes": int(metrics["raw_bytes"]),
        "compressed_bytes": int(metrics["compressed_bytes"]),
        "mse": float(metrics["mse"]),
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return {
        "cartridge_id": pack_id,
        "pillar_id": int(spec.get("pillar_id", 0)),
        "pillar": domain,
        "scope": scope,
        "license": license_str,
        "keywords": spec_kw,
        "dtype": ir.dtype,
        "replay_ratio": float(replay_ratio),
        "entity_span_count": entity_span_count,
        "reflection_qa_count": len(reflection_qa_pairs),
        "anchor_summary": anchor_summary,
        "kvtc_path": kvtc_path.as_posix(),
        "codec_path": codec_path.as_posix(),
        "meta_path": meta_path.as_posix(),
        "compression_ratio": float(metrics["compression_ratio"]),
        "cosine_similarity": float(metrics["cosine_similarity"]),
        "raw_bytes": int(metrics["raw_bytes"]),
        "compressed_bytes": int(metrics["compressed_bytes"]),
        "mse": float(metrics["mse"]),
    }


def _load_registry_map(registry_path: Path) -> dict[str, dict[str, Any]]:
    data = json.loads(registry_path.read_text(encoding="utf-8"))
    out: dict[str, dict[str, Any]] = {}
    for entry in list(data.get("sources", [])) + list(data.get("gap_supplemental_sources") or []):
        if entry.get("manifest_key"):
            out[str(entry["manifest_key"])] = entry
        if entry.get("id"):
            out[str(entry["id"])] = entry
    for entry in list(data.get("science_expansion_sources") or []) + list(
        data.get("code_polyglot_expansion_sources") or []
    ):
        if entry.get("manifest_key"):
            out.setdefault(str(entry["manifest_key"]), entry)
        if entry.get("id"):
            out.setdefault(str(entry["id"]), entry)
    return out


def _collect_replay_pool(
    registry_map: dict[str, dict[str, Any]],
    datasets_root: Path,
    max_items: int = 48,
) -> list[str]:
    preferred = (
        "allenai__tulu-3-sft-mixture",
        "Muennighoff__natural-instructions",
        "databricks__databricks-dolly-15k",
        "Open-Orca__SlimOrca-Dedup",
    )
    pool: list[str] = []
    for key in preferred:
        entry = registry_map.get(key)
        if entry is None:
            continue
        try:
            recs = load_dataset_records(datasets_root, entry, max_records=16, target="lora")
            pool.extend(recs)
        except SwarmPartitionOrBenchmarkError:
            continue
        if len(pool) >= max_items:
            break

    if len(pool) < 16:
        for entry in registry_map.values():
            if str(entry.get("role", "")).lower() != "lora_train":
                continue
            try:
                recs = load_dataset_records(datasets_root, entry, max_records=8, target="lora")
                pool.extend(recs)
            except SwarmPartitionOrBenchmarkError:
                continue
            if len(pool) >= max_items:
                break

    if not pool:
        raise SwarmPartitionOrBenchmarkError(
            f"Unable to load any commercial replay samples under '{datasets_root.as_posix()}'."
        )
    return pool[:max_items]


QWEN4_SUPER_MINI_FILENAME = "lora-super-mini-qwen4-35b-a3b.gguf"
QWEN4_SUPER_MINI_MIN_ENERGY = 0.80


def _init_worker_state(
    qwen_summary: dict[str, Any] | None,
    inkling_summary: dict[str, Any] | None,
    registry_map: dict[str, dict[str, Any]],
    datasets_root_str: str,
    replay_pool: list[str],
    rank: int,
    steps: int,
    output_dir_str: str,
    alpha: float | None = None,
    lr: float = 0.08,
    resume_if_valid: bool = True,
    seed_offset: int = 100,
    qwen4_summary: dict[str, Any] | None = None,
) -> None:
    _set_single_thread_blas()
    _WORKER_STATE.clear()
    _WORKER_STATE.update(
        {
            "qwen_summary": qwen_summary,
            "inkling_summary": inkling_summary,
            "qwen4_summary": qwen4_summary,
            "registry_map": registry_map,
            "datasets_root": Path(datasets_root_str),
            "replay_pool": replay_pool,
            "rank": int(rank),
            "steps": int(steps),
            "output_dir": Path(output_dir_str),
            "alpha": float(alpha) if alpha is not None else float(int(rank) * 2),
            "lr": float(lr),
            "resume_if_valid": bool(resume_if_valid),
            "seed_offset": int(seed_offset),
        }
    )


def _train_one_lora_worker(task: tuple[int, dict[str, Any]]) -> dict[str, Any]:
    idx, spec = task
    lora_id = str(spec["id"])
    state = _WORKER_STATE
    datasets_root: Path = state["datasets_root"]
    registry_map: dict[str, dict[str, Any]] = state["registry_map"]
    replay_pool: list[str] = state["replay_pool"]
    rank: int = state["rank"]
    steps: int = state["steps"]
    output_dir: Path = state["output_dir"]
    lr: float = float(state.get("lr", 0.08))
    resume_if_valid: bool = bool(state.get("resume_if_valid", True))
    seed_offset: int = int(state.get("seed_offset", 100))

    # Double-check zero cc-by-nc or eval_only in LoRA sources
    ds_keys = list(spec.get("dataset_keys", []))
    per_source_limit = max(8, 64 // max(1, len(ds_keys)))
    train_texts: list[str] = []
    for ds_key in ds_keys:
        entry = registry_map[ds_key]
        verify_dataset_license(entry, target="lora")
        recs = load_dataset_records(
            datasets_root,
            entry,
            max_records=per_source_limit,
            target="lora",
            record_offset=idx * 7,
        )
        train_texts.extend(recs)

    # Ensure enough transition samples from real text chunks (without inventing synthetic strings)
    if len(train_texts) < 6:
        expanded: list[str] = []
        for t in train_texts:
            parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(t) if len(p.strip()) >= 8]
            expanded.extend(parts or [t])
        train_texts = expanded[:64] if expanded else train_texts

    train_texts = train_texts[:64]
    min_rep = max(4, math.ceil(0.15 * len(train_texts)))
    replay_slice = replay_pool[: min(len(replay_pool), max(min_rep, 8))]
    if len(replay_slice) < min_rep:
        # Cycle existing real replay records only if pool is tiny
        replay_slice = [replay_pool[i % len(replay_pool)] for i in range(min_rep)]

    alpha = float(spec.get("alpha", state.get("alpha", rank * 2)))
    seed = seed_offset + idx
    result: dict[str, Any] = {
        "id": lora_id,
        "family_id": int(spec.get("family_id", 0)),
        "family": str(spec.get("family", "")),
        "rank": int(rank),
        "keywords": list(spec.get("keywords", [])),
        "licenses": list(spec.get("licenses", [])),
        "centroid": [round(float(x), 7) for x in _embed_text(
            f"{lora_id.replace('-', ' ')} {spec.get('family', '')} {' '.join(spec.get('keywords', []))}",
            dim=1024,
        ).tolist()],
    }

    qwen_summary = state["qwen_summary"]
    if qwen_summary is not None:
        qwen_out = output_dir / "loras_qwen35" / f"{lora_id}.gguf"
        qwen_res = train_lora_from_base_gguf(
            qwen_summary,
            train_samples=train_texts,
            replay_samples=replay_slice,
            rank=rank,
            alpha=alpha,
            steps=steps,
            lr=lr,
            output_path=qwen_out,
            lora_id=lora_id,
            seed=seed,
            resume_if_valid=resume_if_valid,
        )
        result["qwen35"] = qwen_res
        result["qwen35_path"] = qwen_res["output_path"]

    inkling_summary = state["inkling_summary"]
    if inkling_summary is not None:
        ink_out = output_dir / "loras_inkling2" / f"{lora_id}.gguf"
        ink_res = train_lora_from_base_gguf(
            inkling_summary,
            train_samples=train_texts,
            replay_samples=replay_slice,
            rank=rank,
            alpha=alpha,
            steps=steps,
            lr=lr,
            output_path=ink_out,
            lora_id=lora_id,
            seed=seed + 1000,
            resume_if_valid=resume_if_valid,
        )
        result["inkling2"] = ink_res
        result["inkling2_path"] = ink_res["output_path"]

    qwen4_summary = state.get("qwen4_summary")
    if qwen4_summary is not None:
        qwen4_out = output_dir / "loras_qwen4_35b_a3b" / f"{lora_id}.gguf"
        qwen4_res = train_lora_from_base_gguf(
            qwen4_summary,
            train_samples=train_texts,
            replay_samples=replay_slice,
            rank=rank,
            alpha=alpha,
            steps=steps,
            lr=lr,
            output_path=qwen4_out,
            lora_id=lora_id,
            seed=seed + 2000,
            resume_if_valid=resume_if_valid,
        )
        qwen4_res["replay_ratio"] = round(float(len(replay_slice) / float(len(train_texts))), 6)
        result["qwen4_35b_a3b"] = qwen4_res
        result["qwen4_35b_a3b_path"] = qwen4_res["output_path"]

    result["replay_ratio"] = round(float(len(replay_slice) / float(len(train_texts))), 6)
    return result


def _distill_one_cartridge_worker(task: tuple[int, dict[str, Any]]) -> dict[str, Any]:
    idx, spec = task
    state = _WORKER_STATE
    datasets_root: Path = state["datasets_root"]
    registry_map: dict[str, dict[str, Any]] = state["registry_map"]
    replay_pool: list[str] = state["replay_pool"]
    output_dir: Path = state["output_dir"]

    scope = str(spec.get("scope", "commercial_clean"))
    target = "homelab_cartridge" if scope == "personal_homelab_cartridge_only" else "cartridge_commercial"
    ds_keys = list(spec.get("dataset_keys", []))
    per_source_lists: list[list[str]] = []
    per_source_limit = max(8, math.ceil(32 / max(1, len(ds_keys)))) if ds_keys else 32
    for ds_key in ds_keys:
        entry = registry_map[ds_key]
        recs = load_dataset_records(
            datasets_root,
            entry,
            max_records=max(per_source_limit, 16),
            target=target,
            record_offset=idx * 5,
        )
        per_source_lists.append(recs)

    texts: list[str] = []
    round_idx = 0
    while len(texts) < 32 and per_source_lists:
        added_this_round = False
        for recs in per_source_lists:
            if round_idx < len(recs):
                texts.append(recs[round_idx])
                added_this_round = True
                if len(texts) >= 32:
                    break
        if not added_this_round:
            break
        round_idx += 1
    min_rep = max(4, math.ceil(0.15 * len(texts)))
    replay_slice = [replay_pool[i % len(replay_pool)] for i in range(min_rep)]

    return distill_single_cartridge(
        spec=spec,
        texts=texts,
        replay_texts=replay_slice,
        d_model=256,
        k_tokens=16,
        output_dir=output_dir / "cartridges",
    )


def verify_and_reuse_kvtc_cartridge(
    spec: dict[str, Any],
    source_cartridges_dir: Path | str,
    output_dir: Path | str | None = None,
    *,
    min_compression_ratio: float = 16.0,
    min_cosine_similarity: float = 0.995,
) -> dict[str, Any]:
    """Verify an existing `.kvtc` + `.codec.npz` + `.meta.json` pack (>=16x, >=0.995) and reuse it without re-distilling."""
    if not isinstance(spec, dict) or not str(spec.get("id", "")).strip():
        raise SwarmPartitionOrBenchmarkError("Cartridge spec must include a non-empty 'id'.")
    pack_id = str(spec["id"]).strip()
    src_dir = Path(source_cartridges_dir)
    if (src_dir / "cartridges").is_dir() and not (src_dir / f"{pack_id}.kvtc").is_file():
        src_dir = src_dir / "cartridges"

    kvtc_src = src_dir / f"{pack_id}.kvtc"
    codec_src = src_dir / f"{pack_id}.codec.npz"
    meta_src = src_dir / f"{pack_id}.meta.json"
    missing = [p.name for p in (kvtc_src, codec_src, meta_src) if not p.is_file()]
    if missing:
        raise SwarmPartitionOrBenchmarkError(
            f"Missing KVTC cartridge artifact(s) for '{pack_id}' in '{src_dir.as_posix()}': {missing}"
        )

    try:
        meta_obj = json.loads(meta_src.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SwarmPartitionOrBenchmarkError(f"Invalid meta JSON for '{pack_id}': {exc}") from exc
    if not isinstance(meta_obj, dict):
        raise SwarmPartitionOrBenchmarkError(f"Meta JSON for '{pack_id}' must be an object.")

    expected_scope = str(spec.get("scope") or "commercial_clean")
    meta_scope = str(meta_obj.get("scope") or "")
    meta_lic = str(meta_obj.get("license") or "")
    meta_lics = [str(x) for x in (meta_obj.get("licenses") or [])]
    meta_is_nc = (
        meta_scope == "personal_homelab_cartridge_only"
        or "cc-by-nc" in meta_lic.lower()
        or "-nc-" in meta_lic.lower()
        or any("cc-by-nc" in x.lower() or "-nc-" in x.lower() for x in meta_lics)
    )
    if expected_scope == "commercial_clean" and meta_is_nc:
        raise SwarmPartitionOrBenchmarkError(
            f"NC license/scope leaked into commercial cartridge '{pack_id}'."
        )

    kvtc_bytes = kvtc_src.read_bytes()
    try:
        codec_obj = SwarmGateway._load_codec_npz(codec_src)
        recon = decompress_kv_state(kvtc_bytes, codec_obj)
    except Exception as exc:
        raise SwarmPartitionOrBenchmarkError(
            f"Corrupt KVTC payload or codec for '{pack_id}': {exc}"
        ) from exc
    if not np.all(np.isfinite(recon)):
        raise SwarmPartitionOrBenchmarkError(f"Non-finite KVTC reconstruction for '{pack_id}'.")

    raw_bytes = int(recon.nbytes)
    compressed_bytes = int(len(kvtc_bytes))
    actual_ratio = float(raw_bytes / compressed_bytes) if compressed_bytes > 0 else 0.0
    try:
        meta_ratio = float(meta_obj["compression_ratio"])
        meta_cos = float(meta_obj["cosine_similarity"])
    except (KeyError, TypeError, ValueError) as exc:
        raise SwarmPartitionOrBenchmarkError(
            f"Missing or invalid KVTC metrics in '{meta_src.name}': {exc}"
        ) from exc

    if actual_ratio < min_compression_ratio or meta_ratio < min_compression_ratio:
        raise SwarmPartitionOrBenchmarkError(
            f"KVTC compression gate failed for '{pack_id}': actual={actual_ratio:.2f}x, "
            f"meta={meta_ratio:.2f}x (required >= {min_compression_ratio:.1f}x)."
        )
    if not math.isfinite(meta_cos) or meta_cos < min_cosine_similarity:
        raise SwarmPartitionOrBenchmarkError(
            f"KVTC cosine gate failed for '{pack_id}': cos={meta_cos:.5f} "
            f"(required >= {min_cosine_similarity:.3f})."
        )

    if output_dir is not None:
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        dest_kvtc = out_root / kvtc_src.name
        dest_codec = out_root / codec_src.name
        dest_meta = out_root / meta_src.name
        if out_root.resolve() != src_dir.resolve():
            shutil.copy2(kvtc_src, dest_kvtc)
            shutil.copy2(codec_src, dest_codec)
            copied_meta = dict(meta_obj)
            copied_meta["kvtc_path"] = dest_kvtc.as_posix()
            copied_meta["codec_path"] = dest_codec.as_posix()
            _atomic_write_json(dest_meta, copied_meta)
    else:
        dest_kvtc = kvtc_src
        dest_codec = codec_src
        dest_meta = meta_src

    return {
        "cartridge_id": pack_id,
        "pillar_id": int(meta_obj.get("pillar_id", spec.get("pillar_id", 0))),
        "pillar": str(meta_obj.get("pillar", spec.get("pillar", "general"))),
        "scope": str(meta_obj.get("scope", expected_scope)),
        "license": meta_lic or str(spec.get("license") or "apache-2.0"),
        "keywords": list(meta_obj.get("keywords") or spec.get("keywords") or []),
        "dtype": str(meta_obj.get("dtype", "bfloat16")),
        "replay_ratio": float(meta_obj.get("replay_ratio", 0.15)),
        "entity_span_count": int(meta_obj.get("entity_span_count", 0)),
        "reflection_qa_count": len(meta_obj.get("reflection_qa_pairs") or []),
        "anchor_summary": str(meta_obj.get("anchor_summary", "")),
        "kvtc_path": dest_kvtc.as_posix(),
        "codec_path": dest_codec.as_posix(),
        "meta_path": dest_meta.as_posix(),
        "compression_ratio": float(min(actual_ratio, meta_ratio)),
        "cosine_similarity": float(meta_cos),
        "raw_bytes": int(meta_obj.get("raw_bytes", raw_bytes)),
        "compressed_bytes": compressed_bytes,
        "mse": float(meta_obj.get("mse", 0.0)),
        "reused": True,
    }


def distill_qwen4_super_mini(
    lora_paths: Sequence[str | Path],
    output_path: str | Path,
    base_gguf: str | Path | dict[str, Any],
    *,
    target_rank: int = 24,
    target_alpha: float = 48.0,
    min_energy: float = QWEN4_SUPER_MINI_MIN_ENERGY,
    merge_weights: Sequence[float] | None = None,
) -> dict[str, Any]:
    """QR-SVD distill Qwen4-35B-A3B LoRA adapters into an r=24, alpha=48 Super-Mini-Adapter (>=0.80 energy)."""
    src_paths = [Path(p) for p in lora_paths]
    if not src_paths:
        raise GGUFLoRATrainerError("lora_paths must be non-empty for Qwen4 Super-Mini distillation.")
    for sp in src_paths:
        if not sp.is_file():
            raise GGUFLoRATrainerError(f"Missing Qwen4 source LoRA GGUF: {sp.as_posix()}")

    summary = base_gguf if isinstance(base_gguf, dict) else extract_model_summary_from_gguf(base_gguf)
    weights = (
        list(merge_weights)
        if merge_weights is not None
        else [1.0 / float(len(src_paths))] * len(src_paths)
    )
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".tmp_q4_svd_", dir=out_p.parent) as tmp_dir:
        staged_out = Path(tmp_dir) / out_p.name
        receipt = distill_super_mini_lora_gguf(
            src_paths,
            staged_out,
            target_rank=int(target_rank),
            target_alpha=float(target_alpha),
            merge_weights=weights,
            base_gguf=summary,
            architecture=str(summary["architecture"]),
            apply_loop_scaling=False,
        )
        mean_e = float(receipt["mean_energy_retained"])
        if not math.isfinite(mean_e) or mean_e < min_energy:
            raise GGUFLoRATrainerError(
                f"Qwen4-35B-A3B Super-Mini QR-SVD Frobenius spectral energy {mean_e:.4f} "
                f"is below required >= {min_energy:.2f}."
            )
        os.replace(staged_out, out_p)
    receipt["output_path"] = out_p.as_posix()
    return receipt


def train_all_swarm(
    datasets_registry: Path | str,
    datasets_root: Path | str,
    qwen_gguf: Path | str | None,
    inkling_gguf: Path | str | None,
    output_dir: Path | str,
    workers: int = 60,
    commercial_only: bool = False,
    max_loras: int | None = None,
    max_cartridges: int | None = None,
    rank: int = 16,
    steps: int = 24,
    *,
    qwen4_gguf: Path | str | None = None,
    alpha: float | None = None,
    lr: float = 0.08,
    resume_if_valid: bool = True,
    reuse_cartridges_dir: Path | str | None = None,
    distill_super_mini: bool = False,
    super_mini_min_energy: float = QWEN4_SUPER_MINI_MIN_ENERGY,
) -> dict[str, Any]:
    """Train all 124 Qwen3.8 / Inkling-2 / Qwen4-35B-A3B LoRAs and distill or reuse 260 (or 245 commercial) KVTC Cartridges."""
    if workers < 1:
        raise SwarmPartitionOrBenchmarkError(f"workers must be >= 1, got {workers}.")

    eff_alpha = float(alpha) if alpha is not None else float(int(rank) * 2)
    reg_path = Path(datasets_registry)
    ds_root = Path(datasets_root)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    registry_map = _load_registry_map(reg_path)
    lora_specs = build_124_lora_taxonomy(reg_path)
    cartridge_specs = build_245_cartridge_taxonomy(reg_path, commercial_only=commercial_only)

    if max_loras is not None:
        if max_loras < 0:
            raise SwarmPartitionOrBenchmarkError(f"max_loras must be >= 0, got {max_loras}.")
        lora_specs = lora_specs[:max_loras]
    if max_cartridges is not None:
        if max_cartridges < 0:
            raise SwarmPartitionOrBenchmarkError(f"max_cartridges must be >= 0, got {max_cartridges}.")
        cartridge_specs = cartridge_specs[:max_cartridges]

    # Verify zero cc-by-nc in LoRAs and (if commercial_only) zero NC in Cartridges
    nc_in_loras = sum(
        1
        for spec in lora_specs
        if any("cc-by-nc" in str(lic).lower() or "-nc-" in str(lic).lower() for lic in spec.get("licenses", []))
    )
    if nc_in_loras > 0:
        raise SwarmPartitionOrBenchmarkError(f"Found {nc_in_loras} cc-by-nc LoRA specs.")

    if commercial_only:
        for cspec in cartridge_specs:
            if cspec.get("scope") != "commercial_clean" or any(
                "cc-by-nc" in str(lic).lower() or "-nc-" in str(lic).lower()
                for lic in cspec.get("licenses", [])
            ):
                raise SwarmPartitionOrBenchmarkError(
                    f"Non-commercial cartridge '{cspec.get('id')}' leaked into commercial_only run."
                )

    qwen_summary = extract_model_summary_from_gguf(qwen_gguf) if qwen_gguf is not None else None
    inkling_summary = extract_model_summary_from_gguf(inkling_gguf) if inkling_gguf is not None else None
    qwen4_summary = extract_model_summary_from_gguf(qwen4_gguf) if qwen4_gguf is not None else None
    replay_pool = _collect_replay_pool(registry_map, ds_root)

    lora_tasks = (
        list(enumerate(lora_specs))
        if (qwen_summary is not None or inkling_summary is not None or qwen4_summary is not None)
        else []
    )
    reused_count = 0
    cart_results: list[dict[str, Any]] = []
    if reuse_cartridges_dir is not None:
        cart_tasks: list[tuple[int, dict[str, Any]]] = []
        for cspec in cartridge_specs:
            cart_results.append(
                verify_and_reuse_kvtc_cartridge(
                    cspec,
                    reuse_cartridges_dir,
                    out_dir / "cartridges",
                )
            )
        reused_count = len(cart_results)
    else:
        cart_tasks = list(enumerate(cartridge_specs))

    lora_results: list[dict[str, Any]] = []

    total_tasks = len(lora_tasks) + len(cart_tasks)
    eff_workers = min(int(workers), max(1, total_tasks))

    if total_tasks > 0:
        if eff_workers <= 1:
            _init_worker_state(
                qwen_summary,
                inkling_summary,
                registry_map,
                str(ds_root),
                replay_pool,
                rank,
                steps,
                str(out_dir),
                alpha=eff_alpha,
                lr=float(lr),
                resume_if_valid=bool(resume_if_valid),
                qwen4_summary=qwen4_summary,
            )
            lora_results = [_train_one_lora_worker(t) for t in lora_tasks]
            if cart_tasks:
                cart_results = [_distill_one_cartridge_worker(t) for t in cart_tasks]
        else:
            with ProcessPoolExecutor(
                max_workers=eff_workers,
                initializer=_init_worker_state,
                initargs=(
                    qwen_summary,
                    inkling_summary,
                    registry_map,
                    str(ds_root),
                    replay_pool,
                    int(rank),
                    int(steps),
                    str(out_dir),
                    eff_alpha,
                    float(lr),
                    bool(resume_if_valid),
                    100,
                    qwen4_summary,
                ),
            ) as pool:
                lora_futs = {pool.submit(_train_one_lora_worker, t): t[0] for t in lora_tasks}
                cart_futs = {pool.submit(_distill_one_cartridge_worker, t): t[0] for t in cart_tasks}

                lora_by_idx: dict[int, dict[str, Any]] = {}
                for fut in as_completed(lora_futs):
                    idx = lora_futs[fut]
                    lora_by_idx[idx] = fut.result()
                lora_results = [lora_by_idx[i] for i in sorted(lora_by_idx)]

                if cart_tasks:
                    cart_by_idx: dict[int, dict[str, Any]] = {}
                    for fut in as_completed(cart_futs):
                        idx = cart_futs[fut]
                        cart_by_idx[idx] = fut.result()
                    cart_results = [cart_by_idx[i] for i in sorted(cart_by_idx)]

    # Verify loss reduction across 100% of trained LoRAs
    qwen_count = 0
    inkling_count = 0
    qwen4_count = 0
    for rec in lora_results:
        if "qwen35" in rec:
            qwen_count += 1
            if not (rec["qwen35"]["val_loss_after"] < rec["qwen35"]["val_loss_before"]):
                raise GGUFLoRATrainerError(f"Qwen3.5 LoRA '{rec['id']}' failed loss drop check.")
        if "inkling2" in rec:
            inkling_count += 1
            if not (rec["inkling2"]["val_loss_after"] < rec["inkling2"]["val_loss_before"]):
                raise GGUFLoRATrainerError(f"Inkling2 LoRA '{rec['id']}' failed loss drop check.")
        if "qwen4_35b_a3b" in rec:
            qwen4_count += 1
            if not (rec["qwen4_35b_a3b"]["val_loss_after"] < rec["qwen4_35b_a3b"]["val_loss_before"]):
                raise GGUFLoRATrainerError(f"Qwen4-35B-A3B LoRA '{rec['id']}' failed loss drop check.")

    for c_rec in cart_results:
        if c_rec["compression_ratio"] < 16.0 or c_rec["cosine_similarity"] < 0.995:
            raise SwarmPartitionOrBenchmarkError(
                f"KVTC gate failed for '{c_rec['cartridge_id']}'."
            )

    qwen4_super_mini_res: dict[str, Any] | None = None
    if distill_super_mini and qwen4_summary is not None and qwen4_count > 0:
        qwen4_paths = [Path(rec["qwen4_35b_a3b"]["output_path"]) for rec in lora_results if "qwen4_35b_a3b" in rec]
        qwen4_sm_out = out_dir / "super_mini_adapters" / QWEN4_SUPER_MINI_FILENAME
        qwen4_super_mini_res = distill_qwen4_super_mini(
            qwen4_paths,
            qwen4_sm_out,
            qwen4_summary,
            target_rank=24,
            target_alpha=48.0,
            min_energy=float(super_mini_min_energy),
        )

    swarm_index_path = out_dir / "swarm_index.json"
    existing_idx: dict[str, Any] = {}
    if swarm_index_path.is_file():
        try:
            loaded_existing = json.loads(swarm_index_path.read_text(encoding="utf-8"))
            if isinstance(loaded_existing, dict):
                existing_idx = loaded_existing
        except Exception:
            existing_idx = {}

    # Preserve prior architecture fields if running an additive model pass (e.g. --qwen4-gguf only)
    existing_by_id = {
        str(item.get("id")): item
        for item in (existing_idx.get("loras") or [])
        if isinstance(item, dict) and item.get("id")
    }
    merged_loras: list[dict[str, Any]] = []
    for rec in lora_results:
        merged = dict(existing_by_id.get(rec["id"], {}))
        merged.update(rec)
        merged_loras.append(merged)

    super_mini_map = dict(existing_idx.get("super_mini_adapters") or {}) if isinstance(existing_idx.get("super_mini_adapters"), dict) else {}
    if qwen4_super_mini_res is not None:
        super_mini_map["qwen4_35b_a3b"] = f"super_mini_adapters/{QWEN4_SUPER_MINI_FILENAME}"

    ratios = [c["compression_ratio"] for c in cart_results]
    cosines = [c["cosine_similarity"] for c in cart_results]
    homelab_count = sum(1 for c in cart_results if c["scope"] == "personal_homelab_cartridge_only")
    comm_count = len(cart_results) - homelab_count

    eff_qwen_count = sum(1 for rec in merged_loras if "qwen35" in rec)
    eff_inkling_count = sum(1 for rec in merged_loras if "inkling2" in rec)
    eff_qwen4_count = sum(1 for rec in merged_loras if "qwen4_35b_a3b" in rec)

    swarm_index: dict[str, Any] = {
        "schema_version": "5.0.0",
        "commercial_only": bool(commercial_only),
        "qwen_gguf": Path(qwen_gguf).as_posix() if qwen_gguf is not None else existing_idx.get("qwen_gguf"),
        "inkling_gguf": Path(inkling_gguf).as_posix() if inkling_gguf is not None else existing_idx.get("inkling_gguf"),
        "qwen4_gguf": Path(qwen4_gguf).as_posix() if qwen4_gguf is not None else existing_idx.get("qwen4_gguf"),
        "loras": merged_loras,
        "cartridges": [
            {
                "id": c["cartridge_id"],
                "pillar_id": c["pillar_id"],
                "pillar": c["pillar"],
                "scope": c["scope"],
                "license": c["license"],
                "keywords": list(c.get("keywords") or []),
                "kvtc_path": c["kvtc_path"],
                "codec_path": c["codec_path"],
                "meta_path": c["meta_path"],
                "anchor_summary": c["anchor_summary"],
                "compression_ratio": c["compression_ratio"],
                "cosine_similarity": c["cosine_similarity"],
            }
            for c in cart_results
        ],
        "summary": {
            "qwen35_loras_trained": eff_qwen_count,
            "inkling2_loras_trained": eff_inkling_count,
            "qwen4_35b_a3b_loras_trained": eff_qwen4_count,
            "total_cartridges_distilled": len(cart_results),
            "reused_cartridges_count": reused_count,
            "commercial_cartridges": comm_count,
            "homelab_nc_cartridges": homelab_count,
            "cc_by_nc_in_loras": 0,
        },
    }
    if super_mini_map:
        swarm_index["super_mini_adapters"] = super_mini_map

    _atomic_write_json(swarm_index_path, swarm_index)

    out_receipt: dict[str, Any] = {
        "status": "PASS",
        "swarm_index_path": swarm_index_path.as_posix(),
        "commercial_only": bool(commercial_only),
        "workers": int(eff_workers),
        "total_loras_specs": len(lora_specs),
        "qwen35_loras_trained": qwen_count,
        "inkling2_loras_trained": inkling_count,
        "qwen4_35b_a3b_loras_trained": qwen4_count,
        "all_loras_loss_dropped": True,
        "cc_by_nc_in_loras": 0,
        "total_cartridges_distilled": len(cart_results),
        "reused_cartridges_count": reused_count,
        "commercial_cartridges": comm_count,
        "homelab_nc_cartridges": homelab_count,
        "min_kvtc_compression_ratio": float(min(ratios)) if ratios else 0.0,
        "mean_kvtc_compression_ratio": float(sum(ratios) / len(ratios)) if ratios else 0.0,
        "min_kvtc_cosine_similarity": float(min(cosines)) if cosines else 0.0,
        "mean_kvtc_cosine_similarity": float(sum(cosines) / len(cosines)) if cosines else 0.0,
        "loras": merged_loras,
        "cartridges": cart_results,
    }
    if qwen4_super_mini_res is not None:
        out_receipt["qwen4_35b_a3b_super_mini"] = qwen4_super_mini_res
    return out_receipt


def _build_index_lora_manager(lora_entries: list[dict[str, Any]]) -> LRUCompositeLoRAManager:
    lora_specs: list[dict[str, Any]] = []
    for entry in lora_entries:
        spec: dict[str, Any] = {
            "id": entry["id"],
            "family_id": entry.get("family_id", 0),
            "family": entry.get("family", ""),
            "rank": entry.get("rank", 16),
            "keywords": entry.get("keywords", []),
            "qwen35_path": entry.get("qwen35_path"),
            "inkling2_path": entry.get("inkling2_path"),
            "qwen4_35b_a3b_path": entry.get("qwen4_35b_a3b_path"),
        }
        if "routing_enabled" in entry:
            spec["routing_enabled"] = entry["routing_enabled"]
        if "superseded_by" in entry:
            spec["superseded_by"] = entry["superseded_by"]
        if "centroid" in entry:
            spec["centroid"] = np.asarray(entry["centroid"], dtype=np.float64)
        lora_specs.append(spec)
    return LRUCompositeLoRAManager(
        lora_specs=lora_specs,
        max_cpu_loras=max(128, len(lora_specs) + 4),
    )


def _resolve_index_file(idx_dir: Path, raw_p: str) -> Path:
    cand = Path(raw_p)
    if cand.is_file():
        return cand
    rel_cand = idx_dir / raw_p.lstrip("/")
    if rel_cand.is_file():
        return rel_cand
    return idx_dir / "cartridges" / Path(raw_p).name


def _collect_available_cartridges(
    idx_dir: Path,
    cart_entries: list[dict[str, Any]],
) -> list[tuple[dict[str, Any], Path, Path, Path]]:
    available_cart_entries: list[tuple[dict[str, Any], Path, Path, Path]] = []
    missing_first: Path | None = None
    for c_entry in cart_entries:
        meta_path = _resolve_index_file(idx_dir, str(c_entry["meta_path"]))
        kvtc_path = _resolve_index_file(idx_dir, str(c_entry["kvtc_path"]))
        codec_path = _resolve_index_file(idx_dir, str(c_entry["codec_path"]))
        missing_part = next(
            (p for p in (meta_path, kvtc_path, codec_path) if not p.is_file()),
            None,
        )
        if missing_part is None:
            available_cart_entries.append((c_entry, meta_path, kvtc_path, codec_path))
        elif missing_first is None:
            missing_first = missing_part

    if cart_entries and not available_cart_entries and missing_first is not None:
        raise FileNotFoundError(
            f"No indexed cartridge artifacts found on disk (first missing: {missing_first.as_posix()})"
        )
    return available_cart_entries


def _build_index_cartridge_specs(
    available_cart_entries: list[tuple[dict[str, Any], Path, Path, Path]],
) -> list[dict[str, Any]]:
    return [
        {
            "id": c_entry["id"],
            "pillar_id": c_entry.get("pillar_id", 0),
            "pillar": c_entry.get("pillar", ""),
            "scope": c_entry.get("scope", "commercial_clean"),
            "licenses": [c_entry.get("license", "apache-2.0")],
            "keywords": list(c_entry.get("keywords") or []),
            "entity_anchors": list(c_entry.get("entity_anchors") or []),
            "anchor_summary": str(c_entry.get("anchor_summary") or ""),
            "datasets": [],
        }
        for c_entry, _, _, _ in available_cart_entries
    ]


def _hydrate_cartridge_metadata(
    cart_entry: dict[str, Any],
    meta_data: dict[str, Any],
) -> None:
    if "centroid" in meta_data:
        cart_entry["centroid"] = np.asarray(meta_data["centroid"], dtype=np.float64)
    if not cart_entry.get("entity_anchors") and meta_data.get("entity_anchors"):
        cart_entry["entity_anchors"] = tuple(
            str(a).strip().lower()
            for a in (meta_data.get("entity_anchors") or [])
            if len(str(a).strip()) >= 5
        )
    if int(meta_data.get("pillar_id", 0)) in (9, 10):
        cart_entry["domain_tokens"] = frozenset(_extract_p9_domain_tokens(meta_data))


def _register_index_cartridges(
    gateway: SwarmGateway,
    orchestrator: AutoOrchestratorMiddleware,
    available_cart_entries: list[tuple[dict[str, Any], Path, Path, Path]],
    *,
    lazy_cartridges: bool,
) -> None:
    for c_entry, meta_path, kvtc_path, codec_path in available_cart_entries:
        cid = str(c_entry["id"])
        meta_data = json.loads(meta_path.read_text(encoding="utf-8"))
        if cid in orchestrator._cartridges:
            _hydrate_cartridge_metadata(orchestrator._cartridges[cid], meta_data)

        domain_anchor = str(meta_data.get("anchor_summary") or c_entry.get("anchor_summary") or "")
        if lazy_cartridges:
            gateway.register_kvtc_cartridge(
                cartridge_id=cid,
                domain_anchor=domain_anchor,
                kvtc_path=kvtc_path,
                codec_path=codec_path,
            )
        else:
            codec = SwarmGateway._load_codec_npz(codec_path)
            gateway.register_kvtc_cartridge(
                cartridge_id=cid,
                kvtc_payload=kvtc_path.read_bytes(),
                codec=codec,
                domain_anchor=domain_anchor,
            )


def load_swarm_gateway_from_index(
    swarm_index_path: str | Path,
    qwen_backend_url: str | None = None,
    inkling_backend_url: str | None = None,
    transport: Any = None,
    *,
    lazy_cartridges: bool = True,
    default_lora_scale: float = 0.35,
    cartridge_lru_capacity: int = 16,
) -> SwarmGateway:
    """Instantiate a memory-lean SwarmGateway from `swarm_index.json` with lazy LRU KVTC loading."""
    idx_path = Path(swarm_index_path)
    if not idx_path.is_file():
        raise SwarmPartitionOrBenchmarkError(f"swarm_index.json not found: {idx_path.as_posix()}")

    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    lora_entries = list(idx_data.get("loras", []))
    cart_entries = list(idx_data.get("cartridges", []))
    commercial_only = bool(idx_data.get("commercial_only", False))

    lora_mgr = _build_index_lora_manager(lora_entries)
    available_cart_entries = _collect_available_cartridges(idx_path.resolve().parent, cart_entries)
    cartridge_specs = _build_index_cartridge_specs(available_cart_entries)

    orchestrator = AutoOrchestratorMiddleware(
        lora_manager=lora_mgr,
        cartridge_specs=cartridge_specs,
        commercial_only=commercial_only,
        lora_min_cosine=0.20,
    )
    gateway = SwarmGateway(
        qwen_backend_url=qwen_backend_url,
        inkling_backend_url=inkling_backend_url,
        orchestrator=orchestrator,
        commercial_only=commercial_only,
        transport=transport,
        default_lora_scale=default_lora_scale,
        cartridge_lru_capacity=cartridge_lru_capacity,
    )
    _register_index_cartridges(
        gateway,
        orchestrator,
        available_cart_entries,
        lazy_cartridges=lazy_cartridges,
    )
    gateway._swarm_index = idx_data  # type: ignore[attr-defined]
    return gateway


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically via same-directory temp file + os.replace with try/finally cleanup."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(rendered)
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _run_additive_expansion(
    *,
    expansion_name: str,
    lora_specs: list[dict[str, Any]],
    cartridge_specs: list[dict[str, Any]],
    expected_pillar_id: int,
    lora_count_key: str,
    cartridge_count_key: str,
    dry_run_plan_filename: str,
    seed_offset: int,
    datasets_registry: Path | str,
    datasets_root: Path | str,
    qwen_gguf: Path | str | None,
    inkling_gguf: Path | str | None,
    output_dir: Path | str,
    qwen4_gguf: Path | str | None,
    swarm_index_path: Path | str | None,
    workers: int,
    max_loras: int | None,
    max_cartridges: int | None,
    rank: int,
    alpha: float,
    steps: int,
    lr: float,
    resume_if_valid: bool,
    dry_run: bool,
    reuse_cartridges_dir: Path | str | None,
    redistill_qwen4_super_mini: bool,
    qwen4_min_energy: float,
) -> dict[str, Any]:
    """Shared additive expansion runner for Science (Pillar-9) and Polyglot Code (Pillar-10)."""
    if workers < 1:
        raise SwarmPartitionOrBenchmarkError(f"workers must be >= 1, got {workers}.")
    if rank < 1:
        raise SwarmPartitionOrBenchmarkError(f"rank must be >= 1, got {rank}.")
    if not math.isfinite(float(alpha)) or float(alpha) <= 0.0:
        raise SwarmPartitionOrBenchmarkError(f"alpha must be finite and > 0, got {alpha}.")

    reg_path = Path(datasets_registry)
    ds_root = Path(datasets_root)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    idx_path = Path(swarm_index_path) if swarm_index_path is not None else out_dir / "swarm_index.json"

    registry_map = _load_registry_map(reg_path)

    if max_loras is not None:
        if max_loras < 0:
            raise SwarmPartitionOrBenchmarkError(f"max_loras must be >= 0, got {max_loras}.")
        lora_specs = lora_specs[:max_loras]
    if max_cartridges is not None:
        if max_cartridges < 0:
            raise SwarmPartitionOrBenchmarkError(f"max_cartridges must be >= 0, got {max_cartridges}.")
        cartridge_specs = cartridge_specs[:max_cartridges]

    for spec in lora_specs:
        if int(spec.get("rank", rank)) != int(rank):
            spec["rank"] = int(rank)
        spec["alpha"] = float(alpha)
        if spec.get("scope") != "commercial_clean" or any(
            "cc-by-nc" in str(lic).lower() or "-nc-" in str(lic).lower()
            for lic in spec.get("licenses", [])
        ):
            raise SwarmPartitionOrBenchmarkError(
                f"Non-commercial license leaked into {expansion_name} LoRA '{spec.get('id')}'."
            )

    for cspec in cartridge_specs:
        if int(cspec.get("pillar_id", 0)) != expected_pillar_id or cspec.get("scope") != "commercial_clean":
            raise SwarmPartitionOrBenchmarkError(
                f"{expansion_name} cartridge '{cspec.get('id')}' must have pillar_id={expected_pillar_id} "
                f"and scope='commercial_clean'."
            )
        if any(
            "cc-by-nc" in str(lic).lower() or "-nc-" in str(lic).lower()
            for lic in cspec.get("licenses", [])
        ):
            raise SwarmPartitionOrBenchmarkError(
                f"Non-commercial license leaked into {expansion_name} Cartridge '{cspec.get('id')}'."
            )

    if dry_run:
        unique_keys = list(
            dict.fromkeys(
                [k for sp in lora_specs for k in sp.get("dataset_keys", [])]
                + [k for csp in cartridge_specs for k in csp.get("dataset_keys", [])]
            )
        )
        present = 0
        for key in unique_keys:
            entry = registry_map.get(key)
            if entry is not None and _collect_ordered_files(_resolve_source_paths(ds_root, entry)):
                present += 1
        plan = {
            "status": "DRY_RUN",
            "datasets_registry": reg_path.as_posix(),
            "datasets_root": ds_root.as_posix(),
            "swarm_index_path": idx_path.as_posix(),
            lora_count_key: len(lora_specs),
            cartridge_count_key: len(cartridge_specs),
            "lora_ids": [sp["id"] for sp in lora_specs],
            "cartridge_ids": [csp["id"] for csp in cartridge_specs],
            "sources_present_on_disk": present,
            "sources_total": len(unique_keys),
            "rank": int(rank),
            "alpha": float(alpha),
            "cc_by_nc_in_loras": 0,
            "qwen_gguf": Path(qwen_gguf).as_posix() if qwen_gguf is not None else None,
            "inkling_gguf": Path(inkling_gguf).as_posix() if inkling_gguf is not None else None,
            "qwen4_gguf": Path(qwen4_gguf).as_posix() if qwen4_gguf is not None else None,
            "reuse_cartridges_dir": Path(reuse_cartridges_dir).as_posix() if reuse_cartridges_dir is not None else None,
        }
        plan_path = out_dir / dry_run_plan_filename
        _atomic_write_json(plan_path, plan)
        plan["dry_run_plan_path"] = plan_path.as_posix()
        return plan

    qwen_summary = extract_model_summary_from_gguf(qwen_gguf) if qwen_gguf is not None else None
    inkling_summary = extract_model_summary_from_gguf(inkling_gguf) if inkling_gguf is not None else None
    qwen4_summary = extract_model_summary_from_gguf(qwen4_gguf) if qwen4_gguf is not None else None

    if inkling_summary is not None and inkling_summary.get("architecture") in ("inkling2", "inkling2_loop"):
        if int(inkling_summary.get("num_loops", 1)) <= 1 or inkling_summary.get("loop_range") is None:
            raise GGUFLoRATrainerError(
                "Inkling2/inkling2_loop base GGUF must define num_loops > 1 and loop_range (blk.6..17) for alpha/3 scaling."
            )

    if lora_specs and qwen_summary is None and inkling_summary is None and qwen4_summary is None:
        raise ValueError(
            f"{expansion_name} requires at least one of qwen_gguf, inkling_gguf, or qwen4_gguf "
            "when LoRA training is enabled (use max_loras=0 or --dry-run to skip LoRAs)."
        )

    replay_pool = _collect_replay_pool(registry_map, ds_root)
    lora_tasks = list(enumerate(lora_specs))

    reused_count = 0
    cart_results: list[dict[str, Any]] = []
    if reuse_cartridges_dir is not None:
        cart_tasks: list[tuple[int, dict[str, Any]]] = []
        for cspec in cartridge_specs:
            cart_results.append(
                verify_and_reuse_kvtc_cartridge(
                    cspec,
                    reuse_cartridges_dir,
                    out_dir / "cartridges",
                )
            )
        reused_count = len(cart_results)
    else:
        cart_tasks = list(enumerate(cartridge_specs))

    lora_results: list[dict[str, Any]] = []

    total_tasks = len(lora_tasks) + len(cart_tasks)
    eff_workers = min(int(workers), max(1, total_tasks))

    if total_tasks > 0:
        if eff_workers <= 1:
            _init_worker_state(
                qwen_summary,
                inkling_summary,
                registry_map,
                str(ds_root),
                replay_pool,
                rank,
                steps,
                str(out_dir),
                alpha=float(alpha),
                lr=float(lr),
                resume_if_valid=bool(resume_if_valid),
                seed_offset=seed_offset,
                qwen4_summary=qwen4_summary,
            )
            lora_results = [_train_one_lora_worker(t) for t in lora_tasks]
            if cart_tasks:
                cart_results = [_distill_one_cartridge_worker(t) for t in cart_tasks]
        else:
            with ProcessPoolExecutor(
                max_workers=eff_workers,
                initializer=_init_worker_state,
                initargs=(
                    qwen_summary,
                    inkling_summary,
                    registry_map,
                    str(ds_root),
                    replay_pool,
                    int(rank),
                    int(steps),
                    str(out_dir),
                    float(alpha),
                    float(lr),
                    bool(resume_if_valid),
                    seed_offset,
                    qwen4_summary,
                ),
            ) as pool:
                lora_futs = {pool.submit(_train_one_lora_worker, t): t[0] for t in lora_tasks}
                cart_futs = {pool.submit(_distill_one_cartridge_worker, t): t[0] for t in cart_tasks}

                lora_by_idx: dict[int, dict[str, Any]] = {}
                for fut in as_completed(lora_futs):
                    idx = lora_futs[fut]
                    lora_by_idx[idx] = fut.result()
                lora_results = [lora_by_idx[i] for i in sorted(lora_by_idx)]

                if cart_tasks:
                    cart_by_idx: dict[int, dict[str, Any]] = {}
                    for fut in as_completed(cart_futs):
                        idx = cart_futs[fut]
                        cart_by_idx[idx] = fut.result()
                    cart_results = [cart_by_idx[i] for i in sorted(cart_by_idx)]

    if lora_specs and not lora_results:
        raise RuntimeError(f"{expansion_name} produced 0 trained LoRAs while LoRA training was enabled.")

    qwen_count = 0
    inkling_count = 0
    qwen4_count = 0
    expect_ink_loop = bool(
        inkling_summary is not None
        and inkling_summary.get("architecture") in ("inkling2", "inkling2_loop")
        and int(inkling_summary.get("num_loops", 1)) > 1
    )
    for rec in lora_results:
        if "qwen35" in rec:
            qwen_count += 1
            if not (rec["qwen35"]["val_loss_after"] < rec["qwen35"]["val_loss_before"]):
                raise GGUFLoRATrainerError(f"{expansion_name} Qwen3.5 LoRA '{rec['id']}' failed loss drop check.")
        if "inkling2" in rec:
            inkling_count += 1
            if not (rec["inkling2"]["val_loss_after"] < rec["inkling2"]["val_loss_before"]):
                raise GGUFLoRATrainerError(f"{expansion_name} Inkling2 LoRA '{rec['id']}' failed loss drop check.")
            if expect_ink_loop and not rec["inkling2"].get("scaled_loop_tensors"):
                raise GGUFLoRATrainerError(
                    f"{expansion_name} Inkling2 LoRA '{rec['id']}' missing blk.6..17 alpha/num_loops scaling."
                )
        if "qwen4_35b_a3b" in rec:
            qwen4_count += 1
            if not (rec["qwen4_35b_a3b"]["val_loss_after"] < rec["qwen4_35b_a3b"]["val_loss_before"]):
                raise GGUFLoRATrainerError(f"{expansion_name} Qwen4-35B-A3B LoRA '{rec['id']}' failed loss drop check.")

    for c_rec in cart_results:
        if c_rec["compression_ratio"] < 16.0 or c_rec["cosine_similarity"] < 0.995:
            raise SwarmPartitionOrBenchmarkError(
                f"{expansion_name} KVTC gate failed for '{c_rec['cartridge_id']}'."
            )

    new_cart_entries = [
        {
            "id": c["cartridge_id"],
            "pillar_id": c["pillar_id"],
            "pillar": c["pillar"],
            "scope": c["scope"],
            "license": c["license"],
            "keywords": list(c.get("keywords") or []),
            "kvtc_path": c["kvtc_path"],
            "codec_path": c["codec_path"],
            "meta_path": c["meta_path"],
            "anchor_summary": c["anchor_summary"],
            "compression_ratio": c["compression_ratio"],
            "cosine_similarity": c["cosine_similarity"],
        }
        for c in cart_results
    ]

    if idx_path.is_file():
        idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
        if not isinstance(idx_data, dict):
            raise SwarmPartitionOrBenchmarkError(f"Invalid swarm_index.json object at {idx_path.as_posix()}")
    else:
        idx_data = {
            "schema_version": "5.0.0",
            "commercial_only": True,
            "qwen_gguf": Path(qwen_gguf).as_posix() if qwen_gguf is not None else None,
            "inkling_gguf": Path(inkling_gguf).as_posix() if inkling_gguf is not None else None,
            "qwen4_gguf": Path(qwen4_gguf).as_posix() if qwen4_gguf is not None else None,
            "loras": [],
            "cartridges": [],
            "summary": {},
        }

    existing_loras = list(idx_data.get("loras") or [])
    new_lora_by_id = {rec["id"]: rec for rec in lora_results}
    merged_loras: list[dict[str, Any]] = []
    seen_lora_ids: set[str] = set()
    for old_rec in existing_loras:
        lid = str(old_rec.get("id") or "")
        if lid in new_lora_by_id:
            new_rec = dict(new_lora_by_id[lid])
            merged_rec = dict(old_rec)
            merged_rec.update(new_rec)
            for m_key, p_key in (
                ("qwen35", "qwen35_path"),
                ("inkling2", "inkling2_path"),
                ("qwen4_35b_a3b", "qwen4_35b_a3b_path"),
            ):
                if m_key not in new_rec and m_key in old_rec:
                    merged_rec[m_key] = old_rec[m_key]
                if p_key not in new_rec and p_key in old_rec:
                    merged_rec[p_key] = old_rec[p_key]
            merged_loras.append(merged_rec)
        else:
            merged_loras.append(old_rec)
        seen_lora_ids.add(lid)
    for new_rec in lora_results:
        if new_rec["id"] not in seen_lora_ids:
            merged_loras.append(new_rec)
            seen_lora_ids.add(new_rec["id"])

    existing_carts = list(idx_data.get("cartridges") or [])
    new_cart_by_id = {c["id"]: c for c in new_cart_entries}
    merged_carts: list[dict[str, Any]] = []
    seen_cart_ids: set[str] = set()
    for old_c in existing_carts:
        cid = str(old_c.get("id") or "")
        merged_carts.append(new_cart_by_id[cid] if cid in new_cart_by_id else old_c)
        seen_cart_ids.add(cid)
    for new_c in new_cart_entries:
        if new_c["id"] not in seen_cart_ids:
            merged_carts.append(new_c)
            seen_cart_ids.add(new_c["id"])

    idx_data["loras"] = merged_loras
    idx_data["cartridges"] = merged_carts
    if qwen_gguf is not None:
        idx_data["qwen_gguf"] = Path(qwen_gguf).as_posix()
    if inkling_gguf is not None:
        idx_data["inkling_gguf"] = Path(inkling_gguf).as_posix()
    if qwen4_gguf is not None:
        idx_data["qwen4_gguf"] = Path(qwen4_gguf).as_posix()

    qwen4_super_mini_res: dict[str, Any] | None = None
    if redistill_qwen4_super_mini and qwen4_summary is not None:
        qwen4_all_paths: list[Path] = []
        for rec in merged_loras:
            raw_p = rec.get("qwen4_35b_a3b_path") or (rec.get("qwen4_35b_a3b") or {}).get("output_path")
            if raw_p:
                cand = Path(str(raw_p))
                if not cand.is_file():
                    cand_rel = out_dir / str(raw_p).lstrip("/")
                    if cand_rel.is_file():
                        cand = cand_rel
                    else:
                        cand_sub = out_dir / "loras_qwen4_35b_a3b" / cand.name
                        if cand_sub.is_file():
                            cand = cand_sub
                qwen4_all_paths.append(cand)
        qwen4_sm_out = out_dir / "super_mini_adapters" / QWEN4_SUPER_MINI_FILENAME
        qwen4_super_mini_res = distill_qwen4_super_mini(
            qwen4_all_paths,
            qwen4_sm_out,
            qwen4_summary,
            target_rank=24,
            target_alpha=48.0,
            min_energy=float(qwen4_min_energy),
        )
        sm_map = dict(idx_data.get("super_mini_adapters") or {}) if isinstance(idx_data.get("super_mini_adapters"), dict) else {}
        sm_map["qwen4_35b_a3b"] = f"super_mini_adapters/{QWEN4_SUPER_MINI_FILENAME}"
        idx_data["super_mini_adapters"] = sm_map

    summary = dict(idx_data.get("summary") or {})
    homelab_total = sum(1 for c in merged_carts if c.get("scope") == "personal_homelab_cartridge_only")
    summary["qwen35_loras_trained"] = sum(1 for rec in merged_loras if "qwen35" in rec)
    summary["inkling2_loras_trained"] = sum(1 for rec in merged_loras if "inkling2" in rec)
    summary["qwen4_35b_a3b_loras_trained"] = sum(1 for rec in merged_loras if "qwen4_35b_a3b" in rec)
    summary["total_cartridges_distilled"] = len(merged_carts)
    summary["commercial_cartridges"] = len(merged_carts) - homelab_total
    summary["homelab_nc_cartridges"] = homelab_total
    summary["cc_by_nc_in_loras"] = 0
    summary["science_loras_trained"] = sum(
        1 for rec in merged_loras if str(rec.get("id", "")).startswith("lora-sci-")
    )
    summary["science_cartridges_distilled"] = sum(
        1 for c in merged_carts if int(c.get("pillar_id", 0)) == 9
    )
    summary["code_polyglot_loras_trained"] = sum(
        1 for rec in merged_loras if str(rec.get("id", "")).startswith("lora-code-") and str(rec.get("id", "")) != "lora-code-diff-search-replace"
    )
    summary["code_polyglot_cartridges_distilled"] = sum(
        1 for c in merged_carts if int(c.get("pillar_id", 0)) == 10
    )
    idx_data["summary"] = summary

    _atomic_write_json(idx_path, idx_data)

    ratios = [c["compression_ratio"] for c in cart_results]
    cosines = [c["cosine_similarity"] for c in cart_results]
    out_receipt: dict[str, Any] = {
        "status": "PASS",
        "swarm_index_path": idx_path.as_posix(),
        "workers": int(eff_workers),
        f"{lora_count_key}_trained": len(lora_results),
        "qwen35_loras_trained": qwen_count,
        "inkling2_loras_trained": inkling_count,
        "qwen4_35b_a3b_loras_trained": qwen4_count,
        "all_loras_loss_dropped": True,
        "cc_by_nc_in_loras": 0,
        f"{cartridge_count_key}_distilled": len(cart_results),
        "reused_cartridges_count": reused_count,
        "total_indexed_loras": len(merged_loras),
        "total_indexed_cartridges": len(merged_carts),
        "min_kvtc_compression_ratio": float(min(ratios)) if ratios else 0.0,
        "mean_kvtc_compression_ratio": float(sum(ratios) / len(ratios)) if ratios else 0.0,
        "min_kvtc_cosine_similarity": float(min(cosines)) if cosines else 0.0,
        "mean_kvtc_cosine_similarity": float(sum(cosines) / len(cosines)) if cosines else 0.0,
        "loras": lora_results,
        "cartridges": cart_results,
    }
    if qwen4_super_mini_res is not None:
        out_receipt["qwen4_35b_a3b_super_mini"] = qwen4_super_mini_res
    return out_receipt


def train_science_expansion(
    datasets_registry: Path | str = "configs/commercial_datasets_v5.json",
    datasets_root: Path | str = "datasets",
    qwen_gguf: Path | str | None = None,
    inkling_gguf: Path | str | None = None,
    output_dir: Path | str = "artifacts/swarm",
    *,
    qwen4_gguf: Path | str | None = None,
    swarm_index_path: Path | str | None = None,
    workers: int = 16,
    max_loras: int | None = None,
    max_cartridges: int | None = None,
    rank: int = 16,
    alpha: float = 32.0,
    steps: int = 24,
    lr: float = 0.08,
    resume_if_valid: bool = True,
    dry_run: bool = False,
    reuse_cartridges_dir: Path | str | None = None,
    redistill_qwen4_super_mini: bool = False,
    qwen4_min_energy: float = QWEN4_SUPER_MINI_MIN_ENERGY,
) -> dict[str, Any]:
    """Train 5 Science LoRAs (qwen35 + inkling2_loop + qwen4_35b_a3b) and distill or reuse 12 Pillar-9 KVTC Cartridges additively."""
    reg_path = Path(datasets_registry)
    return _run_additive_expansion(
        expansion_name="train_science_expansion",
        lora_specs=build_science_lora_specs(reg_path),
        cartridge_specs=build_science_cartridge_specs(reg_path),
        expected_pillar_id=9,
        lora_count_key="science_loras",
        cartridge_count_key="science_cartridges",
        dry_run_plan_filename="science_dry_run_plan.json",
        seed_offset=500,
        datasets_registry=datasets_registry,
        datasets_root=datasets_root,
        qwen_gguf=qwen_gguf,
        inkling_gguf=inkling_gguf,
        output_dir=output_dir,
        qwen4_gguf=qwen4_gguf,
        swarm_index_path=swarm_index_path,
        workers=workers,
        max_loras=max_loras,
        max_cartridges=max_cartridges,
        rank=rank,
        alpha=alpha,
        steps=steps,
        lr=lr,
        resume_if_valid=resume_if_valid,
        dry_run=dry_run,
        reuse_cartridges_dir=reuse_cartridges_dir,
        redistill_qwen4_super_mini=redistill_qwen4_super_mini,
        qwen4_min_energy=qwen4_min_energy,
    )


def train_code_polyglot_expansion(
    datasets_registry: Path | str = "configs/commercial_datasets_v5.json",
    datasets_root: Path | str = "datasets",
    qwen_gguf: Path | str | None = None,
    inkling_gguf: Path | str | None = None,
    output_dir: Path | str = "artifacts/swarm",
    *,
    qwen4_gguf: Path | str | None = None,
    swarm_index_path: Path | str | None = None,
    workers: int = 16,
    max_loras: int | None = None,
    max_cartridges: int | None = None,
    rank: int = 16,
    alpha: float = 32.0,
    steps: int = 24,
    lr: float = 0.08,
    resume_if_valid: bool = True,
    dry_run: bool = False,
    reuse_cartridges_dir: Path | str | None = None,
    redistill_qwen4_super_mini: bool = False,
    qwen4_min_energy: float = QWEN4_SUPER_MINI_MIN_ENERGY,
) -> dict[str, Any]:
    """Train 4 polyglot/diff LoRAs (qwen35 + inkling2_loop + qwen4_35b_a3b) and distill or reuse 6 Pillar-10 KVTC Cartridges additively."""
    reg_path = Path(datasets_registry)
    return _run_additive_expansion(
        expansion_name="train_code_polyglot_expansion",
        lora_specs=build_code_polyglot_lora_specs(reg_path),
        cartridge_specs=build_code_polyglot_cartridge_specs(reg_path),
        expected_pillar_id=10,
        lora_count_key="code_polyglot_loras",
        cartridge_count_key="code_polyglot_cartridges",
        dry_run_plan_filename="code_polyglot_dry_run_plan.json",
        seed_offset=700,
        datasets_registry=datasets_registry,
        datasets_root=datasets_root,
        qwen_gguf=qwen_gguf,
        inkling_gguf=inkling_gguf,
        output_dir=output_dir,
        qwen4_gguf=qwen4_gguf,
        swarm_index_path=swarm_index_path,
        workers=workers,
        max_loras=max_loras,
        max_cartridges=max_cartridges,
        rank=rank,
        alpha=alpha,
        steps=steps,
        lr=lr,
        resume_if_valid=resume_if_valid,
        dry_run=dry_run,
        reuse_cartridges_dir=reuse_cartridges_dir,
        redistill_qwen4_super_mini=redistill_qwen4_super_mini,
        qwen4_min_energy=qwen4_min_energy,
    )


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m cartridge_forge.swarm_trainer",
        description="Swarm Trainer CLI (full swarm & additive Science expansion).",
    )
    parser.add_argument(
        "--science-expansion",
        action="store_true",
        help="Train 5 Science LoRAs and distill or reuse 12 Pillar-9 KVTC Cartridges additively",
    )
    parser.add_argument(
        "--code-polyglot-expansion",
        action="store_true",
        help="Train 4 polyglot/diff LoRAs and distill or reuse 6 Pillar-10 KVTC Cartridges additively",
    )
    parser.add_argument("--datasets", default="configs/commercial_datasets_v5.json", help="Dataset registry JSON")
    parser.add_argument("--datasets-root", default="datasets", help="Datasets root directory")
    parser.add_argument("--qwen-gguf", default=None, help="Base Qwen3.8 GGUF path")
    parser.add_argument("--inkling-gguf", default=None, help="Base Inkling-2-Mini GGUF path")
    parser.add_argument("--qwen4-gguf", default=None, help="Base Qwen4-35B-A3B GGUF path (shard-1 or single)")
    parser.add_argument("--output-dir", default="artifacts/swarm", help="Output swarm directory")
    parser.add_argument("--swarm-index", default=None, help="Optional explicit swarm_index.json path")
    parser.add_argument("--reuse-cartridges-dir", default=None, help="Verify and reuse existing .kvtc/.codec.npz/.meta.json cartridges instead of re-distilling")
    parser.add_argument("--distill-super-mini", action="store_true", help="QR-SVD distill r=24, alpha=48 Super-Mini-Adapter for Qwen4-35B-A3B")
    parser.add_argument("--workers", type=int, default=16, help="Worker processes")
    parser.add_argument("--commercial-only", action="store_true", help="Exclude NC homelab cartridges in full run")
    parser.add_argument("--max-loras", type=int, default=None, help="Optional cap on LoRAs")
    parser.add_argument("--max-cartridges", type=int, default=None, help="Optional cap on Cartridges")
    parser.add_argument("--rank", type=int, default=16, help="LoRA rank (default: 16)")
    parser.add_argument("--alpha", type=float, default=32.0, help="LoRA alpha (default: 32.0)")
    parser.add_argument("--steps", type=int, default=24, help="Adam steps per LoRA (default: 24)")
    parser.add_argument("--lr", type=float, default=0.08, help="Adam learning rate (default: 0.08)")
    parser.add_argument("--no-resume", action="store_true", help="Retrain existing valid adapters instead of resuming")
    parser.add_argument("--dry-run", action="store_true", help="Validate specs and disk sources without training")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arg_list = list(argv) if argv is not None else sys.argv[1:]
    force_science = False
    force_polyglot = False
    if arg_list and arg_list[0] in ("train-science-expansion", "science-expansion"):
        force_science = True
        arg_list = arg_list[1:]
    elif arg_list and arg_list[0] in ("train-code-polyglot-expansion", "code-polyglot-expansion"):
        force_polyglot = True
        arg_list = arg_list[1:]

    parser = _build_cli_parser()
    args = parser.parse_args(arg_list)

    try:
        if force_polyglot or args.code_polyglot_expansion:
            result = train_code_polyglot_expansion(
                datasets_registry=args.datasets,
                datasets_root=args.datasets_root,
                qwen_gguf=args.qwen_gguf,
                inkling_gguf=args.inkling_gguf,
                qwen4_gguf=args.qwen4_gguf,
                output_dir=args.output_dir,
                swarm_index_path=args.swarm_index,
                workers=int(args.workers),
                max_loras=args.max_loras,
                max_cartridges=args.max_cartridges,
                rank=int(args.rank),
                alpha=float(args.alpha),
                steps=int(args.steps),
                lr=float(args.lr),
                resume_if_valid=not bool(args.no_resume),
                dry_run=bool(args.dry_run),
                reuse_cartridges_dir=args.reuse_cartridges_dir,
                redistill_qwen4_super_mini=bool(args.distill_super_mini),
            )
        elif force_science or args.science_expansion:
            result = train_science_expansion(
                datasets_registry=args.datasets,
                datasets_root=args.datasets_root,
                qwen_gguf=args.qwen_gguf,
                inkling_gguf=args.inkling_gguf,
                qwen4_gguf=args.qwen4_gguf,
                output_dir=args.output_dir,
                swarm_index_path=args.swarm_index,
                workers=int(args.workers),
                max_loras=args.max_loras,
                max_cartridges=args.max_cartridges,
                rank=int(args.rank),
                alpha=float(args.alpha),
                steps=int(args.steps),
                lr=float(args.lr),
                resume_if_valid=not bool(args.no_resume),
                dry_run=bool(args.dry_run),
                reuse_cartridges_dir=args.reuse_cartridges_dir,
                redistill_qwen4_super_mini=bool(args.distill_super_mini),
            )
        else:
            result = train_all_swarm(
                datasets_registry=args.datasets,
                datasets_root=args.datasets_root,
                qwen_gguf=args.qwen_gguf,
                inkling_gguf=args.inkling_gguf,
                output_dir=args.output_dir,
                workers=int(args.workers),
                commercial_only=bool(args.commercial_only),
                max_loras=args.max_loras,
                max_cartridges=args.max_cartridges,
                rank=int(args.rank),
                steps=int(args.steps),
                qwen4_gguf=args.qwen4_gguf,
                alpha=float(args.alpha),
                lr=float(args.lr),
                resume_if_valid=not bool(args.no_resume),
                reuse_cartridges_dir=args.reuse_cartridges_dir,
                distill_super_mini=bool(args.distill_super_mini),
            )
    except Exception as exc:
        print(json.dumps({"status": "ERROR", "error": str(exc)}), file=sys.stderr)
        return 1

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


__all__ = [
    "QWEN4_SUPER_MINI_FILENAME",
    "QWEN4_SUPER_MINI_MIN_ENERGY",
    "build_memo_anchor_summary",
    "distill_qwen4_super_mini",
    "distill_single_cartridge",
    "load_dataset_records",
    "load_swarm_gateway_from_index",
    "main",
    "synthesize_memo_reflection_qa",
    "train_all_swarm",
    "train_code_polyglot_expansion",
    "train_science_expansion",
    "verify_and_reuse_kvtc_cartridge",
]


if __name__ == "__main__":
    raise SystemExit(main())
