"""Commercial-clean polyglot code & dev-docs fetcher with SPDX allowlist and anti-contamination filter (AD-25 / M1)."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from fetch_science_datasets import (
    BANNED_DATASET_PATTERNS as _SCIENCE_BANNED_PATTERNS,
    PERMISSIVE_LICENSES as _SCIENCE_PERMISSIVE_LICENSES,
    _REJECTED_LICENSE_SUBSTRINGS as _SCIENCE_REJECTED_SUBSTRINGS,
    compute_sha256,
    resolve_safe_path,
    validate_relative_path,
)

PERMISSIVE_LICENSES: frozenset[str] = _SCIENCE_PERMISSIVE_LICENSES | frozenset(
    {
        "apache-2.0-with-llvm-exception",
    }
)

BANNED_DATASET_PATTERNS: tuple[str, ...] = _SCIENCE_BANNED_PATTERNS + (
    "multi-swe-bench_trajs",
    "multi-swe-bench-trajs",
    "git/git",
    "junit5",
    "catch2",
    "cgal/cgal",
    "libgit2/libgit2",
    "php/php-src",
)

_REJECTED_LICENSE_SUBSTRINGS: tuple[str, ...] = _SCIENCE_REJECTED_SUBSTRINGS + (
    "epl",
    "bsl",
)

_ALLOWED_RELATIVE_PREFIXES: tuple[str, ...] = (
    "datasets/huggingface/",
    "datasets/dev_docs/",
)

_DOC_ALLOWED_SUFFIXES: frozenset[str] = frozenset(
    {".md", ".mdx", ".markdown", ".rst", ".txt", ".adoc"}
)

DEFAULT_QUARANTINE_PATHS: tuple[str, ...] = (
    "artifacts/ab_benchmarks/qwen4_swe_mini_ab/swe_ab_raw_base.json",
    "datasets/quarantine/swe_bench_lite.jsonl",
    "datasets/quarantine/multi_swe_bench_mini.jsonl",
    "configs/quarantine/swe_bench_lite.jsonl",
    "configs/quarantine/multi_swe_bench_mini.jsonl",
)


@dataclass
class QuarantineIndex:
    """In-memory index of held-out evaluation instance_ids and (repo, base_commit) pairs."""

    instance_ids: set[str] = field(default_factory=set)
    repo_commits: set[tuple[str, str]] = field(default_factory=set)
    loaded_files: list[str] = field(default_factory=list)


def verify_dataset_license(license_str: str | list[str] | tuple[str, ...] | None, dataset_id: str) -> bool:
    """Strictly verify permissive SPDX licensing and block banned datasets/repos/copyleft/NC."""
    ds_id = str(dataset_id or "").strip()
    if not ds_id:
        raise ValueError("Dataset identifier must be a non-empty string.")
    ds_lower = ds_id.lower()
    for banned in BANNED_DATASET_PATTERNS:
        if banned in ds_lower or ds_lower == banned.rstrip("/"):
            raise ValueError(f"Dataset '{ds_id}' matches banned dataset policy ('{banned}').")

    if license_str is None:
        raise ValueError(f"Dataset '{ds_id}' is missing a license specification.")

    if isinstance(license_str, (list, tuple)):
        tokens = [str(item).strip().lower() for item in license_str if str(item).strip()]
        if not tokens:
            raise ValueError(f"Dataset '{ds_id}' has an empty license list.")
    else:
        raw = str(license_str).strip().lower()
        if not raw:
            raise ValueError(f"Dataset '{ds_id}' has an empty license string.")
        tokens = [raw]

    for lic in tokens:
        if lic.endswith("-nc") or lic.endswith("-nd"):
            raise ValueError(f"Dataset '{ds_id}' uses non-permissive license '{lic}'.")
        for bad_tok in _REJECTED_LICENSE_SUBSTRINGS:
            if bad_tok in lic:
                raise ValueError(
                    f"Dataset '{ds_id}' license '{lic}' is forbidden ('{bad_tok}' rejected)."
                )
        if lic not in PERMISSIVE_LICENSES:
            raise ValueError(
                f"Dataset '{ds_id}' license '{lic}' is not in the permissive commercial allowlist."
            )
    return True


def _normalize_repo(val: Any) -> str:
    return str(val or "").strip().lower().rstrip("/")


def _ingest_quarantine_obj(obj: Any, index: QuarantineIndex) -> None:
    if not isinstance(obj, dict):
        return
    if isinstance(obj.get("results"), list):
        for item in obj["results"]:
            _ingest_quarantine_obj(item, index)
        return
    iid = str(obj.get("instance_id") or obj.get("task_id") or "").strip().lower()
    if iid:
        index.instance_ids.add(iid)
    repo = _normalize_repo(obj.get("repo") or obj.get("repository"))
    commit = str(obj.get("base_commit") or obj.get("commit") or "").strip().lower()
    if repo and commit:
        index.repo_commits.add((repo, commit))


def load_quarantine_index(
    quarantine_paths: Iterable[Path | str] | None = None,
    *,
    repo_root: Path | None = None,
) -> QuarantineIndex:
    """Load held-out instance_ids and (repo, base_commit) pairs from JSONL or JSON receipts."""
    index = QuarantineIndex()
    candidates: list[Path] = []
    if quarantine_paths:
        for raw_p in quarantine_paths:
            p = Path(raw_p)
            if not p.is_file():
                raise FileNotFoundError(f"Quarantine file not found: {p.as_posix()}")
            candidates.append(p)
    else:
        base = repo_root if repo_root is not None else Path(".")
        for rel in DEFAULT_QUARANTINE_PATHS:
            cand = base / rel
            if cand.is_file():
                candidates.append(cand)

    for qpath in candidates:
        text = qpath.read_text(encoding="utf-8", errors="replace").strip()
        if not text:
            continue
        index.loaded_files.append(qpath.as_posix())
        if qpath.suffix.lower() == ".json":
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, list):
                for item in parsed:
                    _ingest_quarantine_obj(item, index)
            else:
                _ingest_quarantine_obj(parsed, index)
        else:
            for line in text.splitlines():
                s = line.strip()
                if not s:
                    continue
                try:
                    _ingest_quarantine_obj(json.loads(s), index)
                except json.JSONDecodeError:
                    continue
    return index


def is_row_contaminated(row: dict[str, Any], quarantine: QuarantineIndex) -> bool:
    """Return True if a row overlaps held-out evaluation instance_id or (repo, base_commit)."""
    if not isinstance(row, dict):
        return False
    iid = str(row.get("instance_id") or row.get("task_id") or "").strip().lower()
    if iid and iid in quarantine.instance_ids:
        return True
    repo = _normalize_repo(row.get("repo") or row.get("repository"))
    commit = str(row.get("base_commit") or row.get("commit") or "").strip().lower()
    if repo and commit and (repo, commit) in quarantine.repo_commits:
        return True
    return False


def _row_fails_repo_or_license(row: dict[str, Any]) -> bool:
    repo = _normalize_repo(row.get("repo") or row.get("repository"))
    if repo:
        for banned in BANNED_DATASET_PATTERNS:
            if banned in repo or repo == banned.rstrip("/"):
                return True
    row_lic = row.get("license")
    if row_lic is not None and str(row_lic).strip():
        try:
            verify_dataset_license(row_lic, repo or "row-entry")
        except ValueError:
            return True
    return False


def filter_contaminated_rows(
    rows: Iterable[dict[str, Any]],
    quarantine: QuarantineIndex,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Strip rows matching held-out quarantine IDs/commits or disallowed repos/licenses."""
    kept: list[dict[str, Any]] = []
    q_stripped = 0
    lic_stripped = 0
    for row in rows:
        if not isinstance(row, dict):
            continue
        if is_row_contaminated(row, quarantine):
            q_stripped += 1
            continue
        if _row_fails_repo_or_license(row):
            lic_stripped += 1
            continue
        kept.append(row)
    return kept, {
        "quarantine_stripped": q_stripped,
        "license_or_repo_stripped": lic_stripped,
    }


def _validate_registry_entry(entry: dict[str, Any]) -> None:
    ds_id = str(entry.get("id") or "").strip()
    role = str(entry.get("role") or "").strip().lower()
    if role in {"eval_only", "eval_only_quarantined", "personal_homelab_cartridge_only"}:
        raise ValueError(f"Dataset '{ds_id}' has forbidden role '{role}' for commercial code expansion.")
    if role not in {"lora_train", "cartridge_commercial"}:
        raise ValueError(f"Dataset '{ds_id}' has unexpected role '{role}'.")
    verify_dataset_license(entry.get("license"), ds_id)
    for extra in entry.get("extra_repos") or []:
        verify_dataset_license(extra.get("license"), str(extra.get("id") or ""))
    validate_relative_path(
        str(entry.get("local_path") or ""),
        allowed_prefixes=_ALLOWED_RELATIVE_PREFIXES,
    )


def load_code_polyglot_entries(
    registry_path: Path,
    only: str = "all",
    max_gb: float = 45.0,
) -> tuple[list[dict[str, Any]], float]:
    """Load, license-check, and budget-check code_polyglot_expansion_sources."""
    if not registry_path.is_file():
        raise FileNotFoundError(f"Dataset registry not found: {registry_path.as_posix()}")

    payload = json.loads(registry_path.read_text(encoding="utf-8"))
    entries = payload.get("code_polyglot_expansion_sources")
    if not isinstance(entries, list) or not entries:
        raise ValueError(
            f"Missing or empty 'code_polyglot_expansion_sources' in {registry_path.as_posix()}"
        )

    validated_all: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for entry in entries:
        ds_id = str(entry.get("id") or "").strip()
        if ds_id in seen_ids:
            raise ValueError(f"Duplicate entry ID '{ds_id}' in code_polyglot_expansion_sources.")
        seen_ids.add(ds_id)
        _validate_registry_entry(entry)
        validated_all.append(entry)

    total_budget_gb = round(sum(float(e.get("estimated_gb", 0.0)) for e in validated_all), 4)
    if total_budget_gb > max_gb:
        raise ValueError(
            f"Total code_polyglot_expansion_sources storage budget {total_budget_gb:.2f} GB "
            f"exceeds --max-gb={max_gb:.2f} GB."
        )

    if only == "loras":
        selected = [e for e in validated_all if e.get("role") == "lora_train"]
    elif only == "cartridges":
        selected = [e for e in validated_all if e.get("role") == "cartridge_commercial"]
    elif only == "all":
        selected = validated_all
    else:
        raise ValueError(f"Invalid --only filter: {only!r}")

    selected_gb = round(sum(float(e.get("estimated_gb", 0.0)) for e in selected), 4)
    return selected, selected_gb


def _clone_repo_docs(repo_url: str, doc_subpath: str, dest_dir: Path, timeout_sec: int = 180) -> list[Path]:
    if not repo_url.startswith("https://"):
        raise ValueError(f"Doc repository URL must start with https://, got {repo_url!r}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    sub = doc_subpath.strip().strip("/")
    staging = Path(tempfile.mkdtemp(prefix="poly_doc_"))
    collected: list[Path] = []
    try:
        if sub and sub != ".":
            subprocess.run(
                ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", repo_url, str(staging)],
                check=True,
                timeout=timeout_sec,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            subprocess.run(
                ["git", "-C", str(staging), "sparse-checkout", "set", sub],
                check=True,
                timeout=timeout_sec,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            src_docs = staging / sub
        else:
            subprocess.run(
                ["git", "clone", "--depth", "1", repo_url, str(staging)],
                check=True,
                timeout=timeout_sec,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            src_docs = staging

        if not src_docs.exists():
            raise FileNotFoundError(f"Doc subpath '{doc_subpath}' missing in '{repo_url}'")

        for src_file in sorted(src_docs.rglob("*")):
            if not src_file.is_file() or ".git" in src_file.parts:
                continue
            if src_file.suffix.lower() not in _DOC_ALLOWED_SUFFIXES:
                continue
            rel = src_file.relative_to(src_docs)
            out_file = dest_dir / rel
            out_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, out_file)
            collected.append(out_file)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return collected


def _fetch_polyglot_doc_suite(entry: dict[str, Any], target_dir: Path, timeout_sec: int = 180) -> list[Path]:
    collected = _clone_repo_docs(
        str(entry.get("source_url") or ""),
        str(entry.get("doc_subpath") or "docs"),
        target_dir,
        timeout_sec=timeout_sec,
    )
    for extra in entry.get("extra_repos") or []:
        verify_dataset_license(extra.get("license"), str(extra.get("id") or ""))
        slug = re.sub(r"[^A-Za-z0-9._-]+", "_", str(extra["id"]))
        collected.extend(
            _clone_repo_docs(
                str(extra.get("source_url") or ""),
                str(extra.get("doc_subpath") or "docs"),
                target_dir / slug,
                timeout_sec=timeout_sec,
            )
        )
    return collected


def _filter_jsonl_file_inplace(jsonl_path: Path, quarantine: QuarantineIndex) -> dict[str, int]:
    stats = {"quarantine_stripped": 0, "license_or_repo_stripped": 0}
    tmp_path = jsonl_path.with_suffix(".jsonl.tmp")
    kept_count = 0
    with jsonl_path.open("r", encoding="utf-8", errors="replace") as src_f, tmp_path.open(
        "w", encoding="utf-8"
    ) as dst_f:
        for line in src_f:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                if is_row_contaminated(obj, quarantine):
                    stats["quarantine_stripped"] += 1
                    continue
                if _row_fails_repo_or_license(obj):
                    stats["license_or_repo_stripped"] += 1
                    continue
            dst_f.write(json.dumps(obj, ensure_ascii=False, default=str) + "\n")
            kept_count += 1
    if kept_count > 0:
        tmp_path.replace(jsonl_path)
    else:
        tmp_path.unlink(missing_ok=True)
        jsonl_path.unlink(missing_ok=True)
    return stats


def _fetch_polyglot_hf_dataset(
    entry: dict[str, Any],
    target_dir: Path,
    quarantine: QuarantineIndex,
    max_gb: float = 45.0,
) -> tuple[list[Path], dict[str, int]]:
    from huggingface_hub import HfApi, snapshot_download

    ds_id = str(entry["id"])
    api = HfApi()
    info = api.dataset_info(ds_id)
    card_license = getattr(info.card_data, "license", None) if info.card_data else None
    if card_license:
        lic_str = str(card_license).strip().lower()
        if lic_str == "other" and entry.get("row_license_filter"):
            verify_dataset_license(entry.get("license"), ds_id)
        else:
            verify_dataset_license(card_license, ds_id)

    target_dir.mkdir(parents=True, exist_ok=True)
    max_rows = int(entry.get("max_rows", 60000))
    est_gb = float(entry.get("estimated_gb", 1.0))
    byte_budget = int(min(float(max_gb), max(0.05, est_gb * 1.5)) * (1024**3))

    stats = {"quarantine_stripped": 0, "license_or_repo_stripped": 0}
    saved_files: list[Path] = []
    bytes_written = 0

    try:
        from datasets import get_dataset_config_names, get_dataset_split_names, load_dataset  # type: ignore

        def _stream_into(ds_stream: Any, out_path: Path, row_cap: int) -> bool:
            nonlocal bytes_written
            wrote = 0
            with out_path.open("w", encoding="utf-8") as handle:
                for row in ds_stream:
                    if wrote >= row_cap or bytes_written >= byte_budget:
                        break
                    if isinstance(row, dict):
                        if is_row_contaminated(row, quarantine):
                            stats["quarantine_stripped"] += 1
                            continue
                        if _row_fails_repo_or_license(row):
                            stats["license_or_repo_stripped"] += 1
                            continue
                    line = json.dumps(row, ensure_ascii=False, default=str) + "\n"
                    handle.write(line)
                    bytes_written += len(line.encode("utf-8"))
                    wrote += 1
            if wrote > 0:
                saved_files.append(out_path)
                return True
            out_path.unlink(missing_ok=True)
            return False

        try:
            cfgs = list(get_dataset_config_names(ds_id) or [])
        except Exception:
            cfgs = []
        if not cfgs:
            cfgs = [None]

        per_cfg = max(1, max_rows // len(cfgs))
        for cfg_name in cfgs:
            if bytes_written >= byte_budget:
                break
            try:
                splits = list(get_dataset_split_names(ds_id, cfg_name) or ["train"])
            except Exception:
                splits = ["train", "test"]
            per_split = max(1, per_cfg // max(1, len(splits)))
            for sp in splits:
                if bytes_written >= byte_budget:
                    break
                try:
                    if cfg_name is None:
                        ds_stream = load_dataset(ds_id, split=sp, streaming=True)
                        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", str(sp))
                    else:
                        ds_stream = load_dataset(ds_id, cfg_name, split=sp, streaming=True)
                        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{cfg_name}__{sp}")
                    _stream_into(ds_stream, target_dir / f"{safe_name}.jsonl", per_split)
                except Exception:
                    continue

        if saved_files:
            return saved_files, stats
        raise RuntimeError(f"Streaming produced 0 files for {ds_id}; falling back to snapshot_download.")
    except (ImportError, NotImplementedError, RuntimeError):
        allow_patterns: list[str] = ["*.jsonl", "*.json", "*.parquet", "README.md"]
        try:
            tree = list(api.list_repo_tree(ds_id, repo_type="dataset", recursive=True))
            candidates: list[tuple[int, str]] = []
            for item in tree:
                rpath = getattr(item, "path", None) or getattr(item, "rfilename", None)
                size = getattr(item, "size", None)
                if not isinstance(rpath, str) or size is None:
                    continue
                low = rpath.lower()
                if not (low.endswith(".jsonl") or low.endswith(".json") or low.endswith(".parquet") or low == "readme.md"):
                    continue
                # Skip single multi-GB monster shards (e.g. 17 GB single-repo JSONL) that would blow byte_budget
                if low != "readme.md" and int(size) > min(byte_budget, 512 * 1024 * 1024):
                    continue
                candidates.append((int(size), rpath))
            if candidates:
                candidates.sort(key=lambda pair: (0 if pair[1].lower() == "readme.md" else 1, pair[0], pair[1]))
                picked: list[str] = []
                acc = 0
                for sz, rpath in candidates:
                    if picked and acc + sz > byte_budget:
                        continue
                    picked.append(rpath)
                    acc += sz
                if picked:
                    allow_patterns = picked
        except Exception:
            pass
        snapshot_download(
            repo_id=ds_id,
            repo_type="dataset",
            local_dir=str(target_dir),
            allow_patterns=allow_patterns,
        )
        kept: list[Path] = []
        total_bytes = 0
        for fpath in sorted(target_dir.rglob("*")):
            if not fpath.is_file():
                continue
            fname_low = fpath.name.lower()
            for banned in BANNED_DATASET_PATTERNS:
                if banned.replace("/", "__") in fname_low or banned.split("/")[-1] in fname_low:
                    fpath.unlink(missing_ok=True)
                    stats["license_or_repo_stripped"] += 1
                    break
            else:
                if fpath.suffix.lower() == ".jsonl":
                    f_stats = _filter_jsonl_file_inplace(fpath, quarantine)
                    stats["quarantine_stripped"] += f_stats["quarantine_stripped"]
                    stats["license_or_repo_stripped"] += f_stats["license_or_repo_stripped"]
                if not fpath.is_file():
                    continue
                fsz = fpath.stat().st_size
                if total_bytes + fsz > byte_budget and kept:
                    fpath.unlink(missing_ok=True)
                    continue
                kept.append(fpath)
                total_bytes += fsz
        return kept, stats


def run_fetch(
    registry_path: Path,
    output_root: Path,
    manifest_rel_path: str = "datasets/dev_docs/code_polyglot_fetch_manifest.json",
    only: str = "all",
    max_gb: float = 45.0,
    dry_run: bool = True,
    quarantine_paths: Iterable[Path | str] | None = None,
) -> dict[str, Any]:
    """Validate, optionally download/filter, and write SHA256 fetch manifest for polyglot code sources."""
    entries, selected_gb = load_code_polyglot_entries(registry_path, only=only, max_gb=max_gb)
    quarantine = load_quarantine_index(quarantine_paths, repo_root=output_root)
    manifest_path = resolve_safe_path(
        output_root,
        manifest_rel_path,
        allowed_prefixes=("datasets/dev_docs/",),
    )

    manifest_entries: list[dict[str, Any]] = []
    root_resolved = output_root.resolve()
    total_q_stripped = 0
    total_lic_stripped = 0

    for idx_entry, entry in enumerate(entries, start=1):
        rel_dir = validate_relative_path(
            str(entry["local_path"]),
            allowed_prefixes=_ALLOWED_RELATIVE_PREFIXES,
        )
        target_dir = resolve_safe_path(
            output_root,
            rel_dir.as_posix(),
            allowed_prefixes=_ALLOWED_RELATIVE_PREFIXES,
        )
        file_hashes: list[dict[str, Any]] = []
        fetch_status = "planned" if dry_run else "ok"
        entry_stats = {"quarantine_stripped": 0, "license_or_repo_stripped": 0}

        if not dry_run:
            existing_files = (
                [p for p in sorted(target_dir.rglob("*")) if p.is_file() and p.stat().st_size > 0]
                if target_dir.is_dir()
                else []
            )
            if existing_files:
                fetched = existing_files
                fetch_status = "cached"
            else:
                src_type = str(entry.get("source_type") or "hf_dataset")
                sys.stderr.write(f"[{idx_entry}/{len(entries)}] Fetching {entry['id']}...\n")
                sys.stderr.flush()
                if src_type == "doc_suite":
                    fetched = _fetch_polyglot_doc_suite(entry, target_dir)
                else:
                    fetched, entry_stats = _fetch_polyglot_hf_dataset(
                        entry, target_dir, quarantine, max_gb=max_gb
                    )
            total_q_stripped += entry_stats["quarantine_stripped"]
            total_lic_stripped += entry_stats["license_or_repo_stripped"]
            for fpath in fetched:
                rel_file = fpath.resolve().relative_to(root_resolved).as_posix()
                file_hashes.append(
                    {
                        "path": rel_file,
                        "bytes": fpath.stat().st_size,
                        "sha256": compute_sha256(fpath),
                    }
                )
        else:
            spec_digest = hashlib.sha256(
                json.dumps(entry, sort_keys=True, ensure_ascii=False).encode("utf-8")
            ).hexdigest()
            file_hashes.append(
                {
                    "path": f"{rel_dir.as_posix()}/DRY_RUN_PLANNED",
                    "bytes": 0,
                    "sha256": spec_digest,
                }
            )

        manifest_entries.append(
            {
                "id": entry["id"],
                "manifest_key": entry["manifest_key"],
                "bucket": entry["bucket"],
                "local_path": rel_dir.as_posix(),
                "license": entry["license"],
                "role": entry["role"],
                "source_type": entry.get("source_type", "hf_dataset"),
                "estimated_gb": entry.get("estimated_gb", 0.0),
                "status": fetch_status,
                "quarantine_stripped": entry_stats["quarantine_stripped"],
                "license_or_repo_stripped": entry_stats["license_or_repo_stripped"],
                "files": file_hashes,
            }
        )

    manifest_payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "dry_run": dry_run,
        "only": only,
        "max_gb": max_gb,
        "total_estimated_gb": selected_gb,
        "entry_count": len(manifest_entries),
        "quarantine_instance_ids_loaded": len(quarantine.instance_ids),
        "quarantine_repo_commits_loaded": len(quarantine.repo_commits),
        "quarantine_stripped_total": total_q_stripped,
        "license_or_repo_stripped_total": total_lic_stripped,
        "entries": manifest_entries,
    }
    manifest_payload["manifest_sha256"] = hashlib.sha256(
        json.dumps(manifest_entries, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")

    return {
        "status": "ok",
        "dry_run": dry_run,
        "only": only,
        "entry_count": len(manifest_entries),
        "total_estimated_gb": selected_gb,
        "max_gb": max_gb,
        "quarantine_stripped_total": total_q_stripped,
        "license_or_repo_stripped_total": total_lic_stripped,
        "manifest_path": manifest_path.relative_to(root_resolved).as_posix(),
        "manifest_sha256": manifest_payload["manifest_sha256"],
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch commercial-clean polyglot code datasets and Pillar-10 dev docs with anti-contamination filtering."
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate licenses, paths, and budget without downloading.")
    parser.add_argument("--output-root", default=".", help="Repository root containing datasets/.")
    parser.add_argument("--registry", default="configs/commercial_datasets_v5.json", help="Path to commercial dataset registry JSON.")
    parser.add_argument("--max-gb", type=float, default=45.0, help="Maximum allowed storage budget in GB (default: 45.0).")
    parser.add_argument("--only", choices=("loras", "cartridges", "all"), default="all", help="Filter entries to LoRA sources, doc sources, or all.")
    parser.add_argument(
        "--manifest-path",
        default="datasets/dev_docs/code_polyglot_fetch_manifest.json",
        help="Relative POSIX path inside output-root for the SHA256 fetch manifest.",
    )
    parser.add_argument(
        "--quarantine-jsonl",
        action="append",
        default=None,
        help="Path to held-out eval JSONL/JSON quarantine file (repeatable).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        result = run_fetch(
            registry_path=Path(args.registry),
            output_root=Path(args.output_root),
            manifest_rel_path=args.manifest_path,
            only=args.only,
            max_gb=args.max_gb,
            dry_run=args.dry_run,
            quarantine_paths=args.quarantine_jsonl,
        )
    except Exception as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, indent=2), file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
