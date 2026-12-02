"""Commercial-clean Tier-1 science dataset and documentation fetcher (AD-17 / M1 / M2)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path, PurePosixPath
from typing import Any

PERMISSIVE_LICENSES: frozenset[str] = frozenset(
    {
        "apache-2.0",
        "mit",
        "cc-by-4.0",
        "cc-by-3.0",
        "cc-by-sa-4.0",
        "cc-by-sa-3.0",
        "bsd-3-clause",
        "bsd-2-clause",
        "isc",
        "cc0-1.0",
        "odc-by",
        "psf-2.0",
        "unlicense",
        "public-domain",
        "postgresql",
    }
)

BANNED_DATASET_PATTERNS: tuple[str, ...] = (
    "megascience/",
    "chempile-education",
    "chempile-paper",
    "camel-ai/",
)

_REJECTED_LICENSE_SUBSTRINGS: tuple[str, ...] = (
    "cc-by-nc",
    "-nc-",
    "non-commercial",
    "noncommercial",
    "personal_homelab",
    "agpl",
    "lgpl",
    "gpl",
    "cc-by-nd",
    "-nd-",
    "no-derivatives",
    "noderivatives",
    "eval_only",
    "eval-only",
)

_ALLOWED_RELATIVE_PREFIXES: tuple[str, ...] = (
    "datasets/huggingface/",
    "datasets/sci_docs/",
)

_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_FORBIDDEN_HOME_SEGMENTS: tuple[str, ...] = ("/" + "home/", "/" + "users/", "c:" + "/users/")


def verify_dataset_license(license_str: str | list[str] | tuple[str, ...] | None, dataset_id: str) -> bool:
    """Strictly verify permissive licensing and block NC/GPL/ND/eval_only and banned datasets."""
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


def validate_relative_path(
    raw_path: str,
    allowed_prefixes: tuple[str, ...] = _ALLOWED_RELATIVE_PREFIXES,
) -> PurePosixPath:
    """Validate that a target path is strictly relative, traversal-free, and inside datasets/."""
    text = str(raw_path or "").strip()
    if not text:
        raise ValueError("Target path cannot be empty.")
    if "\x00" in text:
        raise ValueError(f"Target path contains null byte: {raw_path!r}")
    if "\\" in text or _WINDOWS_DRIVE_RE.match(text):
        raise ValueError(f"Target path must be POSIX-relative without drive letters: {raw_path!r}")
    if text.startswith("/") or text.startswith("~"):
        raise ValueError(f"Absolute or tilde-prefixed paths are forbidden: {raw_path!r}")

    lower = text.lower()
    if "://" in lower or any(seg in lower for seg in _FORBIDDEN_HOME_SEGMENTS):
        raise ValueError(f"Forbidden path segment detected in {raw_path!r}")

    posix_path = PurePosixPath(text)
    if posix_path.is_absolute() or ".." in posix_path.parts or "." in posix_path.parts:
        raise ValueError(f"Path traversal or dot-segments are forbidden: {raw_path!r}")

    norm = posix_path.as_posix()
    if not any(norm.startswith(prefix) and len(norm) > len(prefix) for prefix in allowed_prefixes):
        raise ValueError(
            f"Target path '{norm}' must reside under one of {allowed_prefixes}."
        )
    return posix_path


def resolve_safe_path(
    output_root: Path,
    raw_rel_path: str,
    allowed_prefixes: tuple[str, ...] = _ALLOWED_RELATIVE_PREFIXES,
) -> Path:
    """Resolve a validated relative path strictly underneath output_root."""
    rel = validate_relative_path(raw_rel_path, allowed_prefixes=allowed_prefixes)
    root_resolved = output_root.resolve()
    candidate = (root_resolved / rel.as_posix()).resolve()
    if not candidate.is_relative_to(root_resolved):
        raise ValueError(
            f"Resolved path '{candidate}' escapes output_root '{root_resolved}'."
        )
    return candidate


def compute_sha256(file_path: Path) -> str:
    """Compute SHA256 hex digest of a file in 1 MiB streaming chunks."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _validate_registry_entry(entry: dict[str, Any]) -> None:
    ds_id = str(entry.get("id") or "").strip()
    role = str(entry.get("role") or "").strip().lower()
    if role in {"eval_only", "eval_only_quarantined", "personal_homelab_cartridge_only"}:
        raise ValueError(f"Dataset '{ds_id}' has forbidden role '{role}' for commercial science expansion.")
    if role not in {"lora_train", "cartridge_commercial"}:
        raise ValueError(f"Dataset '{ds_id}' has unexpected role '{role}'.")
    verify_dataset_license(entry.get("license"), ds_id)
    validate_relative_path(str(entry.get("local_path") or ""))


def load_science_entries(
    registry_path: Path,
    only: str = "all",
    max_gb: float = 45.0,
) -> tuple[list[dict[str, Any]], float]:
    """Load, filter, license-check, and budget-check science_expansion_sources."""
    if not registry_path.is_file():
        raise FileNotFoundError(f"Dataset registry not found: {registry_path.as_posix()}")

    payload = json.loads(registry_path.read_text(encoding="utf-8"))
    entries = payload.get("science_expansion_sources")
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"Missing or empty 'science_expansion_sources' in {registry_path.as_posix()}")

    validated_all: list[dict[str, Any]] = []
    for entry in entries:
        _validate_registry_entry(entry)
        validated_all.append(entry)

    total_budget_gb = round(sum(float(e.get("estimated_gb", 0.0)) for e in validated_all), 4)
    if total_budget_gb > max_gb:
        raise ValueError(
            f"Total science_expansion_sources storage budget {total_budget_gb:.2f} GB exceeds --max-gb={max_gb:.2f} GB."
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


def _fetch_http_file(entry: dict[str, Any], target_dir: Path, timeout_sec: int = 60) -> list[Path]:
    url = str(entry.get("source_url") or "").strip()
    if not url.startswith("https://"):
        raise ValueError(f"HTTP source '{entry['id']}' must use https:// URL, got {url!r}")
    target_dir.mkdir(parents=True, exist_ok=True)
    filename = PurePosixPath(url.split("?")[0]).name or f"{entry['manifest_key']}.txt"
    dest_path = target_dir / filename
    tmp_path = target_dir / f".{filename}.part"
    req = urllib.request.Request(url, headers={"User-Agent": "cartridge-forge-science-fetcher/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp, tmp_path.open("wb") as out_f:
            shutil.copyfileobj(resp, out_f)
        tmp_path.replace(dest_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return [dest_path]


def _fetch_doc_suite(entry: dict[str, Any], target_dir: Path, timeout_sec: int = 180) -> list[Path]:
    repo_url = str(entry.get("source_url") or "").strip()
    doc_subpath = str(entry.get("doc_subpath") or "docs").strip().strip("/")
    if not repo_url.startswith("https://"):
        raise ValueError(f"Doc suite '{entry['id']}' must use https:// repository URL.")

    target_dir.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f"sci_doc_{entry['manifest_key']}_"))
    collected: list[Path] = []
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", repo_url, str(staging)],
            check=True,
            timeout=timeout_sec,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        subprocess.run(
            ["git", "-C", str(staging), "sparse-checkout", "set", doc_subpath],
            check=True,
            timeout=timeout_sec,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        src_docs = staging / doc_subpath
        if not src_docs.exists():
            raise FileNotFoundError(f"Doc subpath '{doc_subpath}' missing in '{repo_url}'")
        for src_file in sorted(src_docs.rglob("*")):
            if not src_file.is_file():
                continue
            if src_file.suffix.lower() not in {".rst", ".md", ".txt", ".rmd", ".qmd", ".lean", ".py", ".r"}:
                continue
            rel = src_file.relative_to(src_docs)
            out_file = target_dir / rel
            out_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, out_file)
            collected.append(out_file)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return collected


def _row_matches_subset(row: dict[str, Any], subsets_lower: dict[str, str]) -> str | None:
    """Return canonical subset name if a dataset row carries a matching site/subject/tag field."""
    for field in ("site", "domain", "subject", "category", "categories", "subset", "language", "lang", "source"):
        val = row.get(field)
        if val is None:
            continue
        vals = val if isinstance(val, list) else [val]
        for item in vals:
            s = str(item).strip().lower()
            if s in subsets_lower:
                return subsets_lower[s]
            for sub_low, sub_orig in subsets_lower.items():
                if sub_low in s:
                    return sub_orig
    return None


def _fetch_hf_dataset(
    entry: dict[str, Any], target_dir: Path, max_gb: float = 45.0
) -> list[Path]:
    from huggingface_hub import HfApi, snapshot_download

    ds_id = str(entry["id"])
    api = HfApi()
    info = api.dataset_info(ds_id)
    card_license = getattr(info.card_data, "license", None) if info.card_data else None
    if card_license:
        verify_dataset_license(card_license, ds_id)

    target_dir.mkdir(parents=True, exist_ok=True)
    max_rows = int(entry.get("max_rows", 100000))
    subsets = entry.get("subsets") or entry.get("sites")
    est_gb = float(entry.get("estimated_gb", 1.0))
    byte_budget = int(min(float(max_gb), max(0.05, est_gb * 1.5)) * (1024**3))

    try:
        from datasets import load_dataset  # type: ignore

        saved_files: list[Path] = []
        bytes_written = 0
        if subsets and isinstance(subsets, list):
            per_subset_cap = max(1, max_rows // len(subsets))
            fallback_subsets: list[str] = []
            for sub in subsets:
                sub_str = str(sub)
                try:
                    ds_stream = load_dataset(ds_id, sub_str, split="train", streaming=True)
                except (ValueError, KeyError, FileNotFoundError):
                    fallback_subsets.append(sub_str)
                    continue
                out_jsonl = target_dir / f"{sub_str}.jsonl"
                with out_jsonl.open("w", encoding="utf-8") as handle:
                    for idx, row in enumerate(ds_stream):
                        if idx >= per_subset_cap or bytes_written >= byte_budget:
                            break
                        line = json.dumps(row, ensure_ascii=False, default=str) + "\n"
                        handle.write(line)
                        bytes_written += len(line.encode("utf-8"))
                saved_files.append(out_jsonl)
                if bytes_written >= byte_budget:
                    break

            if fallback_subsets and bytes_written < byte_budget:
                # Stream default train split ONCE and partition by row metadata tag without duplicating train
                subsets_lower = {s.lower(): s for s in fallback_subsets}
                counts = {s: 0 for s in fallback_subsets}
                handles: dict[str, Any] = {}
                untagged_path = target_dir / "train.jsonl"
                untagged_handle: Any = None
                untagged_count = 0
                scan_limit = max(max_rows * 20, 200000)
                try:
                    try:
                        ds_stream = load_dataset(ds_id, split="train", streaming=True)
                    except ValueError:
                        ds_stream = None
                        for sub_str in fallback_subsets:
                            if bytes_written >= byte_budget:
                                break
                            try:
                                sub_stream = load_dataset(ds_id, split=sub_str, streaming=True)
                            except (ValueError, KeyError, FileNotFoundError):
                                continue
                            out_jsonl = target_dir / f"{sub_str}.jsonl"
                            with out_jsonl.open("w", encoding="utf-8") as handle:
                                for idx, row in enumerate(sub_stream):
                                    if idx >= per_subset_cap or bytes_written >= byte_budget:
                                        break
                                    line = json.dumps(row, ensure_ascii=False, default=str) + "\n"
                                    handle.write(line)
                                    bytes_written += len(line.encode("utf-8"))
                            saved_files.append(out_jsonl)
                    for scanned, row in enumerate(ds_stream or ()):
                        if scanned >= scan_limit or bytes_written >= byte_budget:
                            break
                        if all(c >= per_subset_cap for c in counts.values()):
                            break
                        matched_sub = _row_matches_subset(row, subsets_lower) if isinstance(row, dict) else None
                        if matched_sub is not None:
                            if counts[matched_sub] >= per_subset_cap:
                                continue
                            if matched_sub not in handles:
                                p = target_dir / f"{matched_sub}.jsonl"
                                handles[matched_sub] = p.open("w", encoding="utf-8")
                                saved_files.append(p)
                            line = json.dumps(row, ensure_ascii=False, default=str) + "\n"
                            handles[matched_sub].write(line)
                            counts[matched_sub] += 1
                            bytes_written += len(line.encode("utf-8"))
                        elif not handles and untagged_count < max_rows:
                            if untagged_handle is None:
                                untagged_handle = untagged_path.open("w", encoding="utf-8")
                                saved_files.append(untagged_path)
                            line = json.dumps(row, ensure_ascii=False, default=str) + "\n"
                            untagged_handle.write(line)
                            untagged_count += 1
                            bytes_written += len(line.encode("utf-8"))
                        elif not handles and untagged_count >= max_rows:
                            break
                finally:
                    for fh in handles.values():
                        fh.close()
                    if untagged_handle is not None:
                        untagged_handle.close()
        else:
            from datasets import get_dataset_config_names, get_dataset_split_names  # type: ignore

            def _stream_into(ds_stream: Any, out_path: Path, row_cap: int) -> bool:
                nonlocal bytes_written
                wrote = 0
                with out_path.open("w", encoding="utf-8") as handle:
                    for idx, row in enumerate(ds_stream):
                        if idx >= row_cap or bytes_written >= byte_budget:
                            break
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
                ds_stream = load_dataset(ds_id, split="train", streaming=True)
                _stream_into(ds_stream, target_dir / "train.jsonl", max_rows)
            except ValueError:
                cfgs = list(get_dataset_config_names(ds_id) or [])
                if not cfgs:
                    cfgs = [None]
                per_cfg = max(1, max_rows // len(cfgs))
                for cfg_name in cfgs:
                    if bytes_written >= byte_budget:
                        break
                    try:
                        splits = list(get_dataset_split_names(ds_id, cfg_name) or ["train"])
                    except Exception:
                        splits = ["train"]
                    per_split = max(1, per_cfg // len(splits))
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
            return saved_files
        raise RuntimeError(f"Streaming produced 0 files for {ds_id}; falling back to snapshot_download.")
    except (ImportError, NotImplementedError, RuntimeError):
        siblings = list(getattr(info, "siblings", None) or [])
        allowed_exts = (".parquet", ".jsonl", ".json", ".txt")
        candidate_files: list[tuple[str, int]] = []
        for sib in siblings:
            rfilename = str(getattr(sib, "rfilename", "") or "")
            if not rfilename:
                continue
            low = rfilename.lower()
            if rfilename == "README.md" or low.endswith(allowed_exts):
                sz = int(getattr(sib, "size", 0) or 0)
                candidate_files.append((rfilename, sz))

        if subsets and isinstance(subsets, list):
            sub_tokens = [str(s).lower() for s in subsets]
            prioritized = [
                item for item in candidate_files
                if item[0] == "README.md" or any(tok in item[0].lower() for tok in sub_tokens)
            ]
            if prioritized:
                candidate_files = prioritized

        selected_patterns: list[str] = []
        cum_bytes = 0
        for rfilename, sz in candidate_files:
            if sz > 0 and cum_bytes + sz > byte_budget and selected_patterns:
                continue
            selected_patterns.append(rfilename)
            cum_bytes += max(0, sz)

        if not selected_patterns:
            if subsets and isinstance(subsets, list):
                selected_patterns = [f"*{s}*.parquet" for s in subsets] + [f"*{s}*.jsonl" for s in subsets] + ["README.md"]
            else:
                selected_patterns = ["*.parquet", "*.jsonl", "*.json", "*.txt", "README.md"]

        snapshot_download(
            repo_id=ds_id,
            repo_type="dataset",
            local_dir=str(target_dir),
            allow_patterns=selected_patterns,
        )
        downloaded = sorted(p for p in target_dir.rglob("*") if p.is_file())
        kept: list[Path] = []
        total_bytes = 0
        for fpath in downloaded:
            fsz = fpath.stat().st_size
            if total_bytes + fsz > byte_budget and kept:
                fpath.unlink(missing_ok=True)
                continue
            kept.append(fpath)
            total_bytes += fsz
        if total_bytes > byte_budget:
            raise ValueError(
                f"Downloaded dataset '{ds_id}' size ({total_bytes} bytes) exceeds budget ({byte_budget} bytes)."
            )
        return kept


def run_fetch(
    registry_path: Path,
    output_root: Path,
    manifest_rel_path: str = "datasets/sci_docs/science_fetch_manifest.json",
    only: str = "all",
    max_gb: float = 45.0,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Validate, optionally download, and write SHA256 fetch manifest for science sources."""
    entries, selected_gb = load_science_entries(registry_path, only=only, max_gb=max_gb)
    manifest_path = resolve_safe_path(
        output_root,
        manifest_rel_path,
        allowed_prefixes=("datasets/sci_docs/",),
    )

    manifest_entries: list[dict[str, Any]] = []
    root_resolved = output_root.resolve()

    for idx_entry, entry in enumerate(entries, start=1):
        rel_dir = validate_relative_path(str(entry["local_path"]))
        target_dir = resolve_safe_path(output_root, rel_dir.as_posix())
        file_hashes: list[dict[str, Any]] = []
        fetch_status = "planned" if dry_run else "ok"

        if not dry_run:
            existing_files = [
                p for p in sorted(target_dir.rglob("*"))
                if p.is_file() and p.stat().st_size > 0
            ] if target_dir.is_dir() else []
            if existing_files:
                sys.stderr.write(f"[{idx_entry}/{len(entries)}] Resume cached {entry['id']} ({len(existing_files)} files)\n")
                sys.stderr.flush()
                fetched = existing_files
                fetch_status = "cached"
            else:
                sys.stderr.write(f"[{idx_entry}/{len(entries)}] Fetching {entry['id']}...\n")
                sys.stderr.flush()
                src_type = str(entry.get("source_type") or "hf_dataset")
                try:
                    if src_type == "http_file":
                        fetched = _fetch_http_file(entry, target_dir)
                    elif src_type == "doc_suite":
                        fetched = _fetch_doc_suite(entry, target_dir)
                    else:
                        fetched = _fetch_hf_dataset(entry, target_dir, max_gb=max_gb)
                except ValueError as exc:
                    msg_low = str(exc).lower()
                    if any(k in msg_low for k in ("license", "disallowed", "banned", "non-commercial", "traversal", "budget")):
                        raise
                    sys.stderr.write(f"[{idx_entry}/{len(entries)}] WARN skipped {entry['id']}: {exc}\n")
                    sys.stderr.flush()
                    fetched = []
                    fetch_status = f"skipped:ValueError"
                except Exception as exc:
                    sys.stderr.write(f"[{idx_entry}/{len(entries)}] WARN skipped {entry['id']}: {exc}\n")
                    sys.stderr.flush()
                    fetched = []
                    fetch_status = f"skipped:{type(exc).__name__}"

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
                "max_rows": entry.get("max_rows"),
                "subsets": entry.get("subsets") or entry.get("sites"),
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
        "manifest_path": manifest_path.relative_to(root_resolved).as_posix(),
        "manifest_sha256": manifest_payload["manifest_sha256"],
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch commercial-clean Tier-1 science datasets and documentation suites."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate licenses, relative paths, and storage budget without downloading.",
    )
    parser.add_argument(
        "--output-root",
        default=".",
        help="Output repository root containing datasets/huggingface/ and datasets/sci_docs/.",
    )
    parser.add_argument(
        "--registry",
        default="configs/commercial_datasets_v5.json",
        help="Path to commercial dataset registry JSON.",
    )
    parser.add_argument(
        "--max-gb",
        type=float,
        default=45.0,
        help="Maximum allowed total estimated storage budget in GB (default: 45.0).",
    )
    parser.add_argument(
        "--only",
        choices=("loras", "cartridges", "all"),
        default="all",
        help="Filter entries to LoRA sources, Cartridge doc sources, or all.",
    )
    parser.add_argument(
        "--manifest-path",
        default="datasets/sci_docs/science_fetch_manifest.json",
        help="Relative POSIX path inside output-root for the SHA256 fetch manifest.",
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
        )
    except Exception as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, indent=2), file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
