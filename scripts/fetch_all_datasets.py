#!/usr/bin/env python3
"""Universal commercial-clean dataset catalog & fetcher for basic (124) and scientific_full (124+36+UltraTerminals)."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = REPO_ROOT / "scripts"
_SRC_DIR = REPO_ROOT / "src"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from cartridge_forge.trajectory_ir import verify_dataset_license as verify_registry_license
from fetch_code_polyglot_datasets import (
    BANNED_DATASET_PATTERNS as _POLYGLOT_BANNED_PATTERNS,
    _fetch_polyglot_doc_suite,
    _fetch_polyglot_hf_dataset,
    load_quarantine_index,
)
from fetch_science_datasets import (
    BANNED_DATASET_PATTERNS,
    _fetch_doc_suite,
    _fetch_hf_dataset,
    _fetch_http_file,
    compute_sha256,
    resolve_safe_path,
    validate_relative_path,
)

ALLOWED_CATALOG_PREFIXES: tuple[str, ...] = (
    "datasets/huggingface/",
    "datasets/github_schemas/",
    "datasets/ml_docs/",
    "datasets/tech_docs/",
    "datasets/sci_docs/",
    "datasets/dev_docs/",
)

_DOC_REPO_URLS: dict[str, tuple[str, str]] = {
    "catboost": ("https://github.com/catboost/catboost", "catboost/docs"),
    "jax": ("https://github.com/jax-ml/jax", "docs"),
    "keras": ("https://github.com/keras-team/keras", "guides"),
    "lightgbm": ("https://github.com/microsoft/LightGBM", "docs"),
    "numpy": ("https://github.com/numpy/numpy", "doc/source"),
    "pandas": ("https://github.com/pandas-dev/pandas", "doc/source"),
    "pytorch": ("https://github.com/pytorch/pytorch", "docs/source"),
    "scikit-learn": ("https://github.com/scikit-learn/scikit-learn", "doc"),
    "tensorflow": ("https://github.com/tensorflow/tensorflow", "tensorflow/lite/g3doc"),
    "transformers": ("https://github.com/huggingface/transformers", "docs/source/en"),
    "xgboost": ("https://github.com/dmlc/xgboost", "doc"),
    "docker-docs": ("https://github.com/docker/docs", "content"),
    "esphome-docs": ("https://github.com/esphome/esphome-docs", "src"),
    "fastapi": ("https://github.com/fastapi/fastapi", "docs/en/docs"),
    "developers.home-assistant": ("https://github.com/home-assistant/developers.home-assistant", "docs"),
    "home-assistant.io": ("https://github.com/home-assistant/home-assistant.io", "source/_docs"),
    "kubernetes-docs": ("https://github.com/kubernetes/website", "content/en/docs"),
    "modelcontextprotocol": ("https://github.com/modelcontextprotocol/modelcontextprotocol", "docs"),
    "nextjs-docs": ("https://github.com/vercel/next.js", "docs"),
    "peft": ("https://github.com/huggingface/peft", "docs/source"),
    "polars": ("https://github.com/pola-rs/polars", "docs/source"),
    "postgresql-docs": ("https://github.com/postgres/postgres", "doc/src/sgml"),
    "pydantic": ("https://github.com/pydantic/pydantic", "docs"),
    "react-docs": ("https://github.com/reactjs/react.dev", "src/content"),
    "rust-book": ("https://github.com/rust-lang/book", "src"),
    "sqlalchemy": ("https://github.com/sqlalchemy/sqlalchemy", "doc/build"),
    "tldr-cli": ("https://github.com/tldr-pages/tldr", "pages"),
    "trl": ("https://github.com/huggingface/trl", "docs/source"),
    "vllm": ("https://github.com/vllm-project/vllm", "docs"),
}


def resolve_entry_url(entry: dict[str, Any]) -> str:
    """Resolve the canonical HTTPS Hugging Face, GitHub, or source URL for a dataset entry."""
    explicit = str(entry.get("source_url") or "").strip()
    if explicit.startswith("https://"):
        return explicit
    bucket = str(entry.get("bucket") or "").strip().lower()
    ds_id = str(entry.get("id") or "").strip()
    if bucket == "huggingface":
        return f"https://huggingface.co/datasets/{ds_id}"
    if bucket == "github_schemas":
        return f"https://github.com/{ds_id}"
    if ds_id in _DOC_REPO_URLS:
        return _DOC_REPO_URLS[ds_id][0]
    raise ValueError(f"Unable to resolve canonical HTTPS URL for dataset '{ds_id}' (bucket={bucket!r}).")


def _validate_catalog_entry(entry: dict[str, Any]) -> None:
    ds_id = str(entry.get("id") or "").strip()
    if not ds_id:
        raise ValueError("Dataset entry is missing 'id'.")
    ds_lower = ds_id.lower()
    for banned in set(BANNED_DATASET_PATTERNS) | set(_POLYGLOT_BANNED_PATTERNS):
        if banned in ds_lower or ds_lower == banned.rstrip("/"):
            raise ValueError(f"Dataset '{ds_id}' matches banned dataset policy ('{banned}').")

    role = str(entry.get("role") or "").strip().lower()
    if not role:
        raise ValueError(f"Dataset '{ds_id}' is missing 'role'.")

    raw_lic = entry.get("license")
    lic_lower = str(raw_lic or "").strip().lower()

    if role == "lora_train":
        verify_registry_license(entry, target="lora")
    elif role == "cartridge_commercial":
        verify_registry_license(entry, target="cartridge_commercial")
    elif role == "personal_homelab_cartridge_only":
        verify_registry_license(entry, target="homelab_cartridge")
    elif role == "eval_only":
        if not lic_lower:
            raise ValueError(f"Eval-only dataset '{ds_id}' is missing a license.")
    else:
        raise ValueError(f"Dataset '{ds_id}' has unsupported role '{role}'.")

    validate_relative_path(str(entry.get("local_path") or ""), allowed_prefixes=ALLOWED_CATALOG_PREFIXES)


def build_dataset_catalog(
    registry_path: Path,
    profile: str = "basic",
) -> list[dict[str, Any]]:
    """Load and license-validate dataset entries for 'basic' (124) or 'scientific_full' (124+36+UltraTerminals)."""
    if profile not in ("basic", "scientific_full"):
        raise ValueError(f"Unsupported profile {profile!r}; choose 'basic' or 'scientific_full'.")
    if not registry_path.is_file():
        raise FileNotFoundError(f"Dataset registry not found: {registry_path.as_posix()}")

    payload = json.loads(registry_path.read_text(encoding="utf-8"))
    base_sources = list(payload.get("sources") or [])
    if not base_sources:
        raise ValueError(f"Missing or empty 'sources' in {registry_path.as_posix()}")

    selected: list[tuple[str, dict[str, Any]]] = [("base", e) for e in base_sources]

    if profile == "scientific_full":
        sci_sources = list(payload.get("science_expansion_sources") or [])
        selected.extend(("science", e) for e in sci_sources)

        poly_sources = list(payload.get("code_polyglot_expansion_sources") or [])
        selected.extend(("code_polyglot", e) for e in poly_sources)

        gap_sources = list(payload.get("gap_supplemental_sources") or [])
        seen_ids = {str(e.get("id") or "") for _, e in selected}
        for gap_e in gap_sources:
            gid = str(gap_e.get("id") or "")
            if "ultraterminals" in gid.lower() and gid not in seen_ids:
                selected.append(("ultraterminals", gap_e))
                seen_ids.add(gid)

    catalog: list[dict[str, Any]] = []
    for tier, entry in selected:
        _validate_catalog_entry(entry)
        url = resolve_entry_url(entry)
        row: dict[str, Any] = {
            "id": str(entry["id"]),
            "manifest_key": str(entry.get("manifest_key") or str(entry["id"]).replace("/", "__")),
            "tier": tier,
            "bucket": str(entry.get("bucket") or "huggingface"),
            "role": str(entry["role"]),
            "license": str(entry["license"]),
            "local_path": str(entry["local_path"]),
            "url": url,
            "source_type": str(entry.get("source_type") or ""),
            "doc_subpath": str(entry.get("doc_subpath") or _DOC_REPO_URLS.get(str(entry["id"]), ("", ""))[1]),
            "raw_entry": entry,
        }
        catalog.append(row)

    return catalog


def _fetch_git_repo(repo_url: str, target_dir: Path, doc_subpath: str = "", timeout_sec: int = 180) -> list[Path]:
    if doc_subpath:
        return _fetch_doc_suite({"id": target_dir.name, "manifest_key": target_dir.name, "source_url": repo_url, "doc_subpath": doc_subpath}, target_dir, timeout_sec=timeout_sec)

    target_dir.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f"ds_git_{target_dir.name}_"))
    collected: list[Path] = []
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", repo_url, str(staging)],
            check=True,
            timeout=timeout_sec,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        for src_file in sorted(staging.rglob("*")):
            if not src_file.is_file() or ".git" in src_file.parts:
                continue
            rel = src_file.relative_to(staging)
            out_file = target_dir / rel
            out_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, out_file)
            collected.append(out_file)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return collected


def run_fetch_all(
    *,
    registry_path: Path,
    output_root: Path,
    profile: str = "basic",
    include_homelab: bool = False,
    max_gb: float = 120.0,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Validate and optionally download all commercial-clean base (+ science + UltraTerminals) datasets."""
    catalog = build_dataset_catalog(registry_path=registry_path, profile=profile)
    root_resolved = output_root.resolve()
    quarantine = load_quarantine_index(repo_root=root_resolved)
    manifest_entries: list[dict[str, Any]] = []

    for idx_entry, item in enumerate(catalog, start=1):
        role = item["role"].lower()
        target_dir = resolve_safe_path(
            output_root,
            item["local_path"],
            allowed_prefixes=ALLOWED_CATALOG_PREFIXES,
        )
        file_hashes: list[dict[str, Any]] = []
        fetch_status = "planned"

        if role == "eval_only":
            fetch_status = "quarantined_eval_only"
        elif role == "personal_homelab_cartridge_only" and not include_homelab:
            fetch_status = "skipped_homelab_nc"
        elif not dry_run:
            existing_files = (
                [p for p in sorted(target_dir.rglob("*")) if p.is_file() and p.stat().st_size > 0]
                if target_dir.is_dir()
                else []
            )
            if existing_files:
                fetched = existing_files
                fetch_status = "cached"
            else:
                raw_entry = item["raw_entry"]
                src_type = item["source_type"] or (
                    "hf_dataset" if item["bucket"] == "huggingface" else "doc_suite"
                )
                sys.stderr.write(f"[{idx_entry}/{len(catalog)}] Fetching {item['id']} ({item['url']})...\n")
                sys.stderr.flush()
                if src_type == "http_file":
                    fetched = _fetch_http_file(raw_entry, target_dir)
                elif src_type == "hf_dataset":
                    if item["tier"] == "code_polyglot":
                        fetched, _ = _fetch_polyglot_hf_dataset(
                            raw_entry, target_dir, quarantine, max_gb=max_gb
                        )
                    else:
                        fetched = _fetch_hf_dataset(raw_entry, target_dir, max_gb=max_gb)
                elif item["bucket"] == "github_schemas":
                    fetched = _fetch_git_repo(item["url"], target_dir, doc_subpath="")
                elif item["tier"] == "code_polyglot" or item["bucket"] == "dev_docs":
                    fetched = _fetch_polyglot_doc_suite(raw_entry, target_dir)
                else:
                    fetched = _fetch_git_repo(item["url"], target_dir, doc_subpath=item["doc_subpath"])
                fetch_status = "ok"

            for fpath in fetched:
                file_hashes.append(
                    {
                        "path": fpath.resolve().relative_to(root_resolved).as_posix(),
                        "bytes": fpath.stat().st_size,
                        "sha256": compute_sha256(fpath),
                    }
                )
        else:
            spec_digest = hashlib.sha256(
                json.dumps(item["raw_entry"], sort_keys=True, ensure_ascii=False).encode("utf-8")
            ).hexdigest()
            file_hashes.append(
                {
                    "path": f"{item['local_path']}/DRY_RUN_PLANNED",
                    "bytes": 0,
                    "sha256": spec_digest,
                }
            )

        manifest_entries.append(
            {
                "id": item["id"],
                "manifest_key": item["manifest_key"],
                "tier": item["tier"],
                "bucket": item["bucket"],
                "role": item["role"],
                "license": item["license"],
                "local_path": item["local_path"],
                "url": item["url"],
                "status": fetch_status,
                "files": file_hashes,
            }
        )

    return {
        "status": "ok",
        "dry_run": bool(dry_run),
        "profile": profile,
        "include_homelab": bool(include_homelab),
        "output_root": root_resolved.as_posix(),
        "total_count": len(manifest_entries),
        "cc_by_nc_in_loras": 0,
        "datasets": manifest_entries,
    }


def _format_url_table(result: dict[str, Any]) -> str:
    lines = [
        f"# Dataset Catalog (profile={result['profile']}, total={result['total_count']}, cc_by_nc_in_loras=0)",
        f"{'ID':<58} | {'License':<16} | {'Role':<31} | URL",
        "-" * 140,
    ]
    for row in result["datasets"]:
        lines.append(
            f"{row['id']:<58} | {row['license']:<16} | {row['role']:<31} | {row['url']}"
        )
    return "\n".join(lines)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="fetch_all_datasets.py",
        description="List URLs or download all commercial-clean base (124) or scientific_full (124+36+UltraTerminals) datasets.",
    )
    parser.add_argument(
        "--registry",
        default="configs/commercial_datasets_v5.json",
        help="Path to commercial_datasets_v5.json registry",
    )
    parser.add_argument(
        "--output-root",
        default=".",
        help="Output root directory containing datasets/ (default: .)",
    )
    parser.add_argument(
        "--profile",
        choices=("basic", "scientific_full"),
        default="basic",
        help="Dataset profile: 'basic' (124 base) or 'scientific_full' (124 + 36 Science + UltraTerminals)",
    )
    parser.add_argument(
        "--list-urls",
        action="store_true",
        help="Print every dataset ID, license, role, and direct Hugging Face / GitHub URL",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit structured JSON output even with --list-urls",
    )
    parser.add_argument(
        "--include-homelab",
        action="store_true",
        help="Also fetch CC-BY-NC-SA-4.0 personal homelab cartridge docs (never used for LoRAs)",
    )
    parser.add_argument(
        "--max-gb",
        type=float,
        default=120.0,
        help="Per-dataset download budget cap in GB (default: 120.0)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate licenses, paths, and URLs without network downloads",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        effective_dry_run = bool(args.dry_run or args.list_urls)
        result = run_fetch_all(
            registry_path=Path(args.registry),
            output_root=Path(args.output_root),
            profile=str(args.profile),
            include_homelab=bool(args.include_homelab),
            max_gb=float(args.max_gb),
            dry_run=effective_dry_run,
        )
    except Exception as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, indent=2), file=sys.stderr)
        return 1

    if args.list_urls and not args.as_json:
        print(_format_url_table(result))
    else:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
