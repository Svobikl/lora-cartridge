"""Commercial-clean UltraTerminals corpus extractor, LoRA trainer, and QR-SVD Super-Mini re-distiller (AD-13 / AD-14 / M1 / M2)."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any, Sequence

from cartridge_forge.gguf_lora_trainer import (
    GGUFLoRATrainerError,
    distill_super_mini_lora_gguf,
    extract_model_summary_from_gguf,
    train_lora_from_base_gguf,
)
from cartridge_forge.installer import InstallerError, extract_tar_safely
from cartridge_forge.swarm_trainer import _collect_replay_pool, _load_registry_map
from cartridge_forge.vllm_orchestrator import _embed_text

ULTRATERMINALS_LORA_ID = "lora-terminal-ultraterminals-agent"
ULTRATERMINALS_FAMILY = "agentic_terminal_execution"
ULTRATERMINALS_FAMILY_ID = 3
ULTRATERMINALS_KEYWORDS: tuple[str, ...] = (
    "terminal",
    "bash",
    "docker",
    "cli",
    "shell",
    "permissions",
    "debug",
    "filesystem",
    "harbor",
    "script",
    "patch",
    "fix",
)

DEFAULT_INKLING_SPECIALIST_IDS: tuple[str, ...] = (
    "lora-agent-xml-json-function-calling",
    "lora-grounding-calibrated-abstention",
    "lora-qwen-concise-nothink-agent",
    "lora-swe-python-backend",
)

QWEN_SUPER_MINI_MIN_ENERGY = 0.85
INKLING_SUPER_MINI_MIN_ENERGY = 0.80
QWEN4_SUPER_MINI_MIN_ENERGY = 0.80
QWEN4_SUPER_MINI_FILENAME = "lora-super-mini-qwen4-35b-a3b.gguf"

COMMERCIAL_CLEAN_SOURCE_LICENSES: frozenset[str] = frozenset(
    {
        "apache-2.0",
        "mit",
        "bsd",
        "bsd-2-clause",
        "bsd-3-clause",
        "isc",
        "cc-by-4.0",
        "0bsd",
        "unlicense",
    }
)

_LICENSE_ALIASES: dict[str, str] = {
    "apache-2.0": "apache-2.0",
    "apache-2": "apache-2.0",
    "apache2": "apache-2.0",
    "apache2.0": "apache-2.0",
    "apache-2.0-only": "apache-2.0",
    "apache-2.0-or-later": "apache-2.0",
    "mit": "mit",
    "mit-license": "mit",
    "bsd": "bsd",
    "bsd-2": "bsd-2-clause",
    "bsd-2-clause": "bsd-2-clause",
    "bsd-3": "bsd-3-clause",
    "bsd-3-clause": "bsd-3-clause",
    "isc": "isc",
    "cc-by-4.0": "cc-by-4.0",
    "cc-by": "cc-by-4.0",
    "0bsd": "0bsd",
    "bsd-0-clause": "0bsd",
    "unlicense": "unlicense",
    "the-unlicense": "unlicense",
}

_FORBIDDEN_LICENSE_RE = re.compile(
    r"(?:^|[-_\s/,])(?:nc|gpl|agpl|lgpl|sspl|mpl|sa)(?:$|[-_\s/,])"
    r"|cc-by-nc|non[-_\s]?commercial|proprietary|all[-_\s]?rights[-_\s]?reserved",
    re.IGNORECASE,
)
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:[/\\]")


def _normalize_and_validate_license(raw_license: Any) -> str | None:
    """Return canonical commercial-clean license ID or None if missing/NC/copyleft."""
    if not isinstance(raw_license, str):
        return None
    stripped = raw_license.strip()
    if not stripped:
        return None
    low = stripped.lower()
    if _FORBIDDEN_LICENSE_RE.search(low):
        return None
    if any(sep in low for sep in (" or ", " and ", "/", ",")):
        return None
    canon = re.sub(r"[\s_]+", "-", low)
    mapped = _LICENSE_ALIASES.get(canon, canon)
    if mapped in COMMERCIAL_CLEAN_SOURCE_LICENSES:
        return mapped
    return None


def _bundle_stem(bundle_path: Path) -> str:
    name = bundle_path.name
    if name.lower().endswith(".tar.gz"):
        return name[:-7]
    if name.lower().endswith(".tgz"):
        return name[:-4]
    return bundle_path.stem


def _validate_relative_ref(ref: str, root_dir: Path) -> Path:
    posix = ref.replace("\\", "/").strip()
    if not posix or "\x00" in posix:
        raise ValueError(f"Invalid empty or NUL bundle path reference: {ref!r}")
    if posix.startswith("/") or _WIN_DRIVE_RE.match(posix):
        raise ValueError(f"Unsafe absolute bundle path reference: {ref!r}")
    pure = PurePosixPath(posix)
    if pure.is_absolute() or ".." in pure.parts:
        raise ValueError(f"Unsafe path traversal in bundle reference: {ref!r}")
    resolved_root = root_dir.resolve()
    resolved = resolved_root.joinpath(*[p for p in pure.parts if p and p != "."]).resolve()
    if resolved != resolved_root and not resolved.is_relative_to(resolved_root):
        raise ValueError(f"Bundle path escapes dataset directory: {ref!r}")
    return resolved


def _index_extracted_solutions(
    extract_root: Path,
) -> tuple[dict[tuple[str, str], Path], dict[str, Path], dict[str, Path]]:
    """Index all extracted solution/solve.sh files by (bundle_stem, task_id), bundle_stem, and task_id."""
    by_bundle_and_task: dict[tuple[str, str], Path] = {}
    by_bundle_list: dict[str, list[Path]] = {}
    by_task_id: dict[str, Path] = {}

    for solve_path in sorted(extract_root.rglob("solve.sh")):
        if solve_path.parent.name != "solution":
            continue
        rel = solve_path.relative_to(extract_root)
        parts = rel.parts
        if not parts:
            continue
        b_stem = parts[0]
        by_bundle_list.setdefault(b_stem, []).append(solve_path)
        # Layout A: <b_stem>/solution/solve.sh (single-task archive)
        # Layout B: <b_stem>/<task_id>/solution/solve.sh
        if len(parts) >= 4:
            tid = parts[-3]
            by_bundle_and_task[(b_stem, tid)] = solve_path
            by_task_id.setdefault(tid, solve_path)
        else:
            by_task_id.setdefault(b_stem, solve_path)

    by_bundle_single = {
        b_stem: paths[0] for b_stem, paths in by_bundle_list.items() if len(paths) == 1
    }
    return by_bundle_and_task, by_bundle_single, by_task_id


def _resolve_solution_path(
    *,
    task_id: str,
    bundle_ref: str,
    by_bundle_and_task: dict[tuple[str, str], Path],
    by_bundle_single: dict[str, Path],
    by_task_id: dict[str, Path],
) -> Path | None:
    if bundle_ref:
        b_stem = _bundle_stem(Path(bundle_ref.replace("\\", "/")))
        if task_id and (b_stem, task_id) in by_bundle_and_task:
            return by_bundle_and_task[(b_stem, task_id)]
        if b_stem in by_bundle_single:
            return by_bundle_single[b_stem]
    if task_id and task_id in by_task_id:
        return by_task_id[task_id]
    return None


def extract_ultraterminals_training_corpus(
    dataset_dir: str | Path,
    *,
    max_samples: int | None = None,
    extract_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Read UltraTerminals data/*.jsonl and safely untar bundles/*.tar.gz with strict commercial-clean filtering."""
    ds_dir = Path(dataset_dir)
    if not ds_dir.is_dir():
        raise ValueError(f"UltraTerminals dataset directory not found: {ds_dir.as_posix()}")

    data_dir = ds_dir / "data"
    jsonl_files = sorted(data_dir.glob("*.jsonl")) if data_dir.is_dir() else []
    if not jsonl_files:
        raise ValueError(f"No data/*.jsonl files found under {ds_dir.as_posix()}")

    if max_samples is not None and max_samples < 1:
        raise ValueError(f"max_samples must be >= 1 when provided, got {max_samples}.")

    bundles_dir = ds_dir / "bundles"
    discovered_tars: list[Path] = []
    if bundles_dir.is_dir():
        discovered_tars.extend(sorted(bundles_dir.glob("*.tar.gz")))
        discovered_tars.extend(sorted(bundles_dir.glob("*.tgz")))

    raw_rows: list[dict[str, Any]] = []
    for jf in jsonl_files:
        with jf.open("r", encoding="utf-8", errors="replace") as fh:
            for line_no, line in enumerate(fh, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON in {jf.as_posix()}:{line_no}: {exc}") from exc
                if not isinstance(obj, dict):
                    raise ValueError(f"Expected JSON object in {jf.as_posix()}:{line_no}.")
                raw_rows.append(obj)

    # Validate any row-referenced bundle paths before extraction
    extra_tars: list[Path] = []
    seen_resolved = {p.resolve() for p in discovered_tars}
    for row in raw_rows:
        b_ref = row.get("bundle_path") or row.get("bundle") or row.get("archive") or row.get("tar_path")
        if isinstance(b_ref, str) and b_ref.strip():
            cand = _validate_relative_ref(b_ref, ds_dir)
            if not cand.is_file():
                cand_in_bundles = _validate_relative_ref(b_ref, bundles_dir) if bundles_dir.is_dir() else cand
                if cand_in_bundles.is_file():
                    cand = cand_in_bundles
            if cand.is_file() and cand.resolve() not in seen_resolved:
                extra_tars.append(cand)
                seen_resolved.add(cand.resolve())

    all_tars = discovered_tars + extra_tars
    if not all_tars:
        raise ValueError(f"No bundles/*.tar.gz archives found under {ds_dir.as_posix()}")

    rejected_reasons: dict[str, int] = {
        "training_not_admissible": 0,
        "quarantine_only": 0,
        "missing_or_disallowed_license": 0,
        "missing_instruction": 0,
        "missing_solution": 0,
    }
    samples: list[dict[str, Any]] = []

    def _run_extraction(extract_root: Path) -> None:
        for tar_path in all_tars:
            b_stem = _bundle_stem(tar_path)
            try:
                extract_tar_safely(tar_path, extract_root / b_stem)
            except InstallerError as exc:
                raise ValueError(
                    f"Unsafe or invalid bundle archive '{tar_path.name}': {exc}"
                ) from exc

        by_bundle_and_task, by_bundle_single, by_task_id = _index_extracted_solutions(extract_root)

        seen_task_ids: set[str] = set()
        for row in raw_rows:
            if max_samples is not None and len(samples) >= max_samples:
                break

            task_id = str(row.get("task_id") or row.get("id") or row.get("name") or "").strip()
            if task_id and task_id in seen_task_ids:
                continue

            if row.get("training_admissible") is False:
                rejected_reasons["training_not_admissible"] += 1
                continue

            usage = str(row.get("usage") or "").strip().lower()
            if usage in {"quarantine_only", "eval_only", "quarantine"}:
                rejected_reasons["quarantine_only"] += 1
                continue

            lic = _normalize_and_validate_license(row.get("source_license"))
            if lic is None:
                rejected_reasons["missing_or_disallowed_license"] += 1
                continue

            instruction = str(row.get("instruction") or "").strip()
            if not instruction:
                rejected_reasons["missing_instruction"] += 1
                continue

            bundle_ref = str(
                row.get("bundle_archive")
                or row.get("bundle_path")
                or row.get("bundle")
                or row.get("archive")
                or row.get("tar_path")
                or ""
            ).strip()
            solve_path = _resolve_solution_path(
                task_id=task_id,
                bundle_ref=bundle_ref,
                by_bundle_and_task=by_bundle_and_task,
                by_bundle_single=by_bundle_single,
                by_task_id=by_task_id,
            )
            if solve_path is None or not solve_path.is_file():
                rejected_reasons["missing_solution"] += 1
                continue

            solve_text = solve_path.read_text(encoding="utf-8", errors="replace").strip()
            if not solve_text:
                rejected_reasons["missing_solution"] += 1
                continue

            text = (
                f"### Instruction\n{instruction}\n\n"
                f"### Solution (solution/solve.sh)\n```bash\n{solve_text}\n```"
            )
            if task_id:
                seen_task_ids.add(task_id)
            samples.append(
                {
                    "task_id": task_id or f"ut-{len(samples):05d}",
                    "instruction": instruction,
                    "solution": solve_text,
                    "source_license": lic,
                    "bundle": bundle_ref or f"{task_id}.tar.gz",
                    "text": text,
                }
            )

    if extract_dir is not None:
        ext_root = Path(extract_dir)
        ext_root.mkdir(parents=True, exist_ok=True)
        _run_extraction(ext_root)
    else:
        with tempfile.TemporaryDirectory(prefix="ut_extract_") as tmp_dir:
            _run_extraction(Path(tmp_dir))

    if not samples:
        raise ValueError(
            "Extracted UltraTerminals corpus is empty after commercial-clean license and admissibility filtering."
        )

    return {
        "samples": samples,
        "train_texts": [s["text"] for s in samples],
        "admissible_count": len(samples),
        "total_rows": len(raw_rows),
        "rejected_count": len(raw_rows) - len(samples),
        "rejected_reasons": rejected_reasons,
        "licenses": sorted({s["source_license"] for s in samples}),
        "nc_count": 0,
    }


def _relative_or_posix(target: Path, base_dir: Path) -> str:
    try:
        return target.resolve().relative_to(base_dir.resolve()).as_posix()
    except ValueError:
        return target.as_posix()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _distill_atomic_with_energy_gate(
    *,
    source_lora_paths: Sequence[Path],
    output_path: Path,
    target_rank: int,
    target_alpha: float,
    merge_weights: Sequence[float] | float,
    base_gguf: str | Path | dict[str, Any],
    architecture: str | None,
    apply_loop_scaling: bool,
    min_energy: float,
    label: str,
) -> dict[str, Any]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".tmp_svd_", dir=output_path.parent) as tmp_dir:
        staged_out = Path(tmp_dir) / output_path.name
        receipt = distill_super_mini_lora_gguf(
            source_lora_paths,
            staged_out,
            target_rank=target_rank,
            target_alpha=target_alpha,
            merge_weights=merge_weights,
            base_gguf=base_gguf,
            architecture=architecture,
            apply_loop_scaling=apply_loop_scaling,
        )
        mean_e = float(receipt["mean_energy_retained"])
        if not math.isfinite(mean_e) or mean_e < min_energy:
            raise GGUFLoRATrainerError(
                f"{label} QR-SVD Frobenius spectral energy {mean_e:.4f} is below required >= {min_energy:.2f}."
            )
        os.replace(staged_out, output_path)
    receipt["output_path"] = output_path.as_posix()
    return receipt


def train_ultraterminals_lora_and_redistill(
    dataset_dir: str | Path,
    swarm_dir: str | Path,
    *,
    qwen_base_gguf: str | Path | None = None,
    inkling_base_gguf: str | Path | None = None,
    qwen_super_adapter_gguf: str | Path | None = None,
    inkling_specialist_paths: Sequence[str | Path] | None = None,
    qwen4_base_gguf: str | Path | None = None,
    qwen4_super_adapter_gguf: str | Path | None = None,
    qwen4_specialist_paths: Sequence[str | Path] | None = None,
    replay_samples: Sequence[Any] | None = None,
    datasets_root: str | Path | None = None,
    datasets_registry: str | Path = "configs/commercial_datasets_v5.json",
    swarm_index_path: str | Path | None = None,
    rank: int = 16,
    alpha: float = 32.0,
    steps: int = 24,
    lr: float = 0.08,
    seed: int = 42,
    max_samples: int = 64,
    qwen_merge_weights: Sequence[float] = (0.75, 0.25),
    inkling_merge_weights: Sequence[float] | None = None,
    qwen4_merge_weights: Sequence[float] | None = None,
    apply_inkling_loop_scaling: bool = False,
    qwen_min_energy: float = QWEN_SUPER_MINI_MIN_ENERGY,
    inkling_min_energy: float = INKLING_SUPER_MINI_MIN_ENERGY,
    qwen4_min_energy: float = QWEN4_SUPER_MINI_MIN_ENERGY,
    resume_if_valid: bool = False,
) -> dict[str, Any]:
    """Train lora-terminal-ultraterminals-agent (r=16, alpha=32), re-distill r=24 Super-Mini-Adapters, and update swarm_index.json."""
    swarm_root = Path(swarm_dir)
    idx_path = Path(swarm_index_path) if swarm_index_path is not None else swarm_root / "swarm_index.json"
    if not idx_path.is_file():
        raise ValueError(f"swarm_index.json not found at {idx_path.as_posix()}")

    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    if not isinstance(idx_data, dict) or not isinstance(idx_data.get("loras"), list):
        raise ValueError(f"Invalid swarm_index.json structure at {idx_path.as_posix()}")

    run_qwen_inkling = any(
        x is not None for x in (qwen_base_gguf, inkling_base_gguf, qwen_super_adapter_gguf)
    )
    run_qwen4 = qwen4_base_gguf is not None
    if not run_qwen_inkling and not run_qwen4:
        raise GGUFLoRATrainerError(
            "Provide either qwen4_base_gguf or (qwen_base_gguf, inkling_base_gguf, qwen_super_adapter_gguf)."
        )

    qwen_super_src: Path | None = None
    spec_paths: list[Path] = []
    if run_qwen_inkling:
        if qwen_base_gguf is None or inkling_base_gguf is None or qwen_super_adapter_gguf is None:
            raise GGUFLoRATrainerError(
                "qwen_base_gguf, inkling_base_gguf, and qwen_super_adapter_gguf must all be provided for Qwen3.5+Inkling2."
            )
        qwen_super_src = Path(qwen_super_adapter_gguf)
        if not qwen_super_src.is_file():
            raise GGUFLoRATrainerError(f"Qwen super-adapter GGUF not found: {qwen_super_src.as_posix()}")

        if inkling_specialist_paths is not None:
            spec_paths = [Path(p) for p in inkling_specialist_paths]
        else:
            spec_paths = [
                swarm_root / "loras_inkling2" / f"{lid}.gguf"
                for lid in DEFAULT_INKLING_SPECIALIST_IDS
            ]
        if not spec_paths:
            raise GGUFLoRATrainerError("inkling_specialist_paths must be non-empty.")
        for sp in spec_paths:
            if not sp.is_file():
                raise GGUFLoRATrainerError(f"Missing Inkling specialist LoRA GGUF: {sp.as_posix()}")

    qwen4_super_src: Path | None = None
    qwen4_spec_paths: list[Path] = []
    if run_qwen4:
        if qwen4_super_adapter_gguf is not None:
            qwen4_super_src = Path(qwen4_super_adapter_gguf)
            if not qwen4_super_src.is_file():
                raise GGUFLoRATrainerError(f"Qwen4 super-adapter GGUF not found: {qwen4_super_src.as_posix()}")
        elif qwen4_specialist_paths is not None:
            qwen4_spec_paths = [Path(p) for p in qwen4_specialist_paths]
            for sp in qwen4_spec_paths:
                if not sp.is_file():
                    raise GGUFLoRATrainerError(f"Missing Qwen4 specialist LoRA GGUF: {sp.as_posix()}")
        else:
            default_q4_sm = swarm_root / "super_mini_adapters" / QWEN4_SUPER_MINI_FILENAME
            if default_q4_sm.is_file():
                qwen4_super_src = default_q4_sm
            else:
                qwen4_spec_paths = sorted(
                    p
                    for p in (swarm_root / "loras_qwen4_35b_a3b").glob("*.gguf")
                    if p.stem != ULTRATERMINALS_LORA_ID
                )

    corpus = extract_ultraterminals_training_corpus(dataset_dir, max_samples=max_samples)
    train_texts: list[str] = list(corpus["train_texts"])

    if replay_samples is not None:
        replay_list = list(replay_samples)
    elif datasets_root is not None:
        reg_map = _load_registry_map(Path(datasets_registry))
        pool = _collect_replay_pool(reg_map, Path(datasets_root))
        min_rep = max(4, math.ceil(0.15 * len(train_texts)))
        replay_list = [pool[i % len(pool)] for i in range(min_rep)] if pool else []
    else:
        raise GGUFLoRATrainerError(
            "General replay mix (>= 15%) requires either replay_samples or datasets_root."
        )

    if not replay_list or (len(replay_list) / float(len(train_texts))) < 0.15 - 1e-9:
        raise GGUFLoRATrainerError(
            f"Replay mix ({len(replay_list)}/{len(train_texts)}) violates >= 15% anti-derailment floor."
        )

    super_mini_dir = swarm_root / "super_mini_adapters"
    existing_sm_map = (
        dict(idx_data.get("super_mini_adapters"))
        if isinstance(idx_data.get("super_mini_adapters"), dict)
        else {}
    )

    qwen_train_res: dict[str, Any] | None = None
    ink_train_res: dict[str, Any] | None = None
    qwen_svd_res: dict[str, Any] | None = None
    ink_svd_res: dict[str, Any] | None = None
    qwen_lora_out: Path | None = None
    ink_lora_out: Path | None = None

    if run_qwen_inkling:
        assert qwen_base_gguf is not None and inkling_base_gguf is not None and qwen_super_src is not None
        qwen_summary = extract_model_summary_from_gguf(qwen_base_gguf)
        ink_summary = extract_model_summary_from_gguf(inkling_base_gguf)

        qwen_lora_out = swarm_root / "loras_qwen35" / f"{ULTRATERMINALS_LORA_ID}.gguf"
        ink_lora_out = swarm_root / "loras_inkling2" / f"{ULTRATERMINALS_LORA_ID}.gguf"
        qwen_lora_out.parent.mkdir(parents=True, exist_ok=True)
        ink_lora_out.parent.mkdir(parents=True, exist_ok=True)

        qwen_train_res = train_lora_from_base_gguf(
            qwen_summary,
            train_samples=train_texts,
            replay_samples=replay_list,
            rank=rank,
            alpha=alpha,
            steps=steps,
            lr=lr,
            output_path=qwen_lora_out,
            lora_id=ULTRATERMINALS_LORA_ID,
            seed=seed,
            resume_if_valid=resume_if_valid,
        )
        ink_train_res = train_lora_from_base_gguf(
            ink_summary,
            train_samples=train_texts,
            replay_samples=replay_list,
            rank=rank,
            alpha=alpha,
            steps=steps,
            lr=lr,
            output_path=ink_lora_out,
            lora_id=ULTRATERMINALS_LORA_ID,
            seed=seed + 1000,
            resume_if_valid=resume_if_valid,
        )

        if ink_summary.get("architecture") in ("inkling2", "inkling2_loop") and int(ink_summary.get("num_loops", 1)) > 1:
            if not ink_train_res.get("scaled_loop_tensors"):
                raise GGUFLoRATrainerError(
                    "Inkling2 UltraTerminals LoRA training failed to apply alpha/num_loops scaling to looped blocks."
                )

        qwen_super_out = super_mini_dir / "lora-super-mini-qwen35.gguf"
        ink_super_out = super_mini_dir / "lora-super-mini-inkling2.gguf"

        qwen_svd_res = _distill_atomic_with_energy_gate(
            source_lora_paths=[qwen_super_src, qwen_lora_out],
            output_path=qwen_super_out,
            target_rank=24,
            target_alpha=48.0,
            merge_weights=list(qwen_merge_weights),
            base_gguf=qwen_summary,
            architecture=str(qwen_summary["architecture"]),
            apply_loop_scaling=False,
            min_energy=qwen_min_energy,
            label="Qwen3.8-27B Super-Mini",
        )

        ink_sources = [*spec_paths, ink_lora_out]
        ink_weights = (
            list(inkling_merge_weights)
            if inkling_merge_weights is not None
            else [1.0 / float(len(ink_sources))] * len(ink_sources)
        )
        ink_svd_res = _distill_atomic_with_energy_gate(
            source_lora_paths=ink_sources,
            output_path=ink_super_out,
            target_rank=24,
            target_alpha=48.0,
            merge_weights=ink_weights,
            base_gguf=ink_summary,
            architecture=str(ink_summary["architecture"]),
            # train_lora_from_base_gguf already scales blk.6..17 by 1/num_loops; avoid double-scaling unless requested
            apply_loop_scaling=apply_inkling_loop_scaling,
            min_energy=inkling_min_energy,
            label="Inkling-2-Mini Super-Mini",
        )
        existing_sm_map["qwen35"] = _relative_or_posix(qwen_super_out, idx_path.parent)
        existing_sm_map["inkling2"] = _relative_or_posix(ink_super_out, idx_path.parent)

    qwen4_train_res: dict[str, Any] | None = None
    qwen4_svd_res: dict[str, Any] | None = None
    qwen4_lora_out: Path | None = None
    if run_qwen4:
        assert qwen4_base_gguf is not None
        qwen4_summary = extract_model_summary_from_gguf(qwen4_base_gguf)
        qwen4_lora_out = swarm_root / "loras_qwen4_35b_a3b" / f"{ULTRATERMINALS_LORA_ID}.gguf"
        qwen4_lora_out.parent.mkdir(parents=True, exist_ok=True)
        qwen4_train_res = train_lora_from_base_gguf(
            qwen4_summary,
            train_samples=train_texts,
            replay_samples=replay_list,
            rank=rank,
            alpha=alpha,
            steps=steps,
            lr=lr,
            output_path=qwen4_lora_out,
            lora_id=ULTRATERMINALS_LORA_ID,
            seed=seed + 2000,
            resume_if_valid=resume_if_valid,
        )
        qwen4_super_out = super_mini_dir / QWEN4_SUPER_MINI_FILENAME
        if qwen4_super_src is not None:
            q4_sources = [qwen4_super_src, qwen4_lora_out]
            q4_weights = list(qwen4_merge_weights) if qwen4_merge_weights is not None else [0.75, 0.25]
        elif qwen4_spec_paths:
            q4_sources = [*qwen4_spec_paths, qwen4_lora_out]
            q4_weights = (
                list(qwen4_merge_weights)
                if qwen4_merge_weights is not None
                else [1.0 / float(len(q4_sources))] * len(q4_sources)
            )
        else:
            q4_sources = [qwen4_lora_out]
            q4_weights = [1.0]

        qwen4_svd_res = _distill_atomic_with_energy_gate(
            source_lora_paths=q4_sources,
            output_path=qwen4_super_out,
            target_rank=24,
            target_alpha=48.0,
            merge_weights=q4_weights,
            base_gguf=qwen4_summary,
            architecture=str(qwen4_summary["architecture"]),
            apply_loop_scaling=False,
            min_energy=qwen4_min_energy,
            label="Qwen4-35B-A3B Super-Mini",
        )
        existing_sm_map["qwen4_35b_a3b"] = _relative_or_posix(qwen4_super_out, idx_path.parent)

    existing_ut = next(
        (dict(rec) for rec in idx_data["loras"] if isinstance(rec, dict) and rec.get("id") == ULTRATERMINALS_LORA_ID),
        {},
    )
    ut_entry: dict[str, Any] = {
        **existing_ut,
        "id": ULTRATERMINALS_LORA_ID,
        "family_id": ULTRATERMINALS_FAMILY_ID,
        "family": ULTRATERMINALS_FAMILY,
        "rank": int(rank),
        "keywords": list(ULTRATERMINALS_KEYWORDS),
        "licenses": list(corpus["licenses"]),
        "centroid": [
            round(float(x), 7)
            for x in _embed_text(
                f"{ULTRATERMINALS_LORA_ID.replace('-', ' ')} {ULTRATERMINALS_FAMILY} {' '.join(ULTRATERMINALS_KEYWORDS)}",
                dim=1024,
            ).tolist()
        ],
    }
    if qwen_train_res is not None and ink_train_res is not None and qwen_lora_out is not None and ink_lora_out is not None:
        qwen_entry_meta = dict(qwen_train_res)
        qwen_entry_meta["output_path"] = _relative_or_posix(qwen_lora_out, idx_path.parent)
        ink_entry_meta = dict(ink_train_res)
        ink_entry_meta["output_path"] = _relative_or_posix(ink_lora_out, idx_path.parent)
        ut_entry["qwen35"] = qwen_entry_meta
        ut_entry["qwen35_path"] = qwen_entry_meta["output_path"]
        ut_entry["inkling2"] = ink_entry_meta
        ut_entry["inkling2_path"] = ink_entry_meta["output_path"]
    if qwen4_train_res is not None and qwen4_lora_out is not None:
        qwen4_entry_meta = dict(qwen4_train_res)
        qwen4_entry_meta["output_path"] = _relative_or_posix(qwen4_lora_out, idx_path.parent)
        ut_entry["qwen4_35b_a3b"] = qwen4_entry_meta
        ut_entry["qwen4_35b_a3b_path"] = qwen4_entry_meta["output_path"]

    updated_loras = [rec for rec in idx_data["loras"] if rec.get("id") != ULTRATERMINALS_LORA_ID]
    updated_loras.append(ut_entry)
    idx_data["loras"] = updated_loras
    idx_data["super_mini_adapters"] = existing_sm_map
    if qwen4_base_gguf is not None:
        idx_data["qwen4_gguf"] = Path(qwen4_base_gguf).as_posix()
    summary = dict(idx_data.get("summary") or {})
    summary["qwen35_loras_trained"] = sum(1 for rec in updated_loras if "qwen35" in rec)
    summary["inkling2_loras_trained"] = sum(1 for rec in updated_loras if "inkling2" in rec)
    summary["qwen4_35b_a3b_loras_trained"] = sum(1 for rec in updated_loras if "qwen4_35b_a3b" in rec)
    summary["cc_by_nc_in_loras"] = 0
    idx_data["summary"] = summary

    _atomic_write_json(idx_path, idx_data)

    out_receipt: dict[str, Any] = {
        "status": "PASS",
        "lora_id": ULTRATERMINALS_LORA_ID,
        "family": ULTRATERMINALS_FAMILY,
        "corpus": {
            "admissible_count": corpus["admissible_count"],
            "total_rows": corpus["total_rows"],
            "rejected_count": corpus["rejected_count"],
            "rejected_reasons": corpus["rejected_reasons"],
            "licenses": corpus["licenses"],
            "nc_count": 0,
        },
        "replay_samples_count": len(replay_list),
        "swarm_index_path": idx_path.as_posix(),
        "total_indexed_loras": len(updated_loras),
    }
    if qwen_train_res is not None:
        out_receipt["qwen35_train"] = qwen_train_res
    if ink_train_res is not None:
        out_receipt["inkling2_train"] = ink_train_res
    if qwen_svd_res is not None:
        out_receipt["qwen35_super_mini"] = qwen_svd_res
    if ink_svd_res is not None:
        out_receipt["inkling2_super_mini"] = ink_svd_res
    if qwen4_train_res is not None:
        out_receipt["qwen4_35b_a3b_train"] = qwen4_train_res
    if qwen4_svd_res is not None:
        out_receipt["qwen4_35b_a3b_super_mini"] = qwen4_svd_res
    return out_receipt


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m cartridge_forge.ultraterminals_adapter",
        description="UltraTerminals commercial-clean extractor, LoRA trainer, and Super-Mini QR-SVD re-distiller.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ext = sub.add_parser("extract", help="Extract commercial-clean UltraTerminals instruction + solve.sh pairs.")
    p_ext.add_argument("--dataset-dir", required=True, help="Path to harness-hub/UltraTerminals directory")
    p_ext.add_argument("--max-samples", type=int, default=None, help="Optional maximum admissible samples")
    p_ext.add_argument("--output-json", default=None, help="Optional file path to write JSON receipt")

    p_tr = sub.add_parser(
        "train-and-redistill",
        help="Train lora-terminal-ultraterminals-agent (r=16) and re-distill r=24 Super-Mini-Adapters.",
    )
    p_tr.add_argument("--dataset-dir", required=True, help="Path to harness-hub/UltraTerminals directory")
    p_tr.add_argument("--swarm-dir", required=True, help="Path to swarm directory containing swarm_index.json")
    p_tr.add_argument("--qwen-base-gguf", default=None, help="Path to Qwen3.8-27B base GGUF")
    p_tr.add_argument("--inkling-base-gguf", default=None, help="Path to Inkling-2-Mini base GGUF")
    p_tr.add_argument("--qwen-super-adapter-gguf", default=None, help="Path to Qwen3.8-27B-super-adapter-lora-F16.gguf")
    p_tr.add_argument("--inkling-specialists", nargs="*", default=None, help="Optional 4 Inkling specialist LoRA GGUFs")
    p_tr.add_argument("--qwen4-base-gguf", default=None, help="Path to Qwen4-35B-A3B base GGUF (shard-1 or single)")
    p_tr.add_argument("--qwen4-super-adapter-gguf", default=None, help="Optional Qwen4 baseline Super-Mini GGUF")
    p_tr.add_argument("--qwen4-specialists", nargs="*", default=None, help="Optional Qwen4 specialist LoRA GGUFs")
    p_tr.add_argument("--datasets-root", default=None, help="Datasets root for >=15%% general replay mix")
    p_tr.add_argument("--replay-json", default=None, help="Optional JSON file containing general replay strings")
    p_tr.add_argument("--datasets-registry", default="configs/commercial_datasets_v5.json", help="Datasets registry JSON")
    p_tr.add_argument("--swarm-index", default=None, help="Optional explicit swarm_index.json path")
    p_tr.add_argument("--rank", type=int, default=16)
    p_tr.add_argument("--alpha", type=float, default=32.0)
    p_tr.add_argument("--steps", type=int, default=24)
    p_tr.add_argument("--lr", type=float, default=0.08)
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.add_argument("--max-samples", type=int, default=64)
    p_tr.add_argument("--qwen-min-energy", type=float, default=QWEN_SUPER_MINI_MIN_ENERGY)
    p_tr.add_argument("--inkling-min-energy", type=float, default=INKLING_SUPER_MINI_MIN_ENERGY)
    p_tr.add_argument("--qwen4-min-energy", type=float, default=QWEN4_SUPER_MINI_MIN_ENERGY)
    p_tr.add_argument("--apply-inkling-loop-scaling", action="store_true")
    p_tr.add_argument("--resume-if-valid", action="store_true")
    p_tr.add_argument("--output-json", default=None, help="Optional file path to write JSON receipt")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "extract":
        result = extract_ultraterminals_training_corpus(
            args.dataset_dir,
            max_samples=args.max_samples,
        )
        # Emit compact summary without duplicating full raw texts unless requested
        out_payload = {
            "admissible_count": result["admissible_count"],
            "total_rows": result["total_rows"],
            "rejected_count": result["rejected_count"],
            "rejected_reasons": result["rejected_reasons"],
            "licenses": result["licenses"],
            "nc_count": result["nc_count"],
        }
    elif args.command == "train-and-redistill":
        replay_override: list[Any] | None = None
        if args.replay_json:
            loaded_rep = json.loads(Path(args.replay_json).read_text(encoding="utf-8"))
            if not isinstance(loaded_rep, list):
                raise ValueError("--replay-json must contain a JSON array.")
            replay_override = loaded_rep
        out_payload = train_ultraterminals_lora_and_redistill(
            dataset_dir=args.dataset_dir,
            swarm_dir=args.swarm_dir,
            qwen_base_gguf=args.qwen_base_gguf,
            inkling_base_gguf=args.inkling_base_gguf,
            qwen_super_adapter_gguf=args.qwen_super_adapter_gguf,
            inkling_specialist_paths=args.inkling_specialists,
            qwen4_base_gguf=args.qwen4_base_gguf,
            qwen4_super_adapter_gguf=args.qwen4_super_adapter_gguf,
            qwen4_specialist_paths=args.qwen4_specialists,
            replay_samples=replay_override,
            datasets_root=args.datasets_root,
            datasets_registry=args.datasets_registry,
            swarm_index_path=args.swarm_index,
            rank=args.rank,
            alpha=args.alpha,
            steps=args.steps,
            lr=args.lr,
            seed=args.seed,
            max_samples=args.max_samples,
            apply_inkling_loop_scaling=bool(args.apply_inkling_loop_scaling),
            qwen_min_energy=float(args.qwen_min_energy),
            inkling_min_energy=float(args.inkling_min_energy),
            qwen4_min_energy=float(args.qwen4_min_energy),
            resume_if_valid=bool(args.resume_if_valid),
        )
    else:
        parser.error(f"Unknown command: {args.command}")
        return 2

    rendered = json.dumps(out_payload, indent=2, ensure_ascii=False)
    if args.output_json:
        Path(args.output_json).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
