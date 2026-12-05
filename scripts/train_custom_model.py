#!/usr/bin/env python3
"""Universal 'Train on ANY GGUF Model' CLI wrapper (auto-detects architecture + trains LoRAs, KVTC Cartridges & Super-Mini)."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from cartridge_forge.gguf_lora_trainer import (
    distill_super_mini_lora_gguf,
    extract_model_summary_from_gguf,
    is_qwen4exp_architecture,
    train_lora_from_base_gguf,
)
from cartridge_forge.swarm_partitioner import (
    build_124_lora_taxonomy,
    build_245_cartridge_taxonomy,
    build_science_cartridge_specs,
    build_science_lora_specs,
)
from cartridge_forge.swarm_trainer import (
    _atomic_write_json,
    _collect_ordered_files,
    _collect_replay_pool,
    _load_registry_map,
    _resolve_source_paths,
    _set_single_thread_blas,
    load_dataset_records,
    train_all_swarm,
    train_science_expansion,
)
from cartridge_forge.trajectory_ir import verify_dataset_license
from cartridge_forge.vllm_orchestrator import _embed_text

_GENERIC_WORKER_STATE: dict[str, Any] = {}

ULTRATERMINALS_LORA_SPEC: dict[str, Any] = {
    "id": "lora-terminal-ultraterminals-agent",
    "family_id": 3,
    "family": "agentic_terminal_execution",
    "rank": 16,
    "keywords": [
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
    ],
    "licenses": ["apache-2.0"],
    "dataset_keys": ["harness-hub__UltraTerminals"],
    "scope": "commercial_clean",
}


def classify_gguf_architecture(architecture: str) -> tuple[str, str]:
    """Map GGUF `general.architecture` into `(model_family, safe_slot_name)`."""
    raw = str(architecture or "").strip()
    norm = raw.lower().replace("-", "_")
    if norm in {"qwen35", "qwen3_5", "qwen3_5_text"}:
        return "qwen35", "qwen35"
    if norm in {"inkling2", "inkling2_loop", "inkling2_loop_text"}:
        return "inkling2_loop", "inkling2"
    if is_qwen4exp_architecture(raw):
        return "qwen4exp", "qwen4_35b_a3b"
    safe = re.sub(r"[^a-z0-9_]+", "_", norm).strip("_") or "custom"
    return "generic", safe


def _init_generic_worker(
    summary: dict[str, Any],
    registry_map: dict[str, dict[str, Any]],
    datasets_root_str: str,
    replay_pool: list[str],
    rank: int,
    alpha: float,
    steps: int,
    lr: float,
    output_dir_str: str,
    slot_name: str,
    resume_if_valid: bool,
) -> None:
    _set_single_thread_blas()
    _GENERIC_WORKER_STATE.clear()
    _GENERIC_WORKER_STATE.update(
        {
            "summary": summary,
            "registry_map": registry_map,
            "datasets_root": Path(datasets_root_str),
            "replay_pool": replay_pool,
            "rank": int(rank),
            "alpha": float(alpha),
            "steps": int(steps),
            "lr": float(lr),
            "output_dir": Path(output_dir_str),
            "slot_name": slot_name,
            "resume_if_valid": bool(resume_if_valid),
        }
    )


def _train_generic_lora_worker(task: tuple[int, dict[str, Any]]) -> dict[str, Any]:
    idx, spec = task
    state = _GENERIC_WORKER_STATE
    lora_id = str(spec["id"])
    datasets_root: Path = state["datasets_root"]
    registry_map: dict[str, dict[str, Any]] = state["registry_map"]
    replay_pool: list[str] = state["replay_pool"]
    rank: int = state["rank"]
    alpha: float = float(spec.get("alpha", state["alpha"]))
    steps: int = state["steps"]
    lr: float = state["lr"]
    output_dir: Path = state["output_dir"]
    slot_name: str = state["slot_name"]
    resume_if_valid: bool = state["resume_if_valid"]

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

    train_texts = train_texts[:64]
    min_rep = max(4, math.ceil(0.15 * len(train_texts)))
    replay_slice = [replay_pool[i % len(replay_pool)] for i in range(max(min_rep, 8))]

    lora_out = output_dir / f"loras_{slot_name}" / f"{lora_id}.gguf"
    res = train_lora_from_base_gguf(
        state["summary"],
        train_samples=train_texts,
        replay_samples=replay_slice,
        rank=rank,
        alpha=alpha,
        steps=steps,
        lr=lr,
        output_path=lora_out,
        lora_id=lora_id,
        seed=3000 + idx,
        resume_if_valid=resume_if_valid,
    )
    return {
        "id": lora_id,
        "family_id": int(spec.get("family_id", 0)),
        "family": str(spec.get("family", "")),
        "rank": int(rank),
        "keywords": list(spec.get("keywords", [])),
        "licenses": list(spec.get("licenses", [])),
        "centroid": [
            round(float(x), 7)
            for x in _embed_text(
                f"{lora_id.replace('-', ' ')} {spec.get('family', '')} {' '.join(spec.get('keywords', []))}",
                dim=1024,
            ).tolist()
        ],
        slot_name: res,
        f"{slot_name}_path": res["output_path"],
        "replay_ratio": round(float(len(replay_slice) / float(len(train_texts))), 6),
    }


def run_train_custom_model(
    *,
    base_gguf: Path,
    datasets_registry: Path,
    datasets_root: Path,
    output_dir: Path,
    profile: str = "basic",
    reuse_cartridges_dir: Path | None = None,
    workers: int = 16,
    distill_super_mini: bool = False,
    include_homelab: bool = False,
    max_loras: int | None = None,
    max_cartridges: int | None = None,
    rank: int = 16,
    alpha: float = 32.0,
    steps: int = 24,
    lr: float = 0.08,
    resume_if_valid: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Auto-detect GGUF architecture and orchestrate base/scientific_full LoRA + KVTC + Super-Mini training."""
    if profile not in ("basic", "scientific_full"):
        raise ValueError(f"Unsupported profile {profile!r}; expected 'basic' or 'scientific_full'.")
    if not base_gguf.is_file():
        raise FileNotFoundError(f"Base GGUF not found: {base_gguf.as_posix()}")

    summary = extract_model_summary_from_gguf(base_gguf)
    detected_arch = str(summary["architecture"])
    model_family, slot_name = classify_gguf_architecture(detected_arch)
    commercial_only = not include_homelab

    base_loras = build_124_lora_taxonomy(datasets_registry)
    base_carts = build_245_cartridge_taxonomy(datasets_registry, commercial_only=commercial_only)
    if profile == "scientific_full":
        sci_loras = build_science_lora_specs(datasets_registry)
        sci_carts = build_science_cartridge_specs(datasets_registry)
        all_loras = base_loras + sci_loras + [dict(ULTRATERMINALS_LORA_SPEC)]
        all_carts = base_carts + sci_carts
    else:
        all_loras = base_loras
        all_carts = base_carts

    if max_loras is not None:
        all_loras = all_loras[:max_loras]
    if max_cartridges is not None:
        all_carts = all_carts[:max_cartridges]

    if dry_run:
        registry_map = _load_registry_map(datasets_registry)
        unique_keys = list(
            dict.fromkeys(
                [k for sp in all_loras for k in sp.get("dataset_keys", [])]
                + [k for csp in all_carts for k in csp.get("dataset_keys", [])]
            )
        )
        present_sources = 0
        for key in unique_keys:
            entry = registry_map.get(key)
            if entry is not None and _collect_ordered_files(_resolve_source_paths(datasets_root, entry)):
                present_sources += 1

        return {
            "status": "DRY_RUN",
            "base_gguf": base_gguf.as_posix(),
            "detected_architecture": detected_arch,
            "model_family": model_family,
            "slot_name": slot_name,
            "d_model": int(summary["d_model"]),
            "vocab_size": int(summary["vocab_size"]),
            "block_count": int(summary["block_count"]),
            "num_loops": int(summary["num_loops"]),
            "target_tensor_count": len(summary["target_shapes"]),
            "profile": profile,
            "commercial_only": commercial_only,
            "workers": int(workers),
            "distill_super_mini": bool(distill_super_mini),
            "reuse_cartridges_dir": reuse_cartridges_dir.as_posix() if reuse_cartridges_dir else None,
            "output_dir": output_dir.as_posix(),
            "planned_loras": len(all_loras),
            "planned_cartridges": len(all_carts),
            "sources_present_on_disk": present_sources,
            "sources_total": len(unique_keys),
            "cc_by_nc_in_loras": 0,
        }

    out_dir = output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if model_family in {"qwen35", "inkling2_loop", "qwen4exp"}:
        kwargs_base: dict[str, Any] = {
            "datasets_registry": datasets_registry,
            "datasets_root": datasets_root,
            "qwen_gguf": base_gguf if model_family == "qwen35" else None,
            "inkling_gguf": base_gguf if model_family == "inkling2_loop" else None,
            "qwen4_gguf": base_gguf if model_family == "qwen4exp" else None,
            "output_dir": out_dir,
            "workers": int(workers),
            "commercial_only": commercial_only,
            "max_loras": max_loras,
            "max_cartridges": max_cartridges,
            "rank": int(rank),
            "alpha": float(alpha),
            "steps": int(steps),
            "lr": float(lr),
            "resume_if_valid": bool(resume_if_valid),
            "reuse_cartridges_dir": reuse_cartridges_dir,
            "distill_super_mini": bool(distill_super_mini and model_family == "qwen4exp"),
        }
        receipt = train_all_swarm(**kwargs_base)
        if profile == "scientific_full":
            sci_receipt = train_science_expansion(
                datasets_registry=datasets_registry,
                datasets_root=datasets_root,
                qwen_gguf=base_gguf if model_family == "qwen35" else None,
                inkling_gguf=base_gguf if model_family == "inkling2_loop" else None,
                qwen4_gguf=base_gguf if model_family == "qwen4exp" else None,
                output_dir=out_dir,
                workers=int(workers),
                max_loras=max_loras,
                max_cartridges=max_cartridges,
                rank=int(rank),
                alpha=float(alpha),
                steps=int(steps),
                lr=float(lr),
                resume_if_valid=bool(resume_if_valid),
                reuse_cartridges_dir=reuse_cartridges_dir,
                redistill_qwen4_super_mini=bool(distill_super_mini and model_family == "qwen4exp"),
            )
            receipt["science_expansion"] = sci_receipt

        if distill_super_mini and model_family in {"qwen35", "inkling2_loop"}:
            idx_path = out_dir / "swarm_index.json"
            idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
            path_key = "qwen35_path" if model_family == "qwen35" else "inkling2_path"
            lora_paths = [Path(rec[path_key]) for rec in idx_data.get("loras", []) if rec.get(path_key)]
            if lora_paths:
                sm_file = f"lora-super-mini-{slot_name}.gguf"
                sm_out = out_dir / "super_mini_adapters" / sm_file
                sm_res = distill_super_mini_lora_gguf(
                    lora_paths,
                    sm_out,
                    target_rank=24,
                    target_alpha=48.0,
                    base_gguf=summary,
                    apply_loop_scaling=(model_family == "inkling2_loop"),
                )
                sm_map = dict(idx_data.get("super_mini_adapters") or {}) if isinstance(idx_data.get("super_mini_adapters"), dict) else {}
                sm_map[slot_name] = f"super_mini_adapters/{sm_file}"
                idx_data["super_mini_adapters"] = sm_map
                _atomic_write_json(idx_path, idx_data)
                receipt["super_mini_distilled"] = sm_res

        receipt["detected_architecture"] = detected_arch
        receipt["model_family"] = model_family
        return receipt

    # Generic transformer GGUF path: distill/reuse cartridges via swarm_trainer, then train LoRAs for detected architecture
    base_res = train_all_swarm(
        datasets_registry=datasets_registry,
        datasets_root=datasets_root,
        qwen_gguf=None,
        inkling_gguf=None,
        qwen4_gguf=None,
        output_dir=out_dir,
        workers=int(workers),
        commercial_only=commercial_only,
        max_loras=0,
        max_cartridges=max_cartridges,
        rank=int(rank),
        alpha=float(alpha),
        steps=int(steps),
        lr=float(lr),
        resume_if_valid=bool(resume_if_valid),
        reuse_cartridges_dir=reuse_cartridges_dir,
    )
    if profile == "scientific_full":
        train_science_expansion(
            datasets_registry=datasets_registry,
            datasets_root=datasets_root,
            qwen_gguf=None,
            inkling_gguf=None,
            qwen4_gguf=None,
            output_dir=out_dir,
            workers=int(workers),
            max_loras=0,
            max_cartridges=max_cartridges,
            rank=int(rank),
            alpha=float(alpha),
            steps=int(steps),
            lr=float(lr),
            resume_if_valid=bool(resume_if_valid),
            reuse_cartridges_dir=reuse_cartridges_dir,
        )

    registry_map = _load_registry_map(datasets_registry)
    replay_pool = _collect_replay_pool(registry_map, datasets_root)
    tasks = list(enumerate(all_loras))
    eff_workers = min(max(1, int(workers)), max(1, len(tasks)))
    lora_results: list[dict[str, Any]] = []

    if tasks:
        if eff_workers <= 1:
            _init_generic_worker(
                summary,
                registry_map,
                str(datasets_root),
                replay_pool,
                rank,
                alpha,
                steps,
                lr,
                str(out_dir),
                slot_name,
                resume_if_valid,
            )
            lora_results = [_train_generic_lora_worker(t) for t in tasks]
        else:
            with ProcessPoolExecutor(
                max_workers=eff_workers,
                initializer=_init_generic_worker,
                initargs=(
                    summary,
                    registry_map,
                    str(datasets_root),
                    replay_pool,
                    int(rank),
                    float(alpha),
                    int(steps),
                    float(lr),
                    str(out_dir),
                    slot_name,
                    bool(resume_if_valid),
                ),
            ) as pool:
                futs = {pool.submit(_train_generic_lora_worker, t): t[0] for t in tasks}
                by_idx = {}
                for fut in as_completed(futs):
                    by_idx[futs[fut]] = fut.result()
                lora_results = [by_idx[i] for i in sorted(by_idx)]

    idx_path = out_dir / "swarm_index.json"
    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    idx_data["custom_gguf"] = base_gguf.as_posix()
    idx_data["custom_architecture"] = detected_arch
    idx_data["loras"] = lora_results

    sm_res: dict[str, Any] | None = None
    if distill_super_mini and lora_results:
        lora_paths = [Path(rec[f"{slot_name}_path"]) for rec in lora_results]
        sm_file = f"lora-super-mini-{slot_name}.gguf"
        sm_out = out_dir / "super_mini_adapters" / sm_file
        sm_res = distill_super_mini_lora_gguf(
            lora_paths,
            sm_out,
            target_rank=24,
            target_alpha=48.0,
            base_gguf=summary,
        )
        sm_map = dict(idx_data.get("super_mini_adapters") or {}) if isinstance(idx_data.get("super_mini_adapters"), dict) else {}
        sm_map[slot_name] = f"super_mini_adapters/{sm_file}"
        idx_data["super_mini_adapters"] = sm_map

    summary_block = dict(idx_data.get("summary") or {})
    summary_block[f"{slot_name}_loras_trained"] = len(lora_results)
    idx_data["summary"] = summary_block
    _atomic_write_json(idx_path, idx_data)

    out_receipt: dict[str, Any] = {
        "status": "PASS",
        "swarm_index_path": idx_path.as_posix(),
        "base_gguf": base_gguf.as_posix(),
        "detected_architecture": detected_arch,
        "model_family": model_family,
        "slot_name": slot_name,
        "profile": profile,
        "loras_trained": len(lora_results),
        "total_cartridges_distilled": len(idx_data.get("cartridges", [])),
        "reused_cartridges_count": base_res.get("reused_cartridges_count", 0),
        "cc_by_nc_in_loras": 0,
    }
    if sm_res is not None:
        out_receipt["super_mini_distilled"] = sm_res
    return out_receipt


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="train_custom_model.py",
        description="Universal trainer: train 124/130 commercial-clean LoRAs + KVTC Cartridges + Super-Mini on ANY GGUF model.",
    )
    parser.add_argument("--base-gguf", required=True, help="Path to any single or shard-1 GGUF model")
    parser.add_argument("--datasets", default="configs/commercial_datasets_v5.json", help="Path to commercial_datasets_v5.json")
    parser.add_argument("--datasets-root", default="datasets", help="Root directory containing dataset buckets")
    parser.add_argument("--output-dir", default="artifacts/custom_swarm", help="Output directory for LoRAs, cartridges, and swarm_index.json")
    parser.add_argument("--profile", choices=("basic", "scientific_full"), default="basic", help="Training profile")
    parser.add_argument("--reuse-cartridges-dir", default=None, help="Verify and reuse existing .kvtc cartridges")
    parser.add_argument("--workers", type=int, default=16, help="Worker processes (default: 16)")
    parser.add_argument("--distill-super-mini", action="store_true", help="QR-SVD distill r=24, alpha=48 Super-Mini-Adapter")
    parser.add_argument("--include-homelab", action="store_true", help="Include 15 NC homelab cartridges (never LoRAs)")
    parser.add_argument("--max-loras", type=int, default=None, help="Optional cap on LoRAs")
    parser.add_argument("--max-cartridges", type=int, default=None, help="Optional cap on cartridges")
    parser.add_argument("--rank", type=int, default=16, help="LoRA rank (default: 16)")
    parser.add_argument("--alpha", type=float, default=32.0, help="LoRA alpha (default: 32.0)")
    parser.add_argument("--steps", type=int, default=24, help="Adam optimization steps per LoRA (default: 24)")
    parser.add_argument("--lr", type=float, default=0.08, help="Adam learning rate (default: 0.08)")
    parser.add_argument("--no-resume", action="store_true", help="Retrain existing adapters instead of resuming")
    parser.add_argument("--dry-run", action="store_true", help="Auto-detect GGUF architecture and verify taxonomy without training")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        result = run_train_custom_model(
            base_gguf=Path(args.base_gguf),
            datasets_registry=Path(args.datasets),
            datasets_root=Path(args.datasets_root),
            output_dir=Path(args.output_dir),
            profile=str(args.profile),
            reuse_cartridges_dir=Path(args.reuse_cartridges_dir) if args.reuse_cartridges_dir else None,
            workers=int(args.workers),
            distill_super_mini=bool(args.distill_super_mini),
            include_homelab=bool(args.include_homelab),
            max_loras=args.max_loras,
            max_cartridges=args.max_cartridges,
            rank=int(args.rank),
            alpha=float(args.alpha),
            steps=int(args.steps),
            lr=float(args.lr),
            resume_if_valid=not bool(args.no_resume),
            dry_run=bool(args.dry_run),
        )
    except Exception as exc:
        print(json.dumps({"status": "ERROR", "error": str(exc)}, indent=2), file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
