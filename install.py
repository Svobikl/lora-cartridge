#!/usr/bin/env python3
"""Cross-platform stdlib bootstrapper delegating to cartridge_forge.installer."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from cartridge_forge.installer import (
    INSTALL_ENGINES,
    INSTALL_MODELS,
    INSTALL_PROFILES,
    MODEL_QUANT_CATALOGS,
    InstallerError,
    detect_hardware_profile,
    resolve_install_engine,
    resolve_llama_cmake_flags,
    resolve_strata_cmake_flags,
    resolve_vllm_launch_spec,
    run_install,
)


def _prompt_quant_for_model(model_key: str) -> str:
    """Interactively prompt the user to pick a base quantization (Enter = Recommended 3-bit default)."""
    catalog = MODEL_QUANT_CATALOGS[model_key]
    labels = {
        "qwen": "Qwen3.8-27B",
        "inkling": "Inkling-2-Mini",
        "qwen4": "Qwen4-35B-A3B",
    }
    keys = list(catalog.keys())
    print(f"\nSelect base quantization for {labels.get(model_key, model_key)}:", file=sys.stderr)
    print(
        "  (All LoRAs, r=24 Super-Mini & 278 KVTC cartridges are quantization-agnostic — no retraining needed.)",
        file=sys.stderr,
    )
    for idx, qname in enumerate(keys, start=1):
        meta = catalog[qname]
        rec = " [Recommended default]" if meta.get("recommended") else ""
        print(
            f"  [{idx}] {qname:12s} ({meta['size_gib']:6.2f} GiB){rec} — {meta['vram_note']}",
            file=sys.stderr,
        )
    try:
        choice = input(f"Enter choice [1-{len(keys)}] or quant name (default 1 = {keys[0]}): ").strip()
    except EOFError:
        return keys[0]
    if not choice:
        return keys[0]
    if choice.isdigit():
        num = int(choice)
        if 1 <= num <= len(keys):
            return keys[num - 1]
    return choice


def _prompt_engine_for_model(model_key: str, hw_profile: dict) -> str:
    """Interactively prompt the user to pick the inference engine (Enter = Recommended default)."""
    recommended, _ = resolve_install_engine("auto", model_key, hw_profile)
    if recommended == "strata":
        options = ["strata", "llama-cpp", "auto"]
    else:
        options = ["llama-cpp", "strata", "auto"]
    descriptions = {
        "strata": "Strata (CUDA SM80+ MoE Qwen4/Inkling + GGUF Multi-LoRA + 262K KV)",
        "llama-cpp": "llama.cpp (Universal CPU / Metal / CUDA GGUF server)",
        "auto": "Automatic per-model routing (Strata for CUDA MoE, llama-cpp otherwise)",
    }
    print(f"\nSelect inference engine for model '{model_key}':", file=sys.stderr)
    for idx, eng in enumerate(options, start=1):
        rec = " [Recommended default]" if eng == recommended else ""
        print(f"  [{idx}] {eng:10s}{rec} — {descriptions[eng]}", file=sys.stderr)
    try:
        choice = input(f"Enter choice [1-{len(options)}] or engine name (default 1 = {recommended}): ").strip()
    except EOFError:
        return recommended
    if not choice:
        return recommended
    if choice.isdigit():
        num = int(choice)
        if 1 <= num <= len(options):
            return options[num - 1]
    norm = choice.lower()
    if norm in {"llama.cpp", "llama_cpp", "llamacpp"}:
        return "llama-cpp"
    return norm


def _build_install_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="install.py",
        description="Universal cross-platform installer for Svobikl/lora-cartridge & GGUF/vLLM runtimes",
    )
    parser.add_argument("--install-dir", default=".", help="Destination install directory (default: .)")
    parser.add_argument(
        "--profile",
        choices=INSTALL_PROFILES,
        default="basic",
        help="Bundle profile: 'basic' (base LoRAs + 245 carts) or 'scientific_full' (+UltraTerminals +Science LoRAs +12 Pillar-9 carts)",
    )
    parser.add_argument(
        "-m",
        "--model",
        choices=INSTALL_MODELS,
        default="both",
        help="Model selection: 'both' (Qwen3.8+Inkling), 'all' (Qwen3.8+Inkling+Qwen4), 'inkling', 'qwen', or 'qwen4' (Qwen4-35B-A3B). Also accepts '-model <choice>'.",
    )
    parser.add_argument(
        "--quant",
        default=None,
        help=(
            "Base GGUF quantization for selected model(s) (e.g. 'default'/'3bit', 'UD-IQ4_XS', "
            "'Q4_K_M', 'UD-Q4_K_XL', 'UD-Q6_K_XL', 'Q8_0', 'BF16'). "
            "Omit in an interactive terminal to choose from the quantization menu (3-bit Recommended default)."
        ),
    )
    parser.add_argument("--qwen-quant", default=None, help="Override quantization specifically for Qwen3.8-27B.")
    parser.add_argument("--inkling-quant", default=None, help="Override quantization specifically for Inkling-2-Mini.")
    parser.add_argument("--qwen4-quant", default=None, help="Override quantization specifically for Qwen4-35B-A3B.")
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="Skip interactive quantization prompt and use the Recommended 3-bit default(s).",
    )
    parser.add_argument(
        "--engine",
        choices=INSTALL_ENGINES,
        default=None,
        help=(
            "Inference engine: 'auto' (Strata for MoE Qwen4/Inkling on CUDA SM80+, llama-cpp for Qwen3.8/CPU/Metal), "
            "'strata', or 'llama-cpp'. Omit in an interactive terminal to choose from the engine menu."
        ),
    )
    parser.add_argument(
        "--lang_pack",
        "--lang-pack",
        dest="lang_pack",
        default="none",
        help="Optional language LoRA pack(s) outside basic/scientific_full: 'none' (default), 'cz' (Czech SFT LoRA), or 'full' (all language packs).",
    )
    parser.add_argument("--include-homelab", action="store_true", help="Include 15 CC-BY-NC homelab cartridges")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved hardware & download plan without I/O")
    parser.add_argument("--build-llama-cpp", action="store_true", help="Clone & build pinned llama.cpp")
    parser.add_argument("--build-strata", action="store_true", help="Clone, apply GGUF LoRA overlay, and build pinned Strata")
    parser.add_argument("--build-engine", action="store_true", help="Build the selected engine (Strata or llama.cpp)")
    parser.add_argument(
        "--with-mlx",
        action="store_true",
        help="Opt-in (experimental): integrate external MLX backend and export MLX adapters",
    )
    parser.add_argument(
        "--mlx-only",
        action="store_true",
        help="Opt-in macOS MLX/oMLX-only mode: skip upstream Qwen4 GGUF downloads",
    )
    parser.add_argument(
        "--macos-omlx",
        action="store_true",
        help="Shortcut for macOS oMLX v0.8.6rc1 (256K + Lightning MTP + MLX-only Qwen4)",
    )
    parser.add_argument("--detect-only", action="store_true", help="Only print detected hardware profile & build flags")
    return parser


def _normalize_install_argv(argv: list[str] | None) -> list[str]:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    return [
        "--model" if tok == "-model" else ("--model=" + tok[7:] if tok.startswith("-model=") else tok)
        for tok in raw_argv
    ]


def _resolve_interactive_quants(
    model_sel: str,
    qwen_q: str | None,
    inkling_q: str | None,
    qwen4_q: str | None,
    eff_mlx_only: bool,
) -> tuple[str | None, str | None, str | None]:
    if model_sel in {"both", "all", "qwen"} and qwen_q is None:
        qwen_q = _prompt_quant_for_model("qwen")
    if model_sel in {"both", "all", "inkling"} and inkling_q is None:
        inkling_q = _prompt_quant_for_model("inkling")
    if model_sel in {"all", "qwen4"} and not eff_mlx_only and qwen4_q is None:
        qwen4_q = _prompt_quant_for_model("qwen4")
    return qwen_q, inkling_q, qwen4_q


def _build_detect_only_payload() -> dict:
    hw = detect_hardware_profile()
    return {
        "status": "OK",
        "hardware_profile": hw,
        "llama_cmake_flags": resolve_llama_cmake_flags(hw),
        "strata_cmake_flags": resolve_strata_cmake_flags(hw),
        "vllm_launch_spec": resolve_vllm_launch_spec(hw, "qwen3.8-27b") if hw.get("vllm_ready") else None,
    }


def _build_run_install_kwargs(args: argparse.Namespace, normalized_argv: list[str]) -> dict:
    qwen_q, inkling_q, qwen4_q = args.qwen_quant, args.inkling_quant, args.qwen4_quant
    hw_override = None
    explicit_model = any(
        tok in {"-m", "--model"} or tok.startswith(("--model=", "-m="))
        for tok in normalized_argv
    )
    eff_model = "qwen4" if (args.macos_omlx and not explicit_model) else str(args.model)
    eff_mlx_only = bool(args.mlx_only or args.macos_omlx)
    eff_with_mlx = bool(args.with_mlx or eff_mlx_only)
    eff_engine = args.engine if args.engine is not None else "auto"
    interactive_tty = not args.dry_run and not args.non_interactive and sys.stdin.isatty()
    if interactive_tty and args.engine is None:
        hw_override = detect_hardware_profile()
        eff_engine = _prompt_engine_for_model(eff_model, hw_override)
    if interactive_tty and args.quant is None:
        qwen_q, inkling_q, qwen4_q = _resolve_interactive_quants(
            eff_model, qwen_q, inkling_q, qwen4_q, eff_mlx_only
        )
    install_kwargs = {
        "install_dir": Path(args.install_dir),
        "profile": str(args.profile),
        "model": eff_model,
        "quant": args.quant,
        "qwen_quant": qwen_q,
        "inkling_quant": inkling_q,
        "qwen4_quant": qwen4_q,
        "engine": str(eff_engine),
        "lang_pack": str(args.lang_pack),
        "include_homelab": bool(args.include_homelab),
        "dry_run": bool(args.dry_run),
        "build_llama_cpp": bool(args.build_llama_cpp),
        "build_strata": bool(args.build_strata),
        "build_engine": bool(args.build_engine),
        "with_mlx": eff_with_mlx,
        "mlx_only": eff_mlx_only,
    }
    if hw_override is not None:
        install_kwargs["hw_profile"] = hw_override
    return install_kwargs


def main(argv: list[str] | None = None) -> int:
    parser = _build_install_parser()
    normalized_argv = _normalize_install_argv(argv)
    args = parser.parse_args(normalized_argv)

    try:
        if args.detect_only:
            payload = _build_detect_only_payload()
        else:
            payload = run_install(**_build_run_install_kwargs(args, normalized_argv))
    except (InstallerError, OSError, ValueError) as exc:
        print(json.dumps({"status": "ERROR", "error": str(exc)}), file=sys.stderr)
        return 1

    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
