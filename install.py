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
    INSTALL_MODELS,
    INSTALL_PROFILES,
    MODEL_QUANT_CATALOGS,
    InstallerError,
    detect_hardware_profile,
    resolve_llama_cmake_flags,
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


def main(argv: list[str] | None = None) -> int:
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
    parser.add_argument("--include-homelab", action="store_true", help="Include 15 CC-BY-NC homelab cartridges")
    parser.add_argument("--dry-run", action="store_true", help="Print resolved hardware & download plan without I/O")
    parser.add_argument("--build-llama-cpp", action="store_true", help="Clone & build pinned llama.cpp")
    parser.add_argument(
        "--with-mlx",
        action="store_true",
        help="Opt-in (experimental): integrate external MLX backend and export MLX adapters",
    )
    parser.add_argument("--detect-only", action="store_true", help="Only print detected hardware profile & build flags")
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    normalized_argv = [
        "--model" if tok == "-model" else ("--model=" + tok[7:] if tok.startswith("-model=") else tok)
        for tok in raw_argv
    ]
    args = parser.parse_args(normalized_argv)

    try:
        if args.detect_only:
            hw = detect_hardware_profile()
            payload = {
                "status": "OK",
                "hardware_profile": hw,
                "llama_cmake_flags": resolve_llama_cmake_flags(hw),
                "vllm_launch_spec": resolve_vllm_launch_spec(hw, "qwen3.8-27b") if hw.get("vllm_ready") else None,
            }
        else:
            qwen_q = args.qwen_quant
            inkling_q = args.inkling_quant
            qwen4_q = args.qwen4_quant
            interactive_ok = (
                not args.dry_run
                and not args.non_interactive
                and args.quant is None
                and sys.stdin.isatty()
            )
            if interactive_ok:
                m_sel = str(args.model)
                if m_sel in {"both", "all", "qwen"} and qwen_q is None:
                    qwen_q = _prompt_quant_for_model("qwen")
                if m_sel in {"both", "all", "inkling"} and inkling_q is None:
                    inkling_q = _prompt_quant_for_model("inkling")
                if m_sel in {"all", "qwen4"} and qwen4_q is None:
                    qwen4_q = _prompt_quant_for_model("qwen4")

            payload = run_install(
                install_dir=Path(args.install_dir),
                profile=str(args.profile),
                model=str(args.model),
                quant=args.quant,
                qwen_quant=qwen_q,
                inkling_quant=inkling_q,
                qwen4_quant=qwen4_q,
                include_homelab=bool(args.include_homelab),
                dry_run=bool(args.dry_run),
                build_llama_cpp=bool(args.build_llama_cpp),
                with_mlx=bool(args.with_mlx),
            )
    except (InstallerError, OSError, ValueError) as exc:
        print(json.dumps({"status": "ERROR", "error": str(exc)}), file=sys.stderr)
        return 1

    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
