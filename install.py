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

from cartridge_forge.installer import (  # noqa: E402
    InstallerError,
    detect_hardware_profile,
    resolve_llama_cmake_flags,
    resolve_vllm_launch_spec,
    run_install,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="install.py",
        description="Universal cross-platform installer for Svobikl/lora-cartridge & GGUF/vLLM runtimes",
    )
    parser.add_argument("--install-dir", default=".", help="Destination install directory (default: .)")
    parser.add_argument(
        "--profile",
        choices=("basic", "scientific_full"),
        default="basic",
        help="Bundle profile: 'basic' (248 base LoRAs + 245 carts) or 'scientific_full' (+2 UltraTerminals +10 Science LoRAs +12 Pillar-9 carts)",
    )
    parser.add_argument(
        "-m",
        "--model",
        choices=("both", "inkling", "qwen"),
        default="both",
        help="Model selection: 'both' (default), 'inkling' (only Inkling-2-Mini + Inkling LoRAs + cartridges), or 'qwen' (only Qwen3.8-27B + Qwen LoRAs + cartridges). Also accepts '-model <choice>'.",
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
            payload = run_install(
                install_dir=Path(args.install_dir),
                profile=str(args.profile),
                model=str(args.model),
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
