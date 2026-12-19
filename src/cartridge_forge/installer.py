"""Cross-platform OS/CPU/GPU hardware probe, build-flag resolver, and safe HF installer (AD-9 / M1..M2)."""

from __future__ import annotations

import ctypes
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterable

from cartridge_forge.strata_lora import (
    STRATA_OVERLAY_FILES,
    STRATA_PATCHED_FILES,
    StrataOverlayError,
    apply_strata_lora_overlay,
    resolve_strata_cmake_flags,
)

LLAMA_CPP_REPO_URL = "https://github.com/ggml-org/llama.cpp.git"
LLAMA_CPP_COMMIT = "72a780e6a6b5e64aee96379f67765760003d7948"
STRATA_REPO_URL = "https://github.com/Niko1221/Strata.git"
STRATA_COMMIT = "7f7dda380ce302f21439c5ad7f94d854f6048afd"

QWEN_GGUF_REPO = "UkisAI/Swift-1.5-Qwen3.8-27B-GSQ-RCO-GGUF"
QWEN_GGUF_FILE = "Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf"

INKLING_GGUF_REPO = "ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF"
INKLING_GGUF_FILE = "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
INKLING_DSPARK_FILE = "dspark-Inkling-2-Mini-Q8_0.gguf"

QWEN4_GGUF_REPO = "nokeepai/Qwen4-35B-A3B-Unbound-GGUF"
QWEN4_ISTA_GGUF_REPO = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
QWEN4_UNSLOTH_GGUF_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
QWEN4_DFLASH2_REPO = "SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF"
QWEN4_DFLASH2_FILE = "dflash2/dflash2-q4_0-sel4.pack"
QWEN_DEFAULT_QUANT = "IQ3_XXS-mtp"
INKLING_DEFAULT_QUANT = "IQ3_S"
QWEN4_DEFAULT_QUANT = "UNBOUND-RCO-IQ3_XXS"

QWEN_QUANT_CATALOG: dict[str, dict[str, Any]] = {
    "IQ3_XXS-mtp": {
        "recommended": True,
        "repo_id": QWEN_GGUF_REPO,
        "size_gib": 9.73,
        "vram_note": "Recommended default — 3-bit GSQ-RCO + MTP (fits 12–16 GB VRAM)",
        "shards": ("Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf",),
    },
    "IQ3_S-mtp": {
        "recommended": False,
        "repo_id": QWEN_GGUF_REPO,
        "size_gib": 11.29,
        "vram_note": "3-bit higher-precision GSQ-RCO + MTP (16 GB VRAM)",
        "shards": ("Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf",),
    },
    "UD-IQ4_XS": {
        "recommended": False,
        "repo_id": "unsloth/Qwen3.8-27B-GGUF",
        "size_gib": 13.37,
        "vram_note": "4-bit dynamic IQ4_XS (16–24 GB VRAM)",
        "shards": ("Qwen3.8-27B-UD-IQ4_XS.gguf",),
    },
    "UD-Q4_K_M": {
        "recommended": False,
        "repo_id": "unsloth/Qwen3.8-27B-GGUF",
        "size_gib": 15.43,
        "vram_note": "4-bit standard Q4_K_M (24 GB VRAM or CPU/RAM)",
        "shards": ("Qwen3.8-27B-UD-Q4_K_M.gguf",),
    },
    "UD-Q4_K_XL": {
        "recommended": False,
        "repo_id": "unsloth/Qwen3.8-27B-GGUF",
        "size_gib": 16.45,
        "vram_note": "4-bit Unsloth Dynamic XL (24 GB VRAM or CPU/RAM)",
        "shards": ("Qwen3.8-27B-UD-Q4_K_XL.gguf",),
    },
    "UD-Q6_K_XL": {
        "recommended": False,
        "repo_id": "unsloth/Qwen3.8-27B-GGUF",
        "size_gib": 23.56,
        "vram_note": "6-bit Unsloth Dynamic XL (32 GB+ VRAM/unified memory)",
        "shards": ("Qwen3.8-27B-UD-Q6_K_XL.gguf",),
    },
    "Q8_0": {
        "recommended": False,
        "repo_id": "unsloth/Qwen3.8-27B-GGUF",
        "size_gib": 27.05,
        "vram_note": "8-bit near-lossless (32–48 GB VRAM/unified memory)",
        "shards": ("Qwen3.8-27B-Q8_0.gguf",),
    },
}

INKLING_QUANT_CATALOG: dict[str, dict[str, Any]] = {
    "IQ3_S": {
        "recommended": True,
        "repo_id": INKLING_GGUF_REPO,
        "size_gib": 10.64,
        "vram_note": "Recommended default — 3-bit GSQ-RCO (fits 12–16 GB VRAM)",
        "shards": ("Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf",),
    },
    "UD-IQ4_XS": {
        "recommended": False,
        "repo_id": "unsloth/Inkling-2-Mini-GGUF",
        "size_gib": 14.65,
        "vram_note": "4-bit dynamic IQ4_XS (16–24 GB VRAM)",
        "shards": ("Inkling-2-Mini-UD-IQ4_XS.gguf",),
    },
    "UD-Q4_K_M": {
        "recommended": False,
        "repo_id": "unsloth/Inkling-2-Mini-GGUF",
        "size_gib": 15.47,
        "vram_note": "4-bit standard Q4_K_M (24 GB VRAM or CPU/RAM)",
        "shards": ("Inkling-2-Mini-UD-Q4_K_M.gguf",),
    },
    "UD-Q4_K_XL": {
        "recommended": False,
        "repo_id": "unsloth/Inkling-2-Mini-GGUF",
        "size_gib": 16.42,
        "vram_note": "4-bit Unsloth Dynamic XL (24 GB VRAM or CPU/RAM)",
        "shards": ("Inkling-2-Mini-UD-Q4_K_XL.gguf",),
    },
    "Q6_K": {
        "recommended": False,
        "repo_id": "bartowski/Inkling-2-Mini-GGUF",
        "size_gib": 23.00,
        "vram_note": "6-bit K-quant (32 GB+ VRAM/unified memory)",
        "shards": ("Inkling-2-Mini-Q6_K.gguf",),
    },
    "UD-Q8_K_XL": {
        "recommended": False,
        "repo_id": "unsloth/Inkling-2-Mini-GGUF",
        "size_gib": 21.30,
        "vram_note": "8-bit Unsloth Dynamic XL (32 GB+ VRAM/unified memory)",
        "shards": ("Inkling-2-Mini-UD-Q8_K_XL.gguf",),
    },
    "Q8_0": {
        "recommended": False,
        "repo_id": "bartowski/Inkling-2-Mini-GGUF",
        "size_gib": 25.91,
        "vram_note": "8-bit near-lossless (32–48 GB VRAM/unified memory)",
        "shards": ("Inkling-2-Mini-Q8_0.gguf",),
    },
}

QWEN4_QUANT_CATALOG: dict[str, dict[str, Any]] = {
    "UNBOUND-RCO-IQ3_XXS": {
        "recommended": True,
        "repo_id": QWEN4_GGUF_REPO,
        "size_gib": 25.20,
        "vram_note": "Recommended default — Unbound v1.4 (0 CJK drift, 16/16 in 0.97s, 358–360 tps DFlash2 on 20 GB SM86)",
        "shards": (
            "RCO-IQ3_XXS/Qwen4-35B-A3B-Unbound-RCO-IQ3_XXS-00001-of-00002.gguf",
            "RCO-IQ3_XXS/Qwen4-35B-A3B-Unbound-RCO-IQ3_XXS-00002-of-00002.gguf",
        ),
    },
    "GSQ-RCO-IQ3_XXS": {
        "recommended": False,
        "repo_id": QWEN4_ISTA_GGUF_REPO,
        "size_gib": 25.20,
        "vram_note": "ISTA-DASLab 100% VRAM-resident 3.25-bpw GSQ-RCO + DFlash2 (322.9 tps on 20 GB SM86)",
        "shards": (
            "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
            "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
        ),
    },
    "GSQ-RCO-IQ3_S": {
        "recommended": False,
        "repo_id": QWEN4_ISTA_GGUF_REPO,
        "size_gib": 26.20,
        "vram_note": "3.50-bpw GSQ-RCO + Dec-7 MTP (24 GB VRAM)",
        "shards": (
            "Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf",
            "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
        ),
    },
    "GSQ-RCO-IQ2_S": {
        "recommended": False,
        "repo_id": QWEN4_ISTA_GGUF_REPO,
        "size_gib": 23.20,
        "vram_note": "Ultra-compact 2.75-bpw GSQ-RCO + Dec-7 MTP (16 GB VRAM)",
        "shards": (
            "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf",
            "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
        ),
    },
    "UD-IQ3_S": {
        "recommended": False,
        "repo_id": QWEN4_UNSLOTH_GGUF_REPO,
        "size_gib": 27.76,
        "vram_note": "Unsloth 3-bit dynamic — fits 16 GB VRAM + Q8_0 KV cache (MoE offload)",
        "shards": (
            "UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf",
            "UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00002-of-00002.gguf",
        ),
    },
    "UD-IQ4_XS": {
        "recommended": False,
        "repo_id": QWEN4_UNSLOTH_GGUF_REPO,
        "size_gib": 29.84,
        "vram_note": "4-bit dynamic IQ4_XS (24 GB+ VRAM or hybrid CPU/GPU)",
        "shards": (
            "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
            "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
        ),
    },
    "UD-Q4_K_M": {
        "recommended": False,
        "repo_id": QWEN4_UNSLOTH_GGUF_REPO,
        "size_gib": 32.77,
        "vram_note": "4-bit standard Q4_K_M (24–32 GB VRAM or CPU/RAM)",
        "shards": (
            "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
            "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
        ),
    },
    "UD-Q4_K_XL": {
        "recommended": False,
        "repo_id": QWEN4_UNSLOTH_GGUF_REPO,
        "size_gib": 33.75,
        "vram_note": "4-bit Unsloth Dynamic XL (32–48 GB VRAM or CPU/RAM)",
        "shards": (
            "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
            "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
        ),
    },
    "UD-Q6_K_XL": {
        "recommended": False,
        "repo_id": QWEN4_UNSLOTH_GGUF_REPO,
        "size_gib": 48.63,
        "vram_note": "6-bit Unsloth Dynamic XL (48–64 GB VRAM/unified memory)",
        "shards": (
            "UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf",
            "UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf",
        ),
    },
    "Q8_0": {
        "recommended": False,
        "repo_id": QWEN4_UNSLOTH_GGUF_REPO,
        "size_gib": 55.87,
        "vram_note": "8-bit near-lossless (64 GB+ VRAM/unified memory or server RAM)",
        "shards": (
            "Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf",
            "Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf",
        ),
    },
    "BF16": {
        "recommended": False,
        "repo_id": QWEN4_UNSLOTH_GGUF_REPO,
        "size_gib": 105.06,
        "vram_note": "Full unquantized BF16 reference weights (128 GB+ RAM/VRAM)",
        "shards": (
            "BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf",
            "BF16/Qwen4-35B-A3B-BF16-00002-of-00003.gguf",
            "BF16/Qwen4-35B-A3B-BF16-00003-of-00003.gguf",
        ),
    },
}

MODEL_QUANT_CATALOGS: dict[str, dict[str, dict[str, Any]]] = {
    "qwen": QWEN_QUANT_CATALOG,
    "inkling": INKLING_QUANT_CATALOG,
    "qwen4": QWEN4_QUANT_CATALOG,
}

_MODEL_DEFAULT_QUANTS: dict[str, str] = {
    "qwen": QWEN_DEFAULT_QUANT,
    "inkling": INKLING_DEFAULT_QUANT,
    "qwen4": QWEN4_DEFAULT_QUANT,
}

_MODEL_QUANT_ALIASES: dict[str, dict[str, str]] = {
    "qwen": {
        "default": "IQ3_XXS-mtp",
        "3bit": "IQ3_XXS-mtp",
        "iq3_xxs": "IQ3_XXS-mtp",
        "iq3_xxs-mtp": "IQ3_XXS-mtp",
        "iq3_s": "IQ3_S-mtp",
        "iq3_s-mtp": "IQ3_S-mtp",
        "iq4_xs": "UD-IQ4_XS",
        "ud-iq4_xs": "UD-IQ4_XS",
        "q4_k_m": "UD-Q4_K_M",
        "ud-q4_k_m": "UD-Q4_K_M",
        "4bit": "UD-Q4_K_XL",
        "q4_k_xl": "UD-Q4_K_XL",
        "ud-q4_k_xl": "UD-Q4_K_XL",
        "q6_k": "UD-Q6_K_XL",
        "q6_k_xl": "UD-Q6_K_XL",
        "ud-q6_k_xl": "UD-Q6_K_XL",
        "8bit": "Q8_0",
        "q8_0": "Q8_0",
    },
    "inkling": {
        "default": "IQ3_S",
        "3bit": "IQ3_S",
        "iq3_s": "IQ3_S",
        "iq4_xs": "UD-IQ4_XS",
        "ud-iq4_xs": "UD-IQ4_XS",
        "q4_k_m": "UD-Q4_K_M",
        "ud-q4_k_m": "UD-Q4_K_M",
        "4bit": "UD-Q4_K_XL",
        "q4_k_xl": "UD-Q4_K_XL",
        "ud-q4_k_xl": "UD-Q4_K_XL",
        "q6_k": "Q6_K",
        "q6_k_xl": "Q6_K",
        "ud-q6_k_xl": "Q6_K",
        "q8_k_xl": "UD-Q8_K_XL",
        "ud-q8_k_xl": "UD-Q8_K_XL",
        "8bit": "Q8_0",
        "q8_0": "Q8_0",
    },
    "qwen4": {
        "default": "UNBOUND-RCO-IQ3_XXS",
        "3bit": "UNBOUND-RCO-IQ3_XXS",
        "unbound": "UNBOUND-RCO-IQ3_XXS",
        "unbound-rco-iq3_xxs": "UNBOUND-RCO-IQ3_XXS",
        "rco-iq3_xxs": "UNBOUND-RCO-IQ3_XXS",
        "iq3_xxs": "GSQ-RCO-IQ3_XXS",
        "gsq-rco-iq3_xxs": "GSQ-RCO-IQ3_XXS",
        "ista-iq3_xxs": "GSQ-RCO-IQ3_XXS",
        "gsq-rco-iq3_s": "GSQ-RCO-IQ3_S",
        "iq2_s": "GSQ-RCO-IQ2_S",
        "gsq-rco-iq2_s": "GSQ-RCO-IQ2_S",
        "iq3_s": "UD-IQ3_S",
        "ud-iq3_s": "UD-IQ3_S",
        "iq4_xs": "UD-IQ4_XS",
        "ud-iq4_xs": "UD-IQ4_XS",
        "q4_k_m": "UD-Q4_K_M",
        "ud-q4_k_m": "UD-Q4_K_M",
        "4bit": "UD-Q4_K_XL",
        "q4_k_xl": "UD-Q4_K_XL",
        "ud-q4_k_xl": "UD-Q4_K_XL",
        "q6_k": "UD-Q6_K_XL",
        "q6_k_xl": "UD-Q6_K_XL",
        "ud-q6_k_xl": "UD-Q6_K_XL",
        "8bit": "Q8_0",
        "q8_0": "Q8_0",
        "bf16": "BF16",
    },
}

QWEN4_GGUF_SHARDS: tuple[str, str] = (
    "RCO-IQ3_XXS/Qwen4-35B-A3B-Unbound-RCO-IQ3_XXS-00001-of-00002.gguf",
    "RCO-IQ3_XXS/Qwen4-35B-A3B-Unbound-RCO-IQ3_XXS-00002-of-00002.gguf",
)


def resolve_model_quant(model_key: str, quant: str | None = None) -> tuple[str, str, tuple[str, ...]]:
    """Normalize a quantization name for model_key ('qwen'|'inkling'|'qwen4') -> (canonical_quant, repo_id, shards)."""
    key = model_key.strip().lower()
    if key not in MODEL_QUANT_CATALOGS:
        raise ValueError(f"Unsupported model_key '{model_key}'. Choose from {tuple(MODEL_QUANT_CATALOGS.keys())}.")
    raw = (quant or _MODEL_DEFAULT_QUANTS[key]).strip()
    if key == "inkling" and raw.lower() in _INKLING_FORBIDDEN_QUANTS:
        raise ValueError(
            f"Quantization '{quant}' is forbidden for Inkling-2-Mini (known corrupted GGUF). "
            f"Choose from: {', '.join(INKLING_QUANT_CATALOG.keys())}."
        )
    canonical = _MODEL_QUANT_ALIASES[key].get(raw.lower())
    if canonical is None:
        supported = ", ".join(MODEL_QUANT_CATALOGS[key].keys())
        raise ValueError(f"Unsupported {key} quantization '{quant}'. Choose from: {supported}.")
    entry = MODEL_QUANT_CATALOGS[key][canonical]
    return canonical, str(entry["repo_id"]), tuple(entry["shards"])


def resolve_qwen4_quant_shards(quant: str | None = None) -> tuple[str, tuple[str, ...]]:
    """Normalize a Qwen4-35B-A3B quantization name and return (canonical_quant, hf_shard_paths)."""
    canonical, _repo, shards = resolve_model_quant("qwen4", quant)
    return canonical, shards

HF_DATASET_REPO = "Svobikl/lora-cartridge"
MLX_REPO_URL = "https://github.com/Svobikl/AppleM5_air_localmodel_optimized_mlx.git"
MLX_OMLX_MODEL = "mlx-community/Inkling-2-Mini-oQ3e-mtp"
MLX_QWEN4_MODEL = "mlx-community/Qwen4-35B-A3B-oQ2.5e-mtp"
MLX_QWEN4_LOCAL_MODEL_ID = "qwen4-35b-a3b-oq25e-mtp"
OMLX_VERSION = "v0.8.6rc1"
OMLX_WHEEL_VERSION = "0.8.6rc1"
_OMLX_SUPPORTED_PYTHON_MINORS = frozenset({11, 12, 13})


def omlx_wheel_url_for_python(py_ver: str) -> str:
    """Return the pinned oMLX v0.8.6rc1 macOS universal2 wheel URL for Python 3.11..3.13."""
    raw = str(py_ver or "").strip()
    match = re.match(r"^(?:cp)?3\.(\d+)(?:\.\d+)*$", raw)
    if not match:
        raise ValueError(
            f"Unsupported Python version '{py_ver}' for oMLX {OMLX_VERSION} (supported: 3.11, 3.12, 3.13)."
        )
    minor = int(match.group(1))
    if minor not in _OMLX_SUPPORTED_PYTHON_MINORS:
        raise ValueError(
            f"Unsupported Python version '{py_ver}' for oMLX {OMLX_VERSION} (supported: 3.11, 3.12, 3.13)."
        )
    tag = f"cp3{minor}"
    return (
        f"https://github.com/jundot/omlx/releases/download/{OMLX_VERSION}/"
        f"omlx-{OMLX_WHEEL_VERSION}-{tag}-{tag}-macosx_15_0_universal2.whl"
    )

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_HW_PROFILES_PATH = _REPO_ROOT / "configs" / "hardware_profiles.json"

_CPU_CMAKE_FLAGS: dict[str, list[str]] = {
    "x86_avx1_no_f16c": [
        "-DGGML_NATIVE=OFF",
        "-DGGML_AVX=ON",
        "-DGGML_F16C=OFF",
        "-DGGML_AVX2=OFF",
        "-DGGML_FMA=OFF",
        "-DGGML_BMI2=OFF",
    ],
    "x86_avx1_f16c": [
        "-DGGML_NATIVE=OFF",
        "-DGGML_AVX=ON",
        "-DGGML_F16C=ON",
        "-DGGML_AVX2=OFF",
        "-DGGML_FMA=OFF",
        "-DGGML_BMI2=OFF",
    ],
    "x86_avx2_fma": [
        "-DGGML_NATIVE=OFF",
        "-DGGML_AVX=ON",
        "-DGGML_F16C=ON",
        "-DGGML_AVX2=ON",
        "-DGGML_FMA=ON",
    ],
    "x86_baseline": [
        "-DGGML_NATIVE=OFF",
        "-DGGML_AVX=OFF",
        "-DGGML_F16C=OFF",
        "-DGGML_AVX2=OFF",
        "-DGGML_FMA=OFF",
        "-DGGML_BMI2=OFF",
    ],
    "arm64_metal": [
        "-DGGML_NATIVE=OFF",
        "-DGGML_METAL=ON",
    ],
    "arm64_cpu": [
        "-DGGML_NATIVE=OFF",
    ],
}

_SM86_FORBIDDEN_QUANTS = frozenset({"fp8", "nvfp4", "nvfp4_native", "mxfp8_native"})
_INKLING_FORBIDDEN_QUANTS = frozenset({"ud-q3_k_xl", "fp8", "nvfp4", "nvfp4_native", "mxfp8_native"})
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:[/\\]")
_KNOWN_SWARM_ANCHORS = (
    "models/",
    "loras_qwen35/",
    "loras_qwen4_35b_a3b/",
    "loras_qwen4/",
    "loras_inkling2/",
    "loras/",
    "cartridges/",
    "super_mini_adapters/",
    "super_mini/",
    "hotpool_loras/",
)


class InstallerError(Exception):
    """Raised when hardware validation, archive extraction, download, or template patching fails."""


def load_hardware_profiles_config(config_path: str | Path | None = None) -> dict[str, Any]:
    path = Path(config_path) if config_path is not None else _DEFAULT_HW_PROFILES_PATH
    if not path.is_file():
        raise InstallerError(f"Hardware profiles config not found: {path.as_posix()}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InstallerError(f"Failed to parse hardware profiles config: {exc}") from exc
    if not isinstance(data, dict):
        raise InstallerError("Hardware profiles config must be a JSON object.")
    return data


def _detect_wsl2(os_norm: str) -> bool:
    if os_norm != "linux":
        return False
    for proc_file in (Path("/proc/sys/kernel/osrelease"), Path("/proc/version")):
        try:
            text = proc_file.read_text(encoding="utf-8", errors="ignore").lower()
            if "microsoft" in text or "wsl" in text:
                return True
        except OSError:
            continue
    return False


def _probe_linux_cpu_info() -> tuple[str, list[str], int | None, int | None, float | None]:
    model = ""
    flags: list[str] = []
    phys_cores: int | None = None
    log_threads: int | None = os.cpu_count()
    ram_gb: float | None = None

    try:
        cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
        phys_ids: set[tuple[str, str]] = set()
        cur_phys = "0"
        cur_core = ""
        for line in cpuinfo.splitlines():
            if ":" not in line:
                continue
            k, v = (part.strip() for part in line.split(":", 1))
            kl = k.lower()
            if kl == "model name" and not model:
                model = v
            elif kl in {"flags", "features"} and not flags:
                flags = v.lower().split()
            elif kl == "physical id":
                cur_phys = v
            elif kl == "core id":
                cur_core = v
                phys_ids.add((cur_phys, cur_core))
            elif kl == "cpu cores" and phys_cores is None:
                try:
                    phys_cores = int(v)
                except ValueError:
                    pass
        if phys_ids:
            phys_cores = len(phys_ids)
    except OSError:
        pass

    try:
        meminfo = Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore")
        for line in meminfo.splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                ram_gb = kb / (1024.0 * 1024.0)
                break
    except (OSError, ValueError, IndexError):
        pass

    return model, flags, phys_cores, log_threads, ram_gb


def _probe_windows_cpu_and_ram() -> tuple[str, list[str], int | None, int | None, float | None]:
    model = platform.processor() or "x86_64"
    flags: list[str] = []
    log_threads = os.cpu_count()
    phys_cores: int | None = None
    ram_gb: float | None = None

    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE,
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
        ) as key:
            val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            if isinstance(val, str) and val.strip():
                model = val.strip()
    except OSError:
        pass

    try:
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        has_avx2 = bool(kernel32.IsProcessorFeaturePresent(40))
        has_avx = bool(kernel32.IsProcessorFeaturePresent(39))
        if has_avx2:
            flags = ["avx", "f16c", "avx2", "fma"]
        elif has_avx:
            model_l = model.lower()
            if any(tok in model_l for tok in ("v2", "ivy", "e7-", "i7-3770", "i5-3570")):
                flags = ["avx", "f16c"]
            else:
                flags = ["avx"]
    except Exception:
        pass

    try:
        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        mem = _MemoryStatusEx()
        mem.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):  # type: ignore[attr-defined]
            ram_gb = float(mem.ullTotalPhys) / (1024.0**3)
    except Exception:
        pass

    if log_threads:
        phys_cores = max(1, log_threads // 2)
    return model, flags, phys_cores, log_threads, ram_gb


def _probe_darwin_cpu_and_ram() -> tuple[str, list[str], int | None, int | None, float | None]:
    model = platform.processor() or "Apple Silicon"
    log_threads = os.cpu_count()
    ram_gb: float | None = None
    try:
        out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=5)
        if out.strip():
            model = out.strip()
    except Exception:
        pass
    try:
        mem_out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=5)
        ram_gb = float(int(mem_out.strip())) / (1024.0**3)
    except Exception:
        pass
    return model, ["asimd"], log_threads, log_threads, ram_gb


def _probe_nvidia_smi() -> tuple[str | None, str | None, float]:
    nvsmi = shutil.which("nvidia-smi")
    if not nvsmi:
        return None, None, 0.0
    try:
        out = subprocess.check_output(
            [
                nvsmi,
                "--query-gpu=name,memory.total,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
            stderr=subprocess.DEVNULL,
        )
    except Exception:
        return None, None, 0.0

    best_name: str | None = None
    best_cc: str | None = None
    best_vram = 0.0
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        name = parts[0]
        try:
            vram_mb = float(parts[1])
        except ValueError:
            vram_mb = 0.0
        vram_gb = vram_mb / 1024.0
        cc = parts[2] if len(parts) >= 3 else None
        if vram_gb >= best_vram:
            best_vram = vram_gb
            best_name = name
            best_cc = cc
    return best_name, best_cc, best_vram


def _normalize_compute_cap(raw_cc: str | None) -> str | None:
    if raw_cc is None or not str(raw_cc).strip():
        return None
    cleaned = str(raw_cc).strip().upper().replace("_", "")
    if cleaned.startswith("SM"):
        return cleaned
    digits = cleaned.replace(".", "")
    if digits.isdigit():
        return f"SM{digits}"
    return cleaned


def detect_hardware_profile(
    *,
    os_name: str | None = None,
    machine: str | None = None,
    cpu_flags: Iterable[str] | None = None,
    cpu_model: str | None = None,
    physical_cores: int | None = None,
    logical_threads: int | None = None,
    ram_gb: float | None = None,
    is_wsl2: bool | None = None,
    gpu_name: str | None = None,
    gpu_compute_cap: str | None = None,
    vram_gb: float | None = None,
    probe_nvidia: bool = True,
) -> dict[str, Any]:
    """Probe OS, WSL2, CPU ISA flags, RAM, and NVIDIA GPU readiness without unsafe heuristics."""
    os_norm = (os_name or platform.system()).strip().lower()
    raw_machine = (machine or platform.machine()).strip().lower()
    if raw_machine in {"amd64", "x86_64", "x64"}:
        machine_norm = "x86_64"
    elif raw_machine in {"arm64", "aarch64"}:
        machine_norm = "arm64"
    else:
        machine_norm = raw_machine

    wsl2_flag = _detect_wsl2(os_norm) if is_wsl2 is None else bool(is_wsl2)

    probed_model = ""
    probed_flags: list[str] = []
    probed_phys: int | None = None
    probed_log: int | None = os.cpu_count()
    probed_ram: float | None = None

    if cpu_flags is None or cpu_model is None or ram_gb is None or physical_cores is None:
        if os_norm == "linux":
            probed_model, probed_flags, probed_phys, probed_log, probed_ram = _probe_linux_cpu_info()
        elif os_norm == "windows":
            probed_model, probed_flags, probed_phys, probed_log, probed_ram = _probe_windows_cpu_and_ram()
        elif os_norm == "darwin":
            probed_model, probed_flags, probed_phys, probed_log, probed_ram = _probe_darwin_cpu_and_ram()

    eff_model = (cpu_model if cpu_model is not None else probed_model) or "unknown-cpu"
    eff_flags_set = {
        str(f).strip().lower()
        for f in (cpu_flags if cpu_flags is not None else probed_flags)
        if str(f).strip()
    }
    eff_phys = int(physical_cores) if physical_cores is not None else (probed_phys or max(1, (probed_log or 2) // 2))
    eff_log = int(logical_threads) if logical_threads is not None else (probed_log or eff_phys)
    eff_ram = float(ram_gb) if ram_gb is not None else (probed_ram or 0.0)

    if machine_norm == "arm64":
        isa_profile = "arm64_metal" if os_norm == "darwin" else "arm64_cpu"
    elif machine_norm == "x86_64":
        if "avx2" in eff_flags_set and "fma" in eff_flags_set:
            isa_profile = "x86_avx2_fma"
        elif "avx2" in eff_flags_set:
            isa_profile = "x86_avx2_fma"
        elif "avx" in eff_flags_set:
            if "f16c" in eff_flags_set:
                isa_profile = "x86_avx1_f16c"
            else:
                isa_profile = "x86_avx1_no_f16c"
        else:
            isa_profile = "x86_baseline"
    else:
        isa_profile = f"unknown_{machine_norm}"

    eff_gpu_name = gpu_name
    eff_gpu_cc = gpu_compute_cap
    eff_vram = float(vram_gb) if vram_gb is not None else 0.0
    if probe_nvidia and gpu_name is None and gpu_compute_cap is None and vram_gb is None:
        eff_gpu_name, eff_gpu_cc, eff_vram = _probe_nvidia_smi()

    norm_cc = _normalize_compute_cap(eff_gpu_cc)
    gpu_present = bool(eff_gpu_name) or eff_vram > 0.0
    cuda_16gb_ready = bool(gpu_present and eff_vram >= 16.0)

    if isa_profile == "x86_avx1_no_f16c":
        rec_threads = min(eff_phys, 6) if eff_phys > 0 else 6
    else:
        rec_threads = max(1, min(eff_phys, 16))

    return {
        "os": os_norm,
        "machine": machine_norm,
        "is_wsl2": wsl2_flag,
        "cpu_model": eff_model,
        "cpu_flags": sorted(eff_flags_set),
        "isa_profile": isa_profile,
        "physical_cores": eff_phys,
        "logical_threads": eff_log,
        "recommended_threads": rec_threads,
        "ram_gb": round(eff_ram, 2),
        "gpu": {
            "present": gpu_present,
            "name": eff_gpu_name,
            "compute_capability": norm_cc,
            "vram_gb": round(eff_vram, 2),
            "cuda_16gb_ready": cuda_16gb_ready,
        },
        "execution_mode": (
            "cuda_vllm"
            if cuda_16gb_ready
            else ("metal" if isa_profile == "arm64_metal" else "llama_cpu")
        ),
        "llama_ngl": 99 if cuda_16gb_ready else 0,
        "vllm_ready": cuda_16gb_ready,
        "vllm_quantization": "awq_marlin" if cuda_16gb_ready else None,
        "blas_arch_override": (
            "AVX" if isa_profile in {"x86_avx1_no_f16c", "x86_avx1_f16c"} else None
        ),
    }


def resolve_llama_cmake_flags(hw_profile: dict[str, Any]) -> list[str]:
    """Resolve deterministic llama.cpp CMake flags preventing AVX1/F16C SIGILL."""
    if not isinstance(hw_profile, dict):
        raise InstallerError("hw_profile must be a dictionary.")
    isa = hw_profile.get("isa_profile")
    if not isinstance(isa, str) or isa not in _CPU_CMAKE_FLAGS:
        raise InstallerError(f"Unknown or unsupported ISA profile: {isa!r}")

    flags = list(_CPU_CMAKE_FLAGS[isa])
    gpu = hw_profile.get("gpu") if isinstance(hw_profile.get("gpu"), dict) else {}
    vram_gb = float(gpu.get("vram_gb", 0.0) or 0.0)
    if gpu.get("cuda_16gb_ready") or (gpu.get("present") and vram_gb >= 16.0):
        flags.append("-DGGML_CUDA=ON")
    return flags


def resolve_vllm_launch_spec(
    hw_profile: dict[str, Any],
    model_key: str,
    *,
    quantization: str | None = None,
    gguf_quant: str | None = None,
) -> dict[str, Any]:
    """Resolve SM86-safe vLLM launch arguments enforcing awq_marlin, max_num_seqs=4, LoRA & prompt_embeds."""
    if not isinstance(hw_profile, dict):
        raise InstallerError("hw_profile must be a dictionary.")

    gpu = hw_profile.get("gpu") if isinstance(hw_profile.get("gpu"), dict) else {}
    vram_gb = float(gpu.get("vram_gb", 0.0) or 0.0)
    if not hw_profile.get("vllm_ready") or vram_gb < 16.0:
        raise InstallerError(
            f"vLLM launch requires >= 16GB CUDA GPU readiness; got vram_gb={vram_gb:.1f}."
        )

    cfg = load_hardware_profiles_config()
    upstream_models = cfg.get("upstream_models", {})
    canonical_key = str(model_key or "").strip().lower()
    if canonical_key not in upstream_models:
        raise InstallerError(f"Unsupported model_key for vLLM launch: {model_key!r}")

    model_cfg = upstream_models[canonical_key]
    eff_quant = (quantization or model_cfg.get("vllm_quantization") or "awq_marlin").strip().lower()
    compute_cap = str(gpu.get("compute_capability") or "").upper()

    if compute_cap == "SM86" or "86" in compute_cap:
        if eff_quant in _SM86_FORBIDDEN_QUANTS or "fp8" in eff_quant or "nvfp4" in eff_quant:
            raise InstallerError(
                f"Quantization {eff_quant!r} is forbidden on Ampere SM86 (use 'awq_marlin')."
            )

    if canonical_key == "inkling-2-mini":
        for candidate in (eff_quant, str(gguf_quant or "").strip().lower()):
            if candidate and (candidate in _INKLING_FORBIDDEN_QUANTS or "ud-q3_k_xl" in candidate):
                raise InstallerError(
                    f"Quantization {candidate!r} is forbidden for Inkling-2-Mini (use IQ3_S/Q8_0 or awq_marlin)."
                )

    max_num_seqs = 4
    max_cpu_loras = 128
    max_loras = int(model_cfg.get("max_loras", 16))
    max_lora_rank = int(model_cfg.get("max_lora_rank", 48))
    repo_id = str(model_cfg.get("vllm_repo_id") or model_cfg["repo_id"])

    args = [
        "vllm",
        "serve",
        repo_id,
        "--quantization",
        eff_quant,
        "--max-num-seqs",
        str(max_num_seqs),
        "--enable-lora",
        "--max-loras",
        str(max_loras),
        "--max-lora-rank",
        str(max_lora_rank),
        "--max-cpu-loras",
        str(max_cpu_loras),
        "--enable-prompt-embeds",
        "--enable-prefix-caching",
        "--gpu-memory-utilization",
        "0.92",
    ]
    if model_cfg.get("tool_call_parser"):
        args.extend(["--enable-auto-tool-choice", "--tool-call-parser", str(model_cfg["tool_call_parser"])])
    if model_cfg.get("reasoning_parser"):
        args.extend(["--reasoning-parser", str(model_cfg["reasoning_parser"])])

    return {
        "model_key": canonical_key,
        "repo_id": repo_id,
        "quantization": eff_quant,
        "max_num_seqs": max_num_seqs,
        "max_cpu_loras": max_cpu_loras,
        "max_loras": max_loras,
        "max_lora_rank": max_lora_rank,
        "enable_prompt_embeds": True,
        "args": args,
    }


def extract_tar_safely(tar_path: str | Path, dest_dir: str | Path) -> list[Path]:
    """Extract a tar archive after atomic member validation rejecting traversal, absolutes, and links."""
    archive_path = Path(tar_path)
    if not archive_path.is_file():
        raise InstallerError(f"Tar archive not found: {archive_path.as_posix()}")

    dest_root = Path(dest_dir).resolve()
    dest_root.mkdir(parents=True, exist_ok=True)

    validated: list[tuple[tarfile.TarInfo, Path]] = []
    try:
        with tarfile.open(archive_path, "r:*") as tf:
            members = tf.getmembers()
            for member in members:
                if member.issym() or member.islnk() or member.isdev() or member.isfifo():
                    raise InstallerError(
                        f"Unsafe link or special member in tar archive: {member.name!r}"
                    )
                raw_name = member.name
                if not raw_name or "\x00" in raw_name:
                    raise InstallerError(f"Invalid empty or NUL tar member name: {raw_name!r}")
                posix_str = raw_name.replace("\\", "/")
                if posix_str.startswith("/") or _WINDOWS_DRIVE_RE.match(posix_str):
                    raise InstallerError(f"Unsafe absolute path in tar archive: {raw_name!r}")
                posix_path = PurePosixPath(posix_str)
                if posix_path.is_absolute() or ".." in posix_path.parts:
                    raise InstallerError(f"Unsafe path traversal in tar archive: {raw_name!r}")

                rel_parts = [p for p in posix_path.parts if p and p != "."]
                if not rel_parts:
                    continue
                target = (dest_root.joinpath(*rel_parts)).resolve()
                if target != dest_root and not target.is_relative_to(dest_root):
                    raise InstallerError(f"Archive member escapes destination root: {raw_name!r}")
                validated.append((member, target))

            extracted_files: list[Path] = []
            for member, target in validated:
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                elif member.isfile():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    src_fh = tf.extractfile(member)
                    if src_fh is None:
                        raise InstallerError(f"Failed to read tar member stream: {member.name!r}")
                    with src_fh, target.open("wb") as dst_fh:
                        shutil.copyfileobj(src_fh, dst_fh)
                    extracted_files.append(target)
                else:
                    raise InstallerError(f"Unsupported tar member type for {member.name!r}")
            return extracted_files
    except InstallerError:
        raise
    except (tarfile.TarError, OSError) as exc:
        raise InstallerError(f"Failed to extract tar archive '{archive_path.name}': {exc}") from exc


def _build_local_file_index(install_root: Path) -> tuple[set[str], dict[str, str]]:
    rel_set: set[str] = set()
    by_name: dict[str, str] = {}
    for p in install_root.rglob("*"):
        if p.is_file():
            rel = p.relative_to(install_root).as_posix()
            rel_set.add(rel)
            by_name.setdefault(p.name, rel)
    return rel_set, by_name


def _rewrite_portable_path(
    raw_path: str,
    rel_set: set[str],
    by_name: dict[str, str],
    fallback_prefix: str | None = None,
) -> str:
    norm = raw_path.replace("\\", "/").strip()
    if not norm:
        return norm

    # Check exact anchored subpath match on disk first
    for anchor in _KNOWN_SWARM_ANCHORS:
        idx = norm.find(anchor)
        if idx != -1:
            candidate = norm[idx:].lstrip("/")
            if candidate in rel_set:
                return candidate

    parts = [p for p in PurePosixPath(norm).parts if p not in {"/", "\\", "."}]
    for i in range(len(parts)):
        suffix = "/".join(parts[i:])
        if suffix in rel_set:
            return suffix

    basename = PurePosixPath(norm).name
    if basename and basename in by_name:
        return by_name[basename]

    # Strip any server or drive prefix if file wasn't present on disk
    for anchor in _KNOWN_SWARM_ANCHORS:
        idx = norm.find(anchor)
        if idx != -1:
            return norm[idx:].lstrip("/")

    if fallback_prefix and basename:
        return f"{fallback_prefix.rstrip('/')}/{basename}"
    return basename


def rewrite_swarm_index_paths(index_path: str | Path, install_dir: str | Path) -> Path:
    """Rewrite swarm_index.json paths portably relative to install_dir (zero /opt or user paths)."""
    idx_path = Path(index_path)
    if not idx_path.is_file():
        raise InstallerError(f"swarm_index.json not found at {idx_path.as_posix()}")
    install_root = Path(install_dir).resolve()

    try:
        data = json.loads(idx_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InstallerError(f"Invalid swarm_index.json: {exc}") from exc

    rel_set, by_name = _build_local_file_index(install_root)

    if isinstance(data.get("qwen_gguf"), str) and data["qwen_gguf"]:
        data["qwen_gguf"] = _rewrite_portable_path(
            data["qwen_gguf"], rel_set, by_name, fallback_prefix="models/qwen3.8-27b"
        )
    if isinstance(data.get("qwen4_gguf"), str) and data["qwen4_gguf"]:
        rewritten_q4 = _rewrite_portable_path(
            data["qwen4_gguf"], rel_set, by_name, fallback_prefix="models/qwen4-35b-a3b"
        )
        if rewritten_q4 not in rel_set:
            installed_q4 = sorted(
                p
                for p in rel_set
                if p.startswith("models/qwen4-35b-a3b/")
                and p.endswith(".gguf")
                and "ngram" not in p.lower()
                and ("00001-of-" in p or "00002-of-" not in p)
            )
            if installed_q4:
                rewritten_q4 = installed_q4[0]
        data["qwen4_gguf"] = rewritten_q4
    if isinstance(data.get("qwen4_gguf_shards"), list):
        data["qwen4_gguf_shards"] = [
            _rewrite_portable_path(s, rel_set, by_name, fallback_prefix="models/qwen4-35b-a3b")
            if isinstance(s, str) and s
            else s
            for s in data["qwen4_gguf_shards"]
        ]
    if isinstance(data.get("inkling_gguf"), str) and data["inkling_gguf"]:
        data["inkling_gguf"] = _rewrite_portable_path(
            data["inkling_gguf"], rel_set, by_name, fallback_prefix="models/inkling-2-mini"
        )
    if isinstance(data.get("dspark_gguf"), str) and data["dspark_gguf"]:
        data["dspark_gguf"] = _rewrite_portable_path(
            data["dspark_gguf"], rel_set, by_name, fallback_prefix="models/inkling-2-mini"
        )

    for entry in data.get("loras", []):
        if not isinstance(entry, dict):
            continue
        if isinstance(entry.get("qwen35_path"), str) and entry["qwen35_path"]:
            entry["qwen35_path"] = _rewrite_portable_path(
                entry["qwen35_path"], rel_set, by_name, fallback_prefix="loras_qwen35"
            )
        if isinstance(entry.get("qwen35"), dict) and isinstance(entry["qwen35"].get("output_path"), str):
            entry["qwen35"]["output_path"] = _rewrite_portable_path(
                entry["qwen35"]["output_path"], rel_set, by_name, fallback_prefix="loras_qwen35"
            )
        if isinstance(entry.get("qwen4_35b_a3b_path"), str) and entry["qwen4_35b_a3b_path"]:
            entry["qwen4_35b_a3b_path"] = _rewrite_portable_path(
                entry["qwen4_35b_a3b_path"], rel_set, by_name, fallback_prefix="loras_qwen4_35b_a3b"
            )
        if isinstance(entry.get("qwen4_35b_a3b"), dict) and isinstance(entry["qwen4_35b_a3b"].get("output_path"), str):
            entry["qwen4_35b_a3b"]["output_path"] = _rewrite_portable_path(
                entry["qwen4_35b_a3b"]["output_path"], rel_set, by_name, fallback_prefix="loras_qwen4_35b_a3b"
            )
        if isinstance(entry.get("inkling2_path"), str) and entry["inkling2_path"]:
            entry["inkling2_path"] = _rewrite_portable_path(
                entry["inkling2_path"], rel_set, by_name, fallback_prefix="loras_inkling2"
            )
        if isinstance(entry.get("inkling2"), dict) and isinstance(entry["inkling2"].get("output_path"), str):
            entry["inkling2"]["output_path"] = _rewrite_portable_path(
                entry["inkling2"]["output_path"], rel_set, by_name, fallback_prefix="loras_inkling2"
            )

    sm_adapters = data.get("super_mini_adapters")
    if isinstance(sm_adapters, dict):
        for sm_key, sm_val in list(sm_adapters.items()):
            if isinstance(sm_val, str) and sm_val:
                sm_adapters[sm_key] = _rewrite_portable_path(
                    sm_val, rel_set, by_name, fallback_prefix="super_mini_adapters"
                )
    elif isinstance(sm_adapters, list):
        data["super_mini_adapters"] = [
            _rewrite_portable_path(item, rel_set, by_name, fallback_prefix="super_mini_adapters")
            if isinstance(item, str) and item
            else item
            for item in sm_adapters
        ]

    for c_entry in data.get("cartridges", []):
        if not isinstance(c_entry, dict):
            continue
        for key in ("kvtc_path", "codec_path", "meta_path"):
            val = c_entry.get(key)
            if isinstance(val, str) and val:
                c_entry[key] = _rewrite_portable_path(
                    val, rel_set, by_name, fallback_prefix="cartridges"
                )

    idx_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return idx_path


def patch_inkling_template_from_install(
    inkling_gguf_path: Path,
    bundled_template_path: Path,
    output_template_path: Path,
) -> Path:
    """Extract tokenizer.chat_template via GGUFReader (or bundled template) and apply build_inkling_jinja_patch."""
    from cartridge_forge.gguf_lora_trainer import GGUFLoRATrainerError, GGUFReader
    from cartridge_forge.inkling_tool_cure import InklingCureError, build_inkling_jinja_patch

    raw_template: str | None = None
    if inkling_gguf_path.is_file():
        try:
            with GGUFReader(inkling_gguf_path) as reader:
                tpl = reader.metadata.get("tokenizer.chat_template")
                if isinstance(tpl, str) and tpl.strip():
                    raw_template = tpl
        except GGUFLoRATrainerError:
            raw_template = None

    if raw_template is None and bundled_template_path.is_file():
        candidate = bundled_template_path.read_text(encoding="utf-8")
        if candidate.strip():
            raw_template = candidate

    if not raw_template:
        raise InstallerError(
            "Unable to locate Inkling chat template in GGUF metadata or bundled inkling_cured.jinja."
        )

    try:
        patched = build_inkling_jinja_patch(raw_template)
    except InklingCureError as exc:
        raise InstallerError(f"Inkling Jinja template patch failed: {exc}") from exc

    output_template_path.parent.mkdir(parents=True, exist_ok=True)
    output_template_path.write_text(patched, encoding="utf-8")
    return output_template_path


def _default_hf_download(repo_id: str, repo_type: str, filename: str, dest_path: Path) -> Path:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise InstallerError("huggingface_hub is required for online model/dataset downloads.") from exc

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        local_file = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type=repo_type,
            local_dir=str(dest_path.parent),
        )
        local_path = Path(local_file)
        if local_path.resolve() != dest_path.resolve() and local_path.is_file():
            shutil.copy2(local_path, dest_path)
        return dest_path
    except Exception as exc:
        raise InstallerError(f"Failed downloading {repo_id}/{filename}: {exc}") from exc


INSTALL_PROFILES = ("basic", "scientific_full")
INSTALL_LANG_PACKS: tuple[str, ...] = ("none", "cz", "full")

LANG_PACK_CATALOG: dict[str, dict[str, Any]] = {
    "cz": {
        "label": "Czech (CZ) — Full SFT Inflection & Morphology LoRA (lora-lang-cs)",
        "aliases": ("cz", "cs", "czech"),
        "archives": {
            "qwen4": ("loras_qwen4_lang_cz.tar.gz",),
            "qwen": (),
            "inkling": (),
        },
    },
}

_LANG_PACK_ALIASES: dict[str, str] = {
    alias: code
    for code, meta in LANG_PACK_CATALOG.items()
    for alias in (code, *meta["aliases"])
}


def resolve_lang_packs(lang_pack: str | None = None) -> tuple[str, ...]:
    """Normalize opt-in --lang_pack ('none'|'cz'|'full' or comma list) -> canonical pack codes."""
    raw = str(lang_pack or "none").strip().lower()
    if not raw or raw in {"none", "off", "0", "false"}:
        return ()
    tokens = [tok.strip() for tok in raw.split(",") if tok.strip()]
    resolved: list[str] = []
    for tok in tokens:
        if tok in {"full", "all"}:
            for code in sorted(LANG_PACK_CATALOG.keys()):
                if code not in resolved:
                    resolved.append(code)
            continue
        code = _LANG_PACK_ALIASES.get(tok)
        if code is None:
            supported = ", ".join(INSTALL_LANG_PACKS)
            raise ValueError(f"Unsupported lang_pack '{lang_pack}'. Choose from: {supported}.")
        if code not in resolved:
            resolved.append(code)
    return tuple(resolved)
INSTALL_MODELS = ("both", "all", "inkling", "qwen", "qwen4")
INSTALL_ENGINES: tuple[str, ...] = ("auto", "strata", "llama-cpp")
_ENGINE_ALIASES: dict[str, str] = {
    "auto": "auto",
    "strata": "strata",
    "llama-cpp": "llama-cpp",
    "llama.cpp": "llama-cpp",
    "llama_cpp": "llama-cpp",
    "llamacpp": "llama-cpp",
}
_MODEL_ALIASES: dict[str, str] = {"qwen4-35b-a3b": "qwen4"}


def _normalize_model_selection(model_selection: str) -> str:
    canonical = _MODEL_ALIASES.get(model_selection, model_selection)
    if canonical not in INSTALL_MODELS:
        raise ValueError(f"Unsupported model selection '{model_selection}'. Choose from {INSTALL_MODELS}.")
    return canonical


def _normalize_engine_selection(engine: str | None) -> str:
    raw = "auto" if engine is None else str(engine).strip().lower()
    canonical = _ENGINE_ALIASES.get(raw)
    if canonical is None:
        raise ValueError(f"Unsupported engine '{engine}'. Choose from {INSTALL_ENGINES}.")
    return canonical


def _is_cuda_sm80_plus(hw_profile: dict[str, Any]) -> bool:
    if not isinstance(hw_profile, dict):
        raise InstallerError("hw_profile must be a dictionary.")
    isa = str(hw_profile.get("isa_profile") or "").strip().lower()
    exec_mode = str(hw_profile.get("execution_mode") or "").strip().lower()
    if isa == "arm64_metal" or exec_mode == "metal":
        return False
    gpu_profile = str(hw_profile.get("gpu_profile") or "").strip().lower()
    if gpu_profile == "cpu_only":
        return False

    gpu = hw_profile.get("gpu") if isinstance(hw_profile.get("gpu"), dict) else {}
    raw_cc = gpu.get("compute_capability")
    present = bool(gpu.get("present") or gpu.get("cuda_16gb_ready") or gpu_profile.startswith("cuda_sm"))
    if not present:
        return False

    if raw_cc is not None and str(raw_cc).strip():
        cleaned = str(raw_cc).strip().upper().replace("SM_", "").replace("SM", "").replace("_", "")
        if "." in cleaned:
            major_s, minor_s = cleaned.split(".", 1)
            if major_s.isdigit():
                cc_num = int(major_s) * 10 + (int(minor_s[:1]) if minor_s[:1].isdigit() else 0)
                return cc_num >= 80
        elif cleaned.isdigit():
            cc_num = int(cleaned) if len(cleaned) >= 2 else int(cleaned) * 10
            return cc_num >= 80
        return False

    return bool(gpu.get("cuda_16gb_ready") or gpu_profile.startswith("cuda_sm8"))


def resolve_install_engine(
    engine: str | None,
    model_selection: str,
    hw_profile: dict[str, Any],
) -> tuple[str, dict[str, str]]:
    """Resolve install engine ('strata' vs 'llama-cpp') and per-model routing (AD-39 / M2)."""
    norm_engine = _normalize_engine_selection(engine)
    canonical_model = _normalize_model_selection(model_selection)
    if not isinstance(hw_profile, dict):
        raise InstallerError("hw_profile must be a dictionary.")

    if canonical_model == "both":
        selected_models = ("qwen", "inkling")
    elif canonical_model == "all":
        selected_models = ("qwen", "inkling", "qwen4")
    else:
        selected_models = (canonical_model,)

    if norm_engine == "strata" and canonical_model == "qwen":
        raise InstallerError(
            "Engine 'strata' does not support dense Qwen3.8-27B ('qwen' / qwen35); "
            "use '--engine llama-cpp' or '--engine auto'."
        )

    if norm_engine == "llama-cpp":
        resolved = {m: "llama-cpp" for m in selected_models}
        return "llama-cpp", resolved

    if norm_engine == "strata":
        resolved = {m: ("llama-cpp" if m == "qwen" else "strata") for m in selected_models}
        return "strata", resolved

    cuda_sm80 = _is_cuda_sm80_plus(hw_profile)
    resolved = {
        m: ("strata" if (m in {"inkling", "qwen4"} and cuda_sm80) else "llama-cpp")
        for m in selected_models
    }
    selected_engine = "strata" if "strata" in resolved.values() else "llama-cpp"
    return selected_engine, resolved


def _append_standard_quant_items(
    append_item: Callable[[str, str, str, str], None],
    model_key: str,
    default_quant: str,
    upstream_entry: dict[str, Any],
    quant_override: str | None,
) -> None:
    resolved_q, repo_id, shards = resolve_model_quant(model_key, quant_override)
    if resolved_q == default_quant:
        fname = upstream_entry["filename"]
        append_item(
            upstream_entry["repo_id"],
            "model",
            fname,
            f"{upstream_entry['target_subdir']}/{PurePosixPath(fname).name}",
        )
        return
    for shard_fname in shards:
        append_item(
            repo_id,
            "model",
            shard_fname,
            f"{upstream_entry['target_subdir']}/{PurePosixPath(shard_fname).name}",
        )


def _append_qwen4_download_items(
    append_item: Callable[[str, str, str, str], None],
    upstream: dict[str, Any],
    qwen4_quant: str | None,
) -> None:
    qwen4 = upstream.get("qwen4-35b-a3b")
    if not isinstance(qwen4, dict):
        raise InstallerError("Missing 'qwen4-35b-a3b' entry in hardware_profiles.json upstream_models.")
    resolved_q4, q4_repo, catalog_shards = resolve_model_quant("qwen4", qwen4_quant)
    if resolved_q4 == QWEN4_DEFAULT_QUANT and qwen4.get("shard_filenames"):
        shard_files = list(qwen4["shard_filenames"])
        q4_repo = qwen4["repo_id"]
    else:
        shard_files = list(catalog_shards)
    for shard_fname in shard_files:
        append_item(
            q4_repo,
            "model",
            shard_fname,
            f"{qwen4['target_subdir']}/{PurePosixPath(shard_fname).name}",
        )
    df2_repo = str(qwen4.get("dflash2_repo_id") or QWEN4_DFLASH2_REPO)
    df2_file = str(qwen4.get("dflash2_filename") or QWEN4_DFLASH2_FILE)
    append_item(
        df2_repo,
        "model",
        df2_file,
        f"{qwen4['target_subdir']}/dflash2/{PurePosixPath(df2_file).name}",
    )


def _append_qwen4_only_dataset_items(
    append_item: Callable[[str, str, str, str], None],
    ds_repo: dict[str, Any],
    ds_repo_id: str,
    ds_repo_type: str,
    install_profile: str,
) -> None:
    for fname in ds_repo.get("qwen4_files", ["swarm_index_qwen4.json"]):
        dest_rel = "swarm_index.json" if fname == "swarm_index_qwen4.json" else fname
        append_item(ds_repo_id, ds_repo_type, fname, dest_rel)

    for arch in ds_repo.get(
        "archives_qwen4_commercial",
        ["super_mini_qwen4.tar.gz", "loras_qwen4_124.tar.gz", "cartridges_commercial_245.tar.gz"],
    ):
        append_item(ds_repo_id, ds_repo_type, arch, f"downloads/{arch}")

    if install_profile == "scientific_full":
        for arch in ds_repo.get(
            "archives_qwen4_scientific_expansion",
            ["loras_qwen4_science_expansion.tar.gz", "science_ultraterminals_expansion.tar.gz"],
        ):
            append_item(ds_repo_id, ds_repo_type, arch, f"downloads/{arch}")


def _append_standard_dataset_items(
    append_item: Callable[[str, str, str, str], None],
    ds_repo: dict[str, Any],
    ds_repo_id: str,
    ds_repo_type: str,
    canonical_model: str,
    install_profile: str,
    *,
    want_qwen: bool,
    want_inkling: bool,
    want_qwen4: bool,
) -> None:
    for fname in ds_repo.get("files", []):
        if fname == "inkling_cured.jinja" and not want_inkling:
            continue
        append_item(ds_repo_id, ds_repo_type, fname, fname)

    skip_prefixes = tuple(
        pref
        for pref, enabled in (
            ("loras_qwen35_", want_qwen),
            ("loras_qwen4_", want_qwen4),
            ("loras_inkling2_", want_inkling),
        )
        if not enabled
    )
    for arch in ds_repo.get("archives_commercial", []):
        if arch.startswith(skip_prefixes):
            continue
        append_item(ds_repo_id, ds_repo_type, arch, f"downloads/{arch}")

    if canonical_model == "all":
        for arch in ds_repo.get("archives_qwen4_commercial", []):
            append_item(ds_repo_id, ds_repo_type, arch, f"downloads/{arch}")

    if install_profile == "scientific_full":
        for arch in ds_repo.get("archives_scientific_expansion", []):
            append_item(ds_repo_id, ds_repo_type, arch, f"downloads/{arch}")
        if canonical_model == "all":
            for arch in ds_repo.get("archives_qwen4_scientific_expansion", []):
                append_item(ds_repo_id, ds_repo_type, arch, f"downloads/{arch}")


def _build_download_plan(
    cfg: dict[str, Any],
    include_homelab: bool,
    install_profile: str = "basic",
    model_selection: str = "both",
    qwen_quant: str | None = None,
    inkling_quant: str | None = None,
    qwen4_quant: str | None = None,
    skip_qwen4_gguf: bool = False,
    lang_packs: tuple[str, ...] = (),
) -> list[dict[str, str]]:
    if install_profile not in INSTALL_PROFILES:
        raise ValueError(f"Unsupported install profile '{install_profile}'. Choose from {INSTALL_PROFILES}.")
    canonical_model = _normalize_model_selection(model_selection)
    upstream = cfg["upstream_models"]
    qwen = upstream["qwen3.8-27b"]
    inkling = upstream["inkling-2-mini"]
    ds_repo = cfg["hf_dataset_repo"]

    want_qwen = canonical_model in {"both", "all", "qwen"}
    want_inkling = canonical_model in {"both", "all", "inkling"}
    want_qwen4 = canonical_model in {"all", "qwen4"}

    plan: list[dict[str, str]] = []
    seen_downloads: set[tuple[str, str]] = set()

    def _append_item(repo_id: str, repo_type: str, filename: str, dest_rel: str) -> None:
        key = (repo_id, filename)
        if key in seen_downloads:
            return
        seen_downloads.add(key)
        plan.append(
            {
                "repo_id": repo_id,
                "repo_type": repo_type,
                "filename": filename,
                "dest_rel": dest_rel,
            }
        )

    if want_qwen:
        _append_standard_quant_items(_append_item, "qwen", QWEN_DEFAULT_QUANT, qwen, qwen_quant)
    if want_qwen4 and not skip_qwen4_gguf:
        _append_qwen4_download_items(_append_item, upstream, qwen4_quant)
    if want_inkling:
        _append_standard_quant_items(_append_item, "inkling", INKLING_DEFAULT_QUANT, inkling, inkling_quant)
        _append_item(
            inkling["repo_id"],
            "model",
            inkling["draft_filename"],
            f"{inkling['target_subdir']}/{PurePosixPath(inkling['draft_filename']).name}",
        )

    ds_repo_id = ds_repo["repo_id"]
    ds_repo_type = ds_repo.get("repo_type", "dataset")
    if canonical_model == "qwen4":
        _append_qwen4_only_dataset_items(_append_item, ds_repo, ds_repo_id, ds_repo_type, install_profile)
    else:
        _append_standard_dataset_items(
            _append_item,
            ds_repo,
            ds_repo_id,
            ds_repo_type,
            canonical_model,
            install_profile,
            want_qwen=want_qwen,
            want_inkling=want_inkling,
            want_qwen4=want_qwen4,
        )

    if include_homelab:
        for arch in ds_repo.get("archives_homelab_nc", []):
            _append_item(ds_repo_id, ds_repo_type, arch, f"downloads/{arch}")

    if lang_packs:
        cfg_lang_packs = ds_repo.get("lang_packs") or {}
        active_model_keys = [
            mk
            for mk, enabled in (("qwen4", want_qwen4), ("qwen", want_qwen), ("inkling", want_inkling))
            if enabled
        ]
        for lp_code in lang_packs:
            lp_entry = cfg_lang_packs.get(lp_code) or LANG_PACK_CATALOG.get(lp_code) or {}
            archives_map = lp_entry.get("archives") or {}
            for mk in active_model_keys:
                for arch in archives_map.get(mk, ()):
                    _append_item(ds_repo_id, ds_repo_type, str(arch), f"downloads/{arch}")

    return plan


def _clone_pinned_repo(repo_url: str, commit: str, target_dir: Path) -> Path:
    if not shutil.which("git"):
        raise InstallerError("'git' is required to clone pinned repository.")
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        if not (target_dir / ".git").exists():
            subprocess.run(
                ["git", "clone", repo_url, str(target_dir)],
                check=True,
                timeout=600,
            )
        subprocess.run(
            ["git", "-C", str(target_dir), "fetch", "--all"],
            check=True,
            timeout=600,
        )
        subprocess.run(
            ["git", "-C", str(target_dir), "checkout", commit],
            check=True,
            timeout=120,
        )
    except subprocess.SubprocessError as exc:
        raise InstallerError(f"Failed cloning pinned repository ({commit}): {exc}") from exc
    return target_dir


def _build_pinned_llama_cpp(
    llama_dir: Path,
    cmake_flags: list[str],
    repo_url: str,
    commit: str,
) -> Path:
    if not shutil.which("git") or not shutil.which("cmake"):
        raise InstallerError("Both 'git' and 'cmake' are required to build llama.cpp.")
    _clone_pinned_repo(repo_url, commit, llama_dir)
    try:
        build_dir = llama_dir / "build"
        subprocess.run(
            ["cmake", "-S", str(llama_dir), "-B", str(build_dir), *cmake_flags],
            check=True,
            timeout=600,
        )
        jobs = str(max(1, min(os.cpu_count() or 4, 8)))
        subprocess.run(
            ["cmake", "--build", str(build_dir), "--target", "llama-server", "-j", jobs],
            check=True,
            timeout=1800,
        )
    except subprocess.SubprocessError as exc:
        raise InstallerError(f"Failed building pinned llama.cpp ({commit}): {exc}") from exc
    return llama_dir / "build"


def _build_pinned_strata(
    strata_dir: Path,
    cmake_flags: list[str],
    targets: Iterable[str] = ("strata",),
) -> Path:
    if not shutil.which("cmake"):
        raise InstallerError("'cmake' is required to build Strata.")
    engine_src = strata_dir / "engine"
    if not (engine_src / "CMakeLists.txt").is_file():
        raise InstallerError(f"Strata CMakeLists.txt not found under {engine_src.as_posix()}")
    build_dir = engine_src / "build"
    target_list = [str(t) for t in targets if str(t).strip()] or ["strata"]
    try:
        subprocess.run(
            ["cmake", "-S", str(engine_src), "-B", str(build_dir), *cmake_flags],
            check=True,
            timeout=600,
        )
        jobs = str(max(1, min(os.cpu_count() or 4, 8)))
        subprocess.run(
            ["cmake", "--build", str(build_dir), "--target", *target_list, "-j", jobs],
            check=True,
            timeout=1800,
        )
    except subprocess.SubprocessError as exc:
        raise InstallerError(f"Failed building pinned Strata ({','.join(target_list)}): {exc}") from exc

    if (
        platform.system().lower() == "linux"
        and platform.machine().lower() in {"x86_64", "amd64"}
        and "-DSTRATA_ISA_FLOOR=avx" in cmake_flags
    ):
        objcopy = shutil.which("objcopy")
        if objcopy:
            for tgt in target_list:
                for cand in (build_dir / tgt, build_dir / "bin" / tgt):
                    if cand.is_file():
                        subprocess.run(
                            [objcopy, "--remove-section=.note.gnu.property", str(cand)],
                            check=False,
                            timeout=60,
                        )
    return build_dir


def _resolve_strata_targets(
    resolved_model_engines: dict[str, str],
    *,
    build_requested: bool,
) -> list[str]:
    targets: list[str] = []
    if "qwen4" in resolved_model_engines and (
        resolved_model_engines["qwen4"] == "strata" or build_requested
    ):
        targets.append("strata")
    if "inkling" in resolved_model_engines and (
        resolved_model_engines["inkling"] == "strata" or build_requested
    ):
        targets.append("strata-inkling")
    return targets or ["strata"]


def _build_strata_plan(
    install_path: Path,
    cfg: dict[str, Any],
    hw_profile: dict[str, Any],
    resolved_model_engines: dict[str, str],
    *,
    build_requested: bool,
) -> dict[str, Any]:
    strata_cfg = cfg.get("ecosystem_plugins", {}).get("strata", {})
    repo_url = str(strata_cfg.get("repo_url") or STRATA_REPO_URL)
    commit = str(strata_cfg.get("commit") or STRATA_COMMIT)
    target_subdir = str(strata_cfg.get("target_subdir") or "integrations/strata")
    geometry = str(strata_cfg.get("geometry") or "q4_lite")
    try:
        cmake_flags = resolve_strata_cmake_flags(hw_profile, geometry=geometry)
    except StrataOverlayError as exc:
        raise InstallerError(f"Failed resolving Strata CMake flags: {exc}") from exc
    return {
        "repo_url": repo_url,
        "commit": commit,
        "target_dir": (install_path / target_subdir).as_posix(),
        "cmake_flags": cmake_flags,
        "overlay_files": [*STRATA_OVERLAY_FILES, *STRATA_PATCHED_FILES],
        "targets": _resolve_strata_targets(resolved_model_engines, build_requested=build_requested),
        "build_requested": bool(build_requested),
    }


def _collect_hotpool_entries(
    dest_root: Path,
    swarm_data: dict[str, Any],
    model_key: str,
) -> list[str]:
    subdir_map = {
        "qwen": "loras_qwen35",
        "inkling": "loras_inkling2",
        "qwen4": "loras_qwen4_35b_a3b",
    }
    index_key_map = {
        "qwen": ("qwen35_path", "qwen35"),
        "inkling": ("inkling2_path", "inkling2"),
        "qwen4": ("qwen4_35b_a3b_path", "qwen4_35b_a3b"),
    }
    sm_tokens = {
        "qwen": ("qwen35",),
        "inkling": ("inkling",),
        "qwen4": ("qwen4",),
    }[model_key]
    sm_fallbacks = {
        "qwen": "super_mini_adapters/lora-super-mini-qwen35.gguf",
        "inkling": "super_mini_adapters/lora-super-mini-inkling2.gguf",
        "qwen4": "super_mini_adapters/lora-super-mini-qwen4-35b-a3b.gguf",
    }

    paths: list[str] = []
    seen: set[str] = set()

    def _add(rel_path: str) -> None:
        clean = rel_path.replace("\\", "/").lstrip("/")
        if not clean or clean in seen:
            return
        seen.add(clean)
        paths.append(clean)

    for sm_dir_name in ("super_mini_adapters", "super_mini"):
        sm_dir = dest_root / sm_dir_name
        if sm_dir.is_dir():
            for p in sorted(sm_dir.glob("*.gguf")):
                if any(tok in p.name.lower() for tok in sm_tokens):
                    _add(p.relative_to(dest_root).as_posix())

    sm_raw = swarm_data.get("super_mini_adapters")
    if isinstance(sm_raw, list):
        for item in sm_raw:
            if isinstance(item, str) and any(tok in item.lower() for tok in sm_tokens):
                _add(item)
    elif isinstance(sm_raw, dict):
        for k, val in sm_raw.items():
            if isinstance(val, str) and any(tok in f"{k}/{val}".lower() for tok in sm_tokens):
                _add(val)

    lora_dir = dest_root / subdir_map[model_key]
    if lora_dir.is_dir():
        for p in sorted(lora_dir.glob("*.gguf")):
            _add(p.relative_to(dest_root).as_posix())
            if len(paths) >= 16:
                break

    flat_k, nested_k = index_key_map[model_key]
    for entry in swarm_data.get("loras", []):
        if len(paths) >= 16:
            break
        if not isinstance(entry, dict):
            continue
        val = entry.get(flat_k)
        if not isinstance(val, str) and isinstance(entry.get(nested_k), dict):
            val = entry[nested_k].get("output_path")
        if isinstance(val, str) and val.strip():
            _add(val)

    if not paths:
        _add(sm_fallbacks[model_key])

    return [f"{p}:0.0" for p in paths[:16]]


def _build_qwen_launcher_entry(
    dest_root: Path,
    swarm_data: dict[str, Any],
    upstream: dict[str, Any],
    selected_quants: dict[str, str],
    engine: str,
    port: int,
    llama_ngl: int,
    threads: int,
) -> tuple[dict[str, Any], list[str], list[str]]:
    _q_q, _q_repo, q_shards = resolve_model_quant("qwen", selected_quants.get("qwen"))
    q_fname = (
        upstream["qwen3.8-27b"]["filename"]
        if _q_q == QWEN_DEFAULT_QUANT
        else PurePosixPath(q_shards[0]).name
    )
    q_rel = str(swarm_data.get("qwen_gguf") or f"{upstream['qwen3.8-27b']['target_subdir']}/{q_fname}")
    q_hot = _collect_hotpool_entries(dest_root, swarm_data, "qwen")
    model_info = {
        "engine": engine,
        "gguf": q_rel,
        "lora_dir": "loras_qwen35",
        "port": port,
    }
    llama_args = [
        "-m",
        q_rel,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-ngl",
        str(llama_ngl),
        "-t",
        str(threads),
        "-c",
        "4096",
        "-ctk",
        "q8_0",
        "-ctv",
        "q8_0",
        "-fa",
        "on",
        "--jinja",
        "--spec-type",
        "draft-mtp",
        "--spec-draft-n-max",
        "3",
        "--lora-scaled",
        ",".join(q_hot),
    ]
    return model_info, q_hot, llama_args


def _build_inkling_launcher_entry(
    dest_root: Path,
    swarm_data: dict[str, Any],
    upstream: dict[str, Any],
    selected_quants: dict[str, str],
    engine: str,
    port: int,
    llama_ngl: int,
    threads: int,
    inkling_jinja_rel: str | None,
) -> tuple[dict[str, Any], list[str], list[str], list[str]]:
    _i_q, _i_repo, i_shards = resolve_model_quant("inkling", selected_quants.get("inkling"))
    i_fname = (
        upstream["inkling-2-mini"]["filename"]
        if _i_q == INKLING_DEFAULT_QUANT
        else PurePosixPath(i_shards[0]).name
    )
    i_sub = upstream["inkling-2-mini"]["target_subdir"]
    i_rel = str(swarm_data.get("inkling_gguf") or f"{i_sub}/{i_fname}")
    dspark_rel = str(
        swarm_data.get("dspark_gguf")
        or f"{i_sub}/{PurePosixPath(upstream['inkling-2-mini']['draft_filename']).name}"
    )
    tpl_rel = inkling_jinja_rel or "models/inkling-2-mini/inkling_cured.jinja"
    i_hot = _collect_hotpool_entries(dest_root, swarm_data, "inkling")
    model_info = {
        "engine": engine,
        "gguf": i_rel,
        "dspark_gguf": dspark_rel,
        "jinja_template": tpl_rel,
        "lora_dir": "loras_inkling2",
        "port": port,
    }
    llama_args = [
        "-m",
        i_rel,
        "-md",
        dspark_rel,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-ngl",
        str(llama_ngl),
        "-t",
        str(threads),
        "-c",
        "8192",
        "-ctk",
        "q8_0",
        "-ctv",
        "q8_0",
        "-fa",
        "on",
        "--jinja",
        "--chat-template-file",
        tpl_rel,
        "--lora-scaled",
        ",".join(i_hot),
    ]
    strata_cmd = [
        "integrations/strata/engine/build/strata-inkling",
        "--native",
        i_rel,
        "--dspark",
        dspark_rel,
        "--max-context",
        "262144",
        "--parallel",
        "1",
        "--kv",
        "auto",
        "--vram-reserve-mib",
        "768",
        "--lora-scaled",
        ",".join(i_hot),
    ]
    return model_info, i_hot, llama_args, strata_cmd


def _build_qwen4_launcher_entry(
    dest_root: Path,
    swarm_data: dict[str, Any],
    upstream: dict[str, Any],
    selected_quants: dict[str, str],
    engine: str,
    port: int,
    llama_ngl: int,
    threads: int,
) -> tuple[dict[str, Any], list[str], list[str], list[str]]:
    _q4_q, _q4_repo, q4_shards = resolve_model_quant("qwen4", selected_quants.get("qwen4"))
    q4_sub = upstream["qwen4-35b-a3b"]["target_subdir"]
    shard_rels = [f"{q4_sub}/{PurePosixPath(s).name}" for s in q4_shards]
    df2_file = str(upstream["qwen4-35b-a3b"].get("dflash2_filename") or QWEN4_DFLASH2_FILE)
    dflash2_rel = f"{q4_sub}/dflash2/{PurePosixPath(df2_file).name}"
    q4_rel = str(swarm_data.get("qwen4_gguf") or shard_rels[0])
    q4_hot = _collect_hotpool_entries(dest_root, swarm_data, "qwen4")
    model_info = {
        "engine": engine,
        "gguf": q4_rel,
        "shards": shard_rels,
        "dflash2_pack": dflash2_rel,
        "drafting": "manual",
        "lora_dir": "loras_qwen4_35b_a3b",
        "port": port,
    }
    llama_args = [
        "-m",
        q4_rel,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-ngl",
        str(llama_ngl),
        "-t",
        str(threads),
        "-c",
        "16384",
        "-ctk",
        "q4_0",
        "-ctv",
        "q4_0",
        "-fa",
        "on",
        "--jinja",
        "--no-mmap",
        "-ot",
        r"per_layer_token_embd.*=CPU,token_embd\.weight=CPU",
        "--lora-scaled",
        ",".join(q4_hot),
    ]
    strata_cmd = [
        "integrations/strata/engine/build/strata",
        "--native",
        q4_rel,
        "--ple-io",
        "ram",
        "--expert-cache",
        "auto",
        "--kv-grow",
        "--prefill",
        "4096",
        "--max-context",
        "262144",
        "--kv",
        "q4_0",
        "--draft",
        "dflash2",
        "--draft-model",
        dflash2_rel,
        "--draft-tap",
        "block-input",
        "--draft-fallback",
        "none",
        "--spec",
        "6",
        "--draft-conf",
        "0.35",
        "--vram-reserve-mib",
        "768",
        "--lora-scaled",
        ",".join(q4_hot),
    ]
    return model_info, q4_hot, llama_args, strata_cmd


def _write_omlx_proxy_launcher(dest_root: Path) -> str:
    omlx_proxy_sh = """#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROXY_SCRIPT="${SCRIPT_DIR}/scripts/omlx_qwen4_proxy.py"
if [[ ! -f "${PROXY_SCRIPT}" ]]; then
  PROXY_SCRIPT="${SCRIPT_DIR}/integrations/mlx/scripts/omlx_qwen4_proxy.py"
fi
if [[ ! -f "${PROXY_SCRIPT}" ]]; then
  echo "ERROR: Missing scripts/omlx_qwen4_proxy.py in ${SCRIPT_DIR}" >&2
  exit 1
fi

PY_BIN=""
for _cand in "${VIRTUAL_ENV:+${VIRTUAL_ENV}/bin/python}" "${SCRIPT_DIR}/.venv/bin/python" python3.13 python3.12 python3.11 python3 python; do
  [[ -n "${_cand}" ]] || continue
  if [[ "${_cand}" == */* ]]; then
    [[ -x "${_cand}" ]] || continue
    _bin="${_cand}"
  else
    _bin="$(command -v "${_cand}" 2>/dev/null || true)"
    [[ -n "${_bin}" ]] || continue
  fi
  if "${_bin}" -c 'import sys; sys.exit(0 if (3, 11) <= sys.version_info[:2] <= (3, 13) else 1)' 2>/dev/null; then
    PY_BIN="${_bin}"
    break
  fi
done
if [[ -z "${PY_BIN}" ]]; then
  echo "ERROR: Python 3.11-3.13 is required for oMLX Qwen4 proxy." >&2
  exit 1
fi

export M5_MLX_HOME="${M5_MLX_HOME:-${SCRIPT_DIR}/integrations/mlx}"
export M5_MLX_HOST="${M5_MLX_HOST:-127.0.0.1}"
export M5_MLX_PORT="${M5_MLX_PORT:-8080}"
export M5_MLX_MODEL_DIR="${M5_MLX_MODEL_DIR:-${SCRIPT_DIR}/models/omlx}"
export M5_MLX_DATA_DIR="${M5_MLX_DATA_DIR:-${SCRIPT_DIR}/integrations/mlx/omlx-data}"
export M5_MLX_LORA_DIR="${M5_MLX_LORA_DIR:-${SCRIPT_DIR}/loras_qwen4_35b_a3b}"
export M5_MLX_LORA_CACHE_DIR="${M5_MLX_LORA_CACHE_DIR:-${SCRIPT_DIR}/integrations/mlx/adapters}"
export M5_MLX_QWEN4_MTP="${M5_MLX_QWEN4_MTP:-1}"

exec "${PY_BIN}" "${PROXY_SCRIPT}" "$@"
"""
    omlx_sh_path = dest_root / "start_omlx_qwen4_proxy.sh"
    omlx_sh_path.write_text(omlx_proxy_sh, encoding="utf-8", newline="\n")
    try:
        os.chmod(omlx_sh_path, 0o755)
    except OSError:
        pass
    return omlx_sh_path.relative_to(dest_root).as_posix()


def _emit_local_swarm_launchers(
    dest_root: Path,
    *,
    profile: str,
    canonical_model: str,
    selected_engine: str,
    resolved_model_engines: dict[str, str],
    swarm_index_path: Path,
    hw_profile: dict[str, Any],
    cfg: dict[str, Any],
    selected_quants: dict[str, str],
    inkling_jinja_rel: str | None,
    with_mlx: bool = False,
    mlx_only: bool = False,
) -> dict[str, Any]:
    del mlx_only
    swarm_data = json.loads(swarm_index_path.read_text(encoding="utf-8"))
    swarm_index_rel = swarm_index_path.relative_to(dest_root).as_posix()
    llama_ngl = int(hw_profile.get("llama_ngl") or 0)
    threads = int(hw_profile.get("recommended_threads") or 8)
    upstream = cfg["upstream_models"]

    models_info: dict[str, Any] = {}
    lora_hotpool: dict[str, list[str]] = {}
    llama_cpp_args: dict[str, list[str]] = {}
    strata_args: dict[str, list[str]] = {}

    model_ports = {
        m: 8181 + idx
        for idx, m in enumerate(m for m in ("qwen4", "inkling", "qwen") if m in resolved_model_engines)
    }

    if "qwen" in resolved_model_engines:
        m_info, q_hot, l_args = _build_qwen_launcher_entry(
            dest_root,
            swarm_data,
            upstream,
            selected_quants,
            resolved_model_engines["qwen"],
            model_ports["qwen"],
            llama_ngl,
            threads,
        )
        models_info["qwen"], lora_hotpool["qwen"], llama_cpp_args["qwen"] = m_info, q_hot, l_args

    if "inkling" in resolved_model_engines:
        m_info, i_hot, l_args, s_args = _build_inkling_launcher_entry(
            dest_root,
            swarm_data,
            upstream,
            selected_quants,
            resolved_model_engines["inkling"],
            model_ports["inkling"],
            llama_ngl,
            threads,
            inkling_jinja_rel,
        )
        models_info["inkling"], lora_hotpool["inkling"] = m_info, i_hot
        llama_cpp_args["inkling"], strata_args["inkling"] = l_args, s_args

    if "qwen4" in resolved_model_engines:
        m_info, q4_hot, l_args, s_args = _build_qwen4_launcher_entry(
            dest_root,
            swarm_data,
            upstream,
            selected_quants,
            resolved_model_engines["qwen4"],
            model_ports["qwen4"],
            llama_ngl,
            threads,
        )
        models_info["qwen4"], lora_hotpool["qwen4"] = m_info, q4_hot
        llama_cpp_args["qwen4"], strata_args["qwen4"] = l_args, s_args

    config_payload = {
        "schema_version": "1.0.0",
        "selected_engine": selected_engine,
        "resolved_model_engines": resolved_model_engines,
        "model": canonical_model,
        "profile": profile,
        "swarm_index_path": swarm_index_rel,
        "server_port": 8181,
        "gateway_port": 8090,
        "models": models_info,
        "lora_hotpool": lora_hotpool,
        "llama_cpp_args": llama_cpp_args,
        "strata_args": strata_args,
    }
    config_path = dest_root / "local_swarm_config.json"
    config_path.write_text(
        json.dumps(config_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    sh_script = """#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_FILE="${SCRIPT_DIR}/local_swarm_config.json"
SWARM_INDEX="${SCRIPT_DIR}/swarm_index.json"

if [[ ! -f "${CONFIG_FILE}" || ! -f "${SWARM_INDEX}" ]]; then
  echo "ERROR: Missing local_swarm_config.json or swarm_index.json in ${SCRIPT_DIR}" >&2
  exit 1
fi

if command -v python3 >/dev/null 2>&1; then
  PY_BIN="python3"
elif command -v python >/dev/null 2>&1; then
  PY_BIN="python"
else
  echo "ERROR: python3 is required to launch the local swarm." >&2
  exit 1
fi

PIDS=()
cleanup() {
  for pid in "${PIDS[@]:-}"; do
    if kill -0 "${pid}" >/dev/null 2>&1; then
      kill "${pid}" >/dev/null 2>&1 || true
      wait "${pid}" >/dev/null 2>&1 || true
    fi
  done
}
trap cleanup EXIT INT TERM

SELECTED_ENGINE="$("${PY_BIN}" -c "import json,sys; print(json.load(open(sys.argv[1]))['selected_engine'])" "${CONFIG_FILE}")"
SERVER_PORT="${SERVER_PORT:-$("${PY_BIN}" -c "import json,sys; print(json.load(open(sys.argv[1]))['server_port'])" "${CONFIG_FILE}")}"
GATEWAY_PORT="${GATEWAY_PORT:-$("${PY_BIN}" -c "import json,sys; print(json.load(open(sys.argv[1]))['gateway_port'])" "${CONFIG_FILE}")}"
PRIMARY_MODEL="$("${PY_BIN}" -c "import json,sys; m=json.load(open(sys.argv[1]))['models']; print('qwen4' if 'qwen4' in m else ('inkling' if 'inkling' in m else next(iter(m))))" "${CONFIG_FILE}")"

if ! "${PY_BIN}" -c "import socket,sys; s=socket.socket(); s.settimeout(0.5); rc=s.connect_ex(('127.0.0.1', int(sys.argv[1]))); s.close(); sys.exit(0 if rc != 0 else 1)" "${SERVER_PORT}"; then
  echo "ERROR: Server port ${SERVER_PORT} is already in use." >&2
  exit 1
fi
if ! "${PY_BIN}" -c "import socket,sys; s=socket.socket(); s.settimeout(0.5); rc=s.connect_ex(('127.0.0.1', int(sys.argv[1]))); s.close(); sys.exit(0 if rc != 0 else 1)" "${GATEWAY_PORT}"; then
  echo "ERROR: Gateway port ${GATEWAY_PORT} is already in use." >&2
  exit 1
fi

if [[ "${SELECTED_ENGINE}" == "strata" ]]; then
  STRATA_BIN_NAME="strata"
  if [[ "${PRIMARY_MODEL}" == "inkling" ]]; then
    STRATA_BIN_NAME="strata-inkling"
  fi
  STRATA_BIN="${SCRIPT_DIR}/integrations/strata/engine/build/${STRATA_BIN_NAME}"
  if [[ ! -x "${STRATA_BIN}" ]]; then
    STRATA_BIN="$(command -v "${STRATA_BIN_NAME}" || true)"
  fi
  if [[ -z "${STRATA_BIN}" || ! -x "${STRATA_BIN}" ]]; then
    echo "ERROR: Strata binary '${STRATA_BIN_NAME}' not found. Re-run installer with --build-strata." >&2
    exit 1
  fi
  SERVE_CFG="${SCRIPT_DIR}/.strata_serve_runtime.json"
  MODEL_REL="$("${PY_BIN}" -c "import json,sys; c=json.load(open(sys.argv[1])); a=c['strata_args'][sys.argv[2]]; i=a.index('--native'); print(a[i+1])" "${CONFIG_FILE}" "${PRIMARY_MODEL}")"
  TOK_DIR="${SCRIPT_DIR}/.strata_tokenizer_${PRIMARY_MODEL}"
  if [[ ! -f "${TOK_DIR}/vocab.json" ]]; then
    mkdir -p "${TOK_DIR}"
    "${STRATA_BIN}" --export-tokenizer "${SCRIPT_DIR}/${MODEL_REL}" "${TOK_DIR}"
  fi
  MTP_DIR=""
  MTP_TOOL="${SCRIPT_DIR}/integrations/strata/terminal/tools/qwen4_mtp_rt.py"
  if [[ "${PRIMARY_MODEL}" == "qwen4" && -f "${MTP_TOOL}" ]]; then
    MTP_DIR="${SCRIPT_DIR}/.strata_mtp_rt_qwen4"
    if [[ ! -f "${MTP_DIR}/dense.txt" ]]; then
      "${PY_BIN}" "${MTP_TOOL}" --gguf "${SCRIPT_DIR}/${MODEL_REL}" --out "${MTP_DIR}" --experts iq4_nl
      DRAFT_VOCAB="${SCRIPT_DIR}/integrations/strata/terminal/data/draft_vocab.bin"
      if [[ -f "${DRAFT_VOCAB}" ]]; then
        cp -f "${DRAFT_VOCAB}" "${MTP_DIR}/draft_vocab.bin"
      fi
    fi
  fi
  "${PY_BIN}" -c "import json,sys; c=json.load(open(sys.argv[1])); m=sys.argv[2]; args=list(c['strata_args'][m][1:]); mtp=sys.argv[5]; args.extend(['--mtp', mtp, '--spec', '3', '--spec-min-p', '0.5'] if mtp else (['--spec', '2'] if m == 'qwen4' and '--spec' not in args else [])); json.dump({'exe': sys.argv[3], 'args': args, 'gpu': [0]}, open(sys.argv[4],'w'), indent=2)" "${CONFIG_FILE}" "${PRIMARY_MODEL}" "${STRATA_BIN}" "${SERVE_CFG}" "${MTP_DIR}"
  PYTHONPATH="${SCRIPT_DIR}/integrations/strata/terminal${PYTHONPATH:+:${PYTHONPATH}}" "${PY_BIN}" -m serve.server --engine strata --config "${SERVE_CFG}" --tokenizer "${TOK_DIR}" --host 127.0.0.1 --port "${SERVER_PORT}" --no-api-key &
  PIDS+=($!)
else
  LLAMA_BIN="${SCRIPT_DIR}/llama.cpp/build/bin/llama-server"
  if [[ ! -x "${LLAMA_BIN}" ]]; then
    LLAMA_BIN="${SCRIPT_DIR}/llama.cpp/build/llama-server"
  fi
  if [[ ! -x "${LLAMA_BIN}" ]]; then
    LLAMA_BIN="$(command -v llama-server || true)"
  fi
  if [[ -z "${LLAMA_BIN}" || ! -x "${LLAMA_BIN}" ]]; then
    echo "ERROR: llama-server binary not found. Re-run installer with --build-llama-cpp." >&2
    exit 1
  fi
  mapfile -t LLAMA_ARGS < <("${PY_BIN}" -c "import json,sys; c=json.load(open(sys.argv[1])); a=list(c['llama_cpp_args'][sys.argv[2]]); a[a.index('--port')+1]=sys.argv[3] if '--port' in a else None; [print(x) for x in a]" "${CONFIG_FILE}" "${PRIMARY_MODEL}" "${SERVER_PORT}")
  # Supports --lora-scaled hot-pool mounting from local_swarm_config.json
  "${LLAMA_BIN}" "${LLAMA_ARGS[@]}" &
  PIDS+=($!)
fi

sleep 1
if ! kill -0 "${PIDS[0]}" >/dev/null 2>&1; then
  echo "ERROR: Backend server exited unexpectedly on port ${SERVER_PORT}." >&2
  exit 1
fi

GW_FLAGS=(--swarm-index "${SWARM_INDEX}" --backend-engine "${SELECTED_ENGINE}" --host 127.0.0.1 --port "${GATEWAY_PORT}")
if [[ "${SELECTED_ENGINE}" == "strata" ]]; then
  GW_FLAGS+=(--lora-scale 0.12)
fi
if [[ "${PRIMARY_MODEL}" == "qwen4" ]]; then
  GW_FLAGS+=(--qwen4-url "http://127.0.0.1:${SERVER_PORT}")
elif [[ "${PRIMARY_MODEL}" == "inkling" ]]; then
  GW_FLAGS+=(--inkling-url "http://127.0.0.1:${SERVER_PORT}")
else
  GW_FLAGS+=(--qwen-url "http://127.0.0.1:${SERVER_PORT}")
fi

PYTHONPATH="${SCRIPT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}" "${PY_BIN}" -m cartridge_forge.cli serve-gateway "${GW_FLAGS[@]}" &
PIDS+=($!)
wait "${PIDS[-1]}"
"""
    sh_path = dest_root / "launch_local_swarm.sh"
    sh_path.write_text(sh_script, encoding="utf-8", newline="\n")
    try:
        os.chmod(sh_path, 0o755)
    except OSError:
        pass

    ps1_script = """[CmdletBinding()]
param(
    [int]$ServerPort = 0,
    [int]$GatewayPort = 0
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ConfigFile = Join-Path $ScriptDir "local_swarm_config.json"
$SwarmIndex = Join-Path $ScriptDir "swarm_index.json"

if (-not (Test-Path $ConfigFile) -or -not (Test-Path $SwarmIndex)) {
    Write-Error "Missing local_swarm_config.json or swarm_index.json in $ScriptDir"
    exit 1
}

$PythonExe = Get-Command python -ErrorAction SilentlyContinue
if (-not $PythonExe) { $PythonExe = Get-Command python3 -ErrorAction SilentlyContinue }
if (-not $PythonExe) {
    Write-Error "Python 3.11+ is required on PATH."
    exit 1
}

$Cfg = Get-Content -Raw -Path $ConfigFile | ConvertFrom-Json
$SelectedEngine = [string]$Cfg.selected_engine
if ($ServerPort -le 0) { $ServerPort = [int]$Cfg.server_port }
if ($GatewayPort -le 0) { $GatewayPort = [int]$Cfg.gateway_port }

$ModelProps = $Cfg.models.PSObject.Properties.Name
$PrimaryModel = if ($ModelProps -contains "qwen4") { "qwen4" } elseif ($ModelProps -contains "inkling") { "inkling" } else { $ModelProps[0] }

foreach ($CheckPort in @($ServerPort, $GatewayPort)) {
    & $PythonExe.Source -c "import socket,sys; s=socket.socket(); s.settimeout(0.5); rc=s.connect_ex(('127.0.0.1', int(sys.argv[1]))); s.close(); sys.exit(0 if rc != 0 else 1)" "$CheckPort"
    if ($LASTEXITCODE -ne 0) {
        Write-Error "Port $CheckPort is already in use on 127.0.0.1."
        exit 1
    }
}

$Procs = @()
try {
    if ($SelectedEngine -eq "strata") {
        $StrataBinName = if ($PrimaryModel -eq "inkling") { "strata-inkling" } else { "strata" }
        $Candidates = @(
            (Join-Path $ScriptDir "integrations\\strata\\engine\\build\\$StrataBinName.exe"),
            (Join-Path $ScriptDir "integrations\\strata\\engine\\build\\Release\\$StrataBinName.exe"),
            (Join-Path $ScriptDir "integrations\\strata\\engine\\build\\$StrataBinName")
        )
        $StrataBin = $Candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
        if (-not $StrataBin) {
            $CmdBin = Get-Command $StrataBinName -ErrorAction SilentlyContinue
            if ($CmdBin) { $StrataBin = $CmdBin.Source }
        }
        if (-not $StrataBin) {
            Write-Error "Strata binary '$StrataBinName' not found. Re-run installer with -BuildStrata."
            exit 1
        }
        $StrataArgs = @($Cfg.strata_args.$PrimaryModel) | Select-Object -Skip 1
        $NativeIdx = [Array]::IndexOf($StrataArgs, "--native")
        $TokDir = Join-Path $ScriptDir ".strata_tokenizer_$PrimaryModel"
        if (($NativeIdx -ge 0) -and (-not (Test-Path (Join-Path $TokDir "vocab.json")))) {
            New-Item -ItemType Directory -Force -Path $TokDir | Out-Null
            $ModelFull = Join-Path $ScriptDir ($StrataArgs[$NativeIdx + 1].Replace("/", "\\"))
            & $StrataBin --export-tokenizer $ModelFull $TokDir
        }
        if (($PrimaryModel -eq "qwen4") -and ($NativeIdx -ge 0)) {
            $MtpTool = Join-Path $ScriptDir "integrations\\strata\\terminal\\tools\\qwen4_mtp_rt.py"
            $MtpDir = Join-Path $ScriptDir ".strata_mtp_rt_qwen4"
            if (Test-Path $MtpTool) {
                if (-not (Test-Path (Join-Path $MtpDir "dense.txt"))) {
                    $ModelFull = Join-Path $ScriptDir ($StrataArgs[$NativeIdx + 1].Replace("/", "\\"))
                    & $PythonExe.Source $MtpTool --gguf $ModelFull --out $MtpDir --experts iq4_nl
                    $DraftVocab = Join-Path $ScriptDir "integrations\\strata\\terminal\\data\\draft_vocab.bin"
                    if (Test-Path $DraftVocab) {
                        Copy-Item -LiteralPath $DraftVocab -Destination (Join-Path $MtpDir "draft_vocab.bin") -Force
                    }
                }
                if (Test-Path (Join-Path $MtpDir "dense.txt")) {
                    $StrataArgs += @("--mtp", $MtpDir, "--spec", "3", "--spec-min-p", "0.5")
                }
            } elseif ($StrataArgs -notcontains "--spec") {
                $StrataArgs += @("--spec", "2")
            }
        }
        $ServeCfgPath = Join-Path $ScriptDir ".strata_serve_runtime.json"
        $ServeJson = @{ exe = $StrataBin; args = $StrataArgs; gpu = @(0) } | ConvertTo-Json -Depth 5
        [System.IO.File]::WriteAllText($ServeCfgPath, $ServeJson, (New-Object System.Text.UTF8Encoding($false)))
        $env:PYTHONPATH = "$(Join-Path $ScriptDir 'integrations\\strata\\terminal');$($env:PYTHONPATH)"
        $SrvProc = Start-Process -FilePath $PythonExe.Source -ArgumentList @("-m", "serve.server", "--engine", "strata", "--config", $ServeCfgPath, "--tokenizer", $TokDir, "--host", "127.0.0.1", "--port", "$ServerPort", "--no-api-key") -WorkingDirectory $ScriptDir -PassThru
        $Procs += $SrvProc
    } else {
        $Candidates = @(
            (Join-Path $ScriptDir "llama.cpp\\build\\bin\\Release\\llama-server.exe"),
            (Join-Path $ScriptDir "llama.cpp\\build\\bin\\llama-server.exe"),
            (Join-Path $ScriptDir "llama.cpp\\build\\llama-server.exe"),
            (Join-Path $ScriptDir "llama.cpp\\build\\bin\\llama-server")
        )
        $LlamaBin = $Candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
        if (-not $LlamaBin) {
            $CmdBin = Get-Command llama-server -ErrorAction SilentlyContinue
            if ($CmdBin) { $LlamaBin = $CmdBin.Source }
        }
        if (-not $LlamaBin) {
            Write-Error "llama-server binary not found. Re-run installer with -BuildLlamaCpp."
            exit 1
        }
        # Supports --lora-scaled hot-pool mounting from local_swarm_config.json
        $LlamaArgs = [string[]]@($Cfg.llama_cpp_args.$PrimaryModel)
        $PortIdx = [Array]::IndexOf($LlamaArgs, "--port")
        if ($PortIdx -ge 0 -and ($PortIdx + 1) -lt $LlamaArgs.Length) {
            $LlamaArgs[$PortIdx + 1] = "$ServerPort"
        }
        $SrvProc = Start-Process -FilePath $LlamaBin -ArgumentList $LlamaArgs -WorkingDirectory $ScriptDir -PassThru
        $Procs += $SrvProc
    }

    Start-Sleep -Seconds 1
    if ($Procs[0].HasExited) {
        Write-Error "Backend server exited unexpectedly on port $ServerPort."
        exit 1
    }

    $GwArgs = @("-m", "cartridge_forge.cli", "serve-gateway", "--swarm-index", $SwarmIndex, "--backend-engine", $SelectedEngine, "--host", "127.0.0.1", "--port", "$GatewayPort")
    if ($SelectedEngine -eq "strata") {
        $GwArgs += @("--lora-scale", "0.12")
    }
    if ($PrimaryModel -eq "qwen4") {
        $GwArgs += @("--qwen4-url", "http://127.0.0.1:$ServerPort")
    } elseif ($PrimaryModel -eq "inkling") {
        $GwArgs += @("--inkling-url", "http://127.0.0.1:$ServerPort")
    } else {
        $GwArgs += @("--qwen-url", "http://127.0.0.1:$ServerPort")
    }

    $env:PYTHONPATH = "$(Join-Path $ScriptDir 'src');$($env:PYTHONPATH)"
    & $PythonExe.Source @GwArgs
    exit $LASTEXITCODE
}
finally {
    foreach ($p in $Procs) {
        if ($p -and -not $p.HasExited) {
            Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
        }
    }
}
"""
    ps1_path = dest_root / "launch_local_swarm.ps1"
    ps1_path.write_text(ps1_script, encoding="utf-8", newline="\n")

    launch_scripts: dict[str, str] = {
        "ps1": ps1_path.relative_to(dest_root).as_posix(),
        "sh": sh_path.relative_to(dest_root).as_posix(),
    }

    if with_mlx and canonical_model == "qwen4":
        launch_scripts["omlx_proxy_sh"] = _write_omlx_proxy_launcher(dest_root)

    return {
        "local_swarm_config_path": config_path.relative_to(dest_root).as_posix(),
        "launch_scripts": launch_scripts,
    }


def _build_mlx_plan(
    install_path: Path,
    cfg: dict[str, Any],
    *,
    model_selection: str = "both",
    mlx_only: bool = False,
    python_version: str | None = None,
) -> dict[str, Any]:
    mlx_cfg = cfg.get("ecosystem_plugins", {}).get("mlx", {})
    repo_url = str(mlx_cfg.get("repo_url") or MLX_REPO_URL)
    target_subdir = str(mlx_cfg.get("target_subdir") or "integrations/mlx")
    target_dir = install_path / target_subdir
    adapters_dir = target_dir / "adapters"
    canonical_model = _normalize_model_selection(model_selection)
    if canonical_model == "qwen4":
        py_ver = python_version or f"{sys.version_info.major}.{sys.version_info.minor}"
        try:
            wheel_url = omlx_wheel_url_for_python(py_ver)
        except ValueError:
            wheel_url = omlx_wheel_url_for_python("3.12")
        omlx_ver = str(mlx_cfg.get("omlx_version") or OMLX_VERSION)
        q4_omlx_model = str(mlx_cfg.get("omlx_qwen4_model") or MLX_QWEN4_MODEL)
        proxy_script = str(mlx_cfg.get("proxy_script") or "scripts/omlx_qwen4_proxy.py")
        ctx_len = int(mlx_cfg.get("qwen4_context_length") or 262144)
        tq_bits = int(mlx_cfg.get("turboquant_kv_bits") or 4)
        return {
            "experimental": True,
            "opt_in": True,
            "mlx_only": bool(mlx_only),
            "repo_url": repo_url,
            "target_dir": target_dir.as_posix(),
            "mlx_adapters_dir": adapters_dir.as_posix(),
            "omlx_model": q4_omlx_model,
            "local_model_id": MLX_QWEN4_LOCAL_MODEL_ID,
            "omlx_version": omlx_ver,
            "omlx_wheel_url": wheel_url,
            "context_length": ctx_len,
            "qwen4_ple_ssd_offload": bool(mlx_cfg.get("qwen4_ple_ssd_offload", True)),
            "turboquant_kv_enabled": bool(mlx_cfg.get("turboquant_kv_enabled", True)),
            "turboquant_kv_scheme": "turboquant",
            "turboquant_kv_bits": tq_bits,
            "turboquant_skip_last": True,
            "mtp_enabled": bool(mlx_cfg.get("mtp_enabled", True)),
            "proxy_script": proxy_script,
            "server_command": "omlx",
            "ctl_command": str(mlx_cfg.get("ctl_command") or "mlx-ctl"),
            "env": {
                "MLX_HOME": target_dir.as_posix(),
                "M5_MLX_QWEN4_MTP": "1",
            },
            "planned_actions": [
                f"install oMLX {omlx_ver} wheel -> {wheel_url}",
                f"prepare {q4_omlx_model} (context={ctx_len}, PLE SSD offload, {tq_bits}-bit TurboQuant KV, MTP)",
                f"clone {repo_url} -> {target_subdir}",
                f"convert Super-Mini & Hot-Pool GGUF LoRAs -> {target_subdir}/adapters/*/adapters.safetensors",
                f"wire macOS proxy entrypoint -> {proxy_script}",
            ],
        }
    return {
        "experimental": True,
        "opt_in": True,
        "repo_url": repo_url,
        "target_dir": target_dir.as_posix(),
        "mlx_adapters_dir": adapters_dir.as_posix(),
        "omlx_model": str(mlx_cfg.get("omlx_model") or MLX_OMLX_MODEL),
        "server_command": str(mlx_cfg.get("server_command") or "mlx-server"),
        "ctl_command": str(mlx_cfg.get("ctl_command") or "mlx-ctl"),
        "env": {
            "MLX_HOME": target_dir.as_posix(),
        },
        "planned_actions": [
            f"clone {repo_url} -> {target_subdir}",
            f"convert Super-Mini & Hot-Pool GGUF LoRAs -> {target_subdir}/adapters/*/adapters.safetensors",
        ],
    }


def _clone_external_repo(repo_url: str, target_dir: Path) -> Path:
    if (target_dir / ".git").exists():
        return target_dir
    if not shutil.which("git"):
        raise InstallerError("'git' is required to clone external MLX integration.")
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", repo_url, str(target_dir)],
            check=True,
            timeout=600,
        )
    except subprocess.SubprocessError as exc:
        raise InstallerError(f"Failed cloning {repo_url}: {exc}") from exc
    return target_dir


def _setup_mlx_integration(
    dest_root: Path,
    cfg: dict[str, Any],
    *,
    model_selection: str = "both",
    mlx_only: bool = False,
    mlx_clone_fn: Callable[[str, Path], Path] | None = None,
) -> dict[str, Any]:
    from cartridge_forge.backends.base import BackendPluginError
    from cartridge_forge.backends.mlx_plugin import convert_gguf_lora_to_mlx_safetensors
    from cartridge_forge.gguf_lora_trainer import GGUFLoRATrainerError, GGUFReader

    plan = _build_mlx_plan(
        dest_root,
        cfg,
        model_selection=model_selection,
        mlx_only=mlx_only,
    )
    repo_url = plan["repo_url"]
    target_dir = (dest_root / "integrations" / "mlx").resolve()
    cloner = mlx_clone_fn or _clone_external_repo
    try:
        cloner(repo_url, target_dir)
    except InstallerError:
        raise
    except Exception as exc:
        raise InstallerError(f"MLX integration clone failed: {exc}") from exc

    if _normalize_model_selection(model_selection) == "qwen4":
        src_proxy = _REPO_ROOT / "scripts" / "omlx_qwen4_proxy.py"
        dst_proxy = dest_root / "scripts" / "omlx_qwen4_proxy.py"
        if src_proxy.is_file() and src_proxy.resolve() != dst_proxy.resolve():
            dst_proxy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_proxy, dst_proxy)

    adapters_root = target_dir / "adapters"
    adapters_root.mkdir(parents=True, exist_ok=True)

    candidate_dirs = [
        dest_root / "super_mini_adapters",
        dest_root / "super_mini",
        dest_root / "hotpool_loras",
    ]
    converted_adapters: list[dict[str, Any]] = []
    seen_stems: set[str] = set()
    for c_dir in candidate_dirs:
        if not c_dir.is_dir():
            continue
        for gguf_file in sorted(c_dir.rglob("*.gguf")):
            try:
                with GGUFReader(gguf_file) as reader:
                    has_lora = any(name.endswith(".lora_a") for name in reader.tensors)
                if not has_lora:
                    continue
            except GGUFLoRATrainerError:
                continue
            stem = gguf_file.stem
            if stem in seen_stems:
                continue
            seen_stems.add(stem)
            try:
                conv = convert_gguf_lora_to_mlx_safetensors(gguf_file, adapters_root / stem)
            except BackendPluginError as exc:
                raise InstallerError(
                    f"Failed converting '{gguf_file.name}' to MLX safetensors: {exc}"
                ) from exc
            converted_adapters.append(conv)

    return {
        **plan,
        "target_dir": target_dir.as_posix(),
        "mlx_adapters_dir": adapters_root.as_posix(),
        "env": {**plan.get("env", {}), "MLX_HOME": target_dir.as_posix()},
        "converted_adapters": converted_adapters,
    }


def _resolve_selected_quants(
    canonical_model: str,
    quant: str | None,
    qwen_quant: str | None,
    inkling_quant: str | None,
    qwen4_quant: str | None,
) -> dict[str, str]:
    eff_qwen_q = qwen_quant if qwen_quant is not None else quant
    eff_inkling_q = inkling_quant if inkling_quant is not None else quant
    eff_qwen4_q = qwen4_quant if qwen4_quant is not None else quant
    selected_quants: dict[str, str] = {}
    if canonical_model in {"both", "all", "qwen"}:
        selected_quants["qwen"] = resolve_model_quant("qwen", eff_qwen_q)[0]
    if canonical_model in {"both", "all", "inkling"}:
        selected_quants["inkling"] = resolve_model_quant("inkling", eff_inkling_q)[0]
    if canonical_model in {"all", "qwen4"}:
        selected_quants["qwen4"] = resolve_model_quant("qwen4", eff_qwen4_q)[0]
    return selected_quants


def _resolve_vllm_target(canonical_model: str) -> str:
    return {
        "inkling": "inkling-2-mini",
        "qwen4": "qwen4-35b-a3b",
    }.get(canonical_model, "qwen3.8-27b")


def _is_macos_arm64_hw(hw_detected: dict[str, Any]) -> bool:
    if str(hw_detected.get("isa_profile") or "").lower() == "arm64_metal":
        return True
    return (
        str(hw_detected.get("os") or "").lower() == "darwin"
        and str(hw_detected.get("machine") or "").lower() == "arm64"
    )


def _download_and_extract_plan(
    dest_root: Path,
    planned_downloads: list[dict[str, str]],
    download_fn: Callable[[str, str, str, Path], Path] | None,
) -> tuple[list[str], int]:
    fetcher = download_fn or _default_hf_download
    downloaded_rel: list[str] = []
    archive_paths: list[Path] = []
    for item in planned_downloads:
        target_file = dest_root / item["dest_rel"]
        try:
            fetched = fetcher(item["repo_id"], item["repo_type"], item["filename"], target_file)
        except InstallerError:
            raise
        except Exception as exc:
            raise InstallerError(
                f"Download failed for {item['repo_id']}/{item['filename']}: {exc}"
            ) from exc
        if not Path(fetched).is_file():
            raise InstallerError(f"Downloaded file missing at {Path(fetched).as_posix()}")
        downloaded_rel.append(item["dest_rel"])
        if item["filename"].endswith(".tar.gz"):
            archive_paths.append(Path(fetched))

    extracted_count = 0
    for arch_path in archive_paths:
        extracted_count += len(extract_tar_safely(arch_path, dest_root))
    return downloaded_rel, extracted_count


def _maybe_patch_inkling_template(
    dest_root: Path,
    cfg: dict[str, Any],
    canonical_model: str,
    selected_quants: dict[str, str],
) -> str | None:
    if canonical_model not in {"both", "all", "inkling"}:
        return None
    _i_q, _i_repo, _i_shards = resolve_model_quant("inkling", selected_quants.get("inkling"))
    inkling_cfg = cfg["upstream_models"]["inkling-2-mini"]
    inkling_fname = (
        inkling_cfg["filename"]
        if _i_q == INKLING_DEFAULT_QUANT
        else PurePosixPath(_i_shards[0]).name
    )
    inkling_gguf_path = dest_root / f"{inkling_cfg['target_subdir']}/{inkling_fname}"
    bundled_tpl_path = dest_root / "inkling_cured.jinja"
    output_tpl_path = dest_root / "models" / "inkling-2-mini" / "inkling_cured.jinja"
    patch_inkling_template_from_install(inkling_gguf_path, bundled_tpl_path, output_tpl_path)
    return output_tpl_path.relative_to(dest_root).as_posix()


def _build_strata_for_install(
    dest_root: Path,
    target_strata_dir: Path,
    strata_plan: dict[str, Any],
    strata_clone_fn: Callable[[str, str, Path], Path] | None,
    strata_build_fn: Callable[[Path, list[str], list[str]], Path] | None,
) -> tuple[str, dict[str, Any]]:
    cloner = strata_clone_fn or _clone_pinned_repo
    try:
        cloner(strata_plan["repo_url"], strata_plan["commit"], target_strata_dir)
    except InstallerError:
        raise
    except Exception as exc:
        raise InstallerError(f"Strata clone failed: {exc}") from exc
    try:
        strata_overlay_res = apply_strata_lora_overlay(target_strata_dir)
    except StrataOverlayError as exc:
        raise InstallerError(f"Strata LoRA overlay failed: {exc}") from exc
    builder = strata_build_fn or _build_pinned_strata
    try:
        built_strata = builder(
            target_strata_dir,
            list(strata_plan["cmake_flags"]),
            list(strata_plan["targets"]),
        )
    except InstallerError:
        raise
    except Exception as exc:
        raise InstallerError(f"Strata build failed: {exc}") from exc
    build_dir = (
        built_strata.relative_to(dest_root).as_posix()
        if built_strata.is_relative_to(dest_root)
        else built_strata.name
    )
    return build_dir, strata_overlay_res


def _maybe_build_engines(
    dest_root: Path,
    cfg: dict[str, Any],
    selected_engine: str,
    strata_plan: dict[str, Any],
    cmake_flags: list[str],
    *,
    eff_build_llama_cpp: bool,
    strata_build_requested: bool,
    llama_cpp_dir: str | Path | None,
    strata_dir: str | Path | None,
    strata_clone_fn: Callable[[str, str, Path], Path] | None,
    strata_build_fn: Callable[[Path, list[str], list[str]], Path] | None,
) -> tuple[str | None, Path, str | None, dict[str, Any] | None]:
    llama_pin = cfg["llama_cpp_pin"]
    llama_build_dir: str | None = None
    if eff_build_llama_cpp:
        target_llama_dir = Path(llama_cpp_dir).resolve() if llama_cpp_dir else (dest_root / "llama.cpp")
        built = _build_pinned_llama_cpp(
            target_llama_dir,
            cmake_flags,
            repo_url=llama_pin["repo_url"],
            commit=llama_pin["commit"],
        )
        llama_build_dir = built.relative_to(dest_root).as_posix() if built.is_relative_to(dest_root) else built.name

    strata_cfg = cfg.get("ecosystem_plugins", {}).get("strata", {})
    strata_subdir = str(strata_cfg.get("target_subdir") or "integrations/strata")
    target_strata_dir = Path(strata_dir).resolve() if strata_dir else (dest_root / strata_subdir)
    strata_build_dir: str | None = None
    strata_overlay_res: dict[str, Any] | None = None

    if strata_build_requested:
        strata_build_dir, strata_overlay_res = _build_strata_for_install(
            dest_root,
            target_strata_dir,
            strata_plan,
            strata_clone_fn,
            strata_build_fn,
        )
    elif selected_engine == "strata" and target_strata_dir.is_dir():
        try:
            strata_overlay_res = apply_strata_lora_overlay(target_strata_dir)
        except StrataOverlayError as exc:
            raise InstallerError(f"Strata LoRA overlay failed: {exc}") from exc

    return llama_build_dir, target_strata_dir, strata_build_dir, strata_overlay_res


def _build_dry_run_payload(
    *,
    install_path_arg: Path,
    profile: str,
    canonical_model: str,
    selected_engine: str,
    resolved_model_engines: dict[str, str],
    selected_quants: dict[str, str],
    selected_lang_packs: list[str],
    include_homelab: bool,
    eff_with_mlx: bool,
    mlx_only: bool,
    skip_qwen4_gguf: bool,
    cfg: dict[str, Any],
    hw_detected: dict[str, Any],
    cmake_flags: list[str],
    eff_build_llama_cpp: bool,
    strata_plan: dict[str, Any],
    vllm_spec: dict[str, Any] | None,
    planned_downloads: list[dict[str, str]],
) -> dict[str, Any]:
    llama_pin = cfg["llama_cpp_pin"]
    mlx_plan = (
        _build_mlx_plan(
            install_path_arg,
            cfg,
            model_selection=canonical_model,
            mlx_only=bool(mlx_only),
        )
        if eff_with_mlx
        else None
    )
    return {
        "status": "DRY_RUN",
        "install_dir": install_path_arg.as_posix(),
        "profile": profile,
        "model": canonical_model,
        "selected_engine": selected_engine,
        "resolved_model_engines": resolved_model_engines,
        "selected_quants": selected_quants,
        "selected_lang_packs": selected_lang_packs,
        "qwen4_quant": selected_quants.get("qwen4"),
        "include_homelab": bool(include_homelab),
        "mlx_enabled": bool(eff_with_mlx),
        "mlx_only": bool(mlx_only),
        "skip_qwen4_gguf": bool(skip_qwen4_gguf),
        "mlx_plugin": mlx_plan,
        "hardware_profile": hw_detected,
        "llama_cpp": {
            "repo_url": llama_pin["repo_url"],
            "commit": llama_pin["commit"],
            "cmake_flags": cmake_flags,
            "build_requested": eff_build_llama_cpp,
        },
        "strata": strata_plan,
        "vllm_launch_spec": vllm_spec,
        "planned_downloads": planned_downloads,
        "planned_archives": [
            item["filename"] for item in planned_downloads if item["filename"].endswith(".tar.gz")
        ],
    }


def run_install(
    install_dir: str | Path = ".",
    *,
    profile: str = "basic",
    model: str = "both",
    quant: str | None = None,
    qwen_quant: str | None = None,
    inkling_quant: str | None = None,
    qwen4_quant: str | None = None,
    engine: str = "auto",
    lang_pack: str = "none",
    include_homelab: bool = False,
    dry_run: bool = False,
    build_llama_cpp: bool = False,
    build_strata: bool = False,
    build_engine: bool = False,
    with_mlx: bool = False,
    mlx_only: bool = False,
    download_fn: Callable[[str, str, str, Path], Path] | None = None,
    mlx_clone_fn: Callable[[str, Path], Path] | None = None,
    strata_clone_fn: Callable[[str, str, Path], Path] | None = None,
    strata_build_fn: Callable[[Path, list[str], list[str]], Path] | None = None,
    hw_profile: dict[str, Any] | None = None,
    configs_dir: str | Path | None = None,
    llama_cpp_dir: str | Path | None = None,
    strata_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Execute or dry-run the universal cross-platform installer (AD-9 / AD-39 / M1..M3)."""
    if profile not in INSTALL_PROFILES:
        raise ValueError(f"Unsupported install profile '{profile}'. Choose from {INSTALL_PROFILES}.")
    canonical_model = _normalize_model_selection(model)
    resolved_lang_packs = resolve_lang_packs(lang_pack)
    selected_quants = _resolve_selected_quants(
        canonical_model, quant, qwen_quant, inkling_quant, qwen4_quant
    )

    cfg_path = Path(configs_dir) / "hardware_profiles.json" if configs_dir else _DEFAULT_HW_PROFILES_PATH
    cfg = load_hardware_profiles_config(cfg_path)
    hw_detected = hw_profile if hw_profile is not None else detect_hardware_profile()

    selected_engine, resolved_model_engines = resolve_install_engine(engine, canonical_model, hw_detected)
    strata_build_requested = bool(build_strata) or (bool(build_engine) and selected_engine == "strata")
    eff_build_llama_cpp = bool(build_llama_cpp) or (bool(build_engine) and selected_engine == "llama-cpp")

    cmake_flags = resolve_llama_cmake_flags(hw_detected)
    vllm_target = _resolve_vllm_target(canonical_model)
    vllm_spec = resolve_vllm_launch_spec(hw_detected, vllm_target) if hw_detected.get("vllm_ready") else None

    eff_with_mlx = bool(with_mlx or mlx_only)
    skip_qwen4_gguf = bool(
        mlx_only or (eff_with_mlx and canonical_model == "qwen4" and _is_macos_arm64_hw(hw_detected))
    )

    planned_downloads = _build_download_plan(
        cfg,
        include_homelab=bool(include_homelab),
        install_profile=profile,
        model_selection=canonical_model,
        qwen_quant=selected_quants.get("qwen"),
        inkling_quant=selected_quants.get("inkling"),
        qwen4_quant=selected_quants.get("qwen4"),
        skip_qwen4_gguf=skip_qwen4_gguf,
        lang_packs=resolved_lang_packs,
    )

    install_path_arg = Path(install_dir)
    strata_plan = _build_strata_plan(
        install_path_arg,
        cfg,
        hw_detected,
        resolved_model_engines,
        build_requested=strata_build_requested,
    )
    if dry_run:
        return _build_dry_run_payload(
            install_path_arg=install_path_arg,
            profile=profile,
            canonical_model=canonical_model,
            selected_engine=selected_engine,
            resolved_model_engines=resolved_model_engines,
            selected_quants=selected_quants,
            selected_lang_packs=list(resolved_lang_packs),
            include_homelab=include_homelab,
            eff_with_mlx=eff_with_mlx,
            mlx_only=mlx_only,
            skip_qwen4_gguf=skip_qwen4_gguf,
            cfg=cfg,
            hw_detected=hw_detected,
            cmake_flags=cmake_flags,
            eff_build_llama_cpp=eff_build_llama_cpp,
            strata_plan=strata_plan,
            vllm_spec=vllm_spec,
            planned_downloads=planned_downloads,
        )

    dest_root = install_path_arg.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    downloaded_rel, extracted_count = _download_and_extract_plan(dest_root, planned_downloads, download_fn)
    swarm_index_path = rewrite_swarm_index_paths(dest_root / "swarm_index.json", dest_root)
    output_tpl_rel = _maybe_patch_inkling_template(dest_root, cfg, canonical_model, selected_quants)

    llama_build_dir, target_strata_dir, strata_build_dir, strata_overlay_res = _maybe_build_engines(
        dest_root,
        cfg,
        selected_engine,
        strata_plan,
        cmake_flags,
        eff_build_llama_cpp=eff_build_llama_cpp,
        strata_build_requested=strata_build_requested,
        llama_cpp_dir=llama_cpp_dir,
        strata_dir=strata_dir,
        strata_clone_fn=strata_clone_fn,
        strata_build_fn=strata_build_fn,
    )

    mlx_result = (
        _setup_mlx_integration(
            dest_root,
            cfg,
            model_selection=canonical_model,
            mlx_only=bool(mlx_only),
            mlx_clone_fn=mlx_clone_fn,
        )
        if eff_with_mlx
        else None
    )

    launcher_meta = _emit_local_swarm_launchers(
        dest_root,
        profile=profile,
        canonical_model=canonical_model,
        selected_engine=selected_engine,
        resolved_model_engines=resolved_model_engines,
        swarm_index_path=swarm_index_path,
        hw_profile=hw_detected,
        cfg=cfg,
        selected_quants=selected_quants,
        inkling_jinja_rel=output_tpl_rel,
        with_mlx=eff_with_mlx,
        mlx_only=bool(mlx_only),
    )

    llama_pin = cfg["llama_cpp_pin"]
    return {
        "status": "INSTALLED",
        "install_dir": install_path_arg.as_posix(),
        "profile": profile,
        "model": canonical_model,
        "selected_engine": selected_engine,
        "resolved_model_engines": resolved_model_engines,
        "selected_quants": selected_quants,
        "selected_lang_packs": list(resolved_lang_packs),
        "qwen4_quant": selected_quants.get("qwen4"),
        "include_homelab": bool(include_homelab),
        "mlx_enabled": bool(eff_with_mlx),
        "mlx_only": bool(mlx_only),
        "skip_qwen4_gguf": bool(skip_qwen4_gguf),
        "mlx_plugin": mlx_result,
        "hardware_profile": hw_detected,
        "llama_cpp": {
            "repo_url": llama_pin["repo_url"],
            "commit": llama_pin["commit"],
            "cmake_flags": cmake_flags,
            "build_dir": llama_build_dir,
        },
        "strata": {
            **strata_plan,
            "target_dir": (
                target_strata_dir.relative_to(dest_root).as_posix()
                if target_strata_dir.is_relative_to(dest_root)
                else target_strata_dir.name
            ),
            "build_dir": strata_build_dir,
            "overlay_result": strata_overlay_res,
        },
        "vllm_launch_spec": vllm_spec,
        "downloaded_files": downloaded_rel,
        "extracted_files_count": extracted_count,
        "swarm_index_path": swarm_index_path.relative_to(dest_root).as_posix(),
        "inkling_jinja_path": output_tpl_rel,
        **launcher_meta,
    }


__all__ = [
    "HF_DATASET_REPO",
    "INKLING_DEFAULT_QUANT",
    "INKLING_DSPARK_FILE",
    "INKLING_GGUF_FILE",
    "INKLING_GGUF_REPO",
    "INKLING_QUANT_CATALOG",
    "INSTALL_ENGINES",
    "INSTALL_LANG_PACKS",
    "INSTALL_MODELS",
    "INSTALL_PROFILES",
    "LANG_PACK_CATALOG",
    "InstallerError",
    "LLAMA_CPP_COMMIT",
    "LLAMA_CPP_REPO_URL",
    "MLX_OMLX_MODEL",
    "MLX_QWEN4_LOCAL_MODEL_ID",
    "MLX_QWEN4_MODEL",
    "MLX_REPO_URL",
    "MODEL_QUANT_CATALOGS",
    "OMLX_VERSION",
    "OMLX_WHEEL_VERSION",
    "QWEN_DEFAULT_QUANT",
    "QWEN_GGUF_FILE",
    "QWEN_GGUF_REPO",
    "QWEN_QUANT_CATALOG",
    "QWEN4_DEFAULT_QUANT",
    "QWEN4_GGUF_REPO",
    "QWEN4_GGUF_SHARDS",
    "QWEN4_QUANT_CATALOG",
    "STRATA_COMMIT",
    "STRATA_REPO_URL",
    "detect_hardware_profile",
    "extract_tar_safely",
    "load_hardware_profiles_config",
    "omlx_wheel_url_for_python",
    "patch_inkling_template_from_install",
    "resolve_install_engine",
    "resolve_lang_packs",
    "resolve_llama_cmake_flags",
    "resolve_model_quant",
    "resolve_qwen4_quant_shards",
    "resolve_vllm_launch_spec",
    "rewrite_swarm_index_paths",
    "run_install",
]
