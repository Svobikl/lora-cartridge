"""Cross-platform OS/CPU/GPU hardware probe, build-flag resolver, and safe HF installer (AD-9 / M1..M2)."""

from __future__ import annotations

import ctypes
import json
import os
import platform
import re
import shutil
import subprocess
import tarfile
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterable

from cartridge_forge.gguf_lora_trainer import GGUFLoRATrainerError, GGUFReader
from cartridge_forge.inkling_tool_cure import InklingCureError, build_inkling_jinja_patch

LLAMA_CPP_REPO_URL = "https://github.com/ggml-org/llama.cpp.git"
LLAMA_CPP_COMMIT = "72a780e6a6b5e64aee96379f67765760003d7948"

QWEN_GGUF_REPO = "UkisAI/Swift-1.5-Qwen3.8-27B-GSQ-RCO-GGUF"
QWEN_GGUF_FILE = "Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf"

INKLING_GGUF_REPO = "ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF"
INKLING_GGUF_FILE = "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
INKLING_DSPARK_FILE = "dspark-Inkling-2-Mini-Q8_0.gguf"

QWEN4_GGUF_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
QWEN_DEFAULT_QUANT = "IQ3_XXS-mtp"
INKLING_DEFAULT_QUANT = "IQ3_S"
QWEN4_DEFAULT_QUANT = "UD-IQ3_S"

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
    "UD-IQ3_S": {
        "recommended": True,
        "repo_id": QWEN4_GGUF_REPO,
        "size_gib": 27.76,
        "vram_note": "Recommended default — fits 16 GB VRAM + Q8_0 KV cache (MoE offload)",
        "shards": (
            "UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf",
            "UD-IQ3_S/Qwen4-35B-A3B-UD-IQ3_S-00002-of-00002.gguf",
        ),
    },
    "UD-IQ4_XS": {
        "recommended": False,
        "repo_id": QWEN4_GGUF_REPO,
        "size_gib": 29.84,
        "vram_note": "4-bit dynamic IQ4_XS (24 GB+ VRAM or hybrid CPU/GPU)",
        "shards": (
            "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
            "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
        ),
    },
    "UD-Q4_K_M": {
        "recommended": False,
        "repo_id": QWEN4_GGUF_REPO,
        "size_gib": 32.77,
        "vram_note": "4-bit standard Q4_K_M (24–32 GB VRAM or CPU/RAM)",
        "shards": (
            "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
            "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
        ),
    },
    "UD-Q4_K_XL": {
        "recommended": False,
        "repo_id": QWEN4_GGUF_REPO,
        "size_gib": 33.75,
        "vram_note": "4-bit Unsloth Dynamic XL (32–48 GB VRAM or CPU/RAM)",
        "shards": (
            "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
            "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
        ),
    },
    "UD-Q6_K_XL": {
        "recommended": False,
        "repo_id": QWEN4_GGUF_REPO,
        "size_gib": 48.63,
        "vram_note": "6-bit Unsloth Dynamic XL (48–64 GB VRAM/unified memory)",
        "shards": (
            "UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf",
            "UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf",
        ),
    },
    "Q8_0": {
        "recommended": False,
        "repo_id": QWEN4_GGUF_REPO,
        "size_gib": 55.87,
        "vram_note": "8-bit near-lossless (64 GB+ VRAM/unified memory or server RAM)",
        "shards": (
            "Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf",
            "Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf",
        ),
    },
    "BF16": {
        "recommended": False,
        "repo_id": QWEN4_GGUF_REPO,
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
        "default": "UD-IQ3_S",
        "3bit": "UD-IQ3_S",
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
    "Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf",
    "Qwen4-35B-A3B-UD-IQ3_S-00002-of-00002.gguf",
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
        data["qwen4_gguf"] = _rewrite_portable_path(
            data["qwen4_gguf"], rel_set, by_name, fallback_prefix="models/qwen4-35b-a3b"
        )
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
INSTALL_MODELS = ("both", "all", "inkling", "qwen", "qwen4")
_MODEL_ALIASES: dict[str, str] = {"qwen4-35b-a3b": "qwen4"}


def _normalize_model_selection(model_selection: str) -> str:
    canonical = _MODEL_ALIASES.get(model_selection, model_selection)
    if canonical not in INSTALL_MODELS:
        raise ValueError(f"Unsupported model selection '{model_selection}'. Choose from {INSTALL_MODELS}.")
    return canonical


def _build_download_plan(
    cfg: dict[str, Any],
    include_homelab: bool,
    install_profile: str = "basic",
    model_selection: str = "both",
    qwen_quant: str | None = None,
    inkling_quant: str | None = None,
    qwen4_quant: str | None = None,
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
    qwen4_only = canonical_model == "qwen4"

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
        resolved_q, q_repo, q_shards = resolve_model_quant("qwen", qwen_quant)
        if resolved_q == QWEN_DEFAULT_QUANT:
            _append_item(
                qwen["repo_id"],
                "model",
                qwen["filename"],
                f"{qwen['target_subdir']}/{PurePosixPath(qwen['filename']).name}",
            )
        else:
            for shard_fname in q_shards:
                _append_item(
                    q_repo,
                    "model",
                    shard_fname,
                    f"{qwen['target_subdir']}/{PurePosixPath(shard_fname).name}",
                )
    if want_qwen4:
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
            _append_item(
                q4_repo,
                "model",
                shard_fname,
                f"{qwen4['target_subdir']}/{PurePosixPath(shard_fname).name}",
            )
    if want_inkling:
        resolved_i, i_repo, i_shards = resolve_model_quant("inkling", inkling_quant)
        if resolved_i == INKLING_DEFAULT_QUANT:
            _append_item(
                inkling["repo_id"],
                "model",
                inkling["filename"],
                f"{inkling['target_subdir']}/{PurePosixPath(inkling['filename']).name}",
            )
        else:
            for shard_fname in i_shards:
                _append_item(
                    i_repo,
                    "model",
                    shard_fname,
                    f"{inkling['target_subdir']}/{PurePosixPath(shard_fname).name}",
                )
        _append_item(
            inkling["repo_id"],
            "model",
            inkling["draft_filename"],
            f"{inkling['target_subdir']}/{PurePosixPath(inkling['draft_filename']).name}",
        )

    ds_repo_id = ds_repo["repo_id"]
    ds_repo_type = ds_repo.get("repo_type", "dataset")

    if qwen4_only:
        for fname in ds_repo.get("qwen4_files", ["swarm_index_qwen4.json"]):
            dest_rel = "swarm_index.json" if fname == "swarm_index_qwen4.json" else fname
            _append_item(ds_repo_id, ds_repo_type, fname, dest_rel)

        for arch in ds_repo.get(
            "archives_qwen4_commercial",
            ["super_mini_qwen4.tar.gz", "loras_qwen4_124.tar.gz", "cartridges_commercial_245.tar.gz"],
        ):
            _append_item(ds_repo_id, ds_repo_type, arch, f"downloads/{arch}")

        if install_profile == "scientific_full":
            for arch in ds_repo.get(
                "archives_qwen4_scientific_expansion",
                ["loras_qwen4_science_expansion.tar.gz", "science_ultraterminals_expansion.tar.gz"],
            ):
                _append_item(ds_repo_id, ds_repo_type, arch, f"downloads/{arch}")
    else:
        for fname in ds_repo.get("files", []):
            if fname == "inkling_cured.jinja" and not want_inkling:
                continue
            _append_item(ds_repo_id, ds_repo_type, fname, fname)

        for arch in ds_repo.get("archives_commercial", []):
            if arch.startswith("loras_qwen35_") and not want_qwen:
                continue
            if arch.startswith("loras_qwen4_") and not want_qwen4:
                continue
            if arch.startswith("loras_inkling2_") and not want_inkling:
                continue
            _append_item(ds_repo_id, ds_repo_type, arch, f"downloads/{arch}")

        if canonical_model == "all":
            for arch in ds_repo.get("archives_qwen4_commercial", []):
                _append_item(ds_repo_id, ds_repo_type, arch, f"downloads/{arch}")

        if install_profile == "scientific_full":
            for arch in ds_repo.get("archives_scientific_expansion", []):
                _append_item(ds_repo_id, ds_repo_type, arch, f"downloads/{arch}")
            if canonical_model == "all":
                for arch in ds_repo.get("archives_qwen4_scientific_expansion", []):
                    _append_item(ds_repo_id, ds_repo_type, arch, f"downloads/{arch}")

    if include_homelab:
        for arch in ds_repo.get("archives_homelab_nc", []):
            _append_item(ds_repo_id, ds_repo_type, arch, f"downloads/{arch}")

    return plan


def _build_pinned_llama_cpp(
    llama_dir: Path,
    cmake_flags: list[str],
    repo_url: str,
    commit: str,
) -> Path:
    if not shutil.which("git") or not shutil.which("cmake"):
        raise InstallerError("Both 'git' and 'cmake' are required to build llama.cpp.")
    try:
        if not (llama_dir / ".git").exists():
            subprocess.run(
                ["git", "clone", repo_url, str(llama_dir)],
                check=True,
                timeout=600,
            )
        subprocess.run(
            ["git", "-C", str(llama_dir), "fetch", "--all"],
            check=True,
            timeout=600,
        )
        subprocess.run(
            ["git", "-C", str(llama_dir), "checkout", commit],
            check=True,
            timeout=120,
        )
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


def _build_mlx_plan(install_path: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    mlx_cfg = cfg.get("ecosystem_plugins", {}).get("mlx", {})
    repo_url = str(mlx_cfg.get("repo_url") or MLX_REPO_URL)
    target_subdir = str(mlx_cfg.get("target_subdir") or "integrations/mlx")
    target_dir = install_path / target_subdir
    adapters_dir = target_dir / "adapters"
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
    mlx_clone_fn: Callable[[str, Path], Path] | None = None,
) -> dict[str, Any]:
    from cartridge_forge.backends.base import BackendPluginError
    from cartridge_forge.backends.mlx_plugin import convert_gguf_lora_to_mlx_safetensors

    plan = _build_mlx_plan(dest_root, cfg)
    repo_url = plan["repo_url"]
    target_dir = (dest_root / "integrations" / "mlx").resolve()
    cloner = mlx_clone_fn or _clone_external_repo
    try:
        cloner(repo_url, target_dir)
    except InstallerError:
        raise
    except Exception as exc:
        raise InstallerError(f"MLX integration clone failed: {exc}") from exc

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
        "env": {"MLX_HOME": target_dir.as_posix()},
        "converted_adapters": converted_adapters,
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
    include_homelab: bool = False,
    dry_run: bool = False,
    build_llama_cpp: bool = False,
    with_mlx: bool = False,
    download_fn: Callable[[str, str, str, Path], Path] | None = None,
    mlx_clone_fn: Callable[[str, Path], Path] | None = None,
    hw_profile: dict[str, Any] | None = None,
    configs_dir: str | Path | None = None,
    llama_cpp_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Execute or dry-run the universal cross-platform installer (AD-9 / M1..M2)."""
    if profile not in INSTALL_PROFILES:
        raise ValueError(f"Unsupported install profile '{profile}'. Choose from {INSTALL_PROFILES}.")
    canonical_model = _normalize_model_selection(model)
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

    cfg_path = Path(configs_dir) / "hardware_profiles.json" if configs_dir else _DEFAULT_HW_PROFILES_PATH
    cfg = load_hardware_profiles_config(cfg_path)
    hw_detected = hw_profile if hw_profile is not None else detect_hardware_profile()
    cmake_flags = resolve_llama_cmake_flags(hw_detected)
    if canonical_model == "inkling":
        vllm_target = "inkling-2-mini"
    elif canonical_model == "qwen4":
        vllm_target = "qwen4-35b-a3b"
    else:
        vllm_target = "qwen3.8-27b"
    vllm_spec = resolve_vllm_launch_spec(hw_detected, vllm_target) if hw_detected.get("vllm_ready") else None

    llama_pin = cfg["llama_cpp_pin"]
    planned_downloads = _build_download_plan(
        cfg,
        include_homelab=bool(include_homelab),
        install_profile=profile,
        model_selection=canonical_model,
        qwen_quant=selected_quants.get("qwen"),
        inkling_quant=selected_quants.get("inkling"),
        qwen4_quant=selected_quants.get("qwen4"),
    )

    install_path_arg = Path(install_dir)
    if dry_run:
        mlx_plan = _build_mlx_plan(install_path_arg, cfg) if with_mlx else None
        return {
            "status": "DRY_RUN",
            "install_dir": install_path_arg.as_posix(),
            "profile": profile,
            "model": canonical_model,
            "selected_quants": selected_quants,
            "qwen4_quant": selected_quants.get("qwen4"),
            "include_homelab": bool(include_homelab),
            "mlx_enabled": bool(with_mlx),
            "mlx_plugin": mlx_plan,
            "hardware_profile": hw_detected,
            "llama_cpp": {
                "repo_url": llama_pin["repo_url"],
                "commit": llama_pin["commit"],
                "cmake_flags": cmake_flags,
                "build_requested": bool(build_llama_cpp),
            },
            "vllm_launch_spec": vllm_spec,
            "planned_downloads": planned_downloads,
            "planned_archives": [
                item["filename"] for item in planned_downloads if item["filename"].endswith(".tar.gz")
            ],
        }

    dest_root = install_path_arg.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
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
        extracted = extract_tar_safely(arch_path, dest_root)
        extracted_count += len(extracted)

    swarm_index_path = rewrite_swarm_index_paths(dest_root / "swarm_index.json", dest_root)

    output_tpl_rel: str | None = None
    if canonical_model in {"both", "all", "inkling"}:
        _i_q, _i_repo, _i_shards = resolve_model_quant("inkling", selected_quants.get("inkling"))
        inkling_fname = (
            cfg["upstream_models"]["inkling-2-mini"]["filename"]
            if _i_q == INKLING_DEFAULT_QUANT
            else PurePosixPath(_i_shards[0]).name
        )
        inkling_rel = f"{cfg['upstream_models']['inkling-2-mini']['target_subdir']}/{inkling_fname}"
        inkling_gguf_path = dest_root / inkling_rel
        bundled_tpl_path = dest_root / "inkling_cured.jinja"
        output_tpl_path = dest_root / "models" / "inkling-2-mini" / "inkling_cured.jinja"
        patch_inkling_template_from_install(inkling_gguf_path, bundled_tpl_path, output_tpl_path)
        output_tpl_rel = output_tpl_path.relative_to(dest_root).as_posix()

    llama_build_dir: str | None = None
    if build_llama_cpp:
        target_llama_dir = Path(llama_cpp_dir).resolve() if llama_cpp_dir else (dest_root / "llama.cpp")
        built = _build_pinned_llama_cpp(
            target_llama_dir,
            cmake_flags,
            repo_url=llama_pin["repo_url"],
            commit=llama_pin["commit"],
        )
        llama_build_dir = built.relative_to(dest_root).as_posix() if built.is_relative_to(dest_root) else built.name

    mlx_result: dict[str, Any] | None = None
    if with_mlx:
        mlx_result = _setup_mlx_integration(
            dest_root,
            cfg,
            mlx_clone_fn=mlx_clone_fn,
        )

    return {
        "status": "INSTALLED",
        "install_dir": install_path_arg.as_posix(),
        "profile": profile,
        "model": canonical_model,
        "selected_quants": selected_quants,
        "qwen4_quant": selected_quants.get("qwen4"),
        "include_homelab": bool(include_homelab),
        "mlx_enabled": bool(with_mlx),
        "mlx_plugin": mlx_result,
        "hardware_profile": hw_detected,
        "llama_cpp": {
            "repo_url": llama_pin["repo_url"],
            "commit": llama_pin["commit"],
            "cmake_flags": cmake_flags,
            "build_dir": llama_build_dir,
        },
        "vllm_launch_spec": vllm_spec,
        "downloaded_files": downloaded_rel,
        "extracted_files_count": extracted_count,
        "swarm_index_path": swarm_index_path.relative_to(dest_root).as_posix(),
        "inkling_jinja_path": output_tpl_rel,
    }


__all__ = [
    "HF_DATASET_REPO",
    "INKLING_DEFAULT_QUANT",
    "INKLING_DSPARK_FILE",
    "INKLING_GGUF_FILE",
    "INKLING_GGUF_REPO",
    "INKLING_QUANT_CATALOG",
    "InstallerError",
    "LLAMA_CPP_COMMIT",
    "LLAMA_CPP_REPO_URL",
    "MLX_OMLX_MODEL",
    "MLX_REPO_URL",
    "MODEL_QUANT_CATALOGS",
    "QWEN_DEFAULT_QUANT",
    "QWEN_GGUF_FILE",
    "QWEN_GGUF_REPO",
    "QWEN_QUANT_CATALOG",
    "QWEN4_DEFAULT_QUANT",
    "QWEN4_GGUF_REPO",
    "QWEN4_GGUF_SHARDS",
    "QWEN4_QUANT_CATALOG",
    "detect_hardware_profile",
    "extract_tar_safely",
    "load_hardware_profiles_config",
    "patch_inkling_template_from_install",
    "resolve_llama_cmake_flags",
    "resolve_model_quant",
    "resolve_qwen4_quant_shards",
    "resolve_vllm_launch_spec",
    "rewrite_swarm_index_paths",
    "run_install",
]
