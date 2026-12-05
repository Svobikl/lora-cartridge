"""Hardware-Independent Local/CUDA Swarm Runtime Benchmark (AD-12 / M5).

Benchmarks both Swift-1.5-Qwen3.8-27B and Inkling-2-Mini + dspark through
`SwarmGateway` against native or WSL2 `llama-server` with strict
`try/finally` process cleanup and PII/IP/SKU-sanitized JSON receipts.
"""

from __future__ import annotations

import argparse
import copy
import getpass
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from cartridge_forge.swarm_gateway import HOTPOOL_LORA_IDS  # noqa: E402
from cartridge_forge.swarm_trainer import load_swarm_gateway_from_index  # noqa: E402
from cartridge_forge.installer import (  # noqa: E402
    INKLING_DSPARK_FILE,
    INKLING_GGUF_FILE,
    QWEN4_GGUF_SHARDS,
    QWEN_GGUF_FILE,
    detect_hardware_profile,
    resolve_llama_cmake_flags,
    resolve_vllm_launch_spec,
)

_WINDOWS_DRIVE_PATH_RE = re.compile(r"^([A-Za-z]):[/\\](.*)$")
_ANY_WIN_ABS_RE = re.compile(r"[A-Za-z]:[/\\][^\s\"'`,;]+")
_RFC1918_RE = re.compile(
    r"\b(?:192\.168\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[0-1])\.\d{1,3}\.\d{1,3})\b"
)
_LINUX_ABS_RE = re.compile(r"/(?:home|opt|mnt|Users)/[^\s\"'`,;]+")
_HW_SKU_RE = re.compile(
    r"\b(?:i[3579]-\d{4,5}[A-Za-z]*|E\d-\d{4}[A-Za-z]*(?:\s+v\d)?|RTX\s*\d{4}(?:\s*\d+GB)?|DL\d{3}(?:-[A-Za-z0-9]+|\s*Gen\d)?|(?:Sandy|Ivy)\s*Bridge|Haswell|Broadwell|\d{4}[Xx]|Xeon(?:\s+[A-Za-z0-9-]+){0,3})\b",
    re.IGNORECASE,
)
_TOK_PER_SEC_RE = re.compile(r"\btok\s*/\s*s\b", re.IGNORECASE)


def _resolve_default_swarm_dir(swarm_dir: str | Path | None = None) -> Path:
    """Resolve default swarm directory, falling back to any artifacts/*_swarm with swarm_index.json."""
    if swarm_dir is not None:
        p = Path(swarm_dir)
        if p != Path("artifacts/swarm") or p.exists():
            return p
    default_dir = REPO_ROOT / "artifacts" / "swarm"
    if (default_dir / "swarm_index.json").is_file():
        return default_dir
    artifacts_root = REPO_ROOT / "artifacts"
    if artifacts_root.is_dir():
        for cand in sorted(artifacts_root.glob("*_swarm")):
            if cand.is_dir() and (cand / "swarm_index.json").is_file():
                return cand
    return Path(swarm_dir) if swarm_dir is not None else Path("artifacts/swarm")


def to_wsl_path(p: str | Path) -> str:
    """Convert a Windows drive path (e.g. h:/foo or H:\\foo) to WSL2 /mnt/<drive>/... POSIX path."""
    raw = str(p).strip()
    if not raw:
        return raw
    norm = raw.replace("\\", "/")
    m = _WINDOWS_DRIVE_PATH_RE.match(norm)
    if m:
        drive = m.group(1).lower()
        rest = m.group(2).lstrip("/")
        return f"/mnt/{drive}/{rest}" if rest else f"/mnt/{drive}"
    return norm


def _sanitize_string_value(val: str, repo_root: Path) -> str:
    root_posix = repo_root.resolve().as_posix().rstrip("/")
    root_wsl = to_wsl_path(root_posix).rstrip("/")
    out = val.replace("\\", "/")
    out = out.replace(root_posix + "/", "").replace(root_posix, ".")
    out = out.replace(root_wsl + "/", "").replace(root_wsl, ".")
    out = _RFC1918_RE.sub("<redacted-ip>", out)

    def _strip_abs(match: re.Match[str]) -> str:
        tok = match.group(0).replace("\\", "/")
        for anchor in (
            "models/",
            "loras_qwen35/",
            "loras_qwen4_35b_a3b/",
            "loras_inkling2/",
            "super_mini_adapters/",
            "super_mini/",
            "cartridges/",
            "artifacts/",
            "configs/",
        ):
            idx = tok.find(anchor)
            if idx != -1:
                return tok[idx:]
        return Path(tok).name

    out = _ANY_WIN_ABS_RE.sub(_strip_abs, out)
    out = _LINUX_ABS_RE.sub(_strip_abs, out)
    out = _HW_SKU_RE.sub("<hw-sku>", out)
    out = _TOK_PER_SEC_RE.sub("tps", out)
    out = re.sub(r"(?<=/)[A-Za-z0-9_-]+_swarm(?=/|$)", "swarm", out)
    out = re.sub(r"\b[A-Za-z0-9_-]+_swarm\b", "swarm", out)

    forbidden_tokens = {"Svob\u00edk"}
    try:
        user = getpass.getuser()
        if user and len(user) >= 3:
            forbidden_tokens.add(user)
    except Exception:
        pass
    for tok in forbidden_tokens:
        if tok in out:
            out = out.replace(tok, "<user>")
    return out


def _summarize_cpu_profile(hw_profile: dict[str, Any]) -> str:
    return (
        f"{hw_profile.get('physical_cores')}C/{hw_profile.get('logical_threads')}T "
        f"({hw_profile.get('isa_profile')})"
    )


def sanitize_receipt_paths(obj: Any, repo_root: Path | None = None) -> Any:
    """Recursively scrub local usernames, hardware SKUs, absolute drive/home paths, and RFC1918 IPs."""
    root = repo_root or REPO_ROOT
    if isinstance(obj, dict):
        cleaned = {k: sanitize_receipt_paths(v, repo_root=root) for k, v in obj.items()}
        if "physical_cores" in obj and "isa_profile" in obj and "cpu_model" in cleaned:
            cleaned["cpu_model"] = _summarize_cpu_profile(obj)
        return cleaned
    if isinstance(obj, list):
        return [sanitize_receipt_paths(v, repo_root=root) for v in obj]
    if isinstance(obj, tuple):
        return [sanitize_receipt_paths(v, repo_root=root) for v in obj]
    if isinstance(obj, Path):
        return _sanitize_string_value(obj.as_posix(), root)
    if isinstance(obj, str):
        return _sanitize_string_value(obj, root)
    return obj


def resolve_gpu_cuda_readiness() -> dict[str, Any]:
    """Build Ampere SM86+ (>=16GB VRAM) vLLM + llama.cpp (-ngl 99) readiness specification."""
    gpu_hw = detect_hardware_profile(
        os_name="linux",
        machine="x86_64",
        cpu_flags=["avx", "f16c", "avx2", "fma"],
        cpu_model="Target CUDA Host (SM86+ >=16GB VRAM)",
        physical_cores=8,
        logical_threads=16,
        ram_gb=64.0,
        gpu_name="NVIDIA Ampere SM86+ (>=16GB VRAM)",
        gpu_compute_cap="8.6",
        vram_gb=20.0,
        probe_nvidia=False,
    )
    return {
        "hardware_profile": gpu_hw,
        "llama_ngl": int(gpu_hw["llama_ngl"]),
        "llama_cli_flags": ["-ngl", str(gpu_hw["llama_ngl"])],
        "cmake_flags": resolve_llama_cmake_flags(gpu_hw),
        "vllm_qwen3_8": resolve_vllm_launch_spec(gpu_hw, "qwen3.8-27b"),
        "vllm_qwen4_35b_a3b": resolve_vllm_launch_spec(gpu_hw, "qwen4-35b-a3b"),
        "vllm_inkling_2_mini": resolve_vllm_launch_spec(gpu_hw, "inkling-2-mini"),
    }


def extract_llama_timings(
    resp_json: dict[str, Any],
    elapsed_s: float | None = None,
) -> dict[str, Any]:
    """Extract prompt/generation throughput metrics from llama-server `timings`, or wall-clock fallback."""
    timings = resp_json.get("timings")
    usage = resp_json.get("usage") if isinstance(resp_json.get("usage"), dict) else {}
    if isinstance(timings, dict) and (
        timings.get("prompt_per_second") is not None
        or timings.get("predicted_per_second") is not None
    ):
        prompt_n = int(timings.get("prompt_n") or usage.get("prompt_tokens") or 0)
        predicted_n = int(timings.get("predicted_n") or usage.get("completion_tokens") or 0)
        prompt_ms = float(timings.get("prompt_ms") or 0.0)
        predicted_ms = float(timings.get("predicted_ms") or 0.0)

        if timings.get("prompt_per_second") is not None:
            pp_tps = float(timings["prompt_per_second"])
        elif prompt_ms > 0.0 and prompt_n > 0:
            pp_tps = round(prompt_n / (prompt_ms / 1000.0), 4)
        else:
            pp_tps = 0.0

        if timings.get("predicted_per_second") is not None:
            tg_tps = float(timings["predicted_per_second"])
        elif predicted_ms > 0.0 and predicted_n > 0:
            tg_tps = round(predicted_n / (predicted_ms / 1000.0), 4)
        else:
            tg_tps = 0.0

        return {
            "pp_tps": round(pp_tps, 4),
            "tg_tps": round(tg_tps, 4),
            "prompt_n": prompt_n,
            "predicted_n": predicted_n,
            "prompt_ms": round(prompt_ms, 2),
            "predicted_ms": round(predicted_ms, 2),
            "timings_source": "llama_server_timings",
        }

    prompt_n = int(usage.get("prompt_tokens") or 0)
    predicted_n = int(usage.get("completion_tokens") or 0)
    dt = float(elapsed_s) if (elapsed_s is not None and elapsed_s > 0.0) else 0.0
    pp_tps = round(prompt_n / dt, 4) if (dt > 0.0 and prompt_n > 0) else 0.0
    tg_tps = round(predicted_n / dt, 4) if (dt > 0.0 and predicted_n > 0) else 0.0
    return {
        "pp_tps": pp_tps,
        "tg_tps": tg_tps,
        "prompt_n": prompt_n,
        "predicted_n": predicted_n,
        "prompt_ms": 0.0,
        "predicted_ms": round(dt * 1000.0, 2) if dt > 0.0 else 0.0,
        "timings_source": "wall_clock_fallback",
    }


def _collect_lora_mount_paths(
    swarm_dir: Path,
    model_subdir: str,
    super_mini_name: str | tuple[str, ...],
    *,
    allow_planned: bool,
) -> list[str]:
    mounted: list[str] = []
    sm_names = (super_mini_name,) if isinstance(super_mini_name, str) else tuple(super_mini_name)
    super_candidates = [
        p
        for name in sm_names
        for p in (swarm_dir / "super_mini_adapters" / name, swarm_dir / "super_mini" / name)
    ]
    super_found = next((p for p in super_candidates if p.is_file()), None)
    if super_found is not None:
        mounted.append(f"{super_found.as_posix()}:0.0")
    elif allow_planned:
        mounted.append(f"{super_candidates[0].as_posix()}:0.0")
    else:
        raise RuntimeError(
            f"BLOCKED_ON_HARDWARE_AUTH: Missing Super-Mini-Adapter {sm_names[0]} under {swarm_dir.as_posix()}"
        )

    lora_dir = swarm_dir / model_subdir
    for lid in HOTPOOL_LORA_IDS:
        cand = lora_dir / f"{lid}.gguf"
        if cand.is_file():
            mounted.append(f"{cand.as_posix()}:0.0")
        elif allow_planned and len(mounted) < 4:
            mounted.append(f"{cand.as_posix()}:0.0")
    return mounted


def _resolve_model_file(
    swarm_dir: Path,
    models_dir: Path,
    subpath_parts: tuple[str, ...],
    *,
    allow_planned: bool,
) -> Path:
    filename = subpath_parts[-1]
    candidates = [
        models_dir.joinpath(*subpath_parts),
        models_dir / filename,
        swarm_dir / "models" / subpath_parts[0] / filename,
        swarm_dir / "models" / filename,
    ]
    found = next((p for p in candidates if p.is_file()), None)
    if found is not None:
        return found
    if allow_planned:
        return candidates[0]
    raise RuntimeError(
        f"BLOCKED_ON_HARDWARE_AUTH: Required GGUF model '{filename}' not found under {models_dir.as_posix()}."
    )


def build_qwen_command(
    llama_bin: str,
    swarm_dir: Path,
    models_dir: Path,
    port: int,
    *,
    threads: int | None = None,
    threads_batch: int | None = None,
    use_wsl_paths: bool = False,
    allow_planned: bool = False,
) -> list[str]:
    eff_threads = int(threads) if threads is not None else 6
    eff_tb = (
        int(threads_batch)
        if threads_batch is not None
        else min(max(eff_threads * 2 - 2, eff_threads), 64)
    )
    model_path = _resolve_model_file(
        swarm_dir,
        models_dir,
        ("qwen3.8-27b", QWEN_GGUF_FILE),
        allow_planned=allow_planned,
    )
    loras = _collect_lora_mount_paths(
        swarm_dir,
        "loras_qwen35",
        "lora-super-mini-qwen35.gguf",
        allow_planned=allow_planned,
    )
    fmt = to_wsl_path if use_wsl_paths else (lambda x: str(Path(x).as_posix()))
    lora_arg = ",".join(
        f"{fmt(item.rsplit(':', 1)[0])}:{item.rsplit(':', 1)[1]}" for item in loras
    )
    cmd = [
        llama_bin,
        "-m",
        fmt(model_path),
        "--host",
        "0.0.0.0" if use_wsl_paths else "127.0.0.1",
        "--port",
        str(port),
        "-t",
        str(eff_threads),
        "-tb",
        str(eff_tb),
        "-c",
        "4096",
        "-b",
        "512",
        "-ub",
        "256",
        "-ctk",
        "q8_0",
        "-ctv",
        "q8_0",
        "-np",
        "1",
        "-fa",
        "on",
        "--jinja",
        "--spec-type",
        "draft-mtp",
        "--spec-draft-n-max",
        "3",
        "--lora-scaled",
        lora_arg,
    ]
    return cmd


def build_qwen4_command(
    llama_bin: str,
    swarm_dir: Path,
    models_dir: Path,
    port: int,
    *,
    threads: int | None = None,
    threads_batch: int | None = None,
    ctx_size: int = 16384,
    lazy_mode: str = "auto",
    mount_loras: bool = True,
    use_numactl: bool = False,
    use_wsl_paths: bool = False,
    allow_planned: bool = False,
) -> list[str]:
    """Build llama-server launch command for split Qwen4-35B-A3B (shard-1 + --lazy-mode auto)."""
    eff_threads = int(threads) if threads is not None else 16
    eff_tb = (
        int(threads_batch)
        if threads_batch is not None
        else min(max(eff_threads * 2 - 2, eff_threads), 64)
    )
    shard1_path = _resolve_model_file(
        swarm_dir,
        models_dir,
        ("qwen4-35b-a3b", QWEN4_GGUF_SHARDS[0]),
        allow_planned=allow_planned,
    )
    if not allow_planned:
        shard2_candidates = [
            shard1_path.parent / QWEN4_GGUF_SHARDS[1],
            models_dir / "qwen4-35b-a3b" / QWEN4_GGUF_SHARDS[1],
            models_dir / QWEN4_GGUF_SHARDS[1],
        ]
        if not any(p.is_file() for p in shard2_candidates):
            raise RuntimeError(
                f"BLOCKED_ON_HARDWARE_AUTH: Missing Qwen4 shard-2 GGUF '{QWEN4_GGUF_SHARDS[1]}'."
            )

    fmt = to_wsl_path if use_wsl_paths else (lambda x: str(Path(x).as_posix()))
    cmd: list[str] = []
    if use_numactl:
        numactl_bin = shutil.which("numactl")
        if numactl_bin or allow_planned:
            cmd.extend([numactl_bin or "numactl", "--interleave=all"])

    cmd.extend(
        [
            llama_bin,
            "-m",
            fmt(shard1_path),
            "--host",
            "0.0.0.0" if use_wsl_paths else "127.0.0.1",
            "--port",
            str(port),
            "--lazy-mode",
            str(lazy_mode),
            "-t",
            str(eff_threads),
            "-tb",
            str(eff_tb),
            "-c",
            str(int(ctx_size)),
            "-b",
            "4096",
            "-ub",
            "1024",
            "-ctk",
            "q8_0",
            "-ctv",
            "q8_0",
            "-np",
            "1",
            "-fa",
            "on",
            "--jinja",
        ]
    )
    if mount_loras:
        loras = _collect_lora_mount_paths(
            swarm_dir,
            "loras_qwen4_35b_a3b",
            (
                "lora-super-mini-qwen4-35b-a3b.gguf",
                "lora-super-mini-qwen4_35b_a3b.gguf",
                "lora-super-mini-qwen4.gguf",
            ),
            allow_planned=allow_planned,
        )
        lora_arg = ",".join(
            f"{fmt(item.rsplit(':', 1)[0])}:{item.rsplit(':', 1)[1]}" for item in loras
        )
        cmd.extend(["--lora-scaled", lora_arg])
    return cmd


def build_inkling_command(
    llama_bin: str,
    swarm_dir: Path,
    models_dir: Path,
    port: int,
    *,
    threads: int | None = None,
    threads_batch: int | None = None,
    use_wsl_paths: bool = False,
    allow_planned: bool = False,
) -> list[str]:
    eff_threads = int(threads) if threads is not None else 6
    eff_tb = (
        int(threads_batch)
        if threads_batch is not None
        else min(max(eff_threads * 2 - 2, eff_threads), 64)
    )
    model_path = _resolve_model_file(
        swarm_dir,
        models_dir,
        ("inkling-2-mini", INKLING_GGUF_FILE),
        allow_planned=allow_planned,
    )
    dspark_path = _resolve_model_file(
        swarm_dir,
        models_dir,
        ("inkling-2-mini", INKLING_DSPARK_FILE),
        allow_planned=allow_planned,
    )
    jinja_candidates = [
        swarm_dir / "inkling_cured.jinja",
        models_dir / "inkling-2-mini" / "inkling_cured.jinja",
        REPO_ROOT / "artifacts" / "ab_benchmarks" / "inkling_cured.jinja",
    ]
    jinja_path = next((p for p in jinja_candidates if p.is_file()), None)
    if jinja_path is None:
        if allow_planned:
            jinja_path = jinja_candidates[0]
        else:
            raise RuntimeError(
                "BLOCKED_ON_HARDWARE_AUTH: Missing cured Inkling template 'inkling_cured.jinja'."
            )

    loras = _collect_lora_mount_paths(
        swarm_dir,
        "loras_inkling2",
        "lora-super-mini-inkling2.gguf",
        allow_planned=allow_planned,
    )
    fmt = to_wsl_path if use_wsl_paths else (lambda x: str(Path(x).as_posix()))
    lora_arg = ",".join(
        f"{fmt(item.rsplit(':', 1)[0])}:{item.rsplit(':', 1)[1]}" for item in loras
    )
    cmd = [
        llama_bin,
        "-m",
        fmt(model_path),
        "-md",
        fmt(dspark_path),
        "--spec-type",
        "draft-dflash",
        "--spec-draft-n-max",
        "8",
        "--host",
        "0.0.0.0" if use_wsl_paths else "127.0.0.1",
        "--port",
        str(port),
        "-t",
        str(eff_threads),
        "-tb",
        str(eff_tb),
        "-c",
        "4096",
        "-b",
        "512",
        "-ub",
        "256",
        "-ctk",
        "q8_0",
        "-ctv",
        "q8_0",
        "-np",
        "1",
        "-fa",
        "on",
        "--jinja",
        "--chat-template-file",
        fmt(jinja_path),
        "--lora-scaled",
        lora_arg,
    ]
    return cmd


def _resolve_llama_binary(
    llama_bin: str | Path | None,
    use_wsl: bool | None,
    wsl_distro: str,
) -> tuple[str, str]:
    """Return ('native'|'wsl', binary_path) or raise BLOCKED_ON_HARDWARE_AUTH."""
    if llama_bin is not None:
        raw_bin = str(llama_bin).strip()
        if use_wsl is False:
            p = Path(raw_bin)
            if p.is_file():
                return "native", str(p)
            which_p = shutil.which(raw_bin)
            if which_p:
                return "native", which_p
            raise RuntimeError(
                f"BLOCKED_ON_HARDWARE_AUTH: llama-server binary not found at '{raw_bin}'."
            )

        if use_wsl is True or raw_bin.startswith(("~/", "/" + "home/", "/opt/", "/usr/")):
            if not shutil.which("wsl"):
                raise RuntimeError(
                    "BLOCKED_ON_HARDWARE_AUTH: 'wsl' command unavailable to launch WSL2 llama-server."
                )
            chk = subprocess.run(
                ["wsl", "-d", wsl_distro, "--", "bash", "-lc", f"test -x {raw_bin}"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if chk.returncode != 0:
                raise RuntimeError(
                    f"BLOCKED_ON_HARDWARE_AUTH: WSL2 ({wsl_distro}) llama-server binary not executable at '{raw_bin}'."
                )
            return "wsl", raw_bin

        p = Path(raw_bin)
        if p.is_file():
            return "native", str(p)
        which_p = shutil.which(raw_bin)
        if which_p:
            return "native", which_p
        raise RuntimeError(
            f"BLOCKED_ON_HARDWARE_AUTH: llama-server binary not found at '{raw_bin}'."
        )

    # Auto-detect native first, then WSL2 AVX1 build
    for cand in (
        shutil.which("llama-server"),
        str(REPO_ROOT / "vendor" / "llama.cpp" / "build" / "bin" / "llama-server"),
        "/opt/llama.cpp/build/bin/llama-server",
    ):
        if cand and Path(cand).is_file():
            return "native", str(cand)

    if use_wsl is not False and shutil.which("wsl"):
        wsl_candidates = [
            "~/llama.cpp/build-avx1/bin/llama-server",
            f"{to_wsl_path(REPO_ROOT)}/vendor/llama.cpp/build/bin/llama-server",
        ]
        for wcand in wsl_candidates:
            chk = subprocess.run(
                ["wsl", "-d", wsl_distro, "--", "bash", "-lc", f"test -x {wcand}"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if chk.returncode == 0:
                return "wsl", wcand

    raise RuntimeError(
        "BLOCKED_ON_HARDWARE_AUTH: llama-server binary not found natively or in WSL2."
    )


def _start_llama_server(
    cmd: list[str],
    mode: str,
    wsl_distro: str,
    log_path: Path,
) -> subprocess.Popen[Any]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fh = log_path.open("w", encoding="utf-8")
    if mode == "wsl":
        # Expand leading ~/ safely in bash without quoting ~
        bin_tok = cmd[0]
        rest_quoted = " ".join(shlex.quote(arg) for arg in cmd[1:])
        if bin_tok.startswith("~/"):
            bin_expr = f'"$HOME"/{shlex.quote(bin_tok[2:])}'
        else:
            bin_expr = shlex.quote(bin_tok)
        bash_cmd = f"exec {bin_expr} {rest_quoted}"
        full_cmd = ["wsl", "-d", wsl_distro, "--", "bash", "-lc", bash_cmd]
        popen_kwargs: dict[str, Any] = {}
        if os.name == "nt":
            popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        proc = subprocess.Popen(
            full_cmd,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            **popen_kwargs,
        )
    else:
        popen_kwargs = {}
        if os.name == "nt":
            popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            popen_kwargs["preexec_fn"] = os.setsid
        proc = subprocess.Popen(
            cmd,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            **popen_kwargs,
        )
    proc._log_fh = log_fh  # type: ignore[attr-defined]
    return proc


def _stop_llama_server(
    proc: subprocess.Popen[Any] | None,
    mode: str,
    port: int,
    wsl_distro: str,
) -> None:
    try:
        if proc is not None and proc.poll() is None:
            if os.name != "nt":
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                except Exception:
                    proc.terminate()
            else:
                proc.terminate()
            try:
                proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                if os.name != "nt":
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    except Exception:
                        proc.kill()
                else:
                    proc.kill()
                proc.wait(timeout=5.0)
    finally:
        if mode == "wsl" and shutil.which("wsl"):
            try:
                subprocess.run(
                    [
                        "wsl",
                        "-d",
                        wsl_distro,
                        "--",
                        "bash",
                        "-lc",
                        f"pkill -f 'llama-server.*--port {int(port)}' || true",
                    ],
                    capture_output=True,
                    timeout=10,
                    check=False,
                )
            except Exception:
                pass
        fh = getattr(proc, "_log_fh", None)
        if fh is not None:
            try:
                fh.close()
            except Exception:
                pass


def _wait_http_ready(
    candidate_urls: str | list[str],
    proc: subprocess.Popen[Any],
    timeout_s: float = 240.0,
) -> str:
    urls = [candidate_urls] if isinstance(candidate_urls, str) else list(candidate_urls)
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            if rc in (-4, 132):
                raise RuntimeError(
                    f"BLOCKED_ON_HARDWARE_AUTH: llama-server crashed with SIGILL (exit code {rc})."
                )
            raise RuntimeError(
                f"BLOCKED_ON_HARDWARE_AUTH: llama-server exited prematurely with code {rc}."
            )
        for u in urls:
            try:
                with urllib.request.urlopen(f"{u.rstrip('/')}/health", timeout=3.0) as resp:
                    if resp.status == 200:
                        return u
            except Exception:
                pass
        time.sleep(1.0)
    raise RuntimeError(f"BLOCKED_ON_HARDWARE_AUTH: llama-server health timeout after {timeout_s}s.")


def _load_gateway_resolving_relative_paths(
    swarm_index_path: Path,
    qwen_url: str,
    inkling_url: str,
) -> Any:
    """Load SwarmGateway resolving relative index paths against swarm_index_path.parent."""
    raw = json.loads(swarm_index_path.read_text(encoding="utf-8"))
    base_dir = swarm_index_path.parent.resolve()
    resolved = copy.deepcopy(raw)
    changed = False
    for c_entry in resolved.get("cartridges", []):
        if not isinstance(c_entry, dict):
            continue
        for key in ("kvtc_path", "codec_path", "meta_path"):
            val = c_entry.get(key)
            if isinstance(val, str) and val and not Path(val).is_file():
                candidate = base_dir / val.lstrip("/")
                if not candidate.is_file():
                    candidate = base_dir / "cartridges" / Path(val).name
                if candidate.is_file():
                    c_entry[key] = candidate.as_posix()
                    changed = True

    if not changed:
        return load_swarm_gateway_from_index(
            swarm_index_path,
            qwen_backend_url=qwen_url,
            inkling_backend_url=inkling_url,
            lazy_cartridges=True,
            default_lora_scale=0.25,
            cartridge_lru_capacity=16,
        )

    with tempfile.TemporaryDirectory() as tmpd:
        tmp_idx = Path(tmpd) / "swarm_index.resolved.json"
        tmp_idx.write_text(json.dumps(resolved, indent=2), encoding="utf-8")
        return load_swarm_gateway_from_index(
            tmp_idx,
            qwen_backend_url=qwen_url,
            inkling_backend_url=inkling_url,
            lazy_cartridges=True,
            default_lora_scale=0.25,
            cartridge_lru_capacity=16,
        )


def _pick_domain_prompt(swarm_index_path: Path) -> str:
    idx_data = json.loads(swarm_index_path.read_text(encoding="utf-8"))
    carts = idx_data.get("cartridges") or []
    for c in carts:
        cid = str(c.get("id", "")).lower()
        pillar = str(c.get("pillar", "")).lower()
        if "czech" in cid or "czech" in pillar:
            return (
                "Explain Czech law statute § 42 (český zákon, právní jednání) and Python FastAPI "
                "backend validation concisely, using lookup_statute if helpful."
            )
    if carts:
        first = carts[0]
        anchor = str(first.get("anchor_summary") or first.get("pillar") or first.get("id") or "domain")
        return f"Summarize key constraints for {anchor[:120]} concisely, calling lookup_statute if needed."
    return "Explain Python backend validation and Czech law statute § 42 concisely."


def _run_two_turn_gateway_probe(
    gateway: Any,
    model_name: str,
    turn1_prompt: str,
) -> dict[str, Any]:
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup_statute",
                "description": "Look up a statutory section or code specification.",
                "parameters": {
                    "type": "object",
                    "properties": {"section": {"type": "string"}},
                    "required": ["section"],
                    "additionalProperties": False,
                },
            },
        }
    ]
    turn1_req = {
        "model": model_name,
        "messages": [{"role": "user", "content": turn1_prompt}],
        "tools": tools,
        "max_tokens": 128,
        "temperature": 0.1,
        "reasoning_effort": "none" if "inkling" in model_name else "low",
    }
    t0 = time.perf_counter()
    st1, r1 = gateway.handle_chat_completions(turn1_req)
    dt1 = time.perf_counter() - t0
    if st1 != 200:
        raise RuntimeError(f"Gateway Turn 1 failed for {model_name}: HTTP {st1} {r1}")

    t1_timings = extract_llama_timings(r1, elapsed_s=dt1)
    m1 = r1.get("_swarm_meta", {})
    msg1 = (r1["choices"][0].get("message") or {}) if r1.get("choices") else {}
    ans1 = str(msg1.get("content") or "").strip()
    tcs1 = msg1.get("tool_calls") if isinstance(msg1.get("tool_calls"), list) else []

    if tcs1:
        assistant_turn1: dict[str, Any] = {
            "role": "assistant",
            "content": ans1,
            "tool_calls": tcs1,
        }
        tool_replies = [
            {
                "role": "tool",
                "tool_call_id": str(tc.get("id") or f"call_{idx}"),
                "name": str((tc.get("function") or {}).get("name") or "lookup_statute"),
                "content": '{"section": "§ 42", "summary": "Legal act validity and representation constraints."}',
            }
            for idx, tc in enumerate(tcs1, start=1)
        ]
        turn2_msgs = [
            {"role": "user", "content": turn1_prompt},
            assistant_turn1,
            *tool_replies,
            {"role": "user", "content": "Summarize that requirement in one concise sentence."},
        ]
    else:
        turn2_msgs = [
            {"role": "user", "content": turn1_prompt},
            {"role": "assistant", "content": ans1 or "Understood; summarized statute § 42."},
            {"role": "user", "content": "Summarize that requirement in one concise sentence."},
        ]

    turn2_req: dict[str, Any] = {
        "model": model_name,
        "messages": turn2_msgs,
        "tools": tools,
        "max_tokens": 96,
        "temperature": 0.1,
        "reasoning_effort": "none" if "inkling" in model_name else "low",
    }
    if tcs1:
        turn2_req["tool_choice"] = "none"
    t1 = time.perf_counter()
    st2, r2 = gateway.handle_chat_completions(turn2_req)
    dt2 = time.perf_counter() - t1
    if st2 != 200:
        raise RuntimeError(f"Gateway Turn 2 failed for {model_name}: HTTP {st2} {r2}")

    t2_timings = extract_llama_timings(r2, elapsed_s=dt2)
    m2 = r2.get("_swarm_meta", {})
    return {
        "pp_tps": t1_timings["pp_tps"],
        "tg_tps": t2_timings["tg_tps"] if t2_timings["tg_tps"] > 0.0 else t1_timings["tg_tps"],
        "turn1": {
            "status": st1,
            "latency_s": round(dt1, 3),
            **t1_timings,
            "active_lora_scales": m1.get("active_lora_scales", []),
            "selected_loras": m1.get("selected_loras", []),
            "selected_cartridges": m1.get("selected_cartridges", []),
            "kvtc_decompressed": bool(m1.get("kvtc_decompressed")),
            "apc_hit": bool(m1.get("apc_hit")),
        },
        "turn2": {
            "status": st2,
            "latency_s": round(dt2, 3),
            **t2_timings,
            "active_lora_scales": m2.get("active_lora_scales", []),
            "selected_loras": m2.get("selected_loras", []),
            "selected_cartridges": m2.get("selected_cartridges", []),
            "kvtc_decompressed": bool(m2.get("kvtc_decompressed")),
            "apc_hit": bool(m2.get("apc_hit")),
        },
    }


def benchmark_gateway_against_live_backends(
    swarm_index_path: Path,
    qwen_url: str | None = None,
    inkling_url: str | None = None,
    qwen4_url: str | None = None,
) -> dict[str, Any]:
    """Run 2-turn routed benchmarks through SwarmGateway against live URLs."""
    prompt = _pick_domain_prompt(swarm_index_path)
    out: dict[str, Any] = {}
    if qwen_url:
        gw_q = _load_gateway_resolving_relative_paths(
            swarm_index_path,
            qwen_url=qwen_url,
            inkling_url=inkling_url or qwen_url,
        )
        out["qwen3_8_27b"] = _run_two_turn_gateway_probe(gw_q, "qwen3.8-27b", prompt)
    if qwen4_url:
        gw_q4 = _load_gateway_resolving_relative_paths(
            swarm_index_path,
            qwen_url=qwen4_url,
            inkling_url=inkling_url or qwen4_url,
        )
        out["qwen4_35b_a3b"] = _run_two_turn_gateway_probe(gw_q4, "qwen4-35b-a3b", prompt)
    if inkling_url:
        gw_i = _load_gateway_resolving_relative_paths(
            swarm_index_path,
            qwen_url=qwen_url or qwen4_url or inkling_url,
            inkling_url=inkling_url,
        )
        out["inkling_2_mini_dspark"] = _run_two_turn_gateway_probe(gw_i, "inkling-2-mini", prompt)
    return out


def run_runtime_benchmark(
    *,
    swarm_dir: str | Path = Path("artifacts/swarm"),
    models_dir: str | Path | None = None,
    output_path: str | Path = Path("artifacts/local_bench_logs/internal_runtime_metrics.json"),
    llama_bin: str | Path | None = None,
    use_wsl: bool | None = None,
    wsl_distro: str = "Ubuntu",
    qwen_port: int = 8082,
    inkling_port: int = 8083,
    qwen4_port: int = 8084,
    model_target: str = "legacy",
    use_numactl: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute or dry-run the hardware-agnostic CPU + CUDA readiness benchmark."""
    if model_target not in {"legacy", "qwen4-35b-a3b", "all"}:
        raise ValueError(f"Unsupported model_target: {model_target!r}")
    include_legacy = model_target in {"legacy", "all"}
    include_qwen4 = model_target in {"qwen4-35b-a3b", "all"}

    s_dir = _resolve_default_swarm_dir(swarm_dir).resolve()
    m_dir = Path(models_dir).resolve() if models_dir else (s_dir / "models")
    out_path = Path(output_path)

    hw_profile = detect_hardware_profile(probe_nvidia=True)
    cmake_flags = resolve_llama_cmake_flags(hw_profile)
    gpu_readiness = resolve_gpu_cuda_readiness()
    cpu_summary = _summarize_cpu_profile(hw_profile)
    rec_threads = int(hw_profile.get("recommended_threads") or 6)
    rec_tb = min(max(rec_threads * 2 - 2, rec_threads), 64)

    if dry_run:
        planned_wsl = bool(use_wsl) or (os.name == "nt" and use_wsl is not False)
        planned_bin = str(llama_bin) if llama_bin else (
            "~/llama.cpp/build-avx1/bin/llama-server" if planned_wsl else "llama-server"
        )
        planned_cmds: dict[str, list[str]] = {}
        if include_legacy:
            planned_cmds["qwen3_8_27b"] = build_qwen_command(
                planned_bin,
                s_dir,
                m_dir,
                qwen_port,
                threads=rec_threads,
                threads_batch=rec_tb,
                use_wsl_paths=planned_wsl,
                allow_planned=True,
            )
            planned_cmds["inkling_2_mini_dspark"] = build_inkling_command(
                planned_bin,
                s_dir,
                m_dir,
                inkling_port,
                threads=rec_threads,
                threads_batch=rec_tb,
                use_wsl_paths=planned_wsl,
                allow_planned=True,
            )
        if include_qwen4:
            planned_cmds["qwen4_35b_a3b"] = build_qwen4_command(
                planned_bin,
                s_dir,
                m_dir,
                qwen4_port,
                threads=rec_threads,
                threads_batch=rec_tb,
                lazy_mode="auto",
                use_numactl=use_numactl,
                use_wsl_paths=planned_wsl,
                allow_planned=True,
            )
        receipt = sanitize_receipt_paths(
            {
                "schema_version": "5.2.0",
                "status": "DRY_RUN",
                "hardware_profile": hw_profile,
                "cpu_profile": cpu_summary,
                "cmake_flags": cmake_flags,
                "execution_transport": "wsl2" if planned_wsl else "native",
                "planned_commands": planned_cmds,
                "gpu_cuda_readiness": gpu_readiness,
            },
            repo_root=REPO_ROOT,
        )
        return receipt

    mode, resolved_bin = _resolve_llama_binary(llama_bin, use_wsl, wsl_distro)
    use_wsl_paths = mode == "wsl"
    swarm_index_path = s_dir / "swarm_index.json"
    if not swarm_index_path.is_file():
        raise RuntimeError(
            f"BLOCKED_ON_HARDWARE_AUTH: swarm_index.json missing at {swarm_index_path.as_posix()}"
        )

    launch_specs: list[tuple[str, int, list[str]]] = []
    if include_legacy:
        launch_specs.append(
            (
                "qwen3_8_27b",
                qwen_port,
                build_qwen_command(
                    resolved_bin,
                    s_dir,
                    m_dir,
                    qwen_port,
                    threads=rec_threads,
                    threads_batch=rec_tb,
                    use_wsl_paths=use_wsl_paths,
                    allow_planned=False,
                ),
            )
        )
        launch_specs.append(
            (
                "inkling_2_mini_dspark",
                inkling_port,
                build_inkling_command(
                    resolved_bin,
                    s_dir,
                    m_dir,
                    inkling_port,
                    threads=rec_threads,
                    threads_batch=rec_tb,
                    use_wsl_paths=use_wsl_paths,
                    allow_planned=False,
                ),
            )
        )
    if include_qwen4:
        launch_specs.append(
            (
                "qwen4_35b_a3b",
                qwen4_port,
                build_qwen4_command(
                    resolved_bin,
                    s_dir,
                    m_dir,
                    qwen4_port,
                    threads=rec_threads,
                    threads_batch=rec_tb,
                    lazy_mode="auto",
                    use_numactl=use_numactl,
                    use_wsl_paths=use_wsl_paths,
                    allow_planned=False,
                ),
            )
        )

    log_dir = REPO_ROOT / "artifacts" / "local_bench_logs"
    models_results: dict[str, Any] = {}

    wsl_ip = ""
    if mode == "wsl" and shutil.which("wsl"):
        try:
            ip_out = subprocess.check_output(
                ["wsl", "-d", wsl_distro, "--", "hostname", "-I"],
                text=True,
                timeout=10,
            ).strip()
            if ip_out:
                wsl_ip = ip_out.split()[0]
        except Exception:
            wsl_ip = ""

    for model_key, port, cmd in launch_specs:
        proc: subprocess.Popen[Any] | None = None
        cand_urls = [f"http://127.0.0.1:{port}"]
        if wsl_ip and wsl_ip != "127.0.0.1":
            cand_urls.append(f"http://{wsl_ip}:{port}")
        try:
            proc = _start_llama_server(cmd, mode, wsl_distro, log_dir / f"{model_key}.log")
            active_url = _wait_http_ready(cand_urls, proc, timeout_s=240.0)
            if model_key == "qwen3_8_27b":
                models_results.update(
                    benchmark_gateway_against_live_backends(swarm_index_path, qwen_url=active_url)
                )
            elif model_key == "qwen4_35b_a3b":
                models_results.update(
                    benchmark_gateway_against_live_backends(swarm_index_path, qwen4_url=active_url)
                )
            else:
                models_results.update(
                    benchmark_gateway_against_live_backends(swarm_index_path, inkling_url=active_url)
                )
        finally:
            _stop_llama_server(proc, mode, port, wsl_distro)

    ab_section: dict[str, Any] = {}
    if include_legacy:
        ink_v2_path = REPO_ROOT / "artifacts" / "ab_benchmarks" / "ab_inkling_iq3s_v2_after.json"
        if ink_v2_path.is_file():
            v2_data = json.loads(ink_v2_path.read_text(encoding="utf-8"))
            ab_section["inkling_2_mini_gsq_rco_iq3_s_plus_dspark"] = {
                "after_pass": f"{v2_data['passed']}/{v2_data['total']}",
                "after_pass_rate": float(v2_data["pass_rate"]),
                "after_by_suite": v2_data.get("by_suite", {}),
            }

    payload: dict[str, Any] = {
        "schema_version": "5.2.0",
        "status": "PASS",
        "hardware_profile": hw_profile,
        "cpu_profile": cpu_summary,
        "cmake_flags": cmake_flags,
        "execution_transport": mode,
        "models": models_results,
        "standardized_ab_benchmarks": ab_section,
        "gpu_cuda_readiness": gpu_readiness,
    }
    if "qwen3_8_27b" in models_results:
        payload["qwen_tg_rate"] = round(float(models_results["qwen3_8_27b"]["tg_tps"]), 4)
    if "inkling_2_mini_dspark" in models_results:
        ink_tps = round(float(models_results["inkling_2_mini_dspark"]["tg_tps"]), 4)
        payload["inkling_tg_rate"] = ink_tps
        payload["generation_rate"] = ink_tps
    if "qwen4_35b_a3b" in models_results:
        q4_tps = round(float(models_results["qwen4_35b_a3b"]["tg_tps"]), 4)
        payload["qwen4_tg_rate"] = q4_tps
        payload.setdefault("generation_rate", q4_tps)

    receipt = sanitize_receipt_paths(payload, repo_root=REPO_ROOT)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark Qwen3.8-27B, Inkling-2-Mini & Qwen4-35B-A3B via SwarmGateway.")
    parser.add_argument("--swarm-dir", default="artifacts/swarm")
    parser.add_argument("--models-dir", default=None)
    parser.add_argument("--output", default="artifacts/local_bench_logs/internal_runtime_metrics.json")
    parser.add_argument("--llama-bin", default=None)
    parser.add_argument("--wsl-distro", default="Ubuntu")
    parser.add_argument("--no-wsl", action="store_true")
    parser.add_argument("--qwen-port", type=int, default=8082)
    parser.add_argument("--inkling-port", type=int, default=8083)
    parser.add_argument("--qwen4-port", type=int, default=8084)
    parser.add_argument(
        "--model-target",
        default="legacy",
        choices=("legacy", "qwen4-35b-a3b", "all"),
    )
    parser.add_argument("--use-numactl", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    use_wsl = False if args.no_wsl else None
    receipt = run_runtime_benchmark(
        swarm_dir=args.swarm_dir,
        models_dir=args.models_dir,
        output_path=args.output,
        llama_bin=args.llama_bin,
        use_wsl=use_wsl,
        wsl_distro=args.wsl_distro,
        qwen_port=args.qwen_port,
        inkling_port=args.inkling_port,
        qwen4_port=args.qwen4_port,
        model_target=args.model_target,
        use_numactl=args.use_numactl,
        dry_run=args.dry_run,
    )
    print(json.dumps(receipt, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
