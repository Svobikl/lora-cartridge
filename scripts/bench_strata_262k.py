#!/usr/bin/env python3
"""Benchmark Strata (strata-q4-lite / strata-inkling) at 262K context on 20 GB VRAM Ampere (SM86) via SwarmGateway."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
STRATA_TERM_DIR = REPO_ROOT / "runtime_engines" / "strata-src" / "terminal"
SWARM_DIR = REPO_ROOT / "runtime_swarm"


def _vram_used_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return -1


def _wait_health(url: str, timeout_s: int = 240, proc: subprocess.Popen | None = None) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(1.0)
    return False


def _sse_direct_metrics(
    url: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int = 160,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if not enable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_t: float | None = None
    chunks = 0
    usage: dict[str, Any] = {}
    preview: list[str] = []
    with urllib.request.urlopen(req, timeout=240) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            d = line[5:].strip()
            if d == "[DONE]":
                break
            try:
                obj = json.loads(d)
            except json.JSONDecodeError:
                continue
            if isinstance(obj.get("usage"), dict) and obj["usage"]:
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or delta.get("reasoning_content") or ""
                if txt:
                    if first_t is None:
                        first_t = time.perf_counter()
                    chunks += 1
                    if len(preview) < 30:
                        preview.append(txt)
    t_end = time.perf_counter()
    ttft_s = (first_t - t0) if first_t is not None else (t_end - t0)
    gen_s = max(1e-6, t_end - (first_t or t0))
    ctok = int(usage.get("completion_tokens") or chunks)
    ptok = int(usage.get("prompt_tokens") or 0)
    return {
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "ttft_ms": round(ttft_s * 1000.0, 2),
        "total_s": round(t_end - t0, 2),
        "decode_tps": round(ctok / gen_s, 2),
        "prompt_tps": round(ptok / max(1e-6, ttft_s), 2) if ptok else None,
        "output_preview": "".join(preview)[:120].replace("\n", " "),
    }


def bench_strata_config(
    name: str,
    model_key: str,
    run_cfg: dict[str, Any],
    tokenizer_path: str | None = None,
    port_srv: int = 8194,
    port_gw: int = 8195,
) -> dict[str, Any]:
    log_dir = REPO_ROOT / "artifacts" / "local_bench_logs" / "sm86_262k"
    log_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = log_dir / f"{name}_cfg.json"
    srv_log = log_dir / f"{name}_srv.log"
    gw_log = log_dir / f"{name}_gw.log"
    cfg_path.write_text(json.dumps(run_cfg, indent=2), encoding="utf-8")

    srv_env = os.environ.copy()
    srv_env["PYTHONPATH"] = str(STRATA_TERM_DIR)
    srv_cmd = [
        sys.executable, "-m", "serve.server",
        "--engine", "strata",
        "--config", str(cfg_path),
        "--host", "127.0.0.1",
        "--port", str(port_srv),
        "--no-api-key",
    ]
    if tokenizer_path:
        srv_cmd.extend(["--tokenizer", tokenizer_path])

    swarm_idx = SWARM_DIR / ("swarm_index_qwen4.json" if model_key == "qwen4" else "swarm_index.json")
    gw_model_flag = "--inkling-url" if model_key == "inkling" else "--qwen4-url"
    gw_env = os.environ.copy()
    gw_env["PYTHONPATH"] = str(SRC_DIR)
    gw_cmd = [
        sys.executable, "-m", "cartridge_forge.cli", "serve-gateway",
        "--swarm-index", str(swarm_idx),
        "--backend-engine", "strata",
        gw_model_flag, f"http://127.0.0.1:{port_srv}",
        "--host", "127.0.0.1",
        "--port", str(port_gw),
    ]

    srv_proc = gw_proc = None
    try:
        with srv_log.open("w", encoding="utf-8") as sfh, gw_log.open("w", encoding="utf-8") as gfh:
            t_boot0 = time.perf_counter()
            srv_proc = subprocess.Popen(srv_cmd, stdout=sfh, stderr=subprocess.STDOUT, env=srv_env, cwd=str(REPO_ROOT))
            if not _wait_health(f"http://127.0.0.1:{port_srv}/health", timeout_s=240, proc=srv_proc):
                return {"name": name, "status": "FAIL_SERVER_BOOT", "log": str(srv_log)}
            boot_s = round(time.perf_counter() - t_boot0, 2)
            vram_idle = _vram_used_mib()

            gw_proc = subprocess.Popen(gw_cmd, stdout=gfh, stderr=subprocess.STDOUT, env=gw_env, cwd=str(REPO_ROOT))
            if not _wait_health(f"http://127.0.0.1:{port_gw}/health", timeout_s=60, proc=gw_proc):
                return {"name": name, "status": "FAIL_GW_BOOT", "log": str(gw_log)}

            gw_model = "inkling-2-mini" if model_key == "inkling" else "qwen4-35b-a3b"
            m1 = [
                {"role": "user", "content": "In Rust using Cargo and clap, write a concise unified diff fixing a missing short flag '-v' and explain in 3 bullet points."}
            ]
            # 1) Gateway E2E turn (278 KVTC cartridge injection active)
            gw_body = json.dumps({"model": gw_model, "messages": m1, "temperature": 0.0, "max_tokens": 160, "stream": False}).encode("utf-8")
            t_gw0 = time.perf_counter()
            with urllib.request.urlopen(
                urllib.request.Request(f"http://127.0.0.1:{port_gw}/v1/chat/completions", data=gw_body, headers={"Content-Type": "application/json"}, method="POST"),
                timeout=240,
            ) as gresp:
                gdata = json.loads(gresp.read().decode("utf-8"))
            dt_gw = time.perf_counter() - t_gw0
            gctok = int((gdata.get("usage") or {}).get("completion_tokens") or 0)
            r1_gw = {"total_s": round(dt_gw, 2), "completion_tokens": gctok, "e2e_tps": round(gctok / max(1e-6, dt_gw), 2)}
            vram_peak = _vram_used_mib()

            # 2) Direct SSE standard mode (exact TTFT & pure decode_tps, identical prompt to llama.cpp tuner)
            r_std = _sse_direct_metrics(f"http://127.0.0.1:{port_srv}/v1/chat/completions", gw_model, m1, max_tokens=160, enable_thinking=True)
            vram_peak = max(vram_peak, _vram_used_mib())

            # 3) Direct SSE fast non-thinking mode (identical prompt to llama.cpp tuner!)
            m_fast = [{"role": "user", "content": "Write a 20-line Python function implementing binary search with edge-case checks."}]
            r_fast = _sse_direct_metrics(f"http://127.0.0.1:{port_srv}/v1/chat/completions", gw_model, m_fast, max_tokens=160, enable_thinking=False)
            vram_peak = max(vram_peak, _vram_used_mib())

            # 4) Direct SSE ~6K-8K prefill test (identical prompt to llama.cpp tuner!)
            long_ctx = ("// Rust Cargo workspace 262K prefill benchmark probe line.\n" * 520)
            m_long = [{"role": "user", "content": long_ctx + "\nSummarize the repeated comment in one short sentence."}]
            r_long = _sse_direct_metrics(f"http://127.0.0.1:{port_srv}/v1/chat/completions", gw_model, m_long, max_tokens=64, enable_thinking=False)
            vram_peak = max(vram_peak, _vram_used_mib())

            return {
                "name": name,
                "engine": "strata",
                "status": "OK",
                "model_key": model_key,
                "ctx_size": 262144,
                "boot_s": boot_s,
                "vram_idle_mib": vram_idle,
                "vram_peak_mib": vram_peak,
                "gateway_kvtc_turn1": r1_gw,
                "standard_mode": r_std,
                "fast_nothink_mode": r_fast,
                "prefill_6k": r_long,
            }
    finally:
        for p in (gw_proc, srv_proc):
            if p and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
        time.sleep(2.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["qwen4"])
    ap.add_argument("--use-wsl-avx-build", action="store_true", help="Use custom compiled Linux AVX1+SM86 Strata binary.")
    ap.add_argument("--cuda-lib-dir", default="", help="Optional LD_LIBRARY_PATH dir for custom CUDA libs.")
    ap.add_argument("--out", default="artifacts/local_bench_logs/sm86_262k/strata_262k_results.json")
    args = ap.parse_args()

    results: list[dict[str, Any]] = []
    if "qwen4" in args.models:
        if args.use_wsl_avx_build:
            q4_exe = str(REPO_ROOT / "runtime_engines" / "strata-q4-lite-avx-sm86" / "strata")
        else:
            q4_exe = str(REPO_ROOT / "runtime_engines" / "strata-q4-lite" / "strata.exe")
        pack_dir = str(REPO_ROOT / "runtime_engines" / "strata_packs" / "qwen4-trunk40" / "pack")
        trunk_gguf = str(REPO_ROOT / "runtime_engines" / "strata_packs" / "qwen4-trunk40" / "qwen4-35b-a3b-trunk40.gguf")
        ple_gguf = str(REPO_ROOT / "models" / "qwen4-35b-a3b" / "Qwen4-35B-A3B-UD-IQ3_S-00002-of-00002.gguf")
        prof_bin = str(REPO_ROOT / "runtime_engines" / "strata_packs" / "qwen4-trunk40" / "expert-profile.bin")

        for kv_fmt in ("q4_0", "int8"):
            env_map = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
            if args.cuda_lib_dir:
                env_map["LD_LIBRARY_PATH"] = f"{args.cuda_lib_dir}:{os.environ.get('LD_LIBRARY_PATH', '')}"
            cfg = {
                "exe": q4_exe,
                "log": str(REPO_ROOT / "artifacts" / "local_bench_logs" / "sm86_262k" / f"strata_avx_qwen4_262k_{kv_fmt}_engine.log"),
                "args": [
                    "--pack", pack_dir,
                    "--native", trunk_gguf,
                    "--native-dense-gguf", trunk_gguf,
                    "--ple-gguf", ple_gguf,
                    "--ple-io", "ram",
                    "--expert-profile", prof_bin,
                    "--expert-cache", "auto",
                    "--kv-grow",
                    "--prefill", "4096",
                    "--max-context", "262144",
                    "--kv", kv_fmt,
                    "--spec", "2",
                    "--vram-reserve-mib", "768",
                ],
                "gpu": [0],
                "env": env_map,
            }
            results.append(bench_strata_config(
                f"strata_qwen4_262k_{kv_fmt}",
                "qwen4",
                cfg,
                tokenizer_path=str(Path(pack_dir) / "tokenizer"),
            ))

    if "inkling" in args.models:
        ink_exe = str(REPO_ROOT / "runtime_engines" / "strata-inkling" / "strata-inkling.exe")
        ink_gguf = str(REPO_ROOT / "models" / "inkling-2-mini" / "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf")
        if Path(ink_exe).is_file():
            cfg = {
                "exe": ink_exe,
                "arch": "inkling2_loop",
                "args": [
                    "--model", ink_gguf,
                    "--max-context", "262144",
                    "--kv", "q4_0",
                    "--vram-reserve-mib", "768",
                ],
                "gpu": [0],
                "env": {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"},
            }
            results.append(bench_strata_config("strata_inkling_262k_q4_0", "inkling", cfg))
        else:
            results.append({"name": "strata_inkling_262k_q4_0", "status": "MISSING_ENGINE", "exe": ink_exe})

    out_p = REPO_ROOT / args.out
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
