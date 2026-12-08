#!/usr/bin/env python3
"""20 GB VRAM Ampere (SM86) 262K-context throughput & TTFT benchmark with live LoRAs + KVTC cartridges."""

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
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cartridge_forge.swarm_gateway import HOTPOOL_LORA_IDS

LLAMA_SERVER = REPO_ROOT / "runtime_engines" / "llama-cpp-cuda" / "llama-server.exe"
SWARM_DIR = REPO_ROOT / "runtime_swarm"

POLYGLOT_PRIORITY = [
    "lora-code-polyglot-systems",
    "lora-code-polyglot-web-jvm",
    "lora-code-concise-diff-apply",
    "lora-code-python-multihunk",
]
DROP_FOR_16_CAP = {
    "lora-sci-lean4-formal",
    "lora-sci-bio-chem",
    "lora-cs-formal-administrative-drafting",
    "lora-qwen-concise-math-stem",
}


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


def _wait_health(url: str, timeout_s: int = 180, proc: subprocess.Popen | None = None) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.8)
    return False


def _stream_chat_metrics(url: str, model: str, messages: list[dict[str, str]], max_tokens: int = 128) -> dict[str, Any]:
    body = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "stream": True,
        }
    ).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    tokens_out = 0
    chunks: list[str] = []
    timings: dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=240) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                obj = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if "timings" in obj and isinstance(obj["timings"], dict):
                timings = obj["timings"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or delta.get("reasoning_content") or ""
                if txt:
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    tokens_out += 1
                    chunks.append(txt)
    t_end = time.perf_counter()
    ttft_ms = round(((first_tok_t or t_end) - t0) * 1000.0, 1)
    gen_s = max(1e-6, t_end - (first_tok_t or t0))
    # Fallback non-stream check if gateway buffered the response
    full_text = "".join(chunks)
    pred_tps = timings.get("predicted_per_second") or round(tokens_out / gen_s, 2)
    prompt_tps = timings.get("prompt_per_second")
    return {
        "ttft_ms": ttft_ms,
        "total_s": round(t_end - t0, 2),
        "stream_chunks": tokens_out,
        "decode_tps": round(float(pred_tps), 2),
        "prompt_tps": round(float(prompt_tps), 2) if prompt_tps else None,
        "output_preview": full_text[:120].replace("\n", " "),
    }


def _nonstream_gateway_metrics(url: str, model: str, messages: list[dict[str, str]], max_tokens: int = 128) -> dict[str, Any]:
    body = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "stream": False,
        }
    ).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=240) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    usage = data.get("usage") or {}
    timings = data.get("timings") or {}
    ctok = int(usage.get("completion_tokens") or timings.get("predicted_n") or 0)
    ptok = int(usage.get("prompt_tokens") or timings.get("prompt_n") or 0)
    ttft_ms = round(float(timings.get("prompt_ms") or (dt * 1000.0)), 1)
    decode_tps = round(float(timings.get("predicted_per_second") or (ctok / max(1e-6, dt))), 2)
    prompt_tps = round(float(timings.get("prompt_per_second") or 0.0), 2)
    meta = data.get("orchestrator_meta") or {}
    return {
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "ttft_ms": ttft_ms,
        "total_s": round(dt, 2),
        "decode_tps": decode_tps,
        "prompt_tps": prompt_tps,
        "selected_loras": meta.get("selected_loras"),
        "selected_cartridge": meta.get("selected_cartridge"),
        "kvtc_decompressed": meta.get("kvtc_decompressed"),
    }


def _lora_args(model_key: str) -> str:
    hotpool = POLYGLOT_PRIORITY + [x for x in HOTPOOL_LORA_IDS if x not in DROP_FOR_16_CAP and x not in POLYGLOT_PRIORITY]
    if model_key == "inkling":
        smini = SWARM_DIR / "super_mini_adapters" / "lora-super-mini-inkling2.gguf"
        ldir = SWARM_DIR / "loras_inkling2"
    elif model_key == "qwen38":
        smini = SWARM_DIR / "super_mini_adapters" / "lora-super-mini-qwen35.gguf"
        ldir = SWARM_DIR / "loras_qwen35"
    else:
        smini = SWARM_DIR / "super_mini_adapters" / "lora-super-mini-qwen4-35b-a3b.gguf"
        ldir = SWARM_DIR / "loras_qwen4_35b_a3b"
    def _rel(p: Path) -> str:
        return p.relative_to(REPO_ROOT).as_posix()

    items = [f"{_rel(smini)}:0.0"]
    for lid in hotpool[:15]:
        lp = ldir / f"{lid}.gguf"
        if lp.is_file():
            items.append(f"{_rel(lp)}:0.0")
    return ",".join(items)


def bench_llama_config(
    name: str,
    model_key: str,
    model_path: Path,
    extra_args: list[str],
    ctx_size: int = 262144,
    port_srv: int = 8192,
    port_gw: int = 8193,
) -> dict[str, Any]:
    log_dir = REPO_ROOT / "artifacts" / "local_bench_logs" / "sm86_262k"
    log_dir.mkdir(parents=True, exist_ok=True)
    srv_log = log_dir / f"{name}_srv.log"
    gw_log = log_dir / f"{name}_gw.log"

    lora_str = _lora_args(model_key)
    cmd = [
        str(LLAMA_SERVER),
        "-m", str(model_path),
        "--host", "127.0.0.1",
        "--port", str(port_srv),
        "--jinja",
        "-c", str(ctx_size),
        "-np", "1",
        "-fa", "on",
        "-b", "2048",
        "-ub", "512",
        "--lora-scaled", lora_str,
        *extra_args,
    ]
    if model_key == "inkling":
        tpl = SWARM_DIR / "inkling_cured.jinja"
        if tpl.is_file():
            cmd.extend(["--chat-template-file", str(tpl)])

    swarm_idx = SWARM_DIR / ("swarm_index_qwen4.json" if model_key == "qwen4" else "swarm_index.json")
    gw_model_flag = "--inkling-url" if model_key == "inkling" else "--qwen-url"
    gw_cmd = [
        sys.executable, "-m", "cartridge_forge.cli", "serve-gateway",
        "--swarm-index", str(swarm_idx),
        gw_model_flag, f"http://127.0.0.1:{port_srv}",
        "--host", "127.0.0.1",
        "--port", str(port_gw),
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC_DIR)

    srv_proc = gw_proc = None
    try:
        with srv_log.open("w", encoding="utf-8") as sfh, gw_log.open("w", encoding="utf-8") as gfh:
            t_boot0 = time.perf_counter()
            srv_proc = subprocess.Popen(cmd, stdout=sfh, stderr=subprocess.STDOUT, cwd=str(REPO_ROOT))
            if not _wait_health(f"http://127.0.0.1:{port_srv}/health", timeout_s=180, proc=srv_proc):
                return {"name": name, "status": "FAIL_SERVER_BOOT", "log": str(srv_log)}
            boot_s = round(time.perf_counter() - t_boot0, 2)
            vram_idle = _vram_used_mib()

            gw_proc = subprocess.Popen(gw_cmd, stdout=gfh, stderr=subprocess.STDOUT, env=env, cwd=str(REPO_ROOT))
            if not _wait_health(f"http://127.0.0.1:{port_gw}/health", timeout_s=60, proc=gw_proc):
                return {"name": name, "status": "FAIL_GW_BOOT", "log": str(gw_log)}

            gw_model = "inkling-2-mini" if model_key == "inkling" else ("qwen4-35b-a3b" if model_key == "qwen4" else "qwen3.8-27b")
            # Turn 1: triggers polyglot Rust LoRA + Pillar-10 Rust Cargo cartridge
            m1 = [
                {"role": "user", "content": "In Rust using Cargo and clap, write a concise unified diff fixing a missing short flag '-v' and explain in 3 bullet points."}
            ]
            # Warmup / Turn 1
            r1 = _nonstream_gateway_metrics(f"http://127.0.0.1:{port_gw}/v1/chat/completions", gw_model, m1, max_tokens=160)
            vram_peak = _vram_used_mib()
            # Turn 2: multi-turn APC prefix hit check (same first_user_idx cartridge!)
            m2 = m1 + [
                {"role": "assistant", "content": "Here is the unified diff adding short flag '-v' in clap."},
                {"role": "user", "content": "Now add a unit test verifying '-v' parses cleanly in 20 lines."},
            ]
            r2 = _nonstream_gateway_metrics(f"http://127.0.0.1:{port_gw}/v1/chat/completions", gw_model, m2, max_tokens=160)
            # Medium-long context prefill test (~4K tokens)
            long_ctx = ("// Rust module benchmark line for 262K context TTFT test.\n" * 350)
            m_long = [{"role": "user", "content": long_ctx + "\nSummarize the repeated comment above in one sentence."}]
            r_long = _nonstream_gateway_metrics(f"http://127.0.0.1:{port_gw}/v1/chat/completions", gw_model, m_long, max_tokens=64)

            return {
                "name": name,
                "status": "OK",
                "model_key": model_key,
                "ctx_size": ctx_size,
                "extra_args": extra_args,
                "boot_s": boot_s,
                "vram_idle_mib": vram_idle,
                "vram_peak_mib": vram_peak,
                "turn1_lora_cart": r1,
                "turn2_apc_hit": r2,
                "long_4k_prefill": r_long,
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
    ap.add_argument("--models", nargs="+", default=["inkling", "qwen38"])
    ap.add_argument("--out", default="artifacts/local_bench_logs/sm86_262k/llama_262k_results.json")
    args = ap.parse_args()

    results: list[dict[str, Any]] = []
    if "inkling" in args.models:
        ink_m = REPO_ROOT / "models" / "inkling-2-mini" / "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
        ink_d = REPO_ROOT / "models" / "inkling-2-mini" / "dspark-Inkling-2-Mini-Q8_0.gguf"
        results.append(bench_llama_config(
            "inkling_262k_q8kv_ngl99", "inkling", ink_m,
            ["-ngl", "99", "-ctk", "q8_0", "-ctv", "q8_0", "-md", str(ink_d), "--spec-draft-n-max", "4"],
        ))
        results.append(bench_llama_config(
            "inkling_262k_q4kv_ngl99", "inkling", ink_m,
            ["-ngl", "99", "-ctk", "q4_0", "-ctv", "q4_0", "-md", str(ink_d), "--spec-draft-n-max", "4"],
        ))

    if "qwen38" in args.models:
        q38_m = REPO_ROOT / "models" / "qwen3.8-27b" / "Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf"
        results.append(bench_llama_config(
            "qwen38_262k_q4kv_mtp_ngl99", "qwen38", q38_m,
            ["-ngl", "99", "-ctk", "q4_0", "-ctv", "q4_0", "--spec-type", "draft-mtp", "--spec-draft-n-max", "3"],
        ))

    if "qwen4" in args.models:
        q4_m = REPO_ROOT / "models" / "qwen4-35b-a3b" / "Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf"
        # Note: all-40-layer GPU (19,967 MiB) spills into Windows WDDM Shared Memory (3.14 tps prefill).
        # Sweep clean zero-WDDM-spill hybrid MoE splits (<= 18.8 GiB VRAM) with 262K q4_0 KV + MTP + 16 LoRAs + 278 KVTC:
        # Candidate 1: blk 0..32 MoE on GPU (~19.5 GB VRAM), PLE + blk 33..40 MoE on CPU + MTP n=4
        results.append(bench_llama_config(
            "qwen4_262k_q4kv_hybrid_blk33_mtp4", "qwen4", q4_m,
            ["-ngl", "99", "-ctk", "q4_0", "-ctv", "q4_0", "-ot", "per_layer_token_embd.*=CPU", "-ot", "blk\\.(3[3-9]|40)\\.ffn_.*_exps\\.=CPU", "--spec-type", "draft-mtp", "--spec-draft-n-max", "4", "-t", "12", "-tb", "16"],
        ))
        # Candidate 2: blk 0..31 MoE on GPU (~19.2 GB VRAM), PLE + blk 32..40 MoE on CPU + MTP n=4
        results.append(bench_llama_config(
            "qwen4_262k_q4kv_hybrid_blk32_mtp4", "qwen4", q4_m,
            ["-ngl", "99", "-ctk", "q4_0", "-ctv", "q4_0", "-ot", "per_layer_token_embd.*=CPU", "-ot", "blk\\.(3[2-9]|40)\\.ffn_.*_exps\\.=CPU", "--spec-type", "draft-mtp", "--spec-draft-n-max", "4", "-t", "12", "-tb", "16"],
        ))

    out_p = REPO_ROOT / args.out
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
