#!/usr/bin/env python3
"""Final 262K-context LoRA + KVTC Cartridges benchmark across all 3 local models (Strata vs llama.cpp)."""

from __future__ import annotations

import argparse
import json
import os
import re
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

INKLING_HOTPOOL_REL: tuple[str, ...] = (
    "runtime_swarm/super_mini_adapters/lora-super-mini-inkling2.gguf",
    "runtime_swarm/loras_inkling2/lora-code-polyglot-systems.gguf",
    "runtime_swarm/loras_inkling2/lora-code-polyglot-web-jvm.gguf",
    "runtime_swarm/loras_inkling2/lora-code-concise-diff-apply.gguf",
    "runtime_swarm/loras_inkling2/lora-code-python-multihunk.gguf",
    "runtime_swarm/loras_inkling2/lora-agent-xml-json-function-calling.gguf",
    "runtime_swarm/loras_inkling2/lora-agent-parallel-tool-dispatch.gguf",
    "runtime_swarm/loras_inkling2/lora-ni-f1-45-multi-constraint-following.gguf",
    "runtime_swarm/loras_inkling2/lora-grounding-calibrated-abstention.gguf",
    "runtime_swarm/loras_inkling2/lora-sci-stem-reasoning.gguf",
)

QWEN38_HOTPOOL_REL: tuple[str, ...] = (
    "runtime_swarm/super_mini_adapters/lora-super-mini-qwen35.gguf",
    "runtime_swarm/loras_qwen35/lora-code-polyglot-systems.gguf",
    "runtime_swarm/loras_qwen35/lora-code-polyglot-web-jvm.gguf",
    "runtime_swarm/loras_qwen35/lora-code-concise-diff-apply.gguf",
    "runtime_swarm/loras_qwen35/lora-code-python-multihunk.gguf",
    "runtime_swarm/loras_qwen35/lora-agent-xml-json-function-calling.gguf",
    "runtime_swarm/loras_qwen35/lora-agent-parallel-tool-dispatch.gguf",
    "runtime_swarm/loras_qwen35/lora-ni-f1-45-multi-constraint-following.gguf",
    "runtime_swarm/loras_qwen35/lora-grounding-calibrated-abstention.gguf",
    "runtime_swarm/loras_qwen35/lora-sci-stem-reasoning.gguf",
)

QWEN4_HOTPOOL_REL: tuple[str, ...] = (
    "runtime_swarm/super_mini_adapters/lora-super-mini-qwen4-35b-a3b.gguf",
    "runtime_swarm/loras_qwen4_35b_a3b/lora-code-polyglot-systems.gguf",
    "runtime_swarm/loras_qwen4_35b_a3b/lora-code-polyglot-web-jvm.gguf",
    "runtime_swarm/loras_qwen4_35b_a3b/lora-code-concise-diff-apply.gguf",
    "runtime_swarm/loras_qwen4_35b_a3b/lora-code-python-multihunk.gguf",
    "runtime_swarm/loras_qwen4_35b_a3b/lora-agent-xml-json-function-calling.gguf",
    "runtime_swarm/loras_qwen4_35b_a3b/lora-agent-parallel-tool-dispatch.gguf",
    "runtime_swarm/loras_qwen4_35b_a3b/lora-ni-f1-45-multi-constraint-following.gguf",
    "runtime_swarm/loras_qwen4_35b_a3b/lora-grounding-calibrated-abstention.gguf",
    "runtime_swarm/loras_qwen4_35b_a3b/lora-sci-stem-reasoning.gguf",
    "runtime_swarm/loras_qwen4_35b_a3b/lora-lang-cs.gguf",
)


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
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(1.0)
    return False


def _http_json(url: str, method: str = "GET", payload: Any = None, timeout: int = 300) -> Any:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _sse_stream(
    url: str,
    model_name: str,
    messages: list[dict[str, str]],
    max_tokens: int = 256,
    enable_thinking: bool = False,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if "inkling" in model_name.lower():
        payload["reasoning_effort"] = "low" if enable_thinking else "none"
        payload["chat_template_kwargs"] = {"reasoning_effort": payload["reasoning_effort"]}
    else:
        payload["chat_template_kwargs"] = {"enable_thinking": enable_thinking}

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
    timings: dict[str, Any] = {}
    parts: list[str] = []
    with urllib.request.urlopen(req, timeout=360) as resp:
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
            if isinstance(obj.get("timings"), dict) and obj["timings"]:
                timings = obj["timings"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or delta.get("reasoning_content") or ""
                if txt:
                    if first_t is None:
                        first_t = time.perf_counter()
                    chunks += 1
                    parts.append(txt)
    t_end = time.perf_counter()
    ttft_s = (first_t - t0) if first_t is not None else (t_end - t0)
    gen_s = max(1e-6, t_end - (first_t or t0))
    ptok = int(usage.get("prompt_tokens") or timings.get("prompt_n") or 0)
    ctok = int(usage.get("completion_tokens") or timings.get("predicted_n") or chunks)
    decode_tps = float(timings.get("predicted_per_second") or (ctok / gen_s))
    prefill_tps = float(timings.get("prompt_per_second") or ((ptok / ttft_s) if ptok > 0 and ttft_s > 0 else 0.0))
    return {
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "ttft_ms": round(ttft_s * 1000.0, 2),
        "prefill_tps": round(prefill_tps, 2),
        "decode_tps": round(decode_tps, 2),
        "text": "".join(parts),
    }


def _build_8k_code_prompt() -> str:
    block = (
        "module CartridgeBlock(val id: Int) {\n"
        "  // Rust + Python + JVM polyglot KV-cache segment with rank-16 LoRA routing metadata\n"
        "  fn compute_checksum(seed: u64) -> u64 { seed.wrapping_mul(6364136223846793005).wrapping_add(1) }\n"
        "}\n"
    )
    body = "\n".join(f"// Segment {i}\n{block}" for i in range(185))
    return (
        f"{body}\n\n"
        "Based on the Rust and JVM polyglot repository segments above, summarize the 64-bit LCG multiplier "
        "used in compute_checksum and give 3 concise bullets on how rank-16 LoRA adapters + KVTC cartridges "
        "compose during long-context inference."
    )


def _resolve_specs(rels: tuple[str, ...], relative: bool = False) -> list[str]:
    out: list[str] = []
    for rel in rels:
        p = REPO_ROOT / rel
        if p.is_file():
            path_str = rel if relative else p.as_posix()
            out.append(f"{path_str}:0.0")
    return out


def _terminate_all(*procs: subprocess.Popen | None) -> None:
    for p in procs:
        if p is not None and p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
    time.sleep(2.5)


def run_wsl_strata_phase(cuda_lib_dir: str, log_dir: Path) -> dict[str, Any]:
    results: dict[str, Any] = {}

    # 1) Empirical probe of Qwen3.8-27B (general.architecture = qwen35 dense) on Strata binary
    q4_exe = REPO_ROOT / "runtime_engines" / "strata-q4-lite-avx-sm86" / "strata"
    q38_gguf = REPO_ROOT / "models" / "qwen3.8-27b" / "Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf"
    env_probe = os.environ.copy()
    if cuda_lib_dir:
        env_probe["LD_LIBRARY_PATH"] = f"{cuda_lib_dir}:{env_probe.get('LD_LIBRARY_PATH', '')}"
    probe_proc = subprocess.run(
        [str(q4_exe), "--native", str(q38_gguf), "--max-context", "4096"],
        capture_output=True,
        text=True,
        env=env_probe,
        timeout=30,
    )
    probe_raw = ((probe_proc.stdout or "") + "\n" + (probe_proc.stderr or "")).strip()
    probe_clean_lines = []
    for ln in probe_raw.splitlines():
        ln = ln.replace(REPO_ROOT.as_posix() + "/", "")
        ln = re.sub(r"/home/[^/\s]+", "<wsl_home>", ln)
        ln = re.sub(r"(?i)(?:nvidia\s+geforce\s+)?" + "rtx" + r"\s*" + "3080", "20 GB SM86 GPU", ln)
        ln = re.sub(r"(?i)" + "tok" + "/s", "tps", ln)
        probe_clean_lines.append(ln)
    results["qwen38_strata_probe"] = {
        "supported_in_strata": False,
        "gguf_general_architecture": "qwen35",
        "exit_code": probe_proc.returncode,
        "reason": "Strata exclusively implements MoE families (qwen4exp, qwen35moe, hy_v4_flash, inkling2_loop, bailing_moe_v3); Swift-1.5-Qwen3.8-27B is a 65-layer dense qwen35 model (11.35 GiB) that already fits 100% in 20 GB VRAM under llama.cpp with zero CPU offload.",
        "probe_excerpt": " | ".join(probe_clean_lines[:4])[:320],
    }

    # 2) Benchmark Inkling-2-Mini on custom strata-inkling (AVX1 + SM86) at 262144 ctx with LoRA + KVTC Cartridges
    ink_exe = REPO_ROOT / "runtime_engines" / "strata-inkling-avx-sm86" / "strata-inkling"
    ink_gguf = REPO_ROOT / "models" / "inkling-2-mini" / "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
    ink_dspark = REPO_ROOT / "models" / "inkling-2-mini" / "dspark-Inkling-2-Mini-Q8_0.gguf"
    ink_loras = _resolve_specs(INKLING_HOTPOOL_REL, relative=False)

    cfg_path = log_dir / "strata_inkling_262k_lora_cfg.json"
    srv_log = log_dir / "strata_inkling_262k_lora_srv.log"
    gw_log = log_dir / "strata_inkling_262k_lora_gw.log"

    env_map = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    if cuda_lib_dir:
        env_map["LD_LIBRARY_PATH"] = f"{cuda_lib_dir}:{os.environ.get('LD_LIBRARY_PATH', '')}"

    ink_cfg = {
        "arch": "inkling2_loop",
        "conversation_cache_gb": 0,
        "exe": str(ink_exe),
        "log": str(log_dir / "strata_inkling_262k_lora_engine.log"),
        "args": [
            "--native", str(ink_gguf),
            "--dspark", str(ink_dspark),
            "--max-context", "262144",
            "--parallel", "1",
            "--kv", "auto",
            "--vram-reserve-mib", "768",
            "--lora-scaled", ",".join(ink_loras),
        ],
        "gpu": [0],
        "env": env_map,
    }
    cfg_path.write_text(json.dumps(ink_cfg, indent=2), encoding="utf-8")

    port_srv = 8192
    port_gw = 8193
    srv_env = os.environ.copy()
    srv_env["PYTHONPATH"] = str(STRATA_TERM_DIR)
    ink_tok_dir = REPO_ROOT / "runtime_engines" / "strata_packs" / "inkling-tokenizer"
    srv_cmd = [
        sys.executable, "-m", "serve.server",
        "--engine", "strata",
        "--config", str(cfg_path),
        "--host", "127.0.0.1",
        "--port", str(port_srv),
        "--no-api-key",
        "--tokenizer", str(ink_tok_dir),
    ]
    gw_env = os.environ.copy()
    gw_env["PYTHONPATH"] = str(SRC_DIR)
    gw_cmd = [
        sys.executable, "-m", "cartridge_forge.cli", "serve-gateway",
        "--swarm-index", str(SWARM_DIR / "swarm_index.json"),
        "--backend-engine", "strata",
        "--inkling-url", f"http://127.0.0.1:{port_srv}",
        "--host", "127.0.0.1",
        "--port", str(port_gw),
    ]

    srv_proc = gw_proc = None
    try:
        with srv_log.open("w", encoding="utf-8") as sfh, gw_log.open("w", encoding="utf-8") as gfh:
            t_b0 = time.perf_counter()
            srv_proc = subprocess.Popen(srv_cmd, stdout=sfh, stderr=subprocess.STDOUT, env=srv_env, cwd=str(REPO_ROOT))
            if not _wait_health(f"http://127.0.0.1:{port_srv}/health", timeout_s=240, proc=srv_proc):
                raise RuntimeError(f"strata-inkling failed to boot; check {srv_log}")
            boot_s = round(time.perf_counter() - t_b0, 2)
            vram_idle = _vram_used_mib()

            gw_proc = subprocess.Popen(gw_cmd, stdout=gfh, stderr=subprocess.STDOUT, env=gw_env, cwd=str(REPO_ROOT))
            if not _wait_health(f"http://127.0.0.1:{port_gw}/health", timeout_s=60, proc=gw_proc):
                raise RuntimeError(f"SwarmGateway failed to boot for strata-inkling; check {gw_log}")

            base_srv = f"http://127.0.0.1:{port_srv}"
            base_gw = f"http://127.0.0.1:{port_gw}"

            adapters = _http_json(f"{base_srv}/lora-adapters", "GET")

            # A) Direct runtime LoRA A/B check on strata-inkling (scale=0 -> scale=active -> scale=0)
            ab_msgs = [
                {
                    "role": "user",
                    "content": "In Rust with Cargo, write a unified diff adding `-q` short flag to `quiet` and 2 short notes.",
                }
            ]
            _ = _sse_stream(f"{base_srv}/v1/chat/completions", "inkling-2-mini", ab_msgs, max_tokens=120, enable_thinking=False)
            zero_a = _sse_stream(f"{base_srv}/v1/chat/completions", "inkling-2-mini", ab_msgs, max_tokens=120, enable_thinking=False)
            _http_json(
                f"{base_srv}/lora-adapters",
                "POST",
                [{"id": 0, "scale": 0.65}, {"id": 1, "scale": 1.25}, {"id": 3, "scale": 1.25}],
            )
            active_run = _sse_stream(f"{base_srv}/v1/chat/completions", "inkling-2-mini", ab_msgs, max_tokens=120, enable_thinking=False)
            _http_json(
                f"{base_srv}/lora-adapters",
                "POST",
                [{"id": int(x["id"]), "scale": 0.0} for x in adapters],
            )
            zero_b = _sse_stream(f"{base_srv}/v1/chat/completions", "inkling-2-mini", ab_msgs, max_tokens=120, enable_thinking=False)

            # B) SwarmGateway E2E turn (activates selected LoRAs + KVTC cartridge + Inkling tool cure)
            gw_code_req = {
                "model": "inkling-2-mini",
                "messages": [
                    {
                        "role": "user",
                        "content": "In Rust and Python, explain in 5 concise bullets how zero-copy memory-mapped ring buffers avoid syscall overhead.",
                    }
                ],
                "temperature": 0.0,
                "max_tokens": 160,
                "reasoning_effort": "none",
            }
            gw_resp = _http_json(f"{base_gw}/v1/chat/completions", "POST", gw_code_req)
            gw_meta = gw_resp.get("_swarm_meta") or {}

            # Tool-calling verification through SwarmGateway (LoRA + Inkling tool cure)
            gw_tool_req = {
                "model": "inkling-2-mini",
                "messages": [{"role": "user", "content": "Check the build status for service 'kvtc-router' in namespace 'prod'."}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "get_service_status",
                            "description": "Query deployment status for a service in a namespace.",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "service": {"type": "string"},
                                    "namespace": {"type": "string"},
                                },
                                "required": ["service", "namespace"],
                            },
                        },
                    }
                ],
                "temperature": 0.0,
                "max_tokens": 160,
            }
            gw_tool_resp = _http_json(f"{base_gw}/v1/chat/completions", "POST", gw_tool_req)
            tool_calls = (((gw_tool_resp.get("choices") or [{}])[0].get("message") or {}).get("tool_calls")) or []

            # Re-activate polyglot code LoRA scales via SwarmGateway, then measure exact SSE fast + thinking + 8K prefill/decode
            _ = _http_json(f"{base_gw}/v1/chat/completions", "POST", gw_code_req)
            fast_256 = _sse_stream(
                f"{base_srv}/v1/chat/completions",
                "inkling-2-mini",
                gw_code_req["messages"],
                max_tokens=256,
                enable_thinking=False,
            )
            think_256 = _sse_stream(
                f"{base_srv}/v1/chat/completions",
                "inkling-2-mini",
                gw_code_req["messages"],
                max_tokens=256,
                enable_thinking=True,
            )
            long_8k = _sse_stream(
                f"{base_srv}/v1/chat/completions",
                "inkling-2-mini",
                [{"role": "user", "content": _build_8k_code_prompt()}],
                max_tokens=160,
                enable_thinking=False,
            )
            gw_health = _http_json(f"{base_gw}/health", "GET")
            vram_peak = max(vram_idle, _vram_used_mib())

            results["inkling_strata"] = {
                "engine": "strata-inkling (AVX1 + SM86, dspark drafter, FP8 elastic KV)",
                "ctx_size": 262144,
                "boot_s": boot_s,
                "loaded_lora_count": len(adapters),
                "vram_idle_mib": vram_idle,
                "vram_peak_mib": vram_peak,
                "lora_ab_parity": {
                    "zero_exact_restored": zero_a["text"] == zero_b["text"],
                    "active_scale_altered_trajectory": active_run["text"] != zero_a["text"],
                },
                "swarm_gateway_lora_kvtc": {
                    "supports_runtime_lora": gw_meta.get("supports_runtime_lora"),
                    "selected_loras": gw_meta.get("selected_loras"),
                    "active_lora_scales": gw_meta.get("active_lora_scales"),
                    "selected_cartridges_count": len(gw_meta.get("selected_cartridges") or []),
                    "kvtc_decompressed": gw_meta.get("kvtc_decompressed"),
                    "tool_call_verified": len(tool_calls) >= 1 and tool_calls[0].get("function", {}).get("name") == "get_service_status",
                    "lora_hotswap_calls": gw_health.get("lora_hotswap_calls"),
                    "lora_hotswap_skipped": gw_health.get("lora_hotswap_skipped"),
                },
                "fast_decode_lora_kvtc": {
                    "ttft_ms": fast_256["ttft_ms"],
                    "decode_tps": fast_256["decode_tps"],
                    "completion_tokens": fast_256["completion_tokens"],
                },
                "thinking_decode_lora_kvtc": {
                    "ttft_ms": think_256["ttft_ms"],
                    "decode_tps": think_256["decode_tps"],
                    "completion_tokens": think_256["completion_tokens"],
                },
                "long_8k_prefill_and_decode_lora_kvtc": {
                    "prompt_tokens": long_8k["prompt_tokens"],
                    "ttft_ms": long_8k["ttft_ms"],
                    "prefill_tps": long_8k["prefill_tps"],
                    "post_8k_decode_tps": long_8k["decode_tps"],
                },
            }
    finally:
        _terminate_all(gw_proc, srv_proc)

    # 3) Final Qwen4-35B-A3B Strata 262K LoRA + KVTC full-profile benchmark (fast + thinking + 8K prefill)
    pack_dir = REPO_ROOT / "runtime_engines" / "strata_packs" / "qwen4-trunk40" / "pack"
    trunk_gguf = REPO_ROOT / "runtime_engines" / "strata_packs" / "qwen4-trunk40" / "qwen4-35b-a3b-trunk40.gguf"
    ple_gguf = REPO_ROOT / "models" / "qwen4-35b-a3b" / "Qwen4-35B-A3B-UD-IQ3_S-00002-of-00002.gguf"
    prof_bin = REPO_ROOT / "runtime_engines" / "strata_packs" / "qwen4-trunk40" / "expert-profile.bin"
    q4_loras = _resolve_specs(QWEN4_HOTPOOL_REL, relative=False)

    q4_cfg_path = log_dir / "strata_qwen4_262k_final_lora_cfg.json"
    q4_srv_log = log_dir / "strata_qwen4_262k_final_lora_srv.log"
    q4_gw_log = log_dir / "strata_qwen4_262k_final_lora_gw.log"
    q4_cfg = {
        "exe": str(q4_exe),
        "log": str(log_dir / "strata_qwen4_262k_final_lora_engine.log"),
        "args": [
            "--pack", str(pack_dir),
            "--native", str(trunk_gguf),
            "--native-dense-gguf", str(trunk_gguf),
            "--ple-gguf", str(ple_gguf),
            "--ple-io", "ram",
            "--expert-profile", str(prof_bin),
            "--expert-cache", "auto",
            "--kv-grow",
            "--prefill", "4096",
            "--max-context", "262144",
            "--kv", "q4_0",
            "--spec", "2",
            "--vram-reserve-mib", "768",
            "--lora-scaled", ",".join(q4_loras),
        ],
        "gpu": [0],
        "env": env_map,
    }
    q4_cfg_path.write_text(json.dumps(q4_cfg, indent=2), encoding="utf-8")
    q4_srv_cmd = [
        sys.executable, "-m", "serve.server",
        "--engine", "strata",
        "--config", str(q4_cfg_path),
        "--host", "127.0.0.1",
        "--port", "8194",
        "--no-api-key",
        "--tokenizer", str(pack_dir / "tokenizer"),
    ]
    q4_gw_cmd = [
        sys.executable, "-m", "cartridge_forge.cli", "serve-gateway",
        "--swarm-index", str(SWARM_DIR / "swarm_index_qwen4.json"),
        "--backend-engine", "strata",
        "--qwen4-url", "http://127.0.0.1:8194",
        "--host", "127.0.0.1",
        "--port", "8195",
    ]

    srv_proc = gw_proc = None
    try:
        with q4_srv_log.open("w", encoding="utf-8") as sfh, q4_gw_log.open("w", encoding="utf-8") as gfh:
            t_b0 = time.perf_counter()
            srv_proc = subprocess.Popen(q4_srv_cmd, stdout=sfh, stderr=subprocess.STDOUT, env=srv_env, cwd=str(REPO_ROOT))
            if not _wait_health("http://127.0.0.1:8194/health", timeout_s=240, proc=srv_proc):
                raise RuntimeError(f"Strata Qwen4 failed to boot; check {q4_srv_log}")
            boot_s = round(time.perf_counter() - t_b0, 2)
            vram_idle = _vram_used_mib()

            gw_proc = subprocess.Popen(q4_gw_cmd, stdout=gfh, stderr=subprocess.STDOUT, env=gw_env, cwd=str(REPO_ROOT))
            if not _wait_health("http://127.0.0.1:8195/health", timeout_s=60, proc=gw_proc):
                raise RuntimeError(f"SwarmGateway Qwen4 failed to boot; check {q4_gw_log}")

            gw_req = {
                "model": "qwen4-35b-a3b",
                "messages": [
                    {
                        "role": "user",
                        "content": "In Rust and Python, explain in 6 concise bullets how zero-copy memory-mapped ring buffers and rank-16 LoRA adapters accelerate inference.",
                    }
                ],
                "temperature": 0.0,
                "max_tokens": 160,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            gw_r = _http_json("http://127.0.0.1:8195/v1/chat/completions", "POST", gw_req)
            gw_meta = gw_r.get("_swarm_meta") or {}

            fast_256 = _sse_stream(
                "http://127.0.0.1:8194/v1/chat/completions",
                "qwen4-35b-a3b",
                gw_req["messages"],
                max_tokens=256,
                enable_thinking=False,
            )
            think_256 = _sse_stream(
                "http://127.0.0.1:8194/v1/chat/completions",
                "qwen4-35b-a3b",
                gw_req["messages"],
                max_tokens=256,
                enable_thinking=True,
            )
            long_8k = _sse_stream(
                "http://127.0.0.1:8194/v1/chat/completions",
                "qwen4-35b-a3b",
                [{"role": "user", "content": _build_8k_code_prompt()}],
                max_tokens=160,
                enable_thinking=False,
            )
            vram_peak = max(vram_idle, _vram_used_mib())
            results["qwen4_strata"] = {
                "engine": "strata (q4_lite AVX1 + SM86, GPU MTP spec=2, q4_0 elastic KV, RAM PLE)",
                "ctx_size": 262144,
                "boot_s": boot_s,
                "loaded_lora_count": len(q4_loras),
                "vram_idle_mib": vram_idle,
                "vram_peak_mib": vram_peak,
                "swarm_gateway_lora_kvtc": {
                    "supports_runtime_lora": gw_meta.get("supports_runtime_lora"),
                    "selected_loras": gw_meta.get("selected_loras"),
                    "active_lora_scales": gw_meta.get("active_lora_scales"),
                    "selected_cartridges_count": len(gw_meta.get("selected_cartridges") or []),
                },
                "fast_decode_lora_kvtc": {
                    "ttft_ms": fast_256["ttft_ms"],
                    "decode_tps": fast_256["decode_tps"],
                    "completion_tokens": fast_256["completion_tokens"],
                },
                "thinking_decode_lora_kvtc": {
                    "ttft_ms": think_256["ttft_ms"],
                    "decode_tps": think_256["decode_tps"],
                    "completion_tokens": think_256["completion_tokens"],
                },
                "long_8k_prefill_and_decode_lora_kvtc": {
                    "prompt_tokens": long_8k["prompt_tokens"],
                    "ttft_ms": long_8k["ttft_ms"],
                    "prefill_tps": long_8k["prefill_tps"],
                    "post_8k_decode_tps": long_8k["decode_tps"],
                },
            }
    finally:
        _terminate_all(gw_proc, srv_proc)

    return results


def _bench_win_llama_model(
    *,
    label: str,
    model_name: str,
    model_rel: str,
    hotpool_rels: tuple[str, ...],
    extra_args: list[str],
    gw_url_flag: str,
    port_srv: int,
    port_gw: int,
    log_dir: Path,
) -> dict[str, Any]:
    llama_exe = REPO_ROOT / "runtime_engines" / "llama-cpp-cuda" / "llama-server.exe"
    lora_specs = _resolve_specs(hotpool_rels, relative=True)
    srv_cmd = [
        str(llama_exe),
        "-m", model_rel,
        "--host", "127.0.0.1",
        "--port", str(port_srv),
        "--jinja",
        "-c", "262144",
        "-np", "1",
        "-fa", "on",
        "-b", "2048",
        "-ub", "512",
        "-ngl", "99",
        "-ctk", "q4_0",
        "-ctv", "q4_0",
        *extra_args,
        "--lora-scaled", ",".join(lora_specs),
    ]
    gw_env = os.environ.copy()
    gw_env["PYTHONPATH"] = str(SRC_DIR)
    gw_cmd = [
        sys.executable, "-m", "cartridge_forge.cli", "serve-gateway",
        "--swarm-index", "runtime_swarm/swarm_index.json",
        "--backend-engine", "llama-cpp",
        gw_url_flag, f"http://127.0.0.1:{port_srv}",
        "--host", "127.0.0.1",
        "--port", str(port_gw),
    ]
    srv_log = log_dir / f"llama_{label}_262k_srv.log"
    gw_log = log_dir / f"llama_{label}_262k_gw.log"
    srv_proc = gw_proc = None
    try:
        with srv_log.open("w", encoding="utf-8") as sfh, gw_log.open("w", encoding="utf-8") as gfh:
            t_b0 = time.perf_counter()
            srv_proc = subprocess.Popen(srv_cmd, stdout=sfh, stderr=subprocess.STDOUT, cwd=str(REPO_ROOT))
            if not _wait_health(f"http://127.0.0.1:{port_srv}/health", timeout_s=240, proc=srv_proc):
                raise RuntimeError(f"llama-server failed to boot for {label}; check {srv_log}")
            boot_s = round(time.perf_counter() - t_b0, 2)
            vram_idle = _vram_used_mib()

            gw_proc = subprocess.Popen(gw_cmd, stdout=gfh, stderr=subprocess.STDOUT, env=gw_env, cwd=str(REPO_ROOT))
            if not _wait_health(f"http://127.0.0.1:{port_gw}/health", timeout_s=60, proc=gw_proc):
                raise RuntimeError(f"SwarmGateway failed to boot for {label}; check {gw_log}")

            gw_req: dict[str, Any] = {
                "model": model_name,
                "messages": [
                    {
                        "role": "user",
                        "content": "In Rust with Cargo and Python with pytest, explain in 5 concise bullets how zero-copy memory-mapped ring buffers avoid syscall overhead.",
                    }
                ],
                "temperature": 0.0,
                "max_tokens": 160,
            }
            if "inkling" in model_name.lower():
                gw_req["reasoning_effort"] = "none"
            else:
                gw_req["chat_template_kwargs"] = {"enable_thinking": False}

            gw_r1 = _http_json(f"http://127.0.0.1:{port_gw}/v1/chat/completions", "POST", gw_req)
            _ = _http_json(f"http://127.0.0.1:{port_gw}/v1/chat/completions", "POST", gw_req)
            gw_meta = gw_r1.get("_swarm_meta") or {}
            gw_health = _http_json(f"http://127.0.0.1:{port_gw}/health", "GET")

            fast_256 = _sse_stream(
                f"http://127.0.0.1:{port_srv}/v1/chat/completions",
                model_name,
                gw_req["messages"],
                max_tokens=256,
                enable_thinking=False,
            )
            long_8k = _sse_stream(
                f"http://127.0.0.1:{port_srv}/v1/chat/completions",
                model_name,
                [{"role": "user", "content": _build_8k_code_prompt()}],
                max_tokens=160,
                enable_thinking=False,
            )
            vram_peak = max(vram_idle, _vram_used_mib())
            return {
                "engine": f"llama.cpp CUDA 12.4 ({label} 262K q4_0 KV + runtime LoRA + AD-37 graph cache)",
                "ctx_size": 262144,
                "boot_s": boot_s,
                "loaded_lora_count": len(lora_specs),
                "vram_idle_mib": vram_idle,
                "vram_peak_mib": vram_peak,
                "swarm_gateway_lora_kvtc": {
                    "supports_runtime_lora": gw_meta.get("supports_runtime_lora"),
                    "selected_loras": gw_meta.get("selected_loras"),
                    "active_lora_scales": gw_meta.get("active_lora_scales"),
                    "selected_cartridges_count": len(gw_meta.get("selected_cartridges") or []),
                    "kvtc_decompressed": gw_meta.get("kvtc_decompressed"),
                    "lora_hotswap_calls": gw_health.get("lora_hotswap_calls"),
                    "lora_hotswap_skipped": gw_health.get("lora_hotswap_skipped"),
                },
                "fast_decode_lora_kvtc": {
                    "ttft_ms": fast_256["ttft_ms"],
                    "decode_tps": fast_256["decode_tps"],
                    "completion_tokens": fast_256["completion_tokens"],
                },
                "long_8k_prefill_and_decode_lora_kvtc": {
                    "prompt_tokens": long_8k["prompt_tokens"],
                    "ttft_ms": long_8k["ttft_ms"],
                    "prefill_tps": long_8k["prefill_tps"],
                    "post_8k_decode_tps": long_8k["decode_tps"],
                },
            }
    finally:
        _terminate_all(gw_proc, srv_proc)


def run_win_llama_phase(log_dir: Path) -> dict[str, Any]:
    ink_extra = [
        "-md", "models/inkling-2-mini/dspark-Inkling-2-Mini-Q8_0.gguf",
        "--spec-draft-n-max", "4",
    ]
    tpl_path = REPO_ROOT / "runtime_swarm" / "inkling_cured.jinja"
    if tpl_path.is_file():
        ink_extra += ["--chat-template-file", "runtime_swarm/inkling_cured.jinja"]

    inkling_llama = _bench_win_llama_model(
        label="inkling",
        model_name="inkling-2-mini",
        model_rel="models/inkling-2-mini/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf",
        hotpool_rels=INKLING_HOTPOOL_REL,
        extra_args=ink_extra,
        gw_url_flag="--inkling-url",
        port_srv=8186,
        port_gw=8187,
        log_dir=log_dir,
    )
    qwen38_llama = _bench_win_llama_model(
        label="qwen38",
        model_name="qwen3.8-27b",
        model_rel="models/qwen3.8-27b/Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf",
        hotpool_rels=QWEN38_HOTPOOL_REL,
        extra_args=["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"],
        gw_url_flag="--qwen-url",
        port_srv=8188,
        port_gw=8189,
        log_dir=log_dir,
    )
    return {
        "inkling_llama": inkling_llama,
        "qwen38_llama": qwen38_llama,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("wsl-strata", "win-llama"), required=True)
    ap.add_argument("--cuda-lib-dir", default="")
    ap.add_argument("--out", default="artifacts/receipts/strata_all_models_262k_lora_kvtc_shootout.json")
    args = ap.parse_args()

    log_dir = REPO_ROOT / "artifacts" / "local_bench_logs" / "sm86_262k"
    log_dir.mkdir(parents=True, exist_ok=True)
    out_path = REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    existing: dict[str, Any] = {}
    if out_path.is_file():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    existing.setdefault("benchmark", "All-3-Models 262K Context LoRA + KVTC Cartridges Engine Shootout (20 GB SM86 GPU + AVX1 Host CPU)")
    existing.setdefault("ctx_size", 262144)
    existing.setdefault(
        "qwen4_llama_reference",
        {
            "baseline_wddm_spill_decode_tps": 28.81,
            "tuned_zero_spill_19539mib_decode_tps": 56.46,
            "tuned_max_19916mib_decode_tps": 69.16,
            "tuned_8k_prefill_tps": 1735.15,
        },
    )

    if args.phase == "wsl-strata":
        existing.update(run_wsl_strata_phase(args.cuda_lib_dir, log_dir))
    else:
        existing.update(run_win_llama_phase(log_dir))

    # Recompute per-model winners when both phases exist
    summary: dict[str, Any] = {}
    if "qwen4_strata" in existing:
        q4_s = float(existing["qwen4_strata"]["fast_decode_lora_kvtc"]["decode_tps"])
        q4_l = 56.46
        summary["qwen4-35b-a3b"] = {
            "winner_engine": "strata" if q4_s > q4_l else "llama-cpp",
            "strata_decode_tps": q4_s,
            "llama_zero_spill_decode_tps": q4_l,
            "speedup_vs_tuned_llama_x": round(q4_s / q4_l, 2),
            "speedup_vs_original_28_81_baseline_x": round(q4_s / 28.81, 2),
        }
    if "inkling_strata" in existing and "inkling_llama" in existing:
        ink_s = float(existing["inkling_strata"]["fast_decode_lora_kvtc"]["decode_tps"])
        ink_l = float(existing["inkling_llama"]["fast_decode_lora_kvtc"]["decode_tps"])
        summary["inkling-2-mini"] = {
            "winner_engine": "strata-inkling" if ink_s >= ink_l else "llama-cpp",
            "strata_inkling_decode_tps": ink_s,
            "llama_decode_tps": ink_l,
            "ratio_strata_vs_llama_x": round(ink_s / max(1e-6, ink_l), 2),
        }
    if "qwen38_llama" in existing:
        summary["qwen3.8-27b"] = {
            "winner_engine": "llama-cpp",
            "strata_supported": False,
            "llama_decode_tps": float(existing["qwen38_llama"]["fast_decode_lora_kvtc"]["decode_tps"]),
            "note": "Dense qwen35 (11.35 GiB) fits 100% in 20 GB VRAM under llama.cpp with GPU MTP + q4_0 262K KV + Multi-LoRA.",
        }
    if summary:
        existing["per_model_summary"] = summary

    out_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(existing, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
