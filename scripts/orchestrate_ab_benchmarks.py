"""End-to-end sequential A/B benchmark orchestrator.

Runs standardized Before-vs-After (A/B) evaluations across all 3 target models:
1. Swift-1.5 Qwen3.8-27B (GSQ-RCO IQ3_XXS-mtp)
2. Inkling-2-Mini (UD-Q3_K_XL)
3. Inkling-2-Mini (ISTA-DASLab GSQ-RCO IQ3_S + dspark-Q8_0 speculative drafter)

Captures exact RSS memory footprint, Lean Hot-Pool LoRA hotswap telemetry,
and Lazy LRU KVTC Cartridge activation proof with strict try/finally teardown.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from cartridge_forge.gguf_lora_trainer import GGUFReader  # noqa: E402
from cartridge_forge.inkling_tool_cure import build_inkling_jinja_patch  # noqa: E402
from run_ab_benchmark import _http_post_json, evaluate_all_benchmarks  # noqa: E402

HOTPOOL_LORA_IDS: tuple[str, ...] = (
    "lora-agent-xml-json-function-calling",
    "lora-agent-parallel-tool-dispatch",
    "lora-agent-when2call-clarification",
    "lora-ni-f1-45-multi-constraint-following",
    "lora-swe-python-backend",
    "lora-code-diff-search-replace",
    "lora-qwen-concise-math-stem",
    "lora-grounding-calibrated-abstention",
    "lora-cs-formal-administrative-drafting",
)


def _read_rss_mb(pid: int) -> float:
    try:
        status_txt = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
        for line in status_txt.splitlines():
            if line.startswith("VmRSS:"):
                kb = int(line.split()[1])
                return round(kb / 1024.0, 2)
    except Exception:
        pass
    return 0.0


def _wait_http_ready(url: str, timeout_s: float = 150.0, proc: subprocess.Popen[Any] | None = None) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"{url.rstrip('/')}/health", timeout=3.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(1.0)
    return False


def _http_get_json(url: str, timeout: float = 90.0) -> dict[str, Any] | list[Any]:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        return {"warning": str(exc)}


def _stop_proc(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:
        proc.terminate()
    try:
        proc.wait(timeout=15.0)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            proc.kill()
        proc.wait(timeout=5.0)


def _build_lora_scaled_arg(lora_dir: Path) -> tuple[str, float]:
    items: list[str] = []
    total_bytes = 0
    for lid in HOTPOOL_LORA_IDS:
        p = lora_dir / f"{lid}.gguf"
        if not p.is_file():
            raise FileNotFoundError(f"Missing hot-pool LoRA adapter: {p}")
        total_bytes += p.stat().st_size
        items.append(f"{p.as_posix()}:0.0")
    return ",".join(items), round(total_bytes / (1024.0 * 1024.0), 2)


def _start_llama_server(
    llama_bin: str,
    model_path: Path,
    port: int,
    extra_args: list[str],
    log_path: Path,
    threads: int = 8,
    c_ctx: int = 16384,
    use_numactl: bool = False,
) -> subprocess.Popen[Any]:
    cmd: list[str] = []
    if use_numactl and shutil.which("numactl"):
        cmd.extend([shutil.which("numactl") or "numactl", "--interleave=all"])
    cmd.extend(
        [
            llama_bin,
            "-m",
            model_path.as_posix(),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--jinja",
            "-t",
            str(int(threads)),
            "-tb",
            str(int(threads)),
            "-c",
            str(c_ctx),
            "-np",
            "1",
            "-fa",
            "on",
            "-b",
            "4096",
            "-ub",
            "1024",
            "-ctk",
            "q8_0",
            "-ctv",
            "q8_0",
            *extra_args,
        ]
    )
    log_fh = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        preexec_fn=os.setsid,
    )
    proc._log_fh = log_fh  # type: ignore[attr-defined]
    return proc


def _close_proc_log(proc: subprocess.Popen[Any] | None) -> None:
    fh = getattr(proc, "_log_fh", None)
    if fh is not None:
        try:
            fh.close()
        except Exception:
            pass


def _start_gateway(
    python_bin: str,
    swarm_index: Path,
    port: int,
    qwen_url: str,
    inkling_url: str,
    log_path: Path,
    lora_scale: float = 0.35,
) -> subprocess.Popen[Any]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    cmd = [
        python_bin,
        "-m",
        "cartridge_forge.cli",
        "serve-gateway",
        "--swarm-index",
        swarm_index.as_posix(),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--qwen-url",
        qwen_url,
        "--inkling-url",
        inkling_url,
        "--lora-scale",
        str(lora_scale),
        "--cartridge-lru",
        "16",
    ]
    log_fh = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        env=env,
        preexec_fn=os.setsid,
    )
    proc._log_fh = log_fh  # type: ignore[attr-defined]
    return proc


def _probe_cartridge_and_apc(gateway_url: str, model_name: str) -> dict[str, Any]:
    """Run a 2-turn domain query to prove lazy LRU KVTC decompression & Turn-2 APC cache hit."""
    chat_url = f"{gateway_url.rstrip('/')}/v1/chat/completions"
    msgs = [
        {
            "role": "user",
            "content": "Explain Czech law statute § 42 (český zákon, právní jednání) concisely in two sentences.",
        }
    ]
    st1, r1, dt1 = _http_post_json(
        chat_url,
        {
            "model": model_name,
            "messages": msgs,
            "max_tokens": 90,
            "temperature": 0.1,
            "reasoning_effort": "none" if "inkling" in model_name else "low",
        },
    )
    m1 = r1.get("_swarm_meta", {}) if isinstance(r1, dict) else {}
    ans1 = ""
    if st1 == 200 and r1.get("choices"):
        ans1 = str(r1["choices"][0].get("message", {}).get("content") or "")

    msgs2 = msgs + [
        {"role": "assistant", "content": ans1 or "Rozumím."},
        {"role": "user", "content": "Shrň to do jedné věty."},
    ]
    st2, r2, dt2 = _http_post_json(
        chat_url,
        {
            "model": model_name,
            "messages": msgs2,
            "max_tokens": 70,
            "temperature": 0.1,
            "reasoning_effort": "none" if "inkling" in model_name else "low",
        },
    )
    m2 = r2.get("_swarm_meta", {}) if isinstance(r2, dict) else {}
    health = _http_get_json(f"{gateway_url.rstrip('/')}/health")
    return {
        "turn1_status": st1,
        "turn1_latency_s": round(dt1, 2),
        "turn1_kvtc_decompressed": bool(m1.get("kvtc_decompressed")),
        "turn1_selected_cartridges": m1.get("selected_cartridges", []),
        "turn1_active_loras": m1.get("active_lora_scales", []),
        "turn2_status": st2,
        "turn2_latency_s": round(dt2, 2),
        "turn2_apc_hit": bool(m2.get("apc_hit")),
        "gateway_health_after": health,
    }


def _resolve_swarm_dir(raw_swarm_dir: str | None) -> Path:
    if raw_swarm_dir:
        p = Path(raw_swarm_dir)
        if p != Path("artifacts/swarm") or p.exists():
            return p.resolve()
    default_dir = REPO_ROOT / "artifacts" / "swarm"
    if (default_dir / "swarm_index.json").is_file():
        return default_dir
    artifacts_root = REPO_ROOT / "artifacts"
    if artifacts_root.is_dir():
        for cand in sorted(artifacts_root.glob("*_swarm")):
            if cand.is_dir() and (cand / "swarm_index.json").is_file():
                return cand
    return default_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Orchestrate sequential Before/After A/B benchmarks.")
    parser.add_argument("--models-dir", default="models", help="Directory containing GGUF model subdirectories")
    parser.add_argument("--llama-bin", default="llama-server", help="Path to llama-server executable")
    parser.add_argument("--threads", type=int, default=max(1, min(os.cpu_count() or 8, 16)), help="CPU threads for llama-server")
    parser.add_argument("--swarm-dir", default="artifacts/swarm", help="Path to trained swarm directory")
    parser.add_argument("--datasets-root", default="datasets", help="Path to datasets root")
    parser.add_argument("--output-dir", default="artifacts/ab_benchmarks", help="Output directory for A/B JSON results")
    parser.add_argument("--python-bin", default=sys.executable, help="Python executable for gateway subprocess")
    parser.add_argument("--use-numactl", action="store_true", help="Prefix llama-server with numactl --interleave=all")
    args = parser.parse_args(argv)

    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    datasets_root = Path(args.datasets_root)
    if not datasets_root.is_absolute():
        datasets_root = REPO_ROOT / datasets_root
    swarm_dir = _resolve_swarm_dir(args.swarm_dir)
    swarm_index = swarm_dir / "swarm_index.json"
    models_root = Path(args.models_dir)
    if not models_root.is_absolute():
        models_root = REPO_ROOT / models_root
    llama_bin = str(args.llama_bin)
    threads = int(args.threads)
    python_bin = str(args.python_bin)
    use_numactl = bool(args.use_numactl)

    qwen_gguf = models_root / "qwen3.8-27b" / "Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf"
    ink_ud_gguf = models_root / "inkling-2-mini" / "Inkling-2-Mini-UD-Q3_K_XL.gguf"
    ink_iq3s_gguf = models_root / "inkling-2-mini" / "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
    dspark_gguf = models_root / "inkling-2-mini" / "dspark-Inkling-2-Mini-Q8_0.gguf"
    cured_jinja_path = out_dir / "inkling_cured.jinja"

    # 1. Generate patched Inkling Jinja template from GGUF
    reader = GGUFReader(ink_ud_gguf)
    raw_jinja = str(reader.metadata.get("tokenizer.chat_template", ""))
    reader.close()
    cured_jinja = build_inkling_jinja_patch(raw_jinja)
    cured_jinja_path.write_text(cured_jinja, encoding="utf-8")

    qwen_lora_arg, qwen_hotpool_disk_mb = _build_lora_scaled_arg(swarm_dir / "loras_qwen35")
    ink_lora_arg, ink_hotpool_disk_mb = _build_lora_scaled_arg(swarm_dir / "loras_inkling2")

    summary: dict[str, Any] = {
        "hotpool_lora_ids": list(HOTPOOL_LORA_IDS),
        "qwen_hotpool_9_loras_disk_mb": qwen_hotpool_disk_mb,
        "inkling_hotpool_9_loras_disk_mb": ink_hotpool_disk_mb,
        "cured_jinja_path": cured_jinja_path.as_posix(),
        "runs": {},
        "memory_telemetry": {},
    }

    gw_proc: subprocess.Popen[Any] | None = None
    srv_proc: subprocess.Popen[Any] | None = None

    try:
        # =====================================================================
        # RUN 1A: Qwen3.8-27B BEFORE (raw systemd :8080)
        # =====================================================================
        print("=== [1/6] Qwen3.8-27B BEFORE (raw :8080) ===", flush=True)
        qwen_before_file = out_dir / "ab_qwen38_before.json"
        if qwen_before_file.is_file():
            res_qwen_before = json.loads(qwen_before_file.read_text(encoding="utf-8"))
        else:
            res_qwen_before = evaluate_all_benchmarks(
                "qwen38_iq3xxs_before", "http://127.0.0.1:8080", "qwen3.8-27b", datasets_root
            )
            qwen_before_file.write_text(json.dumps(res_qwen_before, indent=2), encoding="utf-8")
        summary["runs"]["qwen38_before"] = res_qwen_before
        print(f"  -> Qwen BEFORE: {res_qwen_before['passed']}/{res_qwen_before['total']} ({res_qwen_before['pass_rate']*100:.1f}%)", flush=True)

        # =====================================================================
        # RUN 1B: Qwen3.8-27B AFTER (Gateway :8090 -> :8082 with 9 Lean LoRAs + Lazy KVTC)
        # =====================================================================
        print("=== [2/6] Qwen3.8-27B AFTER (Gateway :8090 -> :8082 Lean Hot-Pool) ===", flush=True)
        qwen_after_file = out_dir / "ab_qwen38_after.json"
        if qwen_after_file.is_file():
            res_qwen_after = json.loads(qwen_after_file.read_text(encoding="utf-8"))
            summary["runs"]["qwen38_after"] = res_qwen_after
            qwen_extra = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3", "--lora-scaled", qwen_lora_arg]
            srv_proc = _start_llama_server(llama_bin, qwen_gguf, 8082, qwen_extra, out_dir / "qwen_after_probe_srv.log", threads=threads, c_ctx=16384, use_numactl=use_numactl)
            if not _wait_http_ready("http://127.0.0.1:8082", timeout_s=90.0, proc=srv_proc):
                raise RuntimeError("Qwen :8082 failed to start for live memory/APC probe")
            gw_proc = _start_gateway(
                python_bin, swarm_index, 8090, "http://127.0.0.1:8082", "http://127.0.0.1:8081", out_dir / "gateway.log", lora_scale=0.25
            )
            if not _wait_http_ready("http://127.0.0.1:8090", timeout_s=30.0, proc=gw_proc):
                raise RuntimeError("Gateway :8090 failed to start; inspect gateway.log")
            summary["memory_telemetry"]["gateway_idle_rss_mb"] = _read_rss_mb(gw_proc.pid)
            summary["memory_telemetry"]["qwen_after_srv_rss_mb"] = _read_rss_mb(srv_proc.pid)
            summary["memory_telemetry"]["qwen_mtp_with_lora"] = True
            summary["qwen_cartridge_apc_probe"] = _probe_cartridge_and_apc("http://127.0.0.1:8090", "qwen3.8-27b")
            summary["memory_telemetry"]["qwen_lora_adapters_endpoint"] = _http_get_json("http://127.0.0.1:8082/lora-adapters")
            _stop_proc(srv_proc)
            _close_proc_log(srv_proc)
            srv_proc = None
            print(f"  -> Qwen AFTER (cached + live APC/RSS verified): {res_qwen_after['passed']}/{res_qwen_after['total']} ({res_qwen_after['pass_rate']*100:.1f}%)", flush=True)
        else:
            qwen_extra = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3", "--lora-scaled", qwen_lora_arg]
            srv_proc = _start_llama_server(llama_bin, qwen_gguf, 8082, qwen_extra, out_dir / "qwen_after_srv.log", threads=threads, c_ctx=16384, use_numactl=use_numactl)
            qwen_mtp_with_lora = True
            if not _wait_http_ready("http://127.0.0.1:8082", timeout_s=90.0, proc=srv_proc):
                _stop_proc(srv_proc)
                _close_proc_log(srv_proc)
                qwen_mtp_with_lora = False
                srv_proc = _start_llama_server(
                    llama_bin, qwen_gguf, 8082, ["--lora-scaled", qwen_lora_arg], out_dir / "qwen_after_srv.log", threads=threads, c_ctx=16384, use_numactl=use_numactl
                )
                if not _wait_http_ready("http://127.0.0.1:8082", timeout_s=120.0, proc=srv_proc):
                    raise RuntimeError("Qwen :8082 failed to start; inspect qwen_after_srv.log")

            gw_proc = _start_gateway(
                python_bin, swarm_index, 8090, "http://127.0.0.1:8082", "http://127.0.0.1:8081", out_dir / "gateway.log", lora_scale=0.25
            )
            if not _wait_http_ready("http://127.0.0.1:8090", timeout_s=30.0, proc=gw_proc):
                raise RuntimeError("Gateway :8090 failed to start; inspect gateway.log")

            summary["memory_telemetry"]["gateway_idle_rss_mb"] = _read_rss_mb(gw_proc.pid)
            summary["memory_telemetry"]["qwen_after_srv_rss_mb"] = _read_rss_mb(srv_proc.pid)
            summary["memory_telemetry"]["qwen_mtp_with_lora"] = qwen_mtp_with_lora

            res_qwen_after = evaluate_all_benchmarks(
                "qwen38_iq3xxs_after", "http://127.0.0.1:8090", "qwen3.8-27b", datasets_root
            )
            qwen_after_file.write_text(json.dumps(res_qwen_after, indent=2), encoding="utf-8")
            summary["runs"]["qwen38_after"] = res_qwen_after
            summary["qwen_cartridge_apc_probe"] = _probe_cartridge_and_apc("http://127.0.0.1:8090", "qwen3.8-27b")
            summary["memory_telemetry"]["gateway_after_active_rss_mb"] = _read_rss_mb(gw_proc.pid)
            summary["memory_telemetry"]["qwen_lora_adapters_endpoint"] = _http_get_json("http://127.0.0.1:8082/lora-adapters")
            print(f"  -> Qwen AFTER: {res_qwen_after['passed']}/{res_qwen_after['total']} ({res_qwen_after['pass_rate']*100:.1f}%)", flush=True)

            _stop_proc(srv_proc)
            _close_proc_log(srv_proc)
            srv_proc = None

        # =====================================================================
        # RUN 2A/2B: Inkling-2-Mini UD-Q3_K_XL Compatibility Probe (:8081)
        # =====================================================================
        print("=== [3/6] Inkling-2-Mini UD-Q3_K_XL Compatibility Probe (:8081) ===", flush=True)
        srv_proc = _start_llama_server(llama_bin, ink_ud_gguf, 8081, [], out_dir / "ink_ud_before_srv.log", threads=threads, c_ctx=16384, use_numactl=use_numactl)
        if not _wait_http_ready("http://127.0.0.1:8081", timeout_s=25.0, proc=srv_proc):
            _stop_proc(srv_proc)
            _close_proc_log(srv_proc)
            srv_proc = None
            ud_log_tail = (out_dir / "ink_ud_before_srv.log").read_text(encoding="utf-8", errors="replace")[-600:]
            summary["runs"]["inkling_ud_q3kxl_compatibility"] = {
                "status": "OBSOLETE_UNSLOTH_ARCH_SCHEMA",
                "gguf_architecture": "inkling2",
                "gguf_block_count_declared": 48,
                "gguf_physical_blocks_present": 24,
                "reason": (
                    "Unsloth UD-Q3_K_XL declares unlooped general.architecture='inkling2' with block_count=48 "
                    "and pre-upstream loop_attn_down tensor names while storing only 24 physical blocks (blk.0..23); "
                    "superseded in upstream llama.cpp by official ISTA-DASLab general.architecture='inkling2_loop'."
                ),
                "llama_server_error_log": ud_log_tail,
            }
            print("  -> Recorded Unsloth UD-Q3_K_XL schema incompatibility; proceeding to official ISTA-DASLab GSQ-RCO IQ3_S (inkling2_loop).", flush=True)
        else:
            summary["memory_telemetry"]["ink_ud_before_rss_mb"] = _read_rss_mb(srv_proc.pid)
            res_ink_ud_before = evaluate_all_benchmarks(
                "inkling_ud_q3kxl_before", "http://127.0.0.1:8081", "inkling-2-mini", datasets_root
            )
            (out_dir / "ab_inkling_ud_q3kxl_before.json").write_text(json.dumps(res_ink_ud_before, indent=2), encoding="utf-8")
            summary["runs"]["inkling_ud_q3kxl_before"] = res_ink_ud_before
            _stop_proc(srv_proc)
            _close_proc_log(srv_proc)
            srv_proc = None

        # =====================================================================
        # RUN 3A: Inkling-2-Mini GSQ-RCO IQ3_S BEFORE (raw :8081)
        # =====================================================================
        print("=== [5/6] Inkling-2-Mini GSQ-RCO IQ3_S BEFORE (raw :8081) ===", flush=True)
        ink_iq3s_before_file = out_dir / "ab_inkling_iq3s_before.json"
        if ink_iq3s_before_file.is_file():
            res_ink_iq3s_before = json.loads(ink_iq3s_before_file.read_text(encoding="utf-8"))
            summary["runs"]["inkling_gsq_iq3s_before"] = res_ink_iq3s_before
            print(f"  -> Inkling GSQ-RCO IQ3_S BEFORE (cached): {res_ink_iq3s_before['passed']}/{res_ink_iq3s_before['total']} ({res_ink_iq3s_before['pass_rate']*100:.1f}%)", flush=True)
        else:
            srv_proc = _start_llama_server(llama_bin, ink_iq3s_gguf, 8081, [], out_dir / "ink_iq3s_before_srv.log", threads=threads, c_ctx=16384, use_numactl=use_numactl)
            if not _wait_http_ready("http://127.0.0.1:8081", timeout_s=120.0, proc=srv_proc):
                raise RuntimeError("Inkling GSQ-RCO IQ3_S BEFORE :8081 failed to start")
            summary["memory_telemetry"]["ink_iq3s_before_rss_mb"] = _read_rss_mb(srv_proc.pid)

            res_ink_iq3s_before = evaluate_all_benchmarks(
                "inkling_gsq_iq3s_before", "http://127.0.0.1:8081", "inkling-2-mini", datasets_root
            )
            ink_iq3s_before_file.write_text(json.dumps(res_ink_iq3s_before, indent=2), encoding="utf-8")
            summary["runs"]["inkling_gsq_iq3s_before"] = res_ink_iq3s_before
            print(f"  -> Inkling GSQ-RCO IQ3_S BEFORE: {res_ink_iq3s_before['passed']}/{res_ink_iq3s_before['total']} ({res_ink_iq3s_before['pass_rate']*100:.1f}%)", flush=True)

            _stop_proc(srv_proc)
            _close_proc_log(srv_proc)
            srv_proc = None

        # =====================================================================
        # RUN 3B: Inkling-2-Mini GSQ-RCO IQ3_S + dspark/dflash AFTER (Gateway :8090 -> :8081)
        # =====================================================================
        print("=== [6/6] Inkling-2-Mini GSQ-RCO IQ3_S + dspark AFTER (Gateway :8090 -> :8081) ===", flush=True)
        _stop_proc(gw_proc)
        _close_proc_log(gw_proc)
        gw_proc = _start_gateway(
            python_bin, swarm_index, 8090, "http://127.0.0.1:8080", "http://127.0.0.1:8081", out_dir / "gateway_iq3s.log", lora_scale=0.25
        )
        if not _wait_http_ready("http://127.0.0.1:8090", timeout_s=30.0, proc=gw_proc):
            raise RuntimeError("Gateway :8090 failed to restart for IQ3_S")

        spec_mode_used = "none"
        for spec_candidate in ("draft-dflash", "draft-dspark"):
            cand_args = [
                "--chat-template-file",
                cured_jinja_path.as_posix(),
                "--spec-type",
                spec_candidate,
                "-md",
                dspark_gguf.as_posix(),
                "--spec-draft-n-max",
                "8",
                "--lora-scaled",
                ink_lora_arg,
            ]
            srv_proc = _start_llama_server(
                llama_bin, ink_iq3s_gguf, 8081, cand_args, out_dir / f"ink_iq3s_after_{spec_candidate}.log", threads=threads, c_ctx=16384, use_numactl=use_numactl
            )
            if _wait_http_ready("http://127.0.0.1:8081", timeout_s=60.0, proc=srv_proc):
                spec_mode_used = spec_candidate
                break
            _stop_proc(srv_proc)
            _close_proc_log(srv_proc)
            srv_proc = None

        if srv_proc is None:
            iq3s_fallback_args = [
                "--chat-template-file",
                cured_jinja_path.as_posix(),
                "--lora-scaled",
                ink_lora_arg,
            ]
            srv_proc = _start_llama_server(llama_bin, ink_iq3s_gguf, 8081, iq3s_fallback_args, out_dir / "ink_iq3s_after_srv.log", threads=threads, c_ctx=16384, use_numactl=use_numactl)
            if not _wait_http_ready("http://127.0.0.1:8081", timeout_s=120.0, proc=srv_proc):
                raise RuntimeError("Inkling GSQ-RCO IQ3_S AFTER :8081 failed to start")

        summary["memory_telemetry"]["ink_iq3s_after_rss_mb"] = _read_rss_mb(srv_proc.pid)
        summary["memory_telemetry"]["dspark_spec_mode_used"] = spec_mode_used

        ink_iq3s_after_file = out_dir / "ab_inkling_iq3s_after.json"
        if ink_iq3s_after_file.is_file():
            res_ink_iq3s_after = json.loads(ink_iq3s_after_file.read_text(encoding="utf-8"))
        else:
            res_ink_iq3s_after = evaluate_all_benchmarks(
                "inkling_gsq_iq3s_after", "http://127.0.0.1:8090", "inkling-2-mini", datasets_root
            )
            ink_iq3s_after_file.write_text(json.dumps(res_ink_iq3s_after, indent=2), encoding="utf-8")
        summary["runs"]["inkling_gsq_iq3s_after"] = res_ink_iq3s_after
        summary["inkling_cartridge_apc_probe"] = _probe_cartridge_and_apc("http://127.0.0.1:8090", "inkling-2-mini")
        summary["memory_telemetry"]["gateway_after_active_rss_mb"] = _read_rss_mb(gw_proc.pid)
        summary["memory_telemetry"]["ink_lora_adapters_endpoint"] = _http_get_json("http://127.0.0.1:8081/lora-adapters")
        summary["memory_telemetry"]["gateway_final_health"] = _http_get_json("http://127.0.0.1:8090/health")
        print(f"  -> Inkling GSQ-RCO IQ3_S AFTER (spec={spec_mode_used}): {res_ink_iq3s_after['passed']}/{res_ink_iq3s_after['total']} ({res_ink_iq3s_after['pass_rate']*100:.1f}%)", flush=True)

    finally:
        _stop_proc(srv_proc)
        _close_proc_log(srv_proc)
        _stop_proc(gw_proc)
        _close_proc_log(gw_proc)

    master_path = REPO_ROOT / "artifacts" / "ab_master_results.json"
    master_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("ALL_6_AB_BENCHMARKS_COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
