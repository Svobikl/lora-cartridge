#!/usr/bin/env python3
"""AD-36 Qwen4-35B-A3B 262K Decode Acceleration Tuner (100%-GPU MoE + GPU MTP + Adaptive Hot-Pool).

Eliminates double-`-ot` WDDM spill and pre-AVX2 `blk.40` CPU offload by emitting
exactly one comma-separated `-ot` override, keeping all 40/40 MoE layers + `blk.40`
MTP drafter on GPU (with optional `blk.38..39` MoE fallback only if 16 LoRAs exceed
19550 MiB), and sweeping `--load-mode none` (`-lm none`), `-b 1024 -ub 256`,
MTP (`n=3..4`, `p-min`) / `none` / `ngram-mod`, and adaptive LoRA hot-pool caps.
"""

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
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (SRC_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from benchmark_runtime import sanitize_receipt_paths
from cartridge_forge.swarm_gateway import CZECH_LORA_ID, HOTPOOL_LORA_IDS

DEFAULT_VRAM_LIMIT_MIB = 19550
DEFAULT_MIN_PREFILL_TPS = 500.0
DEFAULT_CTX_SIZE = 262144

DEFAULT_OT_ALLGPU_PLE_CPU = r"per_layer_token_embd.*=CPU,token_embd\.weight=CPU"
UPPER_MOE_BLK38_39_CPU_CLAUSE = r"blk\.(3[8-9])\.ffn_.*_exps\.=CPU"

POLYGLOT_PRIORITY: tuple[str, ...] = (
    "lora-code-polyglot-systems",
    "lora-code-polyglot-web-jvm",
    "lora-code-concise-diff-apply",
    "lora-code-python-multihunk",
)

LOW_PRIORITY_16_DROP: frozenset[str] = frozenset(
    {
        "lora-sci-lean4-formal",
        "lora-sci-bio-chem",
        "lora-cs-formal-administrative-drafting",
        "lora-qwen-concise-math-stem",
    }
)

_DEPRECATED_OT_RE = re.compile(
    r"DEPRECATED:\s*argument\s+['\"]?-ot['\"]?\s+specified\s+multiple\s+times",
    re.IGNORECASE,
)
_MMAP_CPU_WARN_RE = re.compile(
    r"tensor overrides to CPU are used with mmap enabled",
    re.IGNORECASE,
)
_DRAFT_ACCEPT_RE = re.compile(
    r"draft\s+acceptance\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*\(\s*([0-9]+)\s+accepted\s*/\s*([0-9]+)\s+generated\s*\)(?:,\s*mean\s+len\s*=\s*([0-9]+(?:\.[0-9]+)?))?",
    re.IGNORECASE,
)
_BLK40_PROBES: tuple[str, ...] = (
    "blk.40.ffn_gate_exps.weight",
    "blk.40.ffn_down_exps.weight",
    "blk.40.ffn_up_exps.weight",
    "blk.40.attn_q.weight",
)


def _to_rel_posix(path: Path, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _ot_matches_blk40(ot_value: str) -> bool:
    for clause in ot_value.split(","):
        clause = clause.strip()
        if not clause or "=" not in clause:
            continue
        pattern, buf_type = clause.split("=", 1)
        if buf_type.strip().upper() != "CPU":
            continue
        try:
            compiled = re.compile(pattern.strip())
        except re.error:
            continue
        if any(compiled.search(probe) for probe in _BLK40_PROBES):
            return True
    return False


def build_qwen4_ot_spec(*, upper_moe_cpu: bool = False, ot_override: str | None = None) -> str:
    """Build single comma-separated `-ot` value while forbidding any `blk.40` CPU offload."""
    if ot_override is not None:
        spec = ot_override.strip()
    elif upper_moe_cpu:
        spec = f"{DEFAULT_OT_ALLGPU_PLE_CPU},{UPPER_MOE_BLK38_39_CPU_CLAUSE}"
    else:
        spec = DEFAULT_OT_ALLGPU_PLE_CPU

    if _ot_matches_blk40(spec):
        raise ValueError(
            f"Refusing -ot override that matches blk.40 MTP drafter ({spec!r}); blk.40 must stay on GPU."
        )
    return spec


def build_qwen4_lora_scaled_arg(repo_root: Path, *, hotpool_cap: int = 8) -> str:
    """Build relative-POSIX `--lora-scaled` list prioritizing Super-Mini, Czech (if present), and polyglot/agent LoRAs."""
    if hotpool_cap <= 0:
        return ""

    swarm_dir = repo_root / "runtime_swarm"
    super_mini = swarm_dir / "super_mini_adapters" / "lora-super-mini-qwen4-35b-a3b.gguf"
    lora_dir = swarm_dir / "loras_qwen4_35b_a3b"

    entries: list[str] = []
    seen_ids: set[str] = set()

    if super_mini.is_file():
        entries.append(f"{_to_rel_posix(super_mini, repo_root)}:0.0")
        seen_ids.add("lora-super-mini-qwen4-35b-a3b")

    czech_path = lora_dir / f"{CZECH_LORA_ID}.gguf"
    if czech_path.is_file() and len(entries) < hotpool_cap:
        entries.append(f"{_to_rel_posix(czech_path, repo_root)}:0.0")
        seen_ids.add(CZECH_LORA_ID)

    prioritized = [
        *POLYGLOT_PRIORITY,
        *(lid for lid in HOTPOOL_LORA_IDS if lid not in LOW_PRIORITY_16_DROP),
        *(lid for lid in HOTPOOL_LORA_IDS if lid in LOW_PRIORITY_16_DROP),
    ]
    for lid in prioritized:
        if len(entries) >= hotpool_cap:
            break
        if lid in seen_ids:
            continue
        cand_path = lora_dir / f"{lid}.gguf"
        if cand_path.is_file():
            entries.append(f"{_to_rel_posix(cand_path, repo_root)}:0.0")
            seen_ids.add(lid)

    return ",".join(entries)


def build_qwen4_llama_command(
    *,
    repo_root: Path = REPO_ROOT,
    port_srv: int = 8192,
    ctx_size: int = DEFAULT_CTX_SIZE,
    hotpool_cap: int = 8,
    no_mmap: bool = True,
    batch_size: int = 1024,
    ubatch_size: int = 256,
    kv_type: str = "q4_0",
    spec_type: str = "draft-mtp",
    spec_draft_n_max: int | None = 3,
    spec_draft_p_min: float | None = None,
    upper_moe_cpu: bool = False,
    ot_override: str | None = None,
    threads: int = 12,
    threads_batch: int = 16,
) -> list[str]:
    """Construct validated `llama-server.exe` command for Qwen4-35B-A3B 262K tuning."""
    server_exe = repo_root / "runtime_engines" / "llama-cpp-cuda" / "llama-server.exe"
    model_path = repo_root / "models" / "qwen4-35b-a3b" / "Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf"
    ot_spec = build_qwen4_ot_spec(upper_moe_cpu=upper_moe_cpu, ot_override=ot_override)

    cmd: list[str] = [
        _to_rel_posix(server_exe, repo_root),
        "-m",
        _to_rel_posix(model_path, repo_root),
        "--host",
        "127.0.0.1",
        "--port",
        str(port_srv),
        "--jinja",
        "-c",
        str(ctx_size),
        "-np",
        "1",
        "-fa",
        "on",
        "-ngl",
        "99",
        "-b",
        str(batch_size),
        "-ub",
        str(ubatch_size),
        "-ctk",
        kv_type,
        "-ctv",
        kv_type,
        "-ot",
        ot_spec,
        "-t",
        str(threads),
        "-tb",
        str(threads_batch),
    ]

    # llama.cpp b13056 replaced `--no-mmap` with `--load-mode none` (`-lm none`).
    if no_mmap:
        cmd.extend(["-lm", "none"])

    lora_arg = build_qwen4_lora_scaled_arg(repo_root, hotpool_cap=hotpool_cap)
    if lora_arg:
        cmd.extend(["--lora-scaled", lora_arg])

    if spec_type:
        cmd.extend(["--spec-type", spec_type])
        if spec_type != "none":
            if spec_draft_n_max is not None:
                cmd.extend(["--spec-draft-n-max", str(spec_draft_n_max)])
            if spec_draft_p_min is not None:
                cmd.extend(["--spec-draft-p-min", str(spec_draft_p_min)])

    return cmd


def validate_llama_command(cmd: list[str]) -> dict[str, Any]:
    """Verify single `-ot`, GPU-resident `blk.40`, valid b13056 flags, and relative POSIX `--lora-scaled`."""
    errors: list[str] = []
    ot_values: list[str] = []

    for idx, tok in enumerate(cmd):
        if tok in {"-ot", "--override-tensor"}:
            if idx + 1 < len(cmd):
                ot_values.append(cmd[idx + 1])
            else:
                errors.append(f"Dangling {tok} without value")

    ot_count = len(ot_values)
    if ot_count != 1:
        errors.append(f"Expected exactly 1 -ot/--override-tensor flag, found {ot_count}")

    blk40_offloaded = any(_ot_matches_blk40(v) for v in ot_values)
    if blk40_offloaded:
        errors.append("blk.40 MTP drafter matched a CPU -ot pattern")

    if "--no-mmap" in cmd:
        errors.append("Deprecated --no-mmap flag is unsupported in b13056; use -lm none")

    lora_count = 0
    if "--lora-scaled" in cmd:
        lidx = cmd.index("--lora-scaled")
        if lidx + 1 >= len(cmd) or not cmd[lidx + 1]:
            errors.append("Missing value for --lora-scaled")
        else:
            entries = [e for e in cmd[lidx + 1].split(",") if e]
            lora_count = len(entries)
            for entry in entries:
                if "\\" in entry:
                    errors.append(f"Backslash in --lora-scaled entry: {entry}")
                if re.match(r"^[A-Za-z]:", entry):
                    errors.append(f"Drive-letter colon in --lora-scaled entry: {entry}")
                if entry.count(":") != 1 or not entry.endswith(":0.0"):
                    errors.append(f"Invalid --lora-scaled scale suffix: {entry}")

    return {
        "ok": len(errors) == 0,
        "ot_count": ot_count,
        "blk40_offloaded": blk40_offloaded,
        "lora_count": lora_count,
        "errors": errors,
    }


def inspect_server_log(log_text: str) -> dict[str, Any]:
    """Parse `llama-server` log for deprecated `-ot` warnings, mmap warnings, and draft acceptance stats."""
    deprecated_ot_warnings = len(_DEPRECATED_OT_RE.findall(log_text))
    mmap_cpu_warnings = len(_MMAP_CPU_WARN_RE.findall(log_text))

    accepted_total = 0
    generated_total = 0
    mean_lens: list[float] = []
    samples: list[dict[str, Any]] = []

    for match in _DRAFT_ACCEPT_RE.finditer(log_text):
        rate = float(match.group(1))
        acc = int(match.group(2))
        gen = int(match.group(3))
        mlen = float(match.group(4)) if match.group(4) is not None else None
        accepted_total += acc
        generated_total += gen
        if mlen is not None:
            mean_lens.append(mlen)
        samples.append(
            {
                "rate": rate,
                "accepted": acc,
                "generated": gen,
                "mean_len": mlen,
            }
        )

    draft_acceptance_mean: float | None = None
    if generated_total > 0:
        draft_acceptance_mean = round(accepted_total / generated_total, 5)
    elif samples:
        draft_acceptance_mean = round(sum(s["rate"] for s in samples) / len(samples), 5)

    draft_mean_len = round(sum(mean_lens) / len(mean_lens), 3) if mean_lens else None

    return {
        "deprecated_ot_warnings": deprecated_ot_warnings,
        "mmap_cpu_warnings": mmap_cpu_warnings,
        "draft_accepted_total": accepted_total,
        "draft_generated_total": generated_total,
        "draft_acceptance_mean": draft_acceptance_mean,
        "draft_mean_len": draft_mean_len,
        "draft_sample_count": len(samples),
    }


def evaluate_spill_and_safety(
    *,
    vram_peak_mib: int | None,
    prefill_tps: float | None,
    deprecated_ot_warnings: int = 0,
    cmd: list[str] | None = None,
    vram_limit_mib: int = DEFAULT_VRAM_LIMIT_MIB,
    min_prefill_tps: float = DEFAULT_MIN_PREFILL_TPS,
) -> dict[str, Any]:
    """Fail-closed gate detecting deprecated double-`-ot`, `blk.40` offload, or WDDM spill."""
    reasons: list[str] = []

    if cmd is not None:
        cmd_check = validate_llama_command(cmd)
        if not cmd_check["ok"]:
            reasons.extend(cmd_check["errors"])

    if deprecated_ot_warnings > 0:
        reasons.append(f"deprecated_ot_warnings={deprecated_ot_warnings}")

    if vram_peak_mib is not None and vram_peak_mib > vram_limit_mib:
        reasons.append(f"vram_peak_mib={vram_peak_mib} > {vram_limit_mib}")

    if prefill_tps is not None and prefill_tps < min_prefill_tps:
        reasons.append(f"prefill_tps={prefill_tps:.2f} < {min_prefill_tps:.2f}")

    return {
        "status": "SPILL_REJECTED" if reasons else "OK",
        "reasons": reasons,
    }


def build_candidate_matrix() -> list[dict[str, Any]]:
    """Return the 6-candidate AD-36 Qwen4 262K acceleration sweep matrix."""
    return [
        {
            "name": "raw_no_lora_allgpu_mtp3",
            "description": "0 LoRAs, -lm none (no-mmap), -b 1024 -ub 256, q4_0 KV, draft-mtp n=3 (pure 100%-GPU ceiling)",
            "hotpool_cap": 0,
            "no_mmap": True,
            "batch_size": 1024,
            "ubatch_size": 256,
            "kv_type": "q4_0",
            "spec_type": "draft-mtp",
            "spec_draft_n_max": 3,
            "spec_draft_p_min": None,
            "upper_moe_cpu": False,
            "fallback_upper_moe_cpu": False,
        },
        {
            "name": "swarm_8lora_allgpu_nommap_mtp3",
            "description": "Super-Mini + top 7 LoRAs + 278 KVTC, -lm none (no-mmap), -b 1024 -ub 256, draft-mtp n=3, 40/40 MoE + blk.40 GPU",
            "hotpool_cap": 8,
            "no_mmap": True,
            "batch_size": 1024,
            "ubatch_size": 256,
            "kv_type": "q4_0",
            "spec_type": "draft-mtp",
            "spec_draft_n_max": 3,
            "spec_draft_p_min": None,
            "upper_moe_cpu": False,
            "fallback_upper_moe_cpu": False,
        },
        {
            "name": "swarm_8lora_allgpu_nommap_mtp4_p05",
            "description": "8-LoRA hot-pool, -lm none, -b 1024 -ub 256, draft-mtp n=4 p_min=0.5",
            "hotpool_cap": 8,
            "no_mmap": True,
            "batch_size": 1024,
            "ubatch_size": 256,
            "kv_type": "q4_0",
            "spec_type": "draft-mtp",
            "spec_draft_n_max": 4,
            "spec_draft_p_min": 0.5,
            "upper_moe_cpu": False,
            "fallback_upper_moe_cpu": False,
        },
        {
            "name": "swarm_8lora_allgpu_nommap_nospec",
            "description": "8-LoRA hot-pool, -lm none, -b 1024 -ub 256, --spec-type none (isolates GPU MTP multiplier)",
            "hotpool_cap": 8,
            "no_mmap": True,
            "batch_size": 1024,
            "ubatch_size": 256,
            "kv_type": "q4_0",
            "spec_type": "none",
            "spec_draft_n_max": None,
            "spec_draft_p_min": None,
            "upper_moe_cpu": False,
            "fallback_upper_moe_cpu": False,
        },
        {
            "name": "swarm_12lora_allgpu_mmap_mtp3",
            "description": "12-LoRA hot-pool, default mmap, -b 1024 -ub 256, draft-mtp n=3",
            "hotpool_cap": 12,
            "no_mmap": False,
            "batch_size": 1024,
            "ubatch_size": 256,
            "kv_type": "q4_0",
            "spec_type": "draft-mtp",
            "spec_draft_n_max": 3,
            "spec_draft_p_min": None,
            "upper_moe_cpu": False,
            "fallback_upper_moe_cpu": False,
        },
        {
            "name": "swarm_16lora_allgpu_or_blk38_mtp3",
            "description": "16-LoRA all-GPU, auto-fallback to single -ot with blk.38..39 MoE CPU ONLY if >19550 MiB",
            "hotpool_cap": 16,
            "no_mmap": True,
            "batch_size": 1024,
            "ubatch_size": 256,
            "kv_type": "q4_0",
            "spec_type": "draft-mtp",
            "spec_draft_n_max": 3,
            "spec_draft_p_min": None,
            "upper_moe_cpu": False,
            "fallback_upper_moe_cpu": True,
        },
    ]


def build_chat_payload(
    *,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int = 160,
    enable_thinking: bool = True,
    stream: bool = True,
) -> dict[str, Any]:
    """Build `/v1/chat/completions` payload supporting standard and fast non-thinking modes."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": stream,
    }
    if not enable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    return payload


def parse_sse_stream_lines(
    lines: Iterable[bytes | str],
    *,
    start_t: float,
    timestamps: list[float] | None = None,
) -> dict[str, Any]:
    """Parse SSE response stream into TTFT (ms), decode `tokens_per_second`, and `prefill_tps`."""
    first_tok_t: float | None = None
    last_t: float = start_t
    chunks: list[str] = []
    stream_chunks = 0
    timings: dict[str, Any] = {}
    usage: dict[str, Any] = {}

    for idx, raw_line in enumerate(lines):
        now = timestamps[idx] if timestamps is not None and idx < len(timestamps) else time.perf_counter()
        last_t = now
        line = (
            raw_line.decode("utf-8", errors="ignore") if isinstance(raw_line, (bytes, bytearray)) else str(raw_line)
        ).strip()
        if not line.startswith("data:"):
            continue
        data_str = line[5:].strip()
        if data_str == "[DONE]":
            break
        try:
            obj = json.loads(data_str)
        except json.JSONDecodeError:
            continue
        if isinstance(obj.get("timings"), dict):
            timings = obj["timings"]
        if isinstance(obj.get("usage"), dict):
            usage = obj["usage"]
        choices = obj.get("choices") or []
        if choices:
            delta = choices[0].get("delta") or {}
            txt = delta.get("content") or delta.get("reasoning_content") or ""
            if txt:
                if first_tok_t is None:
                    first_tok_t = now
                stream_chunks += 1
                chunks.append(txt)

    ttft_ms = round(((first_tok_t or last_t) - start_t) * 1000.0, 1)
    gen_s = max(1e-6, last_t - (first_tok_t or start_t))
    completion_tokens = int(timings.get("predicted_n") or usage.get("completion_tokens") or stream_chunks)
    prompt_tokens = int(timings.get("prompt_n") or usage.get("prompt_tokens") or 0)

    pred_tps = timings.get("predicted_per_second")
    if pred_tps is None:
        pred_tps = completion_tokens / gen_s

    prompt_tps = timings.get("prompt_per_second")
    if prompt_tps is None and prompt_tokens > 0 and timings.get("prompt_ms"):
        prompt_tps = prompt_tokens / max(1e-6, float(timings["prompt_ms"]) / 1000.0)

    return {
        "ttft_ms": ttft_ms,
        "total_s": round(max(0.0, last_t - start_t), 3),
        "stream_chunks": stream_chunks,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "tokens_per_second": round(float(pred_tps), 2),
        "prefill_tps": round(float(prompt_tps), 2) if prompt_tps is not None else None,
        "output_preview": "".join(chunks)[:120].replace("\n", " "),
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


def _wait_health(url: str, timeout_s: int = 180, proc: subprocess.Popen[Any] | None = None) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.75)
    return False


def _stream_chat_request(
    url: str,
    *,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int = 160,
    enable_thinking: bool = True,
    timeout_s: int = 240,
) -> dict[str, Any]:
    payload = build_chat_payload(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        enable_thinking=enable_thinking,
        stream=False,
    )
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="ignore"))
    dt = max(1e-6, time.perf_counter() - t0)
    timings = data.get("timings") or {}
    usage = data.get("usage") or {}
    msg = ((data.get("choices") or [{}])[0].get("message") or {})
    text = str(msg.get("content") or msg.get("reasoning_content") or "")
    ptok = int(timings.get("prompt_n") or usage.get("prompt_tokens") or 0)
    ctok = int(timings.get("predicted_n") or usage.get("completion_tokens") or 0)
    ttft_ms = round(float(timings.get("prompt_ms") or (dt * 1000.0)), 2)
    decode_tps = round(float(timings.get("predicted_per_second") or (ctok / dt)), 2)
    prefill_tps_val = timings.get("prompt_per_second")
    prefill_tps = round(float(prefill_tps_val), 2) if prefill_tps_val is not None else None
    return {
        "ttft_ms": ttft_ms,
        "total_s": round(dt, 2),
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "tokens_per_second": decode_tps,
        "prefill_tps": prefill_tps,
        "output_preview": text[:120].replace("\n", " "),
    }


def _terminate_process(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.wait(timeout=5)
        except Exception:
            pass


def run_single_candidate(
    candidate: dict[str, Any],
    *,
    repo_root: Path = REPO_ROOT,
    port_srv: int = 8192,
    port_gw: int = 8193,
    ctx_size: int = DEFAULT_CTX_SIZE,
    vram_limit_mib: int = DEFAULT_VRAM_LIMIT_MIB,
    min_prefill_tps: float = DEFAULT_MIN_PREFILL_TPS,
    log_dir: Path | None = None,
) -> dict[str, Any]:
    """Boot `llama-server.exe` + `SwarmGateway`, run standard + non-thinking + 6K prefill benchmarks, and clean up."""
    name = str(candidate["name"])
    effective_log_dir = log_dir or (repo_root / "artifacts" / "local_bench_logs" / "qwen4_sm86_tune")
    effective_log_dir.mkdir(parents=True, exist_ok=True)
    srv_log = effective_log_dir / f"{name}_srv.log"
    gw_log = effective_log_dir / f"{name}_gw.log"

    cmd = build_qwen4_llama_command(
        repo_root=repo_root,
        port_srv=port_srv,
        ctx_size=ctx_size,
        hotpool_cap=int(candidate["hotpool_cap"]),
        no_mmap=bool(candidate["no_mmap"]),
        batch_size=int(candidate["batch_size"]),
        ubatch_size=int(candidate["ubatch_size"]),
        kv_type=str(candidate["kv_type"]),
        spec_type=str(candidate["spec_type"]),
        spec_draft_n_max=candidate.get("spec_draft_n_max"),
        spec_draft_p_min=candidate.get("spec_draft_p_min"),
        upper_moe_cpu=bool(candidate.get("upper_moe_cpu", False)),
        ot_override=candidate.get("ot_override"),
    )
    cmd_validation = validate_llama_command(cmd)
    if not cmd_validation["ok"]:
        return {
            "name": name,
            "status": "SPILL_REJECTED",
            "spill_reasons": cmd_validation["errors"],
            "cmd_validation": cmd_validation,
            "command": cmd,
        }

    use_gateway = int(candidate["hotpool_cap"]) > 0
    swarm_idx = repo_root / "runtime_swarm" / "swarm_index_qwen4.json"
    gw_cmd = [
        sys.executable,
        "-m",
        "cartridge_forge.cli",
        "serve-gateway",
        "--swarm-index",
        _to_rel_posix(swarm_idx, repo_root),
        "--qwen4-url",
        f"http://127.0.0.1:{port_srv}",
        "--qwen-url",
        f"http://127.0.0.1:{port_srv}",
        "--host",
        "127.0.0.1",
        "--port",
        str(port_gw),
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(repo_root / "src")

    srv_proc: subprocess.Popen[Any] | None = None
    gw_proc: subprocess.Popen[Any] | None = None
    boot_s = 0.0
    vram_idle = -1
    vram_peak = -1
    std_metrics: dict[str, Any] = {}
    fast_metrics: dict[str, Any] = {}
    prefill_metrics: dict[str, Any] = {}
    boot_failure: str | None = None

    try:
        with srv_log.open("w", encoding="utf-8") as sfh, gw_log.open("w", encoding="utf-8") as gfh:
            t_boot = time.perf_counter()
            srv_proc = subprocess.Popen(cmd, stdout=sfh, stderr=subprocess.STDOUT, cwd=str(repo_root))
            if not _wait_health(f"http://127.0.0.1:{port_srv}/health", timeout_s=240, proc=srv_proc):
                boot_failure = "FAIL_SERVER_BOOT"
            else:
                boot_s = round(time.perf_counter() - t_boot, 2)
                vram_idle = _vram_used_mib()
                endpoint_url = f"http://127.0.0.1:{port_srv}/v1/chat/completions"

                if vram_idle > vram_limit_mib:
                    # Early-abort before wasting minutes on WDDM Shared Memory PCIe thrashing (>19850 MiB on 20480 MiB WDDM)
                    vram_peak = vram_idle
                else:
                    if use_gateway:
                        gw_proc = subprocess.Popen(gw_cmd, stdout=gfh, stderr=subprocess.STDOUT, env=env, cwd=str(repo_root))
                        if not _wait_health(f"http://127.0.0.1:{port_gw}/health", timeout_s=60, proc=gw_proc):
                            boot_failure = "FAIL_GW_BOOT"
                        else:
                            endpoint_url = f"http://127.0.0.1:{port_gw}/v1/chat/completions"

                    if boot_failure is None:
                        std_msgs = [
                            {
                                "role": "user",
                                "content": "In Rust using Cargo and clap, write a concise unified diff fixing a missing short flag '-v' and explain in 3 bullet points.",
                            }
                        ]
                        std_metrics = _stream_chat_request(
                            endpoint_url,
                            model="qwen4-35b-a3b",
                            messages=std_msgs,
                            max_tokens=160,
                            enable_thinking=True,
                        )
                        vram_peak = max(vram_idle, _vram_used_mib())

                        fast_msgs = [
                            {
                                "role": "user",
                                "content": "Write a 20-line Python function implementing binary search with edge-case checks.",
                            }
                        ]
                        fast_metrics = _stream_chat_request(
                            endpoint_url,
                            model="qwen4-35b-a3b",
                            messages=fast_msgs,
                            max_tokens=160,
                            enable_thinking=False,
                        )
                        vram_peak = max(vram_peak, _vram_used_mib())

                        ctx_6k = "// Rust Cargo workspace 262K prefill benchmark probe line.\n" * 520
                        prefill_msgs = [
                            {
                                "role": "user",
                                "content": ctx_6k + "\nSummarize the repeated comment in one short sentence.",
                            }
                        ]
                        prefill_metrics = _stream_chat_request(
                            endpoint_url,
                            model="qwen4-35b-a3b",
                            messages=prefill_msgs,
                            max_tokens=64,
                            enable_thinking=False,
                        )
                        vram_peak = max(vram_peak, _vram_used_mib())
    finally:
        _terminate_process(gw_proc)
        _terminate_process(srv_proc)
        time.sleep(0.2 if boot_failure is None and log_dir is not None else 1.5)

    log_txt = srv_log.read_text(encoding="utf-8", errors="ignore") if srv_log.is_file() else ""
    log_stats = inspect_server_log(log_txt)

    if boot_failure is not None:
        return {
            "name": name,
            "status": boot_failure,
            "command": cmd,
            "cmd_validation": cmd_validation,
            "log_stats": log_stats,
            "deprecated_ot_warnings": log_stats["deprecated_ot_warnings"],
            "srv_log": _to_rel_posix(srv_log, repo_root),
            "gw_log": _to_rel_posix(gw_log, repo_root),
        }

    prefill_tps = prefill_metrics.get("prefill_tps")
    safety = evaluate_spill_and_safety(
        vram_peak_mib=vram_peak if vram_peak > 0 else None,
        prefill_tps=prefill_tps,
        deprecated_ot_warnings=int(log_stats["deprecated_ot_warnings"]),
        cmd=cmd,
        vram_limit_mib=vram_limit_mib,
        min_prefill_tps=min_prefill_tps,
    )

    return {
        "name": name,
        "status": safety["status"],
        "spill_reasons": safety["reasons"],
        "hotpool_cap": int(candidate["hotpool_cap"]),
        "upper_moe_cpu": bool(candidate.get("upper_moe_cpu", False)),
        "no_mmap": bool(candidate["no_mmap"]),
        "batch_size": int(candidate["batch_size"]),
        "ubatch_size": int(candidate["ubatch_size"]),
        "spec_type": str(candidate["spec_type"]),
        "spec_draft_n_max": candidate.get("spec_draft_n_max"),
        "spec_draft_p_min": candidate.get("spec_draft_p_min"),
        "boot_s": boot_s,
        "vram_idle_mib": vram_idle,
        "vram_peak_mib": vram_peak,
        "prefill_tps": prefill_tps,
        "decode_tps": fast_metrics.get("tokens_per_second") or std_metrics.get("tokens_per_second"),
        "standard_mode": std_metrics,
        "fast_nothink_mode": fast_metrics,
        "prefill_6k": prefill_metrics,
        "draft_acceptance": log_stats["draft_acceptance_mean"],
        "draft_mean_len": log_stats["draft_mean_len"],
        "deprecated_ot_warnings": log_stats["deprecated_ot_warnings"],
        "log_stats": log_stats,
        "cmd_validation": cmd_validation,
        "command": cmd,
    }


def run_candidate_with_fallback(
    candidate: dict[str, Any],
    *,
    repo_root: Path = REPO_ROOT,
    port_srv: int = 8192,
    port_gw: int = 8193,
    ctx_size: int = DEFAULT_CTX_SIZE,
    vram_limit_mib: int = DEFAULT_VRAM_LIMIT_MIB,
    min_prefill_tps: float = DEFAULT_MIN_PREFILL_TPS,
    adaptive_shrink: bool = False,
    log_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute candidate, applying `blk.38..39` MoE fallback or adaptive hot-pool/`-ub` shrink on WDDM spill."""
    primary = run_single_candidate(
        candidate,
        repo_root=repo_root,
        port_srv=port_srv,
        port_gw=port_gw,
        ctx_size=ctx_size,
        vram_limit_mib=vram_limit_mib,
        min_prefill_tps=min_prefill_tps,
        log_dir=log_dir,
    )
    if primary.get("status") == "OK":
        return primary

    attempts: list[dict[str, Any]] = [primary]

    if candidate.get("fallback_upper_moe_cpu") and not candidate.get("upper_moe_cpu"):
        fb_cand = dict(candidate)
        fb_cand["upper_moe_cpu"] = True
        fb_res = run_single_candidate(
            fb_cand,
            repo_root=repo_root,
            port_srv=port_srv,
            port_gw=port_gw,
            ctx_size=ctx_size,
            vram_limit_mib=vram_limit_mib,
            min_prefill_tps=min_prefill_tps,
            log_dir=log_dir,
        )
        fb_res["fallback_applied"] = "upper_moe_blk38_39_cpu"
        fb_res["prior_attempts"] = attempts
        if fb_res.get("status") == "OK" or not adaptive_shrink:
            return fb_res
        attempts.append(fb_res)

    if adaptive_shrink:
        current_cap = int(candidate["hotpool_cap"])
        for shrink_cap in (12, 8, 6):
            if shrink_cap >= current_cap:
                continue
            sh_cand = dict(candidate)
            sh_cand["hotpool_cap"] = shrink_cap
            sh_res = run_single_candidate(
                sh_cand,
                repo_root=repo_root,
                port_srv=port_srv,
                port_gw=port_gw,
                ctx_size=ctx_size,
                vram_limit_mib=vram_limit_mib,
                min_prefill_tps=min_prefill_tps,
                log_dir=log_dir,
            )
            sh_res["fallback_applied"] = f"shrink_hotpool_cap_{shrink_cap}"
            sh_res["prior_attempts"] = list(attempts)
            if sh_res.get("status") == "OK":
                return sh_res
            attempts.append(sh_res)

        if int(candidate["ubatch_size"]) > 128:
            ub_cand = dict(candidate)
            ub_cand["ubatch_size"] = 128
            ub_res = run_single_candidate(
                ub_cand,
                repo_root=repo_root,
                port_srv=port_srv,
                port_gw=port_gw,
                ctx_size=ctx_size,
                vram_limit_mib=vram_limit_mib,
                min_prefill_tps=min_prefill_tps,
                log_dir=log_dir,
            )
            ub_res["fallback_applied"] = "shrink_ubatch_128"
            ub_res["prior_attempts"] = list(attempts)
            return ub_res

    return attempts[-1]


def _sanitize_receipt_preserving_ot(receipt: dict[str, Any], *, repo_root: Path) -> dict[str, Any]:
    """Run `sanitize_receipt_paths` while preserving `-ot` regex backslashes (`token_embd\\.weight`)."""
    cleaned = sanitize_receipt_paths(receipt, repo_root=repo_root)
    for cand in cleaned.get("candidates") or []:
        cmd = cand.get("command")
        if isinstance(cmd, list):
            for idx, tok in enumerate(cmd):
                if tok in {"-ot", "--override-tensor"} and idx + 1 < len(cmd):
                    cmd[idx + 1] = cmd[idx + 1].replace("/.", "\\.").replace("/(", "\\(").replace("/)", "\\)")
    return cleaned


def build_dry_run_receipt(
    candidates: list[dict[str, Any]],
    *,
    repo_root: Path = REPO_ROOT,
    ctx_size: int = DEFAULT_CTX_SIZE,
    port_srv: int = 8192,
) -> dict[str, Any]:
    """Validate all candidate commands without launching `llama-server.exe`."""
    entries: list[dict[str, Any]] = []
    for cand in candidates:
        cmd = build_qwen4_llama_command(
            repo_root=repo_root,
            port_srv=port_srv,
            ctx_size=ctx_size,
            hotpool_cap=int(cand["hotpool_cap"]),
            no_mmap=bool(cand["no_mmap"]),
            batch_size=int(cand["batch_size"]),
            ubatch_size=int(cand["ubatch_size"]),
            kv_type=str(cand["kv_type"]),
            spec_type=str(cand["spec_type"]),
            spec_draft_n_max=cand.get("spec_draft_n_max"),
            spec_draft_p_min=cand.get("spec_draft_p_min"),
            upper_moe_cpu=bool(cand.get("upper_moe_cpu", False)),
            ot_override=cand.get("ot_override"),
        )
        validation = validate_llama_command(cmd)
        entries.append(
            {
                "name": cand["name"],
                "description": cand["description"],
                "hotpool_cap": int(cand["hotpool_cap"]),
                "no_mmap": bool(cand["no_mmap"]),
                "load_mode_flag": "-lm none" if cand["no_mmap"] else "default-mmap",
                "spec_type": cand["spec_type"],
                "spec_draft_n_max": cand.get("spec_draft_n_max"),
                "spec_draft_p_min": cand.get("spec_draft_p_min"),
                "fallback_upper_moe_cpu": bool(cand.get("fallback_upper_moe_cpu", False)),
                "validation": validation,
                "command": cmd,
            }
        )

    return _sanitize_receipt_preserving_ot(
        {
            "mode": "dry_run",
            "model": "qwen4-35b-a3b",
            "ctx_size": ctx_size,
            "vram_limit_mib": DEFAULT_VRAM_LIMIT_MIB,
            "min_prefill_tps": DEFAULT_MIN_PREFILL_TPS,
            "all_valid": all(e["validation"]["ok"] for e in entries),
            "candidates": entries,
        },
        repo_root=repo_root,
    )


def _select_candidates(matrix: list[dict[str, Any]], requested: list[str] | None) -> list[dict[str, Any]]:
    if not requested:
        return matrix
    wanted: list[str] = []
    for item in requested:
        wanted.extend(part.strip() for part in item.split(",") if part.strip())
    by_name = {c["name"]: c for c in matrix}
    unknown = [w for w in wanted if w not in by_name]
    if unknown:
        raise ValueError(f"Unknown candidate(s): {unknown}. Available: {list(by_name)}")
    return [by_name[w] for w in wanted]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Tune Qwen4-35B-A3B 262K decode on 20 GB SM86 GPU.")
    ap.add_argument("--dry-run", action="store_true", help="Validate command matrix without booting servers.")
    ap.add_argument("--candidates", nargs="+", default=None, help="Subset of candidate names to run.")
    ap.add_argument("--out", default=".asw/evidence/task2_tuner_dryrun.json", help="Output JSON receipt path.")
    ap.add_argument("--ctx-size", type=int, default=DEFAULT_CTX_SIZE)
    ap.add_argument("--vram-limit-mib", type=int, default=DEFAULT_VRAM_LIMIT_MIB)
    ap.add_argument("--min-prefill-tps", type=float, default=DEFAULT_MIN_PREFILL_TPS)
    ap.add_argument("--port-srv", type=int, default=8192)
    ap.add_argument("--port-gw", type=int, default=8193)
    ap.add_argument("--adaptive-shrink", action="store_true", help="Shrink hot-pool / -ub automatically on spill.")
    ap.add_argument("--extra-zero-spill", action="store_true", help="Append ngram-mod all-GPU and blk.36..39 GPU-MTP candidates.")
    args = ap.parse_args(argv)

    base_matrix = build_candidate_matrix()
    if args.extra_zero_spill:
        base_matrix.extend([
            {
                "name": "swarm_6lora_blk39_ngram8",
                "description": "6-LoRA, 39/40 GPU MoE (ONLY blk.39 on CPU!) + -b 256 -ub 128 + zero-VRAM ngram-mod n=8",
                "hotpool_cap": 6,
                "no_mmap": True,
                "batch_size": 256,
                "ubatch_size": 128,
                "kv_type": "q4_0",
                "spec_type": "ngram-mod",
                "spec_draft_n_max": 8,
                "spec_draft_p_min": None,
                "upper_moe_cpu": False,
                "ot_override": r"per_layer_token_embd.*=CPU,token_embd\.weight=CPU,blk\.39\.ffn_.*_exps\.=CPU",
                "fallback_upper_moe_cpu": False,
            },
            {
                "name": "swarm_6lora_blk38_ngram8",
                "description": "6-LoRA, 38/40 GPU MoE (ONLY blk.38..39 on CPU!) + -b 512 -ub 128 + zero-VRAM ngram-mod n=8",
                "hotpool_cap": 6,
                "no_mmap": True,
                "batch_size": 512,
                "ubatch_size": 128,
                "kv_type": "q4_0",
                "spec_type": "ngram-mod",
                "spec_draft_n_max": 8,
                "spec_draft_p_min": None,
                "upper_moe_cpu": False,
                "ot_override": r"per_layer_token_embd.*=CPU,token_embd\.weight=CPU,blk\.(3[8-9])\.ffn_.*_exps\.=CPU",
                "fallback_upper_moe_cpu": False,
            },
            {
                "name": "swarm_6lora_blk37_ngram8",
                "description": "6-LoRA, 37/40 GPU MoE (ONLY blk.37..39 on CPU!) + -b 512 -ub 128 + zero-VRAM ngram-mod n=8",
                "hotpool_cap": 6,
                "no_mmap": True,
                "batch_size": 512,
                "ubatch_size": 128,
                "kv_type": "q4_0",
                "spec_type": "ngram-mod",
                "spec_draft_n_max": 8,
                "spec_draft_p_min": None,
                "upper_moe_cpu": False,
                "ot_override": r"per_layer_token_embd.*=CPU,token_embd\.weight=CPU,blk\.(3[7-9])\.ffn_.*_exps\.=CPU",
                "fallback_upper_moe_cpu": False,
            },
            {
                "name": "swarm_8lora_blk36_ngram8",
                "description": "8-LoRA, 36/40 GPU MoE (ONLY blk.36..39 on CPU!) + -b 512 -ub 128 + zero-VRAM ngram-mod n=8",
                "hotpool_cap": 8,
                "no_mmap": True,
                "batch_size": 512,
                "ubatch_size": 128,
                "kv_type": "q4_0",
                "spec_type": "ngram-mod",
                "spec_draft_n_max": 8,
                "spec_draft_p_min": None,
                "upper_moe_cpu": False,
                "ot_override": r"per_layer_token_embd.*=CPU,token_embd\.weight=CPU,blk\.(3[6-9])\.ffn_.*_exps\.=CPU",
                "fallback_upper_moe_cpu": False,
            },
            {
                "name": "swarm_8lora_blk33_gpu_mtp3",
                "description": "8-LoRA, 33/40 GPU MoE (blk.33..39 CPU) + 100%-GPU blk.40 MTP n=3 + -lm none",
                "hotpool_cap": 8,
                "no_mmap": True,
                "batch_size": 1024,
                "ubatch_size": 256,
                "kv_type": "q4_0",
                "spec_type": "draft-mtp",
                "spec_draft_n_max": 3,
                "spec_draft_p_min": None,
                "upper_moe_cpu": False,
                "ot_override": r"per_layer_token_embd.*=CPU,token_embd\.weight=CPU,blk\.(3[3-9])\.ffn_.*_exps\.=CPU",
                "fallback_upper_moe_cpu": False,
            },
            {
                "name": "swarm_16lora_blk33_gpu_mtp3",
                "description": "16-LoRA full hot-pool, 33/40 GPU MoE (blk.33..39 CPU) + 100%-GPU blk.40 MTP n=3 + -lm none",
                "hotpool_cap": 16,
                "no_mmap": True,
                "batch_size": 1024,
                "ubatch_size": 256,
                "kv_type": "q4_0",
                "spec_type": "draft-mtp",
                "spec_draft_n_max": 3,
                "spec_draft_p_min": None,
                "upper_moe_cpu": False,
                "ot_override": r"per_layer_token_embd.*=CPU,token_embd\.weight=CPU,blk\.(3[3-9])\.ffn_.*_exps\.=CPU",
                "fallback_upper_moe_cpu": False,
            },
        ])
    matrix = _select_candidates(base_matrix, args.candidates)

    if args.dry_run:
        receipt = build_dry_run_receipt(
            matrix,
            repo_root=REPO_ROOT,
            ctx_size=args.ctx_size,
            port_srv=args.port_srv,
        )
    else:
        results: list[dict[str, Any]] = []
        for cand in matrix:
            results.append(
                run_candidate_with_fallback(
                    cand,
                    repo_root=REPO_ROOT,
                    port_srv=args.port_srv,
                    port_gw=args.port_gw,
                    ctx_size=args.ctx_size,
                    vram_limit_mib=args.vram_limit_mib,
                    min_prefill_tps=args.min_prefill_tps,
                    adaptive_shrink=args.adaptive_shrink,
                )
            )
        passing = [r for r in results if r.get("status") == "OK" and r.get("decode_tps")]
        best = max(passing, key=lambda r: float(r["decode_tps"]), default=None)
        receipt = _sanitize_receipt_preserving_ot(
            {
                "mode": "live",
                "model": "qwen4-35b-a3b",
                "ctx_size": args.ctx_size,
                "vram_limit_mib": args.vram_limit_mib,
                "min_prefill_tps": args.min_prefill_tps,
                "winner": best["name"] if best else None,
                "winner_decode_tps": best.get("decode_tps") if best else None,
                "candidates": results,
            },
            repo_root=REPO_ROOT,
        )

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = REPO_ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
