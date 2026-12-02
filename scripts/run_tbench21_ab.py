"""3-Arm NUMA-pinned Terminal-Bench 2.1 Harbor A/B ablation runner.

Executes standardized 12-task Terminal-Bench 2.1 (`terminus-2`) evaluations:
- Arm A (`arm_a_raw_base`): Pure base GGUF via raw `llama-server` on NUMA nodes `0,1` (ports `8080/8081`).
- Arm B (`arm_b_current_swarm`): Pre-UltraTerminals Swarm via `SwarmGateway` on NUMA nodes `2,3` (gateway `:8090` -> `:8082/8083`).
- Arm C (`arm_c_ultraterminals_swarm`): Upgraded Swarm + UltraTerminals LoRA & re-distilled Super-Mini-Adapters (gateway `:8091` -> `:8084/8085`).

Supports parallel execution of Arm A || Arm B (`run_parallel_ab_arms()`), sequential Arm C (`run_harbor_arm()`),
optional 16-case standardized benchmark parity (`evaluate_all_benchmarks()`), strict `try/finally` process cleanup,
and fail-closed `BLOCKED_ON_HARDWARE_AUTH` checks when `harbor` or `docker` is unavailable.
"""

from __future__ import annotations

import argparse
import concurrent.futures
from datetime import datetime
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

from cartridge_forge.swarm_gateway import HOTPOOL_LORA_IDS  # noqa: E402

ARM_A = "arm_a_raw_base"
ARM_B = "arm_b_current_swarm"
ARM_C = "arm_c_ultraterminals_swarm"
SUPPORTED_MODELS: tuple[str, ...] = ("qwen3.8-27b", "inkling-2-mini")

MODEL_GGUF_SPECS: dict[str, dict[str, str]] = {
    "qwen3.8-27b": {
        "gguf_rel": "qwen3.8-27b/Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf",
        "lora_subdir": "loras_qwen35",
    },
    "inkling-2-mini": {
        "gguf_rel": "inkling-2-mini/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf",
        "draft_rel": "inkling-2-mini/dspark-Inkling-2-Mini-Q8_0.gguf",
        "lora_subdir": "loras_inkling2",
    },
}

ARM_TOPOLOGIES: dict[str, dict[str, Any]] = {
    ARM_A: {
        "numa_nodes": "0,1",
        "gateway_port": None,
        "backend_ports": {"qwen3.8-27b": 8080, "inkling-2-mini": 8081},
        "uses_swarm": False,
    },
    ARM_B: {
        "numa_nodes": "2,3",
        "gateway_port": 8090,
        "backend_ports": {"qwen3.8-27b": 8082, "inkling-2-mini": 8083},
        "uses_swarm": True,
    },
    ARM_C: {
        "numa_nodes": "0,1,2,3",
        "gateway_port": 8091,
        "backend_ports": {"qwen3.8-27b": 8084, "inkling-2-mini": 8085},
        "uses_swarm": True,
    },
}


def load_manifest(manifest_path: Path) -> dict[str, Any]:
    """Load and validate a Terminal-Bench (2.1 12-task or stratified Science) manifest."""
    resolved = manifest_path if manifest_path.is_absolute() else (REPO_ROOT / manifest_path)
    data = json.loads(resolved.read_text(encoding="utf-8"))
    tasks = data.get("tasks", [])
    task_ids = [str(t["task_id"]) for t in tasks if isinstance(t, dict) and str(t.get("task_id", "")).strip()]
    if not task_ids or len(set(task_ids)) != len(task_ids):
        raise ValueError(
            f"Expected non-empty unique tasks in manifest {resolved.as_posix()}, got {len(task_ids)}"
        )
    expected_count = data.get("expected_task_count")
    dataset_id = str(data.get("dataset_id", ""))
    if expected_count is not None:
        if len(task_ids) != int(expected_count):
            raise ValueError(
                f"Expected {int(expected_count)} unique tasks in manifest {resolved.as_posix()}, got {len(task_ids)}"
            )
    elif "terminal-bench-2-1" in dataset_id and len(task_ids) != 12:
        raise ValueError(
            f"Expected 12 unique tasks in manifest {resolved.as_posix()}, got {len(task_ids)}"
        )
    return data


def check_harbor_and_docker_ready() -> None:
    """Fail closed with BLOCKED_ON_HARDWARE_AUTH if harbor or docker is missing or unresponsive."""
    missing = [tool for tool in ("harbor", "docker") if shutil.which(tool) is None]
    if missing:
        raise RuntimeError(
            f"BLOCKED_ON_HARDWARE_AUTH: missing required runtime tool(s): {', '.join(missing)}"
        )
    docker_bin = shutil.which("docker") or "docker"
    try:
        probe = subprocess.run(
            [docker_bin, "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"BLOCKED_ON_HARDWARE_AUTH: docker daemon probe failed: {exc}") from exc
    if probe.returncode != 0:
        err = (probe.stderr or probe.stdout or "").strip()
        raise RuntimeError(f"BLOCKED_ON_HARDWARE_AUTH: docker daemon unavailable/unauthorized: {err}")


def _numa_prefix(numa_nodes: str | None, *, require_binary: bool = False) -> list[str]:
    if not numa_nodes:
        return []
    numactl_path = shutil.which("numactl")
    if require_binary and numactl_path is None:
        return []
    exe = numactl_path or "numactl"
    return [exe, f"--cpunodebind={numa_nodes}", f"--membind={numa_nodes}"]


def _resolve_lora_scaled_arg(swarm_dir: Path, lora_subdir: str, *, allow_virtual: bool) -> str:
    lora_dir = swarm_dir / lora_subdir
    items: list[str] = []
    sm_name = "lora-super-mini-qwen35.gguf" if "qwen" in lora_subdir else "lora-super-mini-inkling2.gguf"
    sm_path = swarm_dir / "super_mini_adapters" / sm_name
    if sm_path.is_file() or allow_virtual:
        items.append(f"{sm_path.as_posix()}:0.0")
    for lid in HOTPOOL_LORA_IDS:
        p = lora_dir / f"{lid}.gguf"
        if p.is_file():
            items.append(f"{p.as_posix()}:0.0")
    if items and (not allow_virtual or len(items) > 1):
        return ",".join(items)
    if allow_virtual:
        return ",".join(
            [f"{sm_path.as_posix()}:0.0"]
            + [f"{(lora_dir / f'{lid}.gguf').as_posix()}:0.0" for lid in HOTPOOL_LORA_IDS]
        )
    raise FileNotFoundError(f"No hot-pool LoRA adapters found under {lora_dir.as_posix()}")


def _ensure_inkling_cured_jinja(models_dir: Path, out_path: Path, *, dry_run: bool) -> Path:
    if out_path.is_file():
        return out_path
    gguf_path = models_dir / MODEL_GGUF_SPECS["inkling-2-mini"]["gguf_rel"]
    if dry_run:
        return out_path
    if not gguf_path.is_file():
        raise FileNotFoundError(
            f"Inkling-2-Mini GGUF missing at {gguf_path.as_posix()} and cured Jinja template missing at {out_path.as_posix()}."
        )
    from cartridge_forge.gguf_lora_trainer import GGUFReader
    from cartridge_forge.inkling_tool_cure import build_inkling_jinja_patch

    reader = GGUFReader(gguf_path)
    try:
        raw_jinja = str(reader.metadata.get("tokenizer.chat_template", ""))
    finally:
        reader.close()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(build_inkling_jinja_patch(raw_jinja), encoding="utf-8")
    return out_path


def build_harbor_command(
    *,
    model_name: str,
    api_base: str,
    tasks: list[str],
    jobs_dir: Path,
    tasks_dir: Path | None,
    dataset_id: str,
    agent: str = "terminus-2",
    timeout_per_task_s: int = 3600,
    timeout_multiplier: float | None = None,
    temperature: float = 0.2,
    parser_name: str = "json",
    max_turns: int = 30,
) -> tuple[list[str], dict[str, str]]:
    """Construct the exact `harbor run` CLI command and isolated environment variables."""
    mult = timeout_multiplier if timeout_multiplier is not None else round(max(1.0, float(timeout_per_task_s) / 900.0), 2)
    cmd: list[str] = [
        "harbor",
        "run",
        "--agent",
        agent,
        "-m",
        f"openai/{model_name}",
        "--ak",
        f"api_base={api_base}",
        "--ak",
        f"temperature={temperature}",
        "--ak",
        f"parser_name={parser_name}",
        "--ak",
        f"max_turns={int(max_turns)}",
    ]
    if tasks_dir is not None:
        cmd.extend(["-p", Path(tasks_dir).as_posix()])
    else:
        cmd.extend(["-d", dataset_id])
    for task_id in tasks:
        cmd.extend(["--include-task-name", str(task_id)])
    cmd.extend(
        [
            "--jobs-dir",
            Path(jobs_dir).as_posix(),
            "--timeout-multiplier",
            str(mult),
            "-n",
            "1",
            "-y",
        ]
    )
    env = {"OPENAI_API_KEY": "local-dummy"}
    return cmd, env


def build_arm_execution_plan(
    *,
    arm: str,
    model_name: str,
    manifest: dict[str, Any],
    tasks_dir: Path | None,
    jobs_root: Path,
    models_dir: Path,
    swarm_dir: Path,
    llama_bin: str = "llama-server",
    python_bin: str = sys.executable,
    threads: int = 16,
    ctx_size: int = 32768,
    lora_scale: float = 0.25,
    timeout_multiplier: float | None = None,
    numa_nodes_override: str | None = None,
    gateway_port_override: int | None = None,
    backend_port_override: int | None = None,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Build NUMA-pinned llama-server, optional SwarmGateway, and Harbor commands for one arm+model."""
    if arm not in ARM_TOPOLOGIES:
        raise ValueError(f"Unsupported arm: {arm!r}")
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported model: {model_name!r}")

    topo = ARM_TOPOLOGIES[arm]
    numa_nodes = numa_nodes_override if numa_nodes_override is not None else str(topo["numa_nodes"])
    backend_port = (
        int(backend_port_override)
        if backend_port_override is not None
        else int(topo["backend_ports"][model_name])
    )
    uses_swarm = bool(topo["uses_swarm"])
    gateway_port: int | None = None
    if uses_swarm:
        gateway_port = (
            int(gateway_port_override)
            if gateway_port_override is not None
            else int(topo["gateway_port"])
        )

    model_spec = MODEL_GGUF_SPECS[model_name]
    gguf_path = models_dir / model_spec["gguf_rel"]
    jobs_dir = jobs_root / arm / model_name

    # Build NUMA prefix: in dry-run always emit numactl so plan is explicit across platforms.
    numa_prefix = _numa_prefix(numa_nodes, require_binary=not dry_run)

    llama_cmd: list[str] = [
        *numa_prefix,
        llama_bin,
        "-m",
        gguf_path.as_posix(),
        "--host",
        "127.0.0.1",
        "--port",
        str(backend_port),
        "--jinja",
        "-t",
        str(int(threads)),
        "-tb",
        str(int(threads)),
        "-c",
        str(int(ctx_size)),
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
    ]
    if model_name == "qwen3.8-27b":
        llama_cmd.extend(["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"])
    elif model_name == "inkling-2-mini":
        dspark_path = models_dir / "inkling-2-mini" / "dspark-Inkling-2-Mini-Q8_0.gguf"
        if dspark_path.is_file() or dry_run:
            llama_cmd.extend(
                [
                    "-md",
                    dspark_path.as_posix(),
                    "--spec-type",
                    "draft-dflash",
                    "--spec-draft-n-max",
                    "8",
                ]
            )

    gateway_cmd: list[str] | None = None
    ports: list[int] = [backend_port]

    if uses_swarm and gateway_port is not None:
        lora_scaled_arg = _resolve_lora_scaled_arg(
            swarm_dir, model_spec["lora_subdir"], allow_virtual=dry_run
        )
        if model_name == "inkling-2-mini":
            cured_jinja = _ensure_inkling_cured_jinja(
                models_dir, jobs_dir / "inkling_cured.jinja", dry_run=dry_run
            )
            llama_cmd.extend(["--chat-template-file", cured_jinja.as_posix()])
        llama_cmd.extend(["--lora-scaled", lora_scaled_arg])

        swarm_index = swarm_dir / "swarm_index.json"
        qwen_port = int(topo["backend_ports"]["qwen3.8-27b"])
        ink_port = int(topo["backend_ports"]["inkling-2-mini"])
        if backend_port_override is not None:
            if model_name == "qwen3.8-27b":
                qwen_port = backend_port
            else:
                ink_port = backend_port
        gateway_cmd = [
            *numa_prefix,
            python_bin,
            "-m",
            "cartridge_forge.cli",
            "serve-gateway",
            "--swarm-index",
            swarm_index.as_posix(),
            "--host",
            "127.0.0.1",
            "--port",
            str(gateway_port),
            "--qwen-url",
            f"http://127.0.0.1:{qwen_port}",
            "--inkling-url",
            f"http://127.0.0.1:{ink_port}",
            "--lora-scale",
            str(float(lora_scale)),
            "--cartridge-lru",
            "16",
        ]
        ports.append(gateway_port)
        api_base = f"http://127.0.0.1:{gateway_port}/v1"
        health_urls = [f"http://127.0.0.1:{backend_port}", f"http://127.0.0.1:{gateway_port}"]
    else:
        api_base = f"http://127.0.0.1:{backend_port}/v1"
        health_urls = [f"http://127.0.0.1:{backend_port}"]

    task_ids = [str(t["task_id"]) for t in manifest["tasks"]]
    harbor_cmd, harbor_env = build_harbor_command(
        model_name=model_name,
        api_base=api_base,
        tasks=task_ids,
        jobs_dir=jobs_dir,
        tasks_dir=tasks_dir,
        dataset_id=str(manifest.get("dataset_id", "terminal-bench/terminal-bench-2-1@latest")),
        agent=str(manifest.get("agent", "terminus-2")),
        timeout_per_task_s=int(manifest.get("timeout_per_task_s", 3600)),
        timeout_multiplier=timeout_multiplier,
    )

    return {
        "arm": arm,
        "model": model_name,
        "numa_nodes": numa_nodes,
        "ports": sorted(set(ports)),
        "backend_port": backend_port,
        "gateway_port": gateway_port,
        "api_base": api_base,
        "health_urls": health_urls,
        "jobs_dir": jobs_dir.as_posix(),
        "llama_cmd": llama_cmd,
        "gateway_cmd": gateway_cmd,
        "harbor_cmd": harbor_cmd,
        "harbor_env": harbor_env,
    }


def _wait_http_ready(url: str, timeout_s: float = 120.0, proc: subprocess.Popen[Any] | None = None) -> bool:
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


def _spawn_logged_process(
    cmd: list[str], log_path: Path, env: dict[str, str] | None = None
) -> subprocess.Popen[Any]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fh = log_path.open("w", encoding="utf-8")
    kwargs: dict[str, Any] = {
        "stdout": log_fh,
        "stderr": subprocess.STDOUT,
    }
    if env is not None:
        kwargs["env"] = env
    if os.name == "posix":
        kwargs["preexec_fn"] = os.setsid
    proc = subprocess.Popen(cmd, **kwargs)
    proc._log_fh = log_fh  # type: ignore[attr-defined]
    return proc


def _stop_proc(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None:
        return
    try:
        if proc.poll() is None:
            if os.name == "posix":
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                except Exception:
                    proc.terminate()
            else:
                proc.terminate()
            try:
                proc.wait(timeout=15.0)
            except subprocess.TimeoutExpired:
                if os.name == "posix":
                    try:
                        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                    except Exception:
                        proc.kill()
                else:
                    proc.kill()
                proc.wait(timeout=5.0)
    finally:
        fh = getattr(proc, "_log_fh", None)
        if fh is not None:
            try:
                fh.close()
            except Exception:
                pass


def _parse_iso_duration_s(started_at: Any, finished_at: Any) -> float:
    if not started_at or not finished_at:
        return 0.0
    try:
        t0 = datetime.fromisoformat(str(started_at).replace("Z", "+00:00"))
        t1 = datetime.fromisoformat(str(finished_at).replace("Z", "+00:00"))
        return max(0.0, round((t1 - t0).total_seconds(), 3))
    except Exception:
        return 0.0


def _extract_trial_metrics(trial_dir: Path, result_obj: dict[str, Any]) -> dict[str, Any]:
    reward: float | None = None
    reward_file = trial_dir / "verifier" / "reward.txt"
    if reward_file.is_file():
        raw_txt = reward_file.read_text(encoding="utf-8", errors="replace").strip()
        if raw_txt:
            try:
                reward = float(raw_txt.splitlines()[0].strip())
            except ValueError:
                reward = None

    if reward is None:
        v_res = result_obj.get("verifier_result")
        if isinstance(v_res, dict) and isinstance(v_res.get("rewards"), dict):
            val = v_res["rewards"].get("reward")
            if val is not None:
                reward = float(val)
        elif isinstance(result_obj.get("rewards"), dict) and result_obj["rewards"].get("reward") is not None:
            reward = float(result_obj["rewards"]["reward"])
        elif result_obj.get("reward") is not None:
            reward = float(result_obj["reward"])

    reward_val = float(reward) if reward is not None else 0.0
    passed = reward_val >= 1.0

    agent_res = result_obj.get("agent_result") if isinstance(result_obj.get("agent_result"), dict) else {}
    output_tokens = int(
        agent_res.get("n_output_tokens")
        or agent_res.get("output_tokens")
        or result_obj.get("output_tokens")
        or 0
    )

    meta = agent_res.get("metadata") if isinstance(agent_res.get("metadata"), dict) else {}
    tool_calls_raw = (
        meta.get("tool_calls")
        if meta.get("tool_calls") is not None
        else meta.get("n_tool_calls")
        if meta.get("n_tool_calls") is not None
        else agent_res.get("n_tool_calls")
    )
    tool_calls = int(tool_calls_raw) if isinstance(tool_calls_raw, (int, float)) else 0

    traj_path = trial_dir / "agent" / "trajectory.json"
    if traj_path.is_file():
        try:
            traj = json.loads(traj_path.read_text(encoding="utf-8", errors="replace"))
            steps = traj.get("steps", []) if isinstance(traj, dict) else []
            if tool_calls == 0 and isinstance(steps, list):
                tool_calls = sum(
                    len(step.get("tool_calls", []))
                    for step in steps
                    if isinstance(step, dict) and isinstance(step.get("tool_calls"), list)
                )
            if output_tokens == 0 and isinstance(steps, list):
                output_tokens = sum(
                    int((step.get("metrics") or {}).get("completion_tokens") or 0)
                    for step in steps
                    if isinstance(step, dict)
                )
        except Exception:
            pass

    if tool_calls == 0 and isinstance(meta.get("n_turns"), (int, float)):
        tool_calls = int(meta["n_turns"])

    wall_time_s = float(
        result_obj.get("wall_time_s")
        or result_obj.get("duration_s")
        or result_obj.get("elapsed_s")
        or 0.0
    )
    if wall_time_s == 0.0:
        wall_time_s = _parse_iso_duration_s(result_obj.get("started_at"), result_obj.get("finished_at"))
    if wall_time_s == 0.0 and isinstance(result_obj.get("agent_execution"), dict):
        ae = result_obj["agent_execution"]
        wall_time_s = _parse_iso_duration_s(ae.get("started_at"), ae.get("finished_at"))

    return {
        "passed": passed,
        "reward": reward_val,
        "tool_calls": tool_calls,
        "output_tokens": output_tokens,
        "wall_time_s": round(wall_time_s, 3),
        "trial_dir": trial_dir.as_posix(),
    }


def _match_trial_task_id(trial_dir: Path, result_obj: dict[str, Any], known_task_ids: set[str]) -> str | None:
    task_name = result_obj.get("task_name")
    if isinstance(task_name, str) and task_name in known_task_ids:
        return task_name
    dir_name = trial_dir.name
    if dir_name in known_task_ids:
        return dir_name
    prefix = dir_name.split("__", 1)[0]
    if prefix in known_task_ids:
        return prefix
    for tid in known_task_ids:
        if dir_name.startswith(f"{tid}_"):
            return tid
    return None


def parse_harbor_jobs_dir(
    jobs_dir: Path,
    manifest: dict[str, Any],
    arm_name: str,
    model_name: str,
) -> dict[str, Any]:
    """Parse Harbor job/trial outputs into structured per-task, per-category, and aggregate metrics."""
    manifest_tasks = list(manifest.get("tasks", []))
    known_task_ids = {str(t["task_id"]) for t in manifest_tasks}
    task_to_cat = {str(t["task_id"]): str(t["category"]) for t in manifest_tasks}

    latest_trials: dict[str, tuple[float, Path, dict[str, Any]]] = {}
    if jobs_dir.is_dir():
        candidate_dirs: set[Path] = set()
        for rfile in jobs_dir.rglob("result.json"):
            candidate_dirs.add(rfile.parent)
        for rtxt in jobs_dir.rglob("reward.txt"):
            if rtxt.parent.name == "verifier":
                candidate_dirs.add(rtxt.parent.parent)

        for tdir in sorted(candidate_dirs):
            rpath = tdir / "result.json"
            result_obj: dict[str, Any] = {}
            if rpath.is_file():
                try:
                    loaded = json.loads(rpath.read_text(encoding="utf-8", errors="replace"))
                    if isinstance(loaded, dict):
                        result_obj = loaded
                except Exception:
                    result_obj = {}
            matched_tid = _match_trial_task_id(tdir, result_obj, known_task_ids)
            if matched_tid is None:
                continue
            mtime = rpath.stat().st_mtime if rpath.is_file() else tdir.stat().st_mtime
            prev = latest_trials.get(matched_tid)
            if prev is None or mtime >= prev[0]:
                latest_trials[matched_tid] = (mtime, tdir, result_obj)

    per_task: dict[str, dict[str, Any]] = {}
    per_category: dict[str, dict[str, Any]] = {
        str(cat): {"passed": 0, "total": len(tids), "pass_rate": 0.0, "tasks": list(tids)}
        for cat, tids in dict(manifest.get("categories", {})).items()
    }

    passed_count = 0
    evaluated_count = 0
    total_tool_calls = 0
    total_output_tokens = 0
    total_wall_time_s = 0.0

    for item in manifest_tasks:
        tid = str(item["task_id"])
        cat = str(item["category"])
        if tid in latest_trials:
            _, tdir, robj = latest_trials[tid]
            metrics = _extract_trial_metrics(tdir, robj)
            evaluated_count += 1
            entry = {
                "task_id": tid,
                "category": cat,
                "evaluated": True,
                **metrics,
            }
        else:
            entry = {
                "task_id": tid,
                "category": cat,
                "evaluated": False,
                "passed": False,
                "reward": 0.0,
                "tool_calls": 0,
                "output_tokens": 0,
                "wall_time_s": 0.0,
                "trial_dir": None,
            }
        per_task[tid] = entry
        if entry["passed"]:
            passed_count += 1
            if cat in per_category:
                per_category[cat]["passed"] += 1
        total_tool_calls += int(entry["tool_calls"])
        total_output_tokens += int(entry["output_tokens"])
        total_wall_time_s += float(entry["wall_time_s"])

    for cat_stats in per_category.values():
        cat_total = int(cat_stats["total"])
        cat_stats["pass_rate"] = round(cat_stats["passed"] / cat_total, 4) if cat_total else 0.0

    total_tasks = len(manifest_tasks)
    return {
        "arm": arm_name,
        "model": model_name,
        "jobs_dir": jobs_dir.as_posix(),
        "total_tasks": total_tasks,
        "evaluated_tasks": evaluated_count,
        "passed": passed_count,
        "pass_rate": round(passed_count / total_tasks, 4) if total_tasks else 0.0,
        "total_tool_calls": total_tool_calls,
        "total_output_tokens": total_output_tokens,
        "total_wall_time_s": round(total_wall_time_s, 3),
        "per_category": per_category,
        "tasks": per_task,
    }


def _compute_pair_delta(after: dict[str, Any], before: dict[str, Any]) -> dict[str, Any]:
    a_rate = float(before.get("pass_rate", 0.0))
    b_rate = float(after.get("pass_rate", 0.0))
    cat_deltas: dict[str, dict[str, Any]] = {}
    for cat, a_cat in dict(before.get("per_category", {})).items():
        b_cat = dict(after.get("per_category", {})).get(cat, {})
        cat_deltas[cat] = {
            "passed_delta": int(b_cat.get("passed", 0)) - int(a_cat.get("passed", 0)),
            "pass_rate_delta": round(float(b_cat.get("pass_rate", 0.0)) - float(a_cat.get("pass_rate", 0.0)), 4),
        }
    return {
        "passed_delta": int(after.get("passed", 0)) - int(before.get("passed", 0)),
        "pass_rate_delta": round(b_rate - a_rate, 4),
        "pass_rate_pct_points": round((b_rate - a_rate) * 100.0, 2),
        "tool_calls_delta": int(after.get("total_tool_calls", 0)) - int(before.get("total_tool_calls", 0)),
        "output_tokens_delta": int(after.get("total_output_tokens", 0)) - int(before.get("total_output_tokens", 0)),
        "wall_time_s_delta": round(
            float(after.get("total_wall_time_s", 0.0)) - float(before.get("total_wall_time_s", 0.0)), 3
        ),
        "per_category_deltas": cat_deltas,
    }


def build_3arm_comparison_receipt(
    *,
    manifest: dict[str, Any],
    model_arm_results: dict[str, dict[str, Any]],
    extra_eval_16case: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble the unified 3-Arm comparison JSON receipt with B-A, C-B, and C-A deltas."""
    models_out: dict[str, Any] = {}
    for model_name, arms_map in model_arm_results.items():
        arm_a = arms_map.get(ARM_A, {})
        arm_b = arms_map.get(ARM_B, {})
        arm_c = arms_map.get(ARM_C, {})
        deltas: dict[str, Any] = {}
        if arm_a and arm_b:
            deltas["b_minus_a"] = _compute_pair_delta(arm_b, arm_a)
        if arm_b and arm_c:
            deltas["c_minus_b"] = _compute_pair_delta(arm_c, arm_b)
        if arm_a and arm_c:
            deltas["c_minus_a"] = _compute_pair_delta(arm_c, arm_a)
        models_out[model_name] = {
            ARM_A: arm_a,
            ARM_B: arm_b,
            ARM_C: arm_c,
            "deltas": deltas,
        }

    receipt: dict[str, Any] = {
        "schema_version": "1.0.0",
        "dry_run": False,
        "dataset_id": manifest.get("dataset_id"),
        "timeout_per_task_s": manifest.get("timeout_per_task_s"),
        "agent": manifest.get("agent"),
        "tasks_count": len(manifest.get("tasks", [])),
        "arms": list(manifest.get("arms", [ARM_A, ARM_B, ARM_C])),
        "models": models_out,
    }
    if extra_eval_16case is not None:
        receipt["benchmark_16case"] = extra_eval_16case
    return receipt


def _run_16case_eval(arm: str, model_name: str, api_base: str, datasets_root: Path) -> dict[str, Any]:
    from run_ab_benchmark import evaluate_all_benchmarks

    base_url = api_base[:-3] if api_base.endswith("/v1") else api_base
    return evaluate_all_benchmarks(f"{arm}_{model_name}", base_url, model_name, datasets_root)


def run_harbor_arm(
    *,
    arm: str,
    model_name: str,
    manifest: dict[str, Any],
    tasks_dir: Path | None,
    jobs_root: Path,
    models_dir: Path,
    swarm_dir: Path = REPO_ROOT / "artifacts" / "swarm",
    llama_bin: str = "llama-server",
    python_bin: str = sys.executable,
    threads: int = 16,
    ctx_size: int = 32768,
    lora_scale: float = 0.25,
    timeout_multiplier: float | None = None,
    numa_nodes_override: str | None = None,
    gateway_port_override: int | None = None,
    backend_port_override: int | None = None,
    skip_server_spawn: bool = False,
    run_16case: bool = False,
    datasets_root: Path = REPO_ROOT / "datasets",
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute (or dry-run plan) one Harbor Terminal-Bench 2.1 arm for a single model with strict cleanup."""
    if not dry_run:
        check_harbor_and_docker_ready()

    plan = build_arm_execution_plan(
        arm=arm,
        model_name=model_name,
        manifest=manifest,
        tasks_dir=tasks_dir,
        jobs_root=jobs_root,
        models_dir=models_dir,
        swarm_dir=swarm_dir,
        llama_bin=llama_bin,
        python_bin=python_bin,
        threads=threads,
        ctx_size=ctx_size,
        lora_scale=lora_scale,
        timeout_multiplier=timeout_multiplier,
        numa_nodes_override=numa_nodes_override,
        gateway_port_override=gateway_port_override,
        backend_port_override=backend_port_override,
        dry_run=dry_run,
    )
    if dry_run:
        return plan

    jobs_dir = Path(plan["jobs_dir"])
    jobs_dir.mkdir(parents=True, exist_ok=True)
    spawned: list[subprocess.Popen[Any]] = []

    try:
        if not skip_server_spawn:
            srv_proc = _spawn_logged_process(
                plan["llama_cmd"], jobs_dir / f"{arm}_{model_name}_llama.log"
            )
            spawned.append(srv_proc)
            backend_url = f"http://127.0.0.1:{plan['backend_port']}"
            if not _wait_http_ready(backend_url, timeout_s=150.0, proc=srv_proc):
                raise RuntimeError(f"{arm} llama-server failed health check at {backend_url}")

            if plan["gateway_cmd"] is not None and plan["gateway_port"] is not None:
                gw_env = dict(os.environ)
                gw_env["PYTHONPATH"] = str(REPO_ROOT / "src")
                gw_proc = _spawn_logged_process(
                    plan["gateway_cmd"], jobs_dir / f"{arm}_{model_name}_gateway.log", env=gw_env
                )
                spawned.append(gw_proc)
                gw_url = f"http://127.0.0.1:{plan['gateway_port']}"
                if not _wait_http_ready(gw_url, timeout_s=45.0, proc=gw_proc):
                    raise RuntimeError(f"{arm} SwarmGateway failed health check at {gw_url}")

        harbor_env = {**os.environ, **plan["harbor_env"]}
        harbor_proc = subprocess.run(plan["harbor_cmd"], env=harbor_env, check=False)
        if harbor_proc.returncode != 0:
            raise RuntimeError(
                f"Harbor run failed for {arm}/{model_name} with exit code {harbor_proc.returncode}"
            )

        parsed = parse_harbor_jobs_dir(jobs_dir, manifest, arm, model_name)
        if run_16case and datasets_root.is_dir():
            parsed["benchmark_16case"] = _run_16case_eval(
                arm, model_name, plan["api_base"], datasets_root
            )
        return parsed
    finally:
        for proc in reversed(spawned):
            _stop_proc(proc)


def run_parallel_ab_arms(
    *,
    manifest: dict[str, Any],
    models: list[str],
    tasks_dir: Path | None,
    jobs_root: Path,
    models_dir: Path,
    swarm_dir_b: Path | None = None,
    llama_bin: str = "llama-server",
    python_bin: str = sys.executable,
    threads_per_arm: int = 16,
    ctx_size: int = 32768,
    lora_scale: float = 0.25,
    timeout_multiplier: float | None = None,
    skip_server_spawn: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run Arm A (NUMA 0,1; :8080/:8081) in parallel with Arm B (NUMA 2,3; :8090->:8082/:8083)."""
    if not dry_run:
        check_harbor_and_docker_ready()

    resolved_swarm_b = swarm_dir_b if swarm_dir_b is not None else (REPO_ROOT / "artifacts" / "swarm")

    def _run_arm_sequence(arm_name: str, swarm_dir: Path) -> dict[str, Any]:
        model_results: dict[str, Any] = {}
        for model_name in models:
            model_results[model_name] = run_harbor_arm(
                arm=arm_name,
                model_name=model_name,
                manifest=manifest,
                tasks_dir=tasks_dir,
                jobs_root=jobs_root,
                models_dir=models_dir,
                swarm_dir=swarm_dir,
                llama_bin=llama_bin,
                python_bin=python_bin,
                threads=threads_per_arm,
                ctx_size=ctx_size,
                lora_scale=lora_scale,
                timeout_multiplier=timeout_multiplier,
                skip_server_spawn=skip_server_spawn,
                dry_run=dry_run,
            )
        return {
            "arm": arm_name,
            "numa_nodes": ARM_TOPOLOGIES[arm_name]["numa_nodes"],
            "models": model_results,
        }

    if dry_run:
        arm_a_res = _run_arm_sequence(ARM_A, resolved_swarm_b)
        arm_b_res = _run_arm_sequence(ARM_B, resolved_swarm_b)
        return {
            "dry_run": True,
            "dataset_id": manifest.get("dataset_id"),
            "timeout_per_task_s": manifest.get("timeout_per_task_s"),
            ARM_A: arm_a_res,
            ARM_B: arm_b_res,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        fut_a = pool.submit(_run_arm_sequence, ARM_A, resolved_swarm_b)
        fut_b = pool.submit(_run_arm_sequence, ARM_B, resolved_swarm_b)
        arm_a_res = fut_a.result()
        arm_b_res = fut_b.result()

    return {
        "dry_run": False,
        "dataset_id": manifest.get("dataset_id"),
        "timeout_per_task_s": manifest.get("timeout_per_task_s"),
        ARM_A: arm_a_res,
        ARM_B: arm_b_res,
    }


def _resolve_models_list(model_arg: str) -> list[str]:
    if model_arg == "both":
        return list(SUPPORTED_MODELS)
    return [model_arg]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run 3-Arm NUMA-pinned Harbor Terminal-Bench 2.1 ablation."
    )
    parser.add_argument(
        "--arm",
        choices=["ab_parallel", "arm_a", "arm_b", "arm_c"],
        default="ab_parallel",
        help="Execution arm selection (default: ab_parallel)",
    )
    parser.add_argument(
        "--model",
        choices=["qwen3.8-27b", "inkling-2-mini", "both"],
        default="both",
        help="Target model selection (default: both)",
    )
    parser.add_argument(
        "--tasks-dir",
        default=None,
        help="Local directory containing benchmark tasks (defaults to TB 2.1 local path only for TB 2.1 manifests)",
    )
    parser.add_argument(
        "--manifest",
        default="configs/tbench21_12task_manifest.json",
        help="Path to 12-task Terminal-Bench 2.1 manifest JSON",
    )
    parser.add_argument(
        "--output",
        default="artifacts/receipts/tbench21_ab_results.json",
        help="Output JSON receipt path",
    )
    parser.add_argument(
        "--jobs-root",
        default="artifacts/tbench21_jobs",
        help="Root directory for isolated per-arm Harbor job directories",
    )
    parser.add_argument("--models-dir", default="models", help="Directory containing GGUF models")
    parser.add_argument("--llama-bin", default="llama-server", help="Path to llama-server binary")
    parser.add_argument("--swarm-dir", default="artifacts/swarm", help="Default swarm directory")
    parser.add_argument("--swarm-dir-b", default=None, help="Optional Arm B swarm directory override")
    parser.add_argument("--swarm-dir-c", default=None, help="Optional Arm C swarm directory override")
    parser.add_argument("--threads-per-arm", type=int, default=16, help="CPU threads per llama-server")
    parser.add_argument("--ctx-size", type=int, default=32768, help="Context size per llama-server")
    parser.add_argument("--timeout-multiplier", type=float, default=None, help="Harbor timeout multiplier")
    parser.add_argument("--skip-server-spawn", action="store_true", help="Reuse externally managed servers")
    parser.add_argument("--run-16case", action="store_true", help="Also run 16-case evaluation per arm")
    parser.add_argument("--parse-only", action="store_true", help="Parse existing jobs-root outputs into receipt")
    parser.add_argument("--dry-run", action="store_true", help="Print & write execution plans without launching")
    args = parser.parse_args(argv)

    manifest = load_manifest(Path(args.manifest))
    models = _resolve_models_list(args.model)
    if args.tasks_dir is not None:
        tasks_dir = Path(args.tasks_dir) if args.tasks_dir else None
    elif "terminal-bench-2-1" in str(manifest.get("dataset_id", "")) or str(manifest.get("dataset_id", "")).strip() == "terminal-bench@2.1":
        tasks_dir = Path("/opt/benchmarks/tb21/terminal-bench-2-1")
    else:
        tasks_dir = None
    jobs_root = Path(args.jobs_root)
    models_dir = Path(args.models_dir)
    swarm_dir_b = Path(args.swarm_dir_b) if args.swarm_dir_b else Path(args.swarm_dir)
    swarm_dir_c = Path(args.swarm_dir_c) if args.swarm_dir_c else Path(args.swarm_dir)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.parse_only:
        model_arm_results: dict[str, dict[str, Any]] = {}
        for m in models:
            model_arm_results[m] = {
                arm_id: parse_harbor_jobs_dir(jobs_root / arm_id / m, manifest, arm_id, m)
                for arm_id in (ARM_A, ARM_B, ARM_C)
            }
        payload = build_3arm_comparison_receipt(manifest=manifest, model_arm_results=model_arm_results)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return 0

    if args.arm == "ab_parallel":
        payload = run_parallel_ab_arms(
            manifest=manifest,
            models=models,
            tasks_dir=tasks_dir,
            jobs_root=jobs_root,
            models_dir=models_dir,
            swarm_dir_b=swarm_dir_b,
            llama_bin=args.llama_bin,
            threads_per_arm=args.threads_per_arm,
            ctx_size=args.ctx_size,
            timeout_multiplier=args.timeout_multiplier,
            skip_server_spawn=args.skip_server_spawn,
            dry_run=args.dry_run,
        )
    else:
        arm_map = {"arm_a": ARM_A, "arm_b": ARM_B, "arm_c": ARM_C}
        arm_id = arm_map[args.arm]
        swarm_dir = swarm_dir_c if arm_id == ARM_C else swarm_dir_b
        model_results: dict[str, Any] = {}
        for m in models:
            model_results[m] = run_harbor_arm(
                arm=arm_id,
                model_name=m,
                manifest=manifest,
                tasks_dir=tasks_dir,
                jobs_root=jobs_root,
                models_dir=models_dir,
                swarm_dir=swarm_dir,
                llama_bin=args.llama_bin,
                threads=args.threads_per_arm,
                ctx_size=args.ctx_size,
                timeout_multiplier=args.timeout_multiplier,
                skip_server_spawn=args.skip_server_spawn,
                run_16case=args.run_16case,
                dry_run=args.dry_run,
            )
        payload = {
            "dry_run": bool(args.dry_run),
            "dataset_id": manifest.get("dataset_id"),
            "timeout_per_task_s": manifest.get("timeout_per_task_s"),
            arm_id: {
                "arm": arm_id,
                "numa_nodes": ARM_TOPOLOGIES[arm_id]["numa_nodes"],
                "models": model_results,
            },
        }

    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
