"""Tests for Terminal-Bench 2.1 12-task manifest and 3-Arm NUMA Harbor A/B runner."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


EXPECTED_CATEGORIES: dict[str, list[str]] = {
    "coding_and_bug_fixing": [
        "cancel-async-tasks",
        "fix-code-vulnerability",
        "build-cython-ext",
    ],
    "git_devops_and_sysadmin": [
        "fix-git",
        "nginx-request-logging",
        "configure-git-webserver",
    ],
    "security_and_crypto": [
        "openssl-selfsigned-cert",
        "sanitize-git-repo",
        "password-recovery",
    ],
    "data_sql_and_file_ops": [
        "log-summary-date-ranges",
        "regex-log",
        "sqlite-db-truncate",
    ],
}


def test_manifest_12_unique_official_tasks_and_config() -> None:
    manifest_path = REPO_ROOT / "configs" / "tbench21_12task_manifest.json"
    assert manifest_path.is_file(), "Missing configs/tbench21_12task_manifest.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert data["dataset_id"] == "terminal-bench/terminal-bench-2-1@latest"
    assert data["timeout_per_task_s"] == 3600
    assert data["agent"] == "terminus-2"
    assert data["arms"] == [
        "arm_a_raw_base",
        "arm_b_current_swarm",
        "arm_c_ultraterminals_swarm",
    ]

    categories = data["categories"]
    assert set(categories.keys()) == set(EXPECTED_CATEGORIES.keys())
    for cat, expected_tasks in EXPECTED_CATEGORIES.items():
        assert categories[cat] == expected_tasks

    tasks = data["tasks"]
    assert len(tasks) == 12
    task_ids = [t["task_id"] for t in tasks]
    assert len(set(task_ids)) == 12
    expected_flat = [tid for tids in EXPECTED_CATEGORIES.values() for tid in tids]
    assert set(task_ids) == set(expected_flat)


def test_dry_run_parallel_ab_arms_numa_and_port_isolation(tmp_path: Path) -> None:
    import run_tbench21_ab

    manifest = run_tbench21_ab.load_manifest(REPO_ROOT / "configs" / "tbench21_12task_manifest.json")
    result = run_tbench21_ab.run_parallel_ab_arms(
        manifest=manifest,
        models=["qwen3.8-27b", "inkling-2-mini"],
        tasks_dir=Path("/opt/benchmarks/tb21/terminal-bench-2-1"),
        jobs_root=tmp_path / "jobs",
        models_dir=tmp_path / "models",
        swarm_dir_b=tmp_path / "swarm_b",
        dry_run=True,
    )

    arm_a = result["arm_a_raw_base"]
    arm_b = result["arm_b_current_swarm"]

    assert arm_a["numa_nodes"] == "0,1"
    assert arm_b["numa_nodes"] == "2,3"

    a_ports: set[int] = set()
    b_ports: set[int] = set()
    a_jobs_dirs: set[str] = set()
    b_jobs_dirs: set[str] = set()

    for model_name in ("qwen3.8-27b", "inkling-2-mini"):
        plan_a = arm_a["models"][model_name]
        plan_b = arm_b["models"][model_name]

        a_ports.update(plan_a["ports"])
        b_ports.update(plan_b["ports"])
        a_jobs_dirs.add(plan_a["jobs_dir"])
        b_jobs_dirs.add(plan_b["jobs_dir"])

        # Arm A must be raw llama-server (no SwarmGateway, no --lora-scaled)
        assert plan_a["gateway_cmd"] is None
        llama_cmd_a = " ".join(plan_a["llama_cmd"])
        assert "numactl --cpunodebind=0,1 --membind=0,1" in llama_cmd_a
        assert "--lora-scaled" not in plan_a["llama_cmd"]

        # Arm B must include SwarmGateway + --lora-scaled on NUMA 2,3
        assert plan_b["gateway_cmd"] is not None
        llama_cmd_b = " ".join(plan_b["llama_cmd"])
        gw_cmd_b = " ".join(plan_b["gateway_cmd"])
        assert "numactl --cpunodebind=2,3 --membind=2,3" in llama_cmd_b
        assert "serve-gateway" in gw_cmd_b
        assert "--lora-scaled" in plan_b["llama_cmd"]

        # Verify Harbor CLI flags & env
        for plan, expected_port in ((plan_a, 8080 if model_name == "qwen3.8-27b" else 8081), (plan_b, 8090)):
            hcmd = plan["harbor_cmd"]
            assert hcmd[:2] == ["harbor", "run"]
            assert "--agent" in hcmd and hcmd[hcmd.index("--agent") + 1] == "terminus-2"
            assert "-m" in hcmd and hcmd[hcmd.index("-m") + 1] == f"openai/{model_name}"
            assert f"api_base=http://127.0.0.1:{expected_port}/v1" in hcmd
            assert "temperature=0.2" in hcmd
            assert "parser_name=json" in hcmd
            assert "max_turns=30" in hcmd
            assert "-p" in hcmd
            assert "-n" in hcmd and hcmd[hcmd.index("-n") + 1] == "1"
            assert "-y" in hcmd
            assert "--jobs-dir" in hcmd and hcmd[hcmd.index("--jobs-dir") + 1] == plan["jobs_dir"]
            assert plan["harbor_env"]["OPENAI_API_KEY"] == "local-dummy"

            task_flags = [hcmd[i + 1] for i, tok in enumerate(hcmd) if tok == "--include-task-name"]
            assert len(task_flags) == 12
            assert len(set(task_flags)) == 12

    assert a_ports == {8080, 8081}
    assert b_ports == {8082, 8083, 8090}
    assert a_ports.isdisjoint(b_ports)
    assert a_jobs_dirs.isdisjoint(b_jobs_dirs)


def test_dry_run_cli_arm_c_and_output_receipt(tmp_path: Path) -> None:
    import run_tbench21_ab

    out_json = tmp_path / "dry_run_receipt.json"
    rc = run_tbench21_ab.main(
        [
            "--dry-run",
            "--arm",
            "arm_c",
            "--model",
            "both",
            "--tasks-dir",
            "/opt/benchmarks/tb21/terminal-bench-2-1",
            "--jobs-root",
            str(tmp_path / "jobs"),
            "--output",
            str(out_json),
        ]
    )
    assert rc == 0
    assert out_json.is_file()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["dry_run"] is True
    arm_c = payload["arm_c_ultraterminals_swarm"]
    assert set(arm_c["models"].keys()) == {"qwen3.8-27b", "inkling-2-mini"}
    for model_name in ("qwen3.8-27b", "inkling-2-mini"):
        plan_c = arm_c["models"][model_name]
        assert plan_c["gateway_cmd"] is not None
        assert "--lora-scaled" in plan_c["llama_cmd"]
        assert "arm_c_ultraterminals_swarm" in plan_c["jobs_dir"]


def test_missing_harbor_or_docker_raises_blocked_on_hardware_auth(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import run_tbench21_ab

    manifest = run_tbench21_ab.load_manifest(REPO_ROOT / "configs" / "tbench21_12task_manifest.json")

    # Case 1: harbor missing
    monkeypatch.setattr(run_tbench21_ab.shutil, "which", lambda name: None if name == "harbor" else "/usr/bin/docker")
    with pytest.raises(RuntimeError, match="BLOCKED_ON_HARDWARE_AUTH"):
        run_tbench21_ab.run_harbor_arm(
            arm="arm_a_raw_base",
            model_name="qwen3.8-27b",
            manifest=manifest,
            tasks_dir=Path("/opt/benchmarks/tb21/terminal-bench-2-1"),
            jobs_root=tmp_path / "jobs",
            models_dir=tmp_path / "models",
            dry_run=False,
        )

    # Case 2: docker missing
    monkeypatch.setattr(run_tbench21_ab.shutil, "which", lambda name: "/usr/bin/harbor" if name == "harbor" else None)
    with pytest.raises(RuntimeError, match="BLOCKED_ON_HARDWARE_AUTH"):
        run_tbench21_ab.run_parallel_ab_arms(
            manifest=manifest,
            models=["qwen3.8-27b"],
            tasks_dir=Path("/opt/benchmarks/tb21/terminal-bench-2-1"),
            jobs_root=tmp_path / "jobs2",
            models_dir=tmp_path / "models",
            dry_run=False,
        )


def test_spawned_processes_cleaned_up_in_try_finally_on_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import run_tbench21_ab

    manifest = run_tbench21_ab.load_manifest(REPO_ROOT / "configs" / "tbench21_12task_manifest.json")
    models_dir = tmp_path / "models"
    (models_dir / "qwen3.8-27b").mkdir(parents=True)
    (models_dir / "qwen3.8-27b" / "Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf").write_bytes(b"GGUF")
    swarm_dir = tmp_path / "swarm"
    loras_dir = swarm_dir / "loras_qwen35"
    loras_dir.mkdir(parents=True)
    (loras_dir / "lora-agent-xml-json-function-calling.gguf").write_bytes(b"LORA")
    (swarm_dir / "swarm_index.json").write_text(json.dumps({"loras": []}), encoding="utf-8")

    terminated_pids: list[int] = []

    class FakeProc:
        def __init__(self, pid: int) -> None:
            self.pid = pid
            self._alive = True

        def poll(self) -> int | None:
            return None if self._alive else 0

        def terminate(self) -> None:
            self._alive = False
            terminated_pids.append(self.pid)

        def kill(self) -> None:
            self._alive = False
            terminated_pids.append(self.pid)

        def wait(self, timeout: float | None = None) -> int:
            self._alive = False
            return 0

    pid_counter = iter([1001, 1002])
    monkeypatch.setattr(run_tbench21_ab, "check_harbor_and_docker_ready", lambda: None)
    monkeypatch.setattr(run_tbench21_ab, "_wait_http_ready", lambda url, timeout_s=120.0, proc=None: True)
    monkeypatch.setattr(run_tbench21_ab, "_spawn_logged_process", lambda cmd, log_path, env=None: FakeProc(next(pid_counter)))
    monkeypatch.setattr(
        run_tbench21_ab.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args=args[0], returncode=2, stdout="", stderr="boom"),
    )

    with pytest.raises(RuntimeError, match="Harbor run failed"):
        run_tbench21_ab.run_harbor_arm(
            arm="arm_b_current_swarm",
            model_name="qwen3.8-27b",
            manifest=manifest,
            tasks_dir=Path("/opt/benchmarks/tb21/terminal-bench-2-1"),
            jobs_root=tmp_path / "jobs",
            models_dir=models_dir,
            swarm_dir=swarm_dir,
            dry_run=False,
        )

    assert sorted(terminated_pids) == [1001, 1002]


def _write_fake_trial(
    job_dir: Path,
    task_id: str,
    *,
    reward_txt: str | None = None,
    result_reward: float | None = None,
    tool_calls: int = 4,
    output_tokens: int = 500,
    started_at: str = "2026-11-30T10:00:00+00:00",
    finished_at: str = "2026-11-30T10:01:30+00:00",
) -> None:
    trial_dir = job_dir / f"{task_id}__abc123"
    trial_dir.mkdir(parents=True, exist_ok=True)
    if reward_txt is not None:
        vdir = trial_dir / "verifier"
        vdir.mkdir(parents=True, exist_ok=True)
        (vdir / "reward.txt").write_text(reward_txt, encoding="utf-8")

    result_obj: dict[str, Any] = {
        "task_name": task_id,
        "started_at": started_at,
        "finished_at": finished_at,
        "agent_result": {
            "n_output_tokens": output_tokens,
            "metadata": {"n_turns": max(1, tool_calls)},
        },
    }
    if result_reward is not None:
        result_obj["verifier_result"] = {"rewards": {"reward": result_reward}}
    (trial_dir / "result.json").write_text(json.dumps(result_obj), encoding="utf-8")

    agent_dir = trial_dir / "agent"
    agent_dir.mkdir(parents=True, exist_ok=True)
    traj = {
        "steps": [
            {
                "source": "agent",
                "tool_calls": [{"function_name": "bash"} for _ in range(tool_calls)],
                "metrics": {"completion_tokens": output_tokens},
            }
        ]
    }
    (agent_dir / "trajectory.json").write_text(json.dumps(traj), encoding="utf-8")


def test_parse_harbor_results_and_build_3arm_receipt(tmp_path: Path) -> None:
    import run_tbench21_ab

    manifest = run_tbench21_ab.load_manifest(REPO_ROOT / "configs" / "tbench21_12task_manifest.json")
    all_tasks = [t["task_id"] for t in manifest["tasks"]]

    # Arm A: 3 pass (25%), Arm B: 6 pass (50%), Arm C: 9 pass (75%)
    jobs_a = tmp_path / "jobs" / "arm_a_raw_base" / "qwen3.8-27b" / "job_01"
    jobs_b = tmp_path / "jobs" / "arm_b_current_swarm" / "qwen3.8-27b" / "job_01"
    jobs_c = tmp_path / "jobs" / "arm_c_ultraterminals_swarm" / "qwen3.8-27b" / "job_01"

    for idx, tid in enumerate(all_tasks):
        # Test reward.txt AND result.json-only parsing AND fractional boundary (<1.0 fails)
        if idx < 3:
            _write_fake_trial(jobs_a, tid, reward_txt="1.0\n", tool_calls=6, output_tokens=800)
        elif idx == 3:
            # Boundary: 0.99 must NOT count as passed
            _write_fake_trial(jobs_a, tid, reward_txt=None, result_reward=0.99, tool_calls=6, output_tokens=800)
        else:
            _write_fake_trial(jobs_a, tid, reward_txt="0", tool_calls=8, output_tokens=900)

        if idx < 6:
            _write_fake_trial(jobs_b, tid, reward_txt=None, result_reward=1.0, tool_calls=5, output_tokens=600)
        else:
            _write_fake_trial(jobs_b, tid, reward_txt="0.0", tool_calls=7, output_tokens=700)

        if idx < 9:
            _write_fake_trial(jobs_c, tid, reward_txt="1", tool_calls=4, output_tokens=450)
        # Leave last task missing in Arm C to verify missing-task handling (counts as failed, 11 evaluated / 12 total)
        elif idx < 11:
            _write_fake_trial(jobs_c, tid, reward_txt="0", tool_calls=5, output_tokens=500)

    res_a = run_tbench21_ab.parse_harbor_jobs_dir(jobs_a.parent, manifest, "arm_a_raw_base", "qwen3.8-27b")
    res_b = run_tbench21_ab.parse_harbor_jobs_dir(jobs_b.parent, manifest, "arm_b_current_swarm", "qwen3.8-27b")
    res_c = run_tbench21_ab.parse_harbor_jobs_dir(jobs_c.parent, manifest, "arm_c_ultraterminals_swarm", "qwen3.8-27b")

    assert res_a["passed"] == 3 and res_a["total_tasks"] == 12
    assert res_a["pass_rate"] == pytest.approx(0.25)
    assert res_a["tasks"]["fix-git"]["passed"] is False

    assert res_b["passed"] == 6 and res_b["pass_rate"] == pytest.approx(0.50)
    assert res_c["passed"] == 9 and res_c["evaluated_tasks"] == 11 and res_c["pass_rate"] == pytest.approx(0.75)

    # Category checks: first 3 tasks are coding_and_bug_fixing (3/3 in Arm A, B, C)
    assert res_a["per_category"]["coding_and_bug_fixing"]["passed"] == 3
    assert res_a["per_category"]["coding_and_bug_fixing"]["total"] == 3
    assert res_a["per_category"]["security_and_crypto"]["passed"] == 0
    assert res_c["per_category"]["security_and_crypto"]["passed"] == 3

    receipt = run_tbench21_ab.build_3arm_comparison_receipt(
        manifest=manifest,
        model_arm_results={
            "qwen3.8-27b": {
                "arm_a_raw_base": res_a,
                "arm_b_current_swarm": res_b,
                "arm_c_ultraterminals_swarm": res_c,
            }
        },
    )
    q_entry = receipt["models"]["qwen3.8-27b"]
    assert q_entry["deltas"]["b_minus_a"]["passed_delta"] == 3
    assert q_entry["deltas"]["b_minus_a"]["pass_rate_delta"] == pytest.approx(0.25)
    assert q_entry["deltas"]["c_minus_b"]["passed_delta"] == 3
    assert q_entry["deltas"]["c_minus_b"]["pass_rate_delta"] == pytest.approx(0.25)
    assert q_entry["deltas"]["c_minus_a"]["passed_delta"] == 6
    assert q_entry["deltas"]["c_minus_a"]["pass_rate_delta"] == pytest.approx(0.50)
    assert q_entry["deltas"]["c_minus_a"]["output_tokens_delta"] < 0
    assert q_entry["deltas"]["c_minus_a"]["tool_calls_delta"] < 0


def test_hardware_and_pii_hygiene_in_deliverables() -> None:
    forbidden_re = re.compile(
        r"(?:" + "dl" + "580|" + "396" + "0x|" + "48" + "80|" + "rtx" + r"\s*3080|" + "tok" + "/s)",
        re.IGNORECASE,
    )
    forbidden_user = "Svob\u00edk"
    for rel in ("configs/tbench21_12task_manifest.json", "scripts/run_tbench21_ab.py"):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert forbidden_user not in txt
        assert not forbidden_re.search(txt), f"Forbidden term found in {rel}"
