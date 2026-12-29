"""RED-to-GREEN tests for Artificial Analysis / Agentic xhigh manifest and runner."""

from __future__ import annotations

import getpass
import json
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
MANIFEST_PATH = REPO_ROOT / "configs" / "aa_xhigh_benchmarks_manifest.json"
RUNNER_PATH = SCRIPTS_DIR / "run_aa_xhigh_benchmarks.py"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


_ACTIVE_USER = getpass.getuser().strip()
_USER_FRAGMENT = f"|{re.escape(_ACTIVE_USER)}" if len(_ACTIVE_USER) >= 4 else ""
FORBIDDEN_TERMS_RE = re.compile(
    rf"(?:tok\s*/\s*s|#\s*noqa{_USER_FRAGMENT}|"
    r"\b(?:192\.168\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
    r"172\.(?:1[6-9]|2\d|3[0-1])\.\d{1,3}\.\d{1,3})\b|"
    r"(?:^|[\s\"'`=])[A-Za-z]:[/\\](?!\\n)|"
    r"(?:^|[\s\"'`=])/(?:home|Users)/)",
    re.IGNORECASE,
)


def _assert_sanitized_text(text: str, label: str) -> None:
    match = FORBIDDEN_TERMS_RE.search(text)
    assert match is None, f"Forbidden term {match.group(0)!r} found in {label}"


def test_manifest_exists_sanitized_and_complete() -> None:
    assert MANIFEST_PATH.is_file(), f"Missing manifest at {MANIFEST_PATH}"
    raw = MANIFEST_PATH.read_text(encoding="utf-8")
    _assert_sanitized_text(raw, "configs/aa_xhigh_benchmarks_manifest.json")

    data = json.loads(raw)
    assert data.get("schema_version") == "1.0.0"
    assert data.get("reasoning_effort") == "xhigh"

    benchmarks = data.get("benchmarks", {})
    expected_baselines = {
        "aa_briefcase_v11": ("1489 Elo", "PUBLIC_AVAILABLE"),
        "gdp_pdf_v11": ("31.4%", "PUBLIC_AVAILABLE"),
        "automationbench_aa": ("49.1%", "PUBLIC_AVAILABLE"),
        "terminal_bench_science_01": ("2.38%", "PUBLIC_AVAILABLE"),
        "terminal_bench_41": ("21.21%", "PUBLIC_AVAILABLE"),
        "deepswe_v11": ("61.8%", "PUBLIC_AVAILABLE"),
        "ale_v11": ("28.9%", "BLOCKED_GATED_MANUAL_ARCHIVE"),
        "frontiercode_aa_20": ("16.1%", "CLOSED_PROPRIETARY_HOLDOUT"),
    }
    assert set(benchmarks.keys()) == set(expected_baselines.keys())
    for key, (baseline, status) in expected_baselines.items():
        entry = benchmarks[key]
        assert entry["status"] == status
        assert entry["baseline_xhigh"] == baseline
        assert entry["reasoning_effort"] == "xhigh"


def test_manifest_stratification_guarantees() -> None:
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    benchmarks = data["benchmarks"]

    # 1. AA-Briefcase-Lite: 4 public tasks
    bc_tasks = [t["task_id"] for t in benchmarks["aa_briefcase_v11"]["tasks"]]
    assert bc_tasks == ["w1_t1", "w1_t2", "w1_t3", "w1_t4"]

    # 2. GDP.pdf-v1.1: 2 public sample tasks
    gdp_tasks = [t["task_id"] for t in benchmarks["gdp_pdf_v11"]["tasks"]]
    assert set(gdp_tasks) == {"engineering_62d86273", "finance_investing_14482bbd"}

    # 3. AutomationBench: 15 stratified tasks across all 6 domains
    ab_tasks = benchmarks["automationbench_aa"]["tasks"]
    assert len(ab_tasks) == 15
    assert len({t["task_id"] for t in ab_tasks}) == 15
    ab_domains = {t["domain"] for t in ab_tasks}
    assert ab_domains == {"sales", "marketing", "operations", "support", "finance", "hr"}
    for dom in ab_domains:
        assert sum(1 for t in ab_tasks if t["domain"] == dom) >= 2

    # 4. Terminal-Bench-Science: 14 stratified tasks, >=2 per scientific discipline
    tbs_tasks = benchmarks["terminal_bench_science_01"]["tasks"]
    assert len(tbs_tasks) == 14
    assert len({t["task_id"] for t in tbs_tasks}) == 14
    tbs_disciplines = {t["discipline"] for t in tbs_tasks}
    assert tbs_disciplines == {
        "earth-sciences",
        "engineering-sciences",
        "life-sciences",
        "mathematical-sciences",
        "physical-sciences",
    }
    for disc in tbs_disciplines:
        assert sum(1 for t in tbs_tasks if t["discipline"] == disc) >= 2

    # 5. Terminal-Bench 4.1: 14 stratified tasks across all 7 categories (2 each)
    tb41_tasks = benchmarks["terminal_bench_41"]["tasks"]
    assert len(tb41_tasks) == 14
    assert len({t["task_id"] for t in tb41_tasks}) == 14
    tb41_cats = {t["category"] for t in tb41_tasks}
    assert tb41_cats == {"Hardware", "ML", "Media", "Operations", "Science", "Security", "Software"}
    for cat in tb41_cats:
        assert sum(1 for t in tb41_tasks if t["category"] == cat) == 2

    # 6. DeepSWE v1.1: 14 stratified tasks spanning all 5 programming languages
    ds_tasks = benchmarks["deepswe_v11"]["tasks"]
    assert len(ds_tasks) == 14
    assert len({t["task_id"] for t in ds_tasks}) == 14
    ds_langs = {t["language"] for t in ds_tasks}
    assert ds_langs == {"typescript", "go", "python", "rust", "javascript"}
    for lang in ds_langs:
        assert sum(1 for t in ds_tasks if t["language"] == lang) >= 2

    # 7 & 8. Blocked / proprietary must never synthesize substitute tasks
    assert benchmarks["ale_v11"]["tasks"] == []
    assert benchmarks["frontiercode_aa_20"]["tasks"] == []


def test_xhigh_payload_injection_and_think_stripping() -> None:
    import run_aa_xhigh_benchmarks as runner

    payload = runner.build_chat_completion_payload(
        model="qwen4-35b-a3b",
        messages=[{"role": "user", "content": "Solve task"}],
        reasoning_effort="xhigh",
        tools=[{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}],
        max_tokens=4096,
    )
    assert payload["model"] == "qwen4-35b-a3b"
    assert payload["reasoning_effort"] == "xhigh"
    assert payload["chat_template_kwargs"]["reasoning_effort"] == "xhigh"
    assert payload["chat_template_kwargs"]["enable_thinking"] is True
    assert len(payload["tools"]) == 1

    with pytest.raises(ValueError):
        runner.build_chat_completion_payload(
            model="",
            messages=[{"role": "user", "content": "x"}],
            reasoning_effort="xhigh",
        )
    with pytest.raises(ValueError):
        runner.build_chat_completion_payload(
            model="qwen4-35b-a3b",
            messages=[{"role": "user", "content": "x"}],
            reasoning_effort="invalid_level",
        )

    raw_text = "<think>\nstep 1\nstep 2\n</think>\nFinal answer: 163 dB."
    assert runner.strip_think_blocks(raw_text) == "Final answer: 163 dB."

    unclosed = "<think>still thinking without close"
    assert runner.strip_think_blocks(unclosed) == ""

    multi = "A<think>x</think> B <think>y\nz</think>C"
    assert runner.strip_think_blocks(multi) == "A B C"


def test_harbor_command_pier_normalization_and_reward_parser(tmp_path: Path) -> None:
    import run_aa_xhigh_benchmarks as runner

    # Ensure runner source itself has zero forbidden terms / hardcoded usernames
    _assert_sanitized_text(RUNNER_PATH.read_text(encoding="utf-8"), "scripts/run_aa_xhigh_benchmarks.py")

    cmd = runner.build_harbor_run_command(
        task_dir=REPO_ROOT / "datasets" / "aa_agentic_xhigh" / "tb_41_repo" / "tasks" / "formal-crypto",
        jobs_dir=REPO_ROOT / "artifacts" / "aa_xhigh_jobs" / "terminal_bench_41",
        api_base="http://127.0.0.1:8090/v1",
        model="openai/qwen4-35b-a3b",
        reasoning_effort="xhigh",
        max_turns=30,
    )
    joined = " ".join(cmd)
    assert "harbor" in joined
    assert "openai/qwen4-35b-a3b" in joined
    assert "reasoning_effort=xhigh" in joined
    assert "/mnt/" in joined
    _assert_sanitized_text(joined, "harbor command")

    pier_toml = (
        'schema_version = "1.3"\n'
        'artifacts = ["/logs/artifacts/model.patch"]\n'
        '[task]\nname = "datacurve/sample"\n'
        '[verifier]\nenvironment_mode = "separate"\ntimeout_sec = 1800.0\n'
        '[[verifier.collect]]\ncommand = "git diff"\n'
        '[agent]\ntimeout_sec = 3600.0\n'
        '[environment]\ndocker_image = "example/img:v1"\ncpus = 2\n'
    )
    normalized = runner.normalize_pier_task_toml(pier_toml)
    assert 'schema_version = "1.1"' in normalized
    assert "[[verifier.collect]]" not in normalized
    assert "environment_mode" not in normalized

    docker_cmd = runner.build_docker_exec_fallback_command(
        docker_image="example/img:v1",
        task_dir=tmp_path / "task",
        work_dir=tmp_path / "work",
    )
    assert docker_cmd[0] == "docker"
    assert "example/img:v1" in docker_cmd

    # Reward parser
    trial_dir = tmp_path / "trial_pass"
    (trial_dir / "verifier").mkdir(parents=True)
    (trial_dir / "verifier" / "reward.json").write_text('{"reward": 1.0}', encoding="utf-8")
    assert runner.parse_harbor_trial_outcome(trial_dir)["passed"] is True

    trial_txt = tmp_path / "trial_txt_fail"
    (trial_txt / "verifier").mkdir(parents=True)
    (trial_txt / "verifier" / "reward.txt").write_text("0\n", encoding="utf-8")
    assert runner.parse_harbor_trial_outcome(trial_txt)["passed"] is False

    missing_dir = tmp_path / "trial_missing"
    missing_dir.mkdir(parents=True)
    assert runner.parse_harbor_trial_outcome(missing_dir)["status"] == "MISSING_VERIFIER_OUTPUT"


def test_gated_and_proprietary_fail_closed_and_mock_agent_loop(tmp_path: Path) -> None:
    import run_aa_xhigh_benchmarks as runner

    manifest = runner.load_manifest(MANIFEST_PATH)
    ale_res = runner.evaluate_blocked_suite("ale_v11", manifest["benchmarks"]["ale_v11"])
    assert ale_res["status"] == "BLOCKED_GATED_MANUAL_ARCHIVE"
    assert ale_res["tasks_executed"] == 0
    assert ale_res["baseline_xhigh"] == "28.9%"

    fc_res = runner.evaluate_blocked_suite("frontiercode_aa_20", manifest["benchmarks"]["frontiercode_aa_20"])
    assert fc_res["status"] == "CLOSED_PROPRIETARY_HOLDOUT"
    assert fc_res["tasks_executed"] == 0
    assert fc_res["baseline_xhigh"] == "16.1%"

    # Mock OpenAI chat/completions server to verify multi-turn tool loop + xhigh payload + <think> strip
    observed_bodies: list[dict[str, Any]] = []
    call_idx = {"n": 0}

    class _MockHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            observed_bodies.append(body)
            idx = call_idx["n"]
            call_idx["n"] += 1
            if idx == 0:
                msg = {
                    "role": "assistant",
                    "content": "<think>Inspect the workspace files first.</think>",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "list_files",
                                "arguments": "{}",
                            },
                        }
                    ],
                }
            else:
                msg = {
                    "role": "assistant",
                    "content": "<think>Computed final values.</think>Sound pressure is 163 dB at 1m, 164 dB at 3m, 149 dB at 15m.",
                }
            resp = json.dumps({"id": "cmpl-test", "choices": [{"message": msg, "finish_reason": "stop"}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        task_ws = tmp_path / "gdp_ws"
        task_ws.mkdir(parents=True)
        (task_ws / "sample.txt").write_text("hello", encoding="utf-8")
        out = runner.run_workspace_agent_loop(
            api_base=f"http://127.0.0.1:{srv.server_port}/v1",
            model="qwen4-35b-a3b",
            system_prompt="You are a careful analyst.",
            user_prompt="Inspect files and summarize.",
            workspace_dir=task_ws,
            reasoning_effort="xhigh",
            max_turns=4,
        )
    finally:
        srv.shutdown()
        srv.server_close()

    assert len(observed_bodies) == 2
    assert all(b["reasoning_effort"] == "xhigh" for b in observed_bodies)
    assert all(b["chat_template_kwargs"]["reasoning_effort"] == "xhigh" for b in observed_bodies)
    assert "<think>" not in out["final_output"]
    assert "163 dB" in out["final_output"]
    assert out["turns"] == 2


def test_cli_dry_run_exits_zero_and_sanitizes_receipt(tmp_path: Path) -> None:
    json_out = tmp_path / "dry_run_receipt.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(RUNNER_PATH),
            "--dry-run",
            "--manifest",
            str(MANIFEST_PATH),
            "--json-out",
            str(json_out),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"
    assert json_out.is_file()
    raw = json_out.read_text(encoding="utf-8")
    _assert_sanitized_text(raw, "dry_run_receipt.json")
    receipt = json.loads(raw)
    assert receipt["mode"] == "dry-run"
    assert receipt["api_base"] == "http://127.0.0.1:8090/v1"
    assert receipt["reasoning_effort"] == "xhigh"
    assert receipt["suites"]["ale_v11"]["status"] == "BLOCKED_GATED_MANUAL_ARCHIVE"
    assert receipt["suites"]["frontiercode_aa_20"]["status"] == "CLOSED_PROPRIETARY_HOLDOUT"


@pytest.mark.parametrize(
    ("context_limit", "expected"),
    [
        (524288, 458752),
        (262144, 196608),
        (131072, 65536),
        (65536, 55705),
        (8192, 8192),
    ],
)
def test_compute_effective_max_input_tokens_valid_limits(context_limit: int, expected: int) -> None:
    import run_aa_xhigh_benchmarks as runner

    assert runner.compute_effective_max_input_tokens(context_limit) == expected


@pytest.mark.parametrize("bad_limit", [0, -1])
def test_compute_effective_max_input_tokens_rejects_non_positive(bad_limit: int) -> None:
    import run_aa_xhigh_benchmarks as runner

    with pytest.raises(ValueError, match="context_limit"):
        runner.compute_effective_max_input_tokens(bad_limit)


def test_build_harbor_run_command_reserves_thinking_headroom() -> None:
    import run_aa_xhigh_benchmarks as runner

    cmd = runner.build_harbor_run_command(
        task_dir=REPO_ROOT / "datasets" / "aa_agentic_xhigh" / "tb_41_repo" / "tasks" / "formal-crypto",
        jobs_dir=REPO_ROOT / "artifacts" / "aa_xhigh_jobs" / "terminal_bench_41",
        api_base="http://127.0.0.1:8090/v1",
        context_limit=524288,
    )
    joined = " ".join(cmd)
    assert '"max_input_tokens":458752' in joined
    assert '"max_input_tokens":524288' not in joined


def test_run_python_strips_sensitive_parent_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import run_aa_xhigh_benchmarks as runner

    secret_vars = {
        "AA_JUDGE_API_KEY": "secret-aa-judge",
        "GEMINI_API_KEY": "secret-gemini",
        "OPENAI_API_KEY": "secret-openai",
        "ANTHROPIC_API_KEY": "secret-anthropic",
        "HF_TOKEN": "secret-hf",
    }
    for k, v in secret_vars.items():
        monkeypatch.setenv(k, v)

    out = runner._execute_workspace_tool(
        "run_python",
        {"code": "import os, json; print(json.dumps(dict(os.environ)))"},
        tmp_path,
        {},
    )
    res = json.loads(out)
    assert res["returncode"] == 0, res
    child_env = json.loads(res["stdout"])
    for k in secret_vars:
        assert k not in child_env
    assert "PATH" in child_env


def test_bash_lc_commands_shlex_quote_untrusted_inputs(tmp_path: Path) -> None:
    import shlex
    import run_aa_xhigh_benchmarks as runner

    bad_api_base = "http://127.0.0.1:8090/v1;touch /tmp/pwn"
    bad_model = "openai/qwen4 $(whoami)"
    bad_effort = "xhigh' && id"
    bad_agent = "terminus-2;rm -rf /"

    cmd = runner.build_harbor_run_command(
        task_dir=tmp_path / "task dir",
        jobs_dir=tmp_path / "jobs dir",
        api_base=bad_api_base,
        model=bad_model,
        reasoning_effort=bad_effort,
        agent=bad_agent,
    )
    script = cmd[-1]
    assert shlex.quote(bad_agent) in script
    assert shlex.quote(bad_model) in script
    assert shlex.quote(f"api_base={bad_api_base}") in script
    assert shlex.quote(f"reasoning_effort={bad_effort}") in script

    cmd_no_effort = runner.build_harbor_run_command(
        task_dir=tmp_path / "task",
        jobs_dir=tmp_path / "jobs",
        api_base="http://127.0.0.1:8090/v1",
        reasoning_effort=None,
    )
    assert "reasoning_effort=" not in cmd_no_effort[-1]

    manifest = runner.load_manifest(MANIFEST_PATH)
    ab_entry = manifest["benchmarks"]["automationbench_aa"]
    ab_cmd = runner.build_automationbench_wsl_command(
        ab_entry,
        api_base=bad_api_base,
        model=bad_model,
        reasoning_effort=bad_effort,
        export_path=tmp_path / "out.json",
        api_key="key;echo pwn",
    )
    ab_script = ab_cmd[-1]
    assert shlex.quote(bad_model) in ab_script
    assert shlex.quote(bad_api_base) in ab_script
    assert shlex.quote("key;echo pwn") in ab_script
    assert shlex.quote(bad_effort) in ab_script


def test_parse_harbor_trial_outcome_handles_corrupt_reward_json(tmp_path: Path) -> None:
    import run_aa_xhigh_benchmarks as runner

    trial_bad_json = tmp_path / "trial_corrupt_reward"
    (trial_bad_json / "verifier").mkdir(parents=True)
    (trial_bad_json / "verifier" / "reward.json").write_text("{corrupt json", encoding="utf-8")
    parsed = runner.parse_harbor_trial_outcome(trial_bad_json)
    assert parsed["passed"] is False
    assert parsed["reward"] == 0.0
    assert parsed["status"] == "INVALID_REWARD"

    trial_bad_type = tmp_path / "trial_bad_type"
    (trial_bad_type / "verifier").mkdir(parents=True)
    (trial_bad_type / "verifier" / "reward.json").write_text('{"reward": "not-a-float"}', encoding="utf-8")
    parsed_type = runner.parse_harbor_trial_outcome(trial_bad_type)
    assert parsed_type["passed"] is False
    assert parsed_type["status"] == "INVALID_REWARD"


def test_judge_binary_criteria_rejects_prose_substring_false_positive(monkeypatch: pytest.MonkeyPatch) -> None:
    import run_aa_xhigh_benchmarks as runner

    def _fake_post(_api_base: str, _api_key: str, _payload: dict[str, Any], timeout_s: int = 600) -> dict[str, Any]:
        return {
            "choices": [
                {
                    "message": {
                        "content": 'The submission failed because "passed": true was not satisfied.'
                    }
                }
            ]
        }

    monkeypatch.setattr(runner, "_post_chat_completion", _fake_post)
    res = runner._judge_binary_criteria(
        criteria=[{"name": "c1", "description": "Check accuracy"}],
        submission_text="Answer",
        judge_api_base="http://127.0.0.1:8090/v1",
        judge_model="judge-m",
        judge_api_key="dummy",
    )
    assert res["passed_criteria"] == 0
    assert res["criteria_results"][0]["passed"] is False


def test_execute_live_suites_refuses_mismatched_checkpoint_merge(tmp_path: Path) -> None:
    import run_aa_xhigh_benchmarks as runner

    manifest = runner.load_manifest(MANIFEST_PATH)
    ckpt_path = tmp_path / "live_checkpoint.json"
    ckpt_path.write_text(
        json.dumps(
            {
                "mode": "live",
                "model": "other-model",
                "reasoning_effort": "medium",
                "suites": {
                    "aa_briefcase_v11": {"status": "EXECUTED", "passed": 4},
                },
            }
        ),
        encoding="utf-8",
    )
    out = runner._execute_live_suites(
        manifest,
        selected=["ale_v11"],
        api_base="http://127.0.0.1:8090/v1",
        model="qwen4-35b-a3b",
        reasoning_effort="xhigh",
        jobs_root=tmp_path / "jobs",
        json_out=ckpt_path,
    )
    assert "aa_briefcase_v11" not in out["suites"]
    assert "ale_v11" in out["suites"]

    # Matching model + reasoning_effort should preserve prior suite
    ckpt_match = tmp_path / "live_checkpoint_match.json"
    ckpt_match.write_text(
        json.dumps(
            {
                "mode": "live",
                "model": "qwen4-35b-a3b",
                "reasoning_effort": "xhigh",
                "suites": {
                    "aa_briefcase_v11": {"status": "EXECUTED", "passed": 4},
                },
            }
        ),
        encoding="utf-8",
    )
    out_match = runner._execute_live_suites(
        manifest,
        selected=["ale_v11"],
        api_base="http://127.0.0.1:8090/v1",
        model="qwen4-35b-a3b",
        reasoning_effort="xhigh",
        jobs_root=tmp_path / "jobs",
        json_out=ckpt_match,
    )
    assert out_match["suites"]["aa_briefcase_v11"]["status"] == "EXECUTED"


