"""RED-to-GREEN tests for AD-34 Windows boot autostart & healthcheck PowerShell wrappers."""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
START_SCRIPT = REPO_ROOT / "scripts" / "start_local_swarm.ps1"
REGISTER_SCRIPT = REPO_ROOT / "scripts" / "register_windows_boot_task.ps1"


def _run_ps(script: Path, *args: str, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    cmd = [
        "powershell.exe",
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(script),
        *args,
    ]
    return subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _extract_lora_scaled_value(stdout: str) -> str:
    match = re.search(r"--lora-scaled\s+([^\s]+)", stdout)
    assert match is not None, f"--lora-scaled flag missing from output:\n{stdout}"
    return match.group(1).strip().strip('"').strip("'")


def _assert_relative_posix_lora_scaled(lora_arg: str) -> None:
    entries = [item for item in lora_arg.split(",") if item]
    assert len(entries) >= 1, f"Empty --lora-scaled value: {lora_arg}"
    for entry in entries:
        assert "\\" not in entry, f"Backslash found in --lora-scaled entry: {entry}"
        assert not re.match(r"^[A-Za-z]:", entry), (
            f"Drive-letter colon found in --lora-scaled entry: {entry}"
        )
        assert entry.count(":") == 1, f"Expected single scale colon in --lora-scaled entry: {entry}"
        rel_path, scale = entry.split(":", 1)
        assert not rel_path.startswith("/"), f"Expected relative path, got: {rel_path}"
        assert scale == "0.0", f"Expected :0.0 hot-pool init scale, got: {entry}"


def _build_temp_repo(tmp_path: Path, *, include_czech_lora: bool = False) -> Path:
    (tmp_path / "runtime_engines" / "llama-cpp-cuda").mkdir(parents=True, exist_ok=True)
    (tmp_path / "runtime_engines" / "llama-cpp-cuda" / "llama-server.exe").write_bytes(b"MZ")

    q4_dir = tmp_path / "models" / "qwen4-35b-a3b"
    q4_dir.mkdir(parents=True, exist_ok=True)
    (q4_dir / "Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf").write_bytes(b"GGUF")
    (q4_dir / "Qwen4-35B-A3B-UD-IQ3_S-00002-of-00002.gguf").write_bytes(b"GGUF")

    swarm_dir = tmp_path / "runtime_swarm"
    (swarm_dir / "super_mini_adapters").mkdir(parents=True, exist_ok=True)
    (swarm_dir / "super_mini_adapters" / "lora-super-mini-qwen4-35b-a3b.gguf").write_bytes(b"GGUF")
    loras_dir = swarm_dir / "loras_qwen4_35b_a3b"
    loras_dir.mkdir(parents=True, exist_ok=True)
    (loras_dir / "lora-code-polyglot-systems.gguf").write_bytes(b"GGUF")
    if include_czech_lora:
        (loras_dir / "lora-lang-cs.gguf").write_bytes(b"GGUF")

    (swarm_dir / "swarm_index_qwen4.json").write_text('{"loras": [], "cartridges": []}', encoding="utf-8")
    return tmp_path


@pytest.mark.parametrize(
    ("model_key", "expected_backend", "expected_token", "expected_swarm_index", "expected_url_flag"),
    [
        (
            "qwen4",
            "strata",
            "trunk40.gguf",
            "runtime_swarm/swarm_index_qwen4.json",
            "--qwen4-url http://127.0.0.1:8181",
        ),
        (
            "qwen38",
            "llama-cpp",
            "Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf",
            "runtime_swarm/swarm_index.json",
            "--qwen-url http://127.0.0.1:8181",
        ),
        (
            "inkling",
            "llama-cpp",
            "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf",
            "runtime_swarm/swarm_index.json",
            "--inkling-url http://127.0.0.1:8181",
        ),
    ],
)
def test_start_local_swarm_dry_run_models(
    model_key: str,
    expected_backend: str,
    expected_token: str,
    expected_swarm_index: str,
    expected_url_flag: str,
) -> None:
    assert START_SCRIPT.is_file(), f"Missing launcher script: {START_SCRIPT}"
    extra = (
        ["-BackendEngine", "llama-cpp"]
        if model_key == "inkling"
        else (["-BackendEngine", "strata"] if model_key == "qwen4" else [])
    )
    proc = _run_ps(START_SCRIPT, "-DryRun", "-Model", model_key, *extra)
    assert proc.returncode == 0, f"DryRun failed for {model_key}:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    out = proc.stdout
    assert expected_token in out
    assert f"--backend-engine {expected_backend}" in out
    assert "--port 8090" in out
    assert expected_swarm_index in out
    assert expected_url_flag in out

    lora_arg = _extract_lora_scaled_value(out)
    _assert_relative_posix_lora_scaled(lora_arg)

    if model_key == "qwen4":
        assert "strata-q4-lite-avx-sm86/strata" in out
        assert "--max-context 262144" in out
        assert "--ple-io ram" in out
        assert "--qwen-url http://127.0.0.1:8181" in out
        unbound_df2 = REPO_ROOT / "runtime_engines" / "strata_packs" / "qwen4-unbound-iq3xxs" / "dflash2" / "dflash2-q4_0-sel4.pack"
        unbound_vocab = REPO_ROOT / "runtime_engines" / "strata_packs" / "qwen4-unbound-iq3xxs" / "mtp-rt" / "draft_vocab.bin"
        ista_df2 = REPO_ROOT / "runtime_engines" / "strata_packs" / "qwen4-ista-iq3xxs" / "dflash2" / "dflash2-q4_0-sel4.pack"
        ista_vocab = REPO_ROOT / "runtime_engines" / "strata_packs" / "qwen4-ista-iq3xxs" / "mtp-rt" / "draft_vocab.bin"
        ista_mtp_dense = REPO_ROOT / "runtime_engines" / "strata_packs" / "qwen4-ista-iq3xxs" / "mtp-rt" / "dense.txt"
        legacy_mtp_dense = REPO_ROOT / "runtime_engines" / "strata_packs" / "qwen4-trunk40" / "mtp-rt-dec7" / "dense.txt"
        if unbound_df2.is_file() and unbound_vocab.is_file():
            assert "--draft dflash2" in out
            assert "--draft-model runtime_engines/strata_packs/qwen4-unbound-iq3xxs/dflash2/dflash2-q4_0-sel4.pack" in out
            assert "--draft-tap block-input --draft-fallback none" in out
            assert "--spec 6 --draft-conf 0.35" in out
        elif ista_df2.is_file() and ista_vocab.is_file():
            assert "--draft dflash2" in out
            assert "--draft-model runtime_engines/strata_packs/qwen4-ista-iq3xxs/dflash2/dflash2-q4_0-sel4.pack" in out
            assert "--draft-tap block-input --draft-fallback none" in out
            assert "--spec 6 --draft-conf 0.35" in out
        elif ista_mtp_dense.is_file():
            assert "--mtp runtime_engines/strata_packs/qwen4-ista-iq3xxs/mtp-rt" in out
            assert "--spec 6" in out
        elif legacy_mtp_dense.is_file():
            assert "--mtp runtime_engines/strata_packs/qwen4-trunk40/mtp-rt-dec7" in out
            assert "--spec 6" in out
        else:
            assert "--spec 2" in out
    elif model_key == "qwen38":
        assert "llama-server.exe" in out
        assert "-c 262144" in out
        assert "-ctk q4_0" in out
        assert "-ctv q4_0" in out
        assert "-fa on" in out
    elif model_key == "inkling":
        assert "llama-server.exe" in out
        assert "-c 262144" in out
        assert "dspark-Inkling-2-Mini-Q8_0.gguf" in out
        assert "inkling_cured.jinja" in out


def test_start_local_swarm_qwen4_llama_cpp_enforces_ad36_single_ot_and_gpu_mtp() -> None:
    """AD-36 RED/GREEN: Qwen4 llama.cpp profile must pass single comma-separated -ot and zero blk.40 CPU offload."""
    proc = _run_ps(START_SCRIPT, "-DryRun", "-Model", "qwen4", "-BackendEngine", "llama-cpp")
    assert proc.returncode == 0, f"Qwen4 llama-cpp DryRun failed:\n{proc.stdout}\n{proc.stderr}"
    out = proc.stdout
    assert "llama-server.exe" in out
    assert "--backend-engine llama-cpp" in out
    assert "-c 262144" in out
    assert len(re.findall(r"(?:^|\s)-ot(?:\s|$)", out)) == 1, (
        f"AD-36 violation: expected exactly one -ot flag, got:\n{out}"
    )
    assert "per_layer_token_embd.*=CPU,token_embd\\.weight=CPU" in out
    assert "blk\\." not in out and "blk." not in out, (
        f"AD-36 violation: MoE/MTP blk.* must stay 100% on GPU, got:\n{out}"
    )
    assert "--no-mmap" in out


def test_start_local_swarm_inkling_strata_and_qwen38_strata_fail_closed() -> None:
    """strata-inkling dry-run emits --backend-engine strata + --dspark; qwen38 on strata fails closed."""
    ink_proc = _run_ps(START_SCRIPT, "-DryRun", "-Model", "inkling", "-BackendEngine", "strata")
    assert ink_proc.returncode == 0, f"Inkling strata DryRun failed:\n{ink_proc.stdout}\n{ink_proc.stderr}"
    assert "strata-inkling-avx-sm86/strata-inkling" in ink_proc.stdout
    assert "--backend-engine strata" in ink_proc.stdout
    assert "--max-context 262144" in ink_proc.stdout
    assert "dspark-Inkling-2-Mini-Q8_0.gguf" in ink_proc.stdout
    _assert_relative_posix_lora_scaled(_extract_lora_scaled_value(ink_proc.stdout))

    q38_proc = _run_ps(START_SCRIPT, "-DryRun", "-Model", "qwen38", "-BackendEngine", "strata")
    assert q38_proc.returncode == 1, f"Expected fail-closed exit code 1 for qwen38 on strata:\n{q38_proc.stdout}"


def test_start_local_swarm_includes_czech_lora_when_present(tmp_path: Path) -> None:
    assert START_SCRIPT.is_file(), f"Missing launcher script: {START_SCRIPT}"
    fake_repo = _build_temp_repo(tmp_path, include_czech_lora=True)
    proc = _run_ps(START_SCRIPT, "-DryRun", "-Model", "qwen4", "-RepoRoot", str(fake_repo))
    assert proc.returncode == 0, f"DryRun failed:\n{proc.stdout}\n{proc.stderr}"
    lora_arg = _extract_lora_scaled_value(proc.stdout)
    _assert_relative_posix_lora_scaled(lora_arg)
    assert "runtime_swarm/loras_qwen4_35b_a3b/lora-lang-cs.gguf:0.0" in lora_arg


def test_start_local_swarm_missing_model_fails_closed(tmp_path: Path) -> None:
    assert START_SCRIPT.is_file(), f"Missing launcher script: {START_SCRIPT}"
    missing = tmp_path / "does-not-exist-model.gguf"
    proc = _run_ps(START_SCRIPT, "-Model", "qwen4", "-ModelPath", str(missing))
    assert proc.returncode == 1, f"Expected exit code 1 on missing model, got {proc.returncode}:\n{proc.stdout}\n{proc.stderr}"
    combined = (proc.stdout + "\n" + proc.stderr).lower()
    assert "missing" in combined or "not found" in combined


def test_start_local_swarm_pid_lock_and_stop(tmp_path: Path) -> None:
    assert START_SCRIPT.is_file(), f"Missing launcher script: {START_SCRIPT}"
    fake_repo = _build_temp_repo(tmp_path, include_czech_lora=False)
    state_dir = fake_repo / ".asw" / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    pid_file = state_dir / "local_swarm.pids.json"

    dummy_proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        pid_file.write_text(
            json.dumps({"model": "qwen4", "server_pid": dummy_proc.pid, "gateway_pid": None}),
            encoding="utf-8",
        )
        lock_proc = _run_ps(START_SCRIPT, "-Model", "qwen4", "-RepoRoot", str(fake_repo))
        assert lock_proc.returncode == 1, (
            f"Expected fail-closed exit code 1 when PID lock is active:\n{lock_proc.stdout}\n{lock_proc.stderr}"
        )

        stop_proc = _run_ps(START_SCRIPT, "-Stop", "-RepoRoot", str(fake_repo))
        assert stop_proc.returncode == 0, f"-Stop failed:\n{stop_proc.stdout}\n{stop_proc.stderr}"
        assert not pid_file.exists(), "PID lock file was not removed by -Stop"
        deadline = time.time() + 5.0
        while dummy_proc.poll() is None and time.time() < deadline:
            time.sleep(0.1)
        assert dummy_proc.poll() is not None, "Dummy process was not terminated by -Stop"
    finally:
        if dummy_proc.poll() is None:
            dummy_proc.kill()
            dummy_proc.wait(timeout=5)


def test_register_windows_boot_task_dry_run() -> None:
    assert REGISTER_SCRIPT.is_file(), f"Missing register script: {REGISTER_SCRIPT}"
    proc = _run_ps(REGISTER_SCRIPT, "-DryRun")
    assert proc.returncode == 0, f"Register DryRun failed:\n{proc.stdout}\n{proc.stderr}"
    out = proc.stdout
    assert "CartridgeForgeLocalSwarm" in out
    assert "AtLogOn" in out
    assert "-WindowStyle Hidden" in out
    assert "start_local_swarm.ps1" in out
    assert "CartridgeForgeLocalSwarm.lnk" in out


def test_boot_scripts_free_of_pii_skus_and_rfc1918() -> None:
    import os

    current_user = os.environ.get("USERNAME", "").strip()
    for script in (START_SCRIPT, REGISTER_SCRIPT):
        assert script.is_file(), f"Missing script: {script}"
        text = script.read_text(encoding="utf-8")
        assert not re.search(r"(?:192\.168|10\.|172\.(?:1[6-9]|2\d|3[01])\.)", text), (
            f"RFC1918 IP found in {script.name}"
        )
        assert not re.search(r"C:\\" + r"Users\\", text, re.IGNORECASE), (
            f"Personal user path found in {script.name}"
        )
        assert not re.search(r"\bNVIDIA\b|\bGeForce\b", text, re.IGNORECASE), (
            f"Forbidden SKU found in {script.name}"
        )
        if len(current_user) >= 3:
            assert current_user.lower() not in text.lower(), (
                f"Local username found in {script.name}"
            )


def test_start_local_swarm_custom_ports_dry_run() -> None:
    proc = _run_ps(
        START_SCRIPT,
        "-DryRun",
        "-Model",
        "qwen4",
        "-ServerPort",
        "18081",
        "-GatewayPort",
        "18090",
    )
    assert proc.returncode == 0, f"Custom port DryRun failed:\n{proc.stdout}\n{proc.stderr}"
    assert "--port 18081" in proc.stdout
    assert "--qwen4-url http://127.0.0.1:18081" in proc.stdout
    assert "--qwen-url http://127.0.0.1:18081" in proc.stdout
    assert "--port 18090" in proc.stdout


def test_start_local_swarm_missing_engine_fails_closed(tmp_path: Path) -> None:
    proc = _run_ps(START_SCRIPT, "-Model", "qwen4", "-RepoRoot", str(tmp_path))
    assert proc.returncode == 1, f"Expected exit code 1 when engine/model missing:\n{proc.stdout}\n{proc.stderr}"


def test_register_windows_boot_task_startup_fallback_and_unregister(tmp_path: Path) -> None:
    reg_proc = _run_ps(
        REGISTER_SCRIPT,
        "-ForceStartupFallback",
        "-StartupDir",
        str(tmp_path),
    )
    assert reg_proc.returncode == 0, f"Startup fallback failed:\n{reg_proc.stdout}\n{reg_proc.stderr}"
    lnk_path = tmp_path / "CartridgeForgeLocalSwarm.lnk"
    assert lnk_path.is_file(), f"Expected shortcut file at {lnk_path}"
    assert lnk_path.stat().st_size > 0

    unreg_proc = _run_ps(
        REGISTER_SCRIPT,
        "-Unregister",
        "-StartupDir",
        str(tmp_path),
    )
    assert unreg_proc.returncode == 0, f"Unregister failed:\n{unreg_proc.stdout}\n{unreg_proc.stderr}"
    assert not lnk_path.exists(), f"Shortcut was not removed by -Unregister: {lnk_path}"


def test_start_local_swarm_mtp_dec7_toggle_and_incomplete_dir_fallback(tmp_path: Path) -> None:
    fake_repo = _build_temp_repo(tmp_path, include_czech_lora=False)
    strata_bin_dir = fake_repo / "runtime_engines" / "strata-q4-lite-avx-sm86"
    strata_bin_dir.mkdir(parents=True, exist_ok=True)
    (strata_bin_dir / "strata").write_bytes(b"ELF")

    pack_root = fake_repo / "runtime_engines" / "strata_packs" / "qwen4-trunk40"
    (pack_root / "pack" / "tokenizer").mkdir(parents=True, exist_ok=True)
    (pack_root / "qwen4-35b-a3b-trunk40.gguf").write_bytes(b"GGUF")
    (pack_root / "expert-profile.bin").write_bytes(b"STRP")

    # Negative / edge case: incomplete mtp-rt-dec7 directory without dense.txt must NOT enable --mtp
    incomplete_mtp = pack_root / "mtp-rt-dec7"
    incomplete_mtp.mkdir(parents=True, exist_ok=True)
    proc_fallback = _run_ps(START_SCRIPT, "-DryRun", "-Model", "qwen4", "-RepoRoot", str(fake_repo))
    assert proc_fallback.returncode == 0, proc_fallback.stderr
    assert "--mtp " not in proc_fallback.stdout
    assert "--spec 2" in proc_fallback.stdout

    # Positive case: valid mtp-rt-dec7/dense.txt activates --mtp ... --spec 6
    (incomplete_mtp / "dense.txt").write_text("fc_embedding.weight q8_0 2048 2048 0 142606336\n", encoding="utf-8")
    proc_mtp = _run_ps(START_SCRIPT, "-DryRun", "-Model", "qwen4", "-RepoRoot", str(fake_repo))
    assert proc_mtp.returncode == 0, proc_mtp.stderr
    assert "--mtp runtime_engines/strata_packs/qwen4-trunk40/mtp-rt-dec7" in proc_mtp.stdout
    assert "--spec 6" in proc_mtp.stdout

    # Positive & negative edge case for ISTA DFlash2 pack: requires both pack and draft_vocab.bin
    ista_root = fake_repo / "runtime_engines" / "strata_packs" / "qwen4-ista-iq3xxs"
    (ista_root / "pack" / "tokenizer").mkdir(parents=True, exist_ok=True)
    (ista_root / "qwen4-ista-iq3xxs-trunk40.gguf").write_bytes(b"GGUF")
    (ista_root / "expert-profile.bin").write_bytes(b"STRP")
    (ista_root / "mtp-rt").mkdir(parents=True, exist_ok=True)
    (ista_root / "mtp-rt" / "dense.txt").write_text("fc_embedding.weight q8_0 2048 2048 0 142606336\n", encoding="utf-8")
    (ista_root / "dflash2").mkdir(parents=True, exist_ok=True)
    (ista_root / "dflash2" / "dflash2-q4_0-sel4.pack").write_bytes(b"DF2P\x01\x00\x00\x00")
    # Missing draft_vocab.bin must fail closed to MTP --spec 6
    proc_no_vocab = _run_ps(START_SCRIPT, "-DryRun", "-Model", "qwen4", "-RepoRoot", str(fake_repo))
    assert proc_no_vocab.returncode == 0, proc_no_vocab.stderr
    assert "--draft dflash2" not in proc_no_vocab.stdout
    assert "--mtp runtime_engines/strata_packs/qwen4-ista-iq3xxs/mtp-rt" in proc_no_vocab.stdout
    # With draft_vocab.bin present, DFlash2 activates as default
    (ista_root / "mtp-rt" / "draft_vocab.bin").write_bytes(b"VOCAB")
    proc_df2 = _run_ps(START_SCRIPT, "-DryRun", "-Model", "qwen4", "-RepoRoot", str(fake_repo))
    assert proc_df2.returncode == 0, proc_df2.stderr
    assert "--draft dflash2" in proc_df2.stdout
    assert "--spec 6 --draft-conf 0.35" in proc_df2.stdout


