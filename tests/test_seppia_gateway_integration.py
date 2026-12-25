"""TDD tests for Seppia backend integration in SwarmGateway, CLI, and Windows boot wrapper."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from cartridge_forge.cli import load_swarm_gateway_from_index
from cartridge_forge.swarm_gateway import (
    SUPPORTED_GATEWAY_ENGINES,
    SwarmGateway,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_seppia_engine_supported_and_enables_runtime_lora_hotswap() -> None:
    assert "seppia" in SUPPORTED_GATEWAY_ENGINES
    assert SwarmGateway._normalize_backend_engine("seppia") == "seppia"
    assert SwarmGateway._normalize_backend_engine("SEPPIA") == "seppia"

    index_path = REPO_ROOT / "runtime_swarm" / "swarm_index_qwen4.json"
    if not index_path.exists():
        pytest.skip("swarm_index_qwen4.json not present")
    gw = load_swarm_gateway_from_index(
        swarm_index_path=index_path,
        qwen_backend_url="http://127.0.0.1:8181",
        inkling_backend_url="http://127.0.0.1:8081",
    )
    gw.configure_backend(backend_engine="seppia", qwen4_backend_url="http://127.0.0.1:8181")
    assert gw.backend_engine == "seppia"
    assert gw.supports_runtime_lora is True
    # Cartridges remain indexed and routable on Seppia
    assert gw.orchestrator.indexed_cartridge_count > 0


def test_seppia_invalid_backend_engine_negative_edge_case() -> None:
    with pytest.raises(ValueError, match="Unsupported backend_engine"):
        SwarmGateway._normalize_backend_engine("unknown_nonexistent_engine")


def test_start_local_swarm_dry_run_selects_seppia_by_default() -> None:
    if sys.platform != "win32":
        pytest.skip("Windows PowerShell boot wrapper test")
    seppia_exe = REPO_ROOT / "runtime_engines" / "seppia-win-v085-sm86" / "seppia.exe"
    if not seppia_exe.exists():
        pytest.skip("seppia.exe not built in runtime_engines/seppia-win-v085-sm86")
    script = REPO_ROOT / "scripts" / "start_local_swarm.ps1"
    proc = subprocess.run(
        [
            "powershell.exe",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(script),
            "-Model",
            "qwen4",
            "-DryRun",
        ],
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        timeout=30,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    out = proc.stdout
    assert "[DRY-RUN] BackendEngine: seppia" in out
    assert "seppia.exe" in out
    assert "--ctx 262144" in out
    assert "--kv-disk" in out
    assert "--cuda-graphs on" in out
    assert "--backend-engine seppia" in out
    assert "[DRY-RUN] SeppiaLoraOverlay:" in out
    assert "lora-lang-cs.gguf:0.0" in out
