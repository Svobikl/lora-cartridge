"""RED-to-GREEN tests for AD-36 Qwen4-35B-A3B SM86 262K decode tuner."""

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


def _make_fake_qwen4_repo(tmp_path: Path, *, include_czech: bool = True, num_loras: int = 20) -> Path:
    (tmp_path / "runtime_engines" / "llama-cpp-cuda").mkdir(parents=True, exist_ok=True)
    (tmp_path / "runtime_engines" / "llama-cpp-cuda" / "llama-server.exe").write_bytes(b"MZ")

    m_dir = tmp_path / "models" / "qwen4-35b-a3b"
    m_dir.mkdir(parents=True, exist_ok=True)
    (m_dir / "Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf").write_bytes(b"GGUF")
    (m_dir / "Qwen4-35B-A3B-UD-IQ3_S-00002-of-00002.gguf").write_bytes(b"GGUF")

    swarm_dir = tmp_path / "runtime_swarm"
    (swarm_dir / "super_mini_adapters").mkdir(parents=True, exist_ok=True)
    (swarm_dir / "super_mini_adapters" / "lora-super-mini-qwen4-35b-a3b.gguf").write_bytes(b"GGUF")
    loras_dir = swarm_dir / "loras_qwen4_35b_a3b"
    loras_dir.mkdir(parents=True, exist_ok=True)

    if include_czech:
        (loras_dir / "lora-lang-cs.gguf").write_bytes(b"GGUF")

    from cartridge_forge.swarm_gateway import HOTPOOL_LORA_IDS

    ordered_ids = [
        "lora-code-polyglot-systems",
        "lora-code-polyglot-web-jvm",
        "lora-code-concise-diff-apply",
        "lora-code-python-multihunk",
        *HOTPOOL_LORA_IDS,
    ]
    created = 0
    for lid in ordered_ids:
        if created >= num_loras:
            break
        p = loras_dir / f"{lid}.gguf"
        if not p.exists():
            p.write_bytes(b"GGUF")
            created += 1

    (swarm_dir / "swarm_index_qwen4.json").write_text('{"loras": [], "cartridges": []}', encoding="utf-8")
    return tmp_path


def _assert_single_ot_and_gpu_blk40(cmd: list[str], *, expect_upper_moe: bool = False) -> str:
    assert cmd.count("-ot") == 1, f"Expected exactly 1 -ot flag, got {cmd.count('-ot')}: {cmd}"
    assert "--override-tensor" not in cmd
    ot_val = cmd[cmd.index("-ot") + 1]
    assert "per_layer_token_embd.*=CPU" in ot_val
    assert r"token_embd\.weight=CPU" in ot_val
    if expect_upper_moe:
        assert r"blk\.(3[8-9])\.ffn_.*_exps\.=CPU" in ot_val
    else:
        assert "blk." not in ot_val

    for clause in ot_val.split(","):
        pattern = clause.split("=", 1)[0]
        assert re.search(pattern, "blk.40.ffn_gate_exps.weight") is None
        assert re.search(pattern, "blk.40.ffn_down_exps.weight") is None
    return ot_val


def test_command_builder_single_ot_relative_lora_and_caps(tmp_path: Path) -> None:
    from tune_qwen4_sm86_decode import build_qwen4_llama_command

    repo = _make_fake_qwen4_repo(tmp_path, include_czech=True, num_loras=20)

    # Raw baseline: 0 LoRAs -> no --lora-scaled flag
    cmd_raw = build_qwen4_llama_command(
        repo_root=repo,
        hotpool_cap=0,
        no_mmap=True,
        spec_type="draft-mtp",
        spec_draft_n_max=3,
    )
    _assert_single_ot_and_gpu_blk40(cmd_raw, expect_upper_moe=False)
    assert "--lora-scaled" not in cmd_raw
    assert "--no-mmap" not in cmd_raw
    assert cmd_raw[cmd_raw.index("-c") + 1] == "262144"
    assert cmd_raw[cmd_raw.index("-b") + 1] == "1024"
    assert cmd_raw[cmd_raw.index("-ub") + 1] == "256"
    assert cmd_raw[cmd_raw.index("-ctk") + 1] == "q4_0"
    assert cmd_raw[cmd_raw.index("-ctv") + 1] == "q4_0"
    assert cmd_raw[cmd_raw.index("-lm") + 1] == "none"

    # 8-LoRA hot-pool with Czech LoRA + Super-Mini + polyglot priority
    cmd_8 = build_qwen4_llama_command(
        repo_root=repo,
        hotpool_cap=8,
        no_mmap=True,
        spec_type="draft-mtp",
        spec_draft_n_max=4,
        spec_draft_p_min=0.5,
    )
    _assert_single_ot_and_gpu_blk40(cmd_8, expect_upper_moe=False)
    lora_val = cmd_8[cmd_8.index("--lora-scaled") + 1]
    entries = lora_val.split(",")
    assert len(entries) == 8
    assert entries[0] == "runtime_swarm/super_mini_adapters/lora-super-mini-qwen4-35b-a3b.gguf:0.0"
    assert "runtime_swarm/loras_qwen4_35b_a3b/lora-lang-cs.gguf:0.0" in entries
    assert "runtime_swarm/loras_qwen4_35b_a3b/lora-code-polyglot-systems.gguf:0.0" in entries
    for entry in entries:
        assert "\\" not in entry
        assert not re.match(r"^[A-Za-z]:", entry)
        assert entry.endswith(":0.0")
    assert cmd_8[cmd_8.index("--spec-draft-n-max") + 1] == "4"
    assert cmd_8[cmd_8.index("--spec-draft-p-min") + 1] == "0.5"

    # Optional upper-MoE fallback (blk.38..39 ONLY, never blk.40)
    cmd_16_fb = build_qwen4_llama_command(
        repo_root=repo,
        hotpool_cap=16,
        no_mmap=False,
        upper_moe_cpu=True,
    )
    _assert_single_ot_and_gpu_blk40(cmd_16_fb, expect_upper_moe=True)
    assert "-lm" not in cmd_16_fb
    assert len(cmd_16_fb[cmd_16_fb.index("--lora-scaled") + 1].split(",")) == 16

    # Reject any explicit override touching blk.40
    with pytest.raises(ValueError, match="blk\\.40"):
        build_qwen4_llama_command(
            repo_root=repo,
            hotpool_cap=8,
            ot_override=r"per_layer_token_embd.*=CPU,blk\.(3[2-9]|40)\.ffn_.*_exps\.=CPU",
        )


def test_spill_detection_and_log_inspection() -> None:
    from tune_qwen4_sm86_decode import (
        evaluate_spill_and_safety,
        inspect_server_log,
        validate_llama_command,
    )

    bad_cmd = [
        "llama-server.exe",
        "-ot",
        "per_layer_token_embd.*=CPU",
        "-ot",
        r"blk\.(3[3-9]|40)\.ffn_.*_exps\.=CPU",
    ]
    cmd_check = validate_llama_command(bad_cmd)
    assert cmd_check["ok"] is False
    assert cmd_check["ot_count"] == 2
    assert cmd_check["blk40_offloaded"] is True

    bad_log = (
        "0.00.168.577 W DEPRECATED: argument '-ot' specified multiple times, use comma-separated values instead (only last value will be used)\n"
        "0.24.922.952 I slot print_timing: id  0 | task 2 | draft acceptance = 0.50000 (   90 accepted /   180 generated), mean len =  2.50\n"
        "0.36.849.210 I slot print_timing: id  0 | task 73 | draft acceptance = 0.60000 (  120 accepted /   200 generated), mean len =  2.80\n"
    )
    parsed = inspect_server_log(bad_log)
    assert parsed["deprecated_ot_warnings"] == 1
    assert parsed["draft_accepted_total"] == 210
    assert parsed["draft_generated_total"] == 380
    assert parsed["draft_acceptance_mean"] == pytest.approx(210 / 380, abs=1e-4)
    assert parsed["draft_mean_len"] == pytest.approx(2.65, abs=1e-3)

    # Deprecated -ot triggers SPILL_REJECTED
    res_ot = evaluate_spill_and_safety(
        vram_peak_mib=18500,
        prefill_tps=850.0,
        deprecated_ot_warnings=parsed["deprecated_ot_warnings"],
        cmd=bad_cmd,
    )
    assert res_ot["status"] == "SPILL_REJECTED"

    # VRAM > 19550 triggers SPILL_REJECTED
    res_vram = evaluate_spill_and_safety(vram_peak_mib=19967, prefill_tps=850.0, deprecated_ot_warnings=0)
    assert res_vram["status"] == "SPILL_REJECTED"

    # Prefill < 500.0 (WDDM spill signature) triggers SPILL_REJECTED
    res_prefill = evaluate_spill_and_safety(vram_peak_mib=19200, prefill_tps=112.4, deprecated_ot_warnings=0)
    assert res_prefill["status"] == "SPILL_REJECTED"

    # Healthy 100%-GPU run passes
    res_ok = evaluate_spill_and_safety(vram_peak_mib=18640, prefill_tps=920.5, deprecated_ot_warnings=0)
    assert res_ok["status"] == "OK"


def test_candidate_matrix_contains_all_six_profiles(tmp_path: Path) -> None:
    from tune_qwen4_sm86_decode import build_candidate_matrix, build_qwen4_llama_command

    repo = _make_fake_qwen4_repo(tmp_path, include_czech=False, num_loras=20)
    matrix = build_candidate_matrix()
    names = [c["name"] for c in matrix]
    assert names == [
        "raw_no_lora_allgpu_mtp3",
        "swarm_8lora_allgpu_nommap_mtp3",
        "swarm_8lora_allgpu_nommap_mtp4_p05",
        "swarm_8lora_allgpu_nommap_nospec",
        "swarm_12lora_allgpu_mmap_mtp3",
        "swarm_16lora_allgpu_or_blk38_mtp3",
    ]

    by_name = {c["name"]: c for c in matrix}
    assert by_name["raw_no_lora_allgpu_mtp3"]["hotpool_cap"] == 0
    assert by_name["raw_no_lora_allgpu_mtp3"]["no_mmap"] is True
    assert by_name["swarm_8lora_allgpu_nommap_mtp4_p05"]["spec_draft_n_max"] == 4
    assert by_name["swarm_8lora_allgpu_nommap_mtp4_p05"]["spec_draft_p_min"] == pytest.approx(0.5)
    assert by_name["swarm_8lora_allgpu_nommap_nospec"]["spec_type"] == "none"
    assert by_name["swarm_12lora_allgpu_mmap_mtp3"]["hotpool_cap"] == 12
    assert by_name["swarm_12lora_allgpu_mmap_mtp3"]["no_mmap"] is False
    assert by_name["swarm_16lora_allgpu_or_blk38_mtp3"]["hotpool_cap"] == 16
    assert by_name["swarm_16lora_allgpu_or_blk38_mtp3"]["fallback_upper_moe_cpu"] is True

    for cand in matrix:
        cmd = build_qwen4_llama_command(
            repo_root=repo,
            hotpool_cap=cand["hotpool_cap"],
            no_mmap=cand["no_mmap"],
            batch_size=cand["batch_size"],
            ubatch_size=cand["ubatch_size"],
            kv_type=cand["kv_type"],
            spec_type=cand["spec_type"],
            spec_draft_n_max=cand.get("spec_draft_n_max"),
            spec_draft_p_min=cand.get("spec_draft_p_min"),
            upper_moe_cpu=cand.get("upper_moe_cpu", False),
        )
        _assert_single_ot_and_gpu_blk40(cmd, expect_upper_moe=False)


def test_sse_stream_metrics_and_request_payload_modes() -> None:
    from tune_qwen4_sm86_decode import build_chat_payload, parse_sse_stream_lines

    std_payload = build_chat_payload(
        model="qwen4-35b-a3b",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=128,
        enable_thinking=True,
    )
    assert std_payload["stream"] is True
    assert "chat_template_kwargs" not in std_payload

    fast_payload = build_chat_payload(
        model="qwen4-35b-a3b",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=128,
        enable_thinking=False,
    )
    assert fast_payload["stream"] is True
    assert fast_payload["chat_template_kwargs"] == {"enable_thinking": False}

    sse_lines = [
        b'data: {"choices":[{"delta":{"content":"First"}}]}\n',
        b'data: {"choices":[{"delta":{"content":" second"}}]}\n',
        b'data: {"choices":[{"delta":{}}],"timings":{"prompt_n":6144,"prompt_ms":6200.0,"prompt_per_second":990.97,"predicted_n":128,"predicted_ms":2000.0,"predicted_per_second":64.0}}\n',
        b"data: [DONE]\n",
    ]
    parsed = parse_sse_stream_lines(sse_lines, start_t=10.0, timestamps=[10.15, 10.18, 12.15, 12.15])
    assert parsed["ttft_ms"] == pytest.approx(150.0, abs=0.5)
    assert parsed["tokens_per_second"] == pytest.approx(64.0, abs=0.01)
    assert parsed["prefill_tps"] == pytest.approx(990.97, abs=0.01)
    assert parsed["prompt_tokens"] == 6144
    assert parsed["completion_tokens"] == 128


def test_fallback_upper_moe_and_process_teardown_on_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import tune_qwen4_sm86_decode as tuner

    repo = _make_fake_qwen4_repo(tmp_path, include_czech=True, num_loras=20)
    calls: list[dict[str, Any]] = []

    def fake_run_single(candidate: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        calls.append({"name": candidate["name"], "upper_moe_cpu": candidate.get("upper_moe_cpu", False)})
        if not candidate.get("upper_moe_cpu", False):
            return {
                "name": candidate["name"],
                "status": "SPILL_REJECTED",
                "spill_reasons": ["vram_peak_mib=19980 > 19550"],
                "vram_peak_mib": 19980,
                "prefill_tps": 180.0,
                "deprecated_ot_warnings": 0,
                "decode_tps": 12.0,
            }
        return {
            "name": candidate["name"],
            "status": "OK",
            "spill_reasons": [],
            "vram_peak_mib": 19120,
            "prefill_tps": 840.0,
            "deprecated_ot_warnings": 0,
            "decode_tps": 52.4,
        }

    monkeypatch.setattr(tuner, "run_single_candidate", fake_run_single)
    cand16 = next(c for c in tuner.build_candidate_matrix() if c["name"] == "swarm_16lora_allgpu_or_blk38_mtp3")
    res = tuner.run_candidate_with_fallback(cand16, repo_root=repo)
    assert len(calls) == 2
    assert calls[0]["upper_moe_cpu"] is False
    assert calls[1]["upper_moe_cpu"] is True
    assert res["status"] == "OK"
    assert res["fallback_applied"] == "upper_moe_blk38_39_cpu"


def test_process_teardown_on_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import tune_qwen4_sm86_decode as tuner

    repo = _make_fake_qwen4_repo(tmp_path, include_czech=True, num_loras=20)
    cand16 = next(c for c in tuner.build_candidate_matrix() if c["name"] == "swarm_16lora_allgpu_or_blk38_mtp3")

    # Verify try/finally kills subprocesses even when HTTP benchmarking raises
    terminated: list[str] = []

    class FakeProc:
        def __init__(self, label: str) -> None:
            self.label = label
            self.returncode = None

        def poll(self) -> int | None:
            return self.returncode

        def terminate(self) -> None:
            terminated.append(f"term:{self.label}")
            self.returncode = 0

        def wait(self, timeout: int = 10) -> int:
            return 0

        def kill(self) -> None:
            terminated.append(f"kill:{self.label}")
            self.returncode = -9

    procs = [FakeProc("srv"), FakeProc("gw")]
    monkeypatch.setattr(tuner.subprocess, "Popen", lambda *a, **kw: procs.pop(0))
    monkeypatch.setattr(tuner, "_wait_health", lambda *a, **kw: True)
    monkeypatch.setattr(tuner, "_vram_used_mib", lambda: 18500)

    def boom(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("injected benchmark failure")

    monkeypatch.setattr(tuner, "_stream_chat_request", boom)
    with pytest.raises(RuntimeError, match="injected benchmark failure"):
        tuner.run_single_candidate(cand16, repo_root=repo, log_dir=tmp_path / "logs")
    assert "term:gw" in terminated
    assert "term:srv" in terminated


def test_dry_run_cli_and_privacy_hygiene(tmp_path: Path) -> None:
    from tune_qwen4_sm86_decode import main

    out_path = tmp_path / "dryrun_receipt.json"
    rc = main(["--dry-run", "--out", str(out_path)])
    assert rc == 0
    assert out_path.is_file()

    raw = out_path.read_text(encoding="utf-8")
    assert "tok" + "/s" not in raw.lower()
    assert not re.search(r"[A-Za-z]:[/\\]", raw)
    assert not re.search(r"\b192\.168\.\d+\.\d+\b", raw)

    data = json.loads(raw)
    assert data["mode"] == "dry_run"
    assert len(data["candidates"]) == 6
    for cand in data["candidates"]:
        assert cand["validation"]["ok"] is True
        assert cand["validation"]["ot_count"] == 1
        assert cand["validation"]["blk40_offloaded"] is False
        cmd = cand["command"]
        assert r"token_embd\.weight=CPU" in cmd[cmd.index("-ot") + 1]
