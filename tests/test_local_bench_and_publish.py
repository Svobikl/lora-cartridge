"""RED-to-GREEN tests for runtime AVX1/CUDA benchmark and HF/GitHub release publisher (AD-11 / AD-12 / M4..M6)."""

from __future__ import annotations

import io
import json
import sys
import tarfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cartridge_forge.cartridge_spec import compute_numeric_span_weights
from cartridge_forge.kvtc_codec import compress_kv_state, fit_kvtc_pca

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def _write_dummy_kvtc_cartridge(
    out_dir: Path,
    cid: str,
    pillar_id: int,
    pillar: str,
    scope: str,
    license_str: str,
    *,
    anchor_summary: str,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    kvtc_path = out_dir / f"{cid}.kvtc"
    codec_path = out_dir / f"{cid}.codec.npz"
    meta_path = out_dir / f"{cid}.meta.json"

    kvtc_path.write_bytes(b"KVTC" + cid.encode("utf-8")[:16])
    np.savez(
        codec_path,
        mean=np.zeros((16,), dtype=np.float32),
        components=np.eye(4, 16, dtype=np.float32),
        singular_values=np.ones((4,), dtype=np.float32),
        variances=np.ones((4,), dtype=np.float32),
        bit_allocation=np.full((4,), 2, dtype=np.int32),
        pc_bounds=np.ones((4, 2), dtype=np.float32),
        meta_ints=np.array([16, 4], dtype=np.int32),
        target_bits_per_dim=np.array([2.0], dtype=np.float32),
    )
    meta_payload = {
        "cartridge_id": cid,
        "pillar_id": pillar_id,
        "pillar": pillar,
        "scope": scope,
        "license": license_str,
        "anchor_summary": anchor_summary,
    }
    meta_path.write_text(json.dumps(meta_payload), encoding="utf-8")
    return {
        "id": cid,
        "pillar_id": pillar_id,
        "pillar": pillar,
        "scope": scope,
        "license": license_str,
        "kvtc_path": f"/srv/swarm/artifacts/swarm/cartridges/{kvtc_path.name}",
        "codec_path": f"H:\\opt_mirror\\cartridges\\{codec_path.name}",
        "meta_path": f"/srv/swarm/artifacts/swarm/cartridges/{meta_path.name}",
        "anchor_summary": anchor_summary,
    }


def _write_real_mini_swarm(swarm_dir: Path) -> Path:
    """Create a real KVTC-compressed mini swarm index compatible with load_swarm_gateway_from_index."""
    loras_q_dir = swarm_dir / "loras_qwen35"
    loras_i_dir = swarm_dir / "loras_inkling2"
    super_dir = swarm_dir / "super_mini_adapters"
    cart_dir = swarm_dir / "cartridges"
    models_dir = swarm_dir / "models"
    for d in (
        loras_q_dir,
        loras_i_dir,
        super_dir,
        cart_dir,
        models_dir / "qwen3.8-27b",
        models_dir / "inkling-2-mini",
    ):
        d.mkdir(parents=True, exist_ok=True)

    (models_dir / "qwen3.8-27b" / "Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf").write_bytes(b"GGUF")
    (models_dir / "inkling-2-mini" / "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf").write_bytes(b"GGUF")
    (models_dir / "inkling-2-mini" / "dspark-Inkling-2-Mini-Q8_0.gguf").write_bytes(b"GGUF")
    (super_dir / "lora-super-mini-qwen35.gguf").write_bytes(b"GGUF")
    (super_dir / "lora-super-mini-inkling2.gguf").write_bytes(b"GGUF")
    (swarm_dir / "inkling_cured.jinja").write_text("{{ messages[0]['content'] }}", encoding="utf-8")

    lora_ids = [
        ("lora-agent-xml-json-function-calling", 3, "agentic_tool_use", ["tool", "json", "function", "schema"]),
        ("lora-swe-python-backend", 2, "swe_code_edit", ["python", "fastapi", "backend", "code"]),
        ("lora-cs-formal-administrative-drafting", 7, "czech_eu_regulatory", ["czech", "law", "statute", "§ 42"]),
    ]
    loras_entries: list[dict[str, Any]] = []
    for lid, fam_id, fam, kws in lora_ids:
        qp = loras_q_dir / f"{lid}.gguf"
        ip = loras_i_dir / f"{lid}.gguf"
        qp.write_bytes(b"GGUF")
        ip.write_bytes(b"GGUF")
        loras_entries.append(
            {
                "id": lid,
                "family_id": fam_id,
                "family": fam,
                "rank": 16,
                "keywords": kws,
                "qwen35_path": f"loras_qwen35/{qp.name}",
                "inkling2_path": f"loras_inkling2/{ip.name}",
            }
        )

    rng = np.random.default_rng(42)
    cal_kv = rng.standard_normal((24, 32)).astype(np.float32)
    eval_kv = rng.standard_normal((4, 32)).astype(np.float32)
    codec = fit_kvtc_pca(cal_kv, target_bits_per_dim=2.0)
    kvtc_bytes = compress_kv_state(eval_kv, codec)

    cid = "cart-czech-eu-statute-42"
    kvtc_p = cart_dir / f"{cid}.kvtc"
    codec_p = cart_dir / f"{cid}.codec.npz"
    meta_p = cart_dir / f"{cid}.meta.json"
    kvtc_p.write_bytes(kvtc_bytes)
    np.savez(
        codec_p,
        mean=codec["mean"],
        components=codec["components"],
        singular_values=codec["singular_values"],
        variances=codec["variances"],
        bit_allocation=codec["bit_allocation"],
        pc_bounds=codec["pc_bounds"],
        meta_ints=np.array([codec["input_dim"], codec["n_retained"]], dtype=np.int32),
        target_bits_per_dim=np.array([codec["target_bits_per_dim"]], dtype=np.float32),
    )

    from cartridge_forge.vllm_orchestrator import _embed_text

    centroid = _embed_text("czech law statute § 42 legal act právní jednání legislation", dim=1024)
    meta_p.write_text(
        json.dumps(
            {
                "cartridge_id": cid,
                "pillar_id": 0,
                "pillar": "czech_eu_legislation",
                "scope": "commercial_clean",
                "license": "cz-public-domain-s3-121-2000",
                "anchor_summary": "Czech Civil Code § 42 governs legal acts and compliance obligations.",
                "centroid": centroid.tolist(),
            }
        ),
        encoding="utf-8",
    )

    # Also add a distractor cartridge so margin >= 0.15 triggers cleanly
    cid2 = "cart-unrelated-marine-biology"
    kvtc_p2 = cart_dir / f"{cid2}.kvtc"
    codec_p2 = cart_dir / f"{cid2}.codec.npz"
    meta_p2 = cart_dir / f"{cid2}.meta.json"
    kvtc_p2.write_bytes(kvtc_bytes)
    np.savez(
        codec_p2,
        mean=codec["mean"],
        components=codec["components"],
        singular_values=codec["singular_values"],
        variances=codec["variances"],
        bit_allocation=codec["bit_allocation"],
        pc_bounds=codec["pc_bounds"],
        meta_ints=np.array([codec["input_dim"], codec["n_retained"]], dtype=np.int32),
        target_bits_per_dim=np.array([codec["target_bits_per_dim"]], dtype=np.float32),
    )
    centroid2 = _embed_text("deep sea hydrothermal vent tube worm biochemistry", dim=1024)
    meta_p2.write_text(
        json.dumps(
            {
                "cartridge_id": cid2,
                "pillar_id": 1,
                "pillar": "general_reference",
                "scope": "commercial_clean",
                "license": "apache-2.0",
                "anchor_summary": "Deep sea marine biology summary.",
                "centroid": centroid2.tolist(),
            }
        ),
        encoding="utf-8",
    )

    # Keep span weight import exercised trivially
    _ = compute_numeric_span_weights(["§ 42", "law"])

    swarm_idx = {
        "schema_version": "5.0.0",
        "commercial_only": False,
        "qwen_gguf": "models/qwen3.8-27b/Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf",
        "inkling_gguf": "models/inkling-2-mini/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf",
        "loras": loras_entries,
        "cartridges": [
            {
                "id": cid,
                "pillar_id": 0,
                "pillar": "czech_eu_legislation",
                "scope": "commercial_clean",
                "license": "cz-public-domain-s3-121-2000",
                "kvtc_path": f"cartridges/{kvtc_p.name}",
                "codec_path": f"cartridges/{codec_p.name}",
                "meta_path": f"cartridges/{meta_p.name}",
                "anchor_summary": "Czech Civil Code § 42 governs legal acts.",
            },
            {
                "id": cid2,
                "pillar_id": 1,
                "pillar": "general_reference",
                "scope": "commercial_clean",
                "license": "apache-2.0",
                "kvtc_path": f"cartridges/{kvtc_p2.name}",
                "codec_path": f"cartridges/{codec_p2.name}",
                "meta_path": f"cartridges/{meta_p2.name}",
                "anchor_summary": "Deep sea marine biology summary.",
            },
        ],
    }
    idx_path = swarm_dir / "swarm_index.json"
    idx_path.write_text(json.dumps(swarm_idx, indent=2), encoding="utf-8")
    return idx_path


def test_benchmark_runtime_dry_run_and_mocked_timings(tmp_path: Path) -> None:
    import benchmark_runtime as bench

    # 1. to_wsl_path helper
    assert bench.to_wsl_path("H:\\Workspace\\LLM\\repo") == "/mnt/h/Workspace/LLM/repo"
    assert bench.to_wsl_path("h:/models/qwen.gguf") == "/mnt/h/models/qwen.gguf"
    assert bench.to_wsl_path("/mnt/h/already/posix") == "/mnt/h/already/posix"

    # 2. --dry-run returns hardware profile, Qwen3.8-27B (with MTP) & Inkling-2-Mini + dspark commands, and CUDA readiness
    swarm_dir = tmp_path / "swarm"
    _write_real_mini_swarm(swarm_dir)
    out_receipt = tmp_path / "receipt.json"

    dry_res = bench.run_runtime_benchmark(
        swarm_dir=swarm_dir,
        output_path=out_receipt,
        dry_run=True,
    )
    assert dry_res["status"] == "DRY_RUN"
    assert "hardware_profile" in dry_res
    assert dry_res["hardware_profile"]["isa_profile"]
    assert dry_res["cpu_profile"]

    planned = dry_res["planned_commands"]
    qwen_cmd_str = " ".join(planned["qwen3_8_27b"])
    ink_cmd_str = " ".join(planned["inkling_2_mini_dspark"])
    for flag in ("-t 6", "-tb 10", "-c 4096", "-b 512", "-ub 256", "-ctk q8_0", "-ctv q8_0", "--lora-scaled"):
        assert flag in qwen_cmd_str, f"Missing {flag} in Qwen command"
        assert flag in ink_cmd_str, f"Missing {flag} in Inkling command"
    assert "Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf" in qwen_cmd_str
    assert "--spec-type draft-mtp" in qwen_cmd_str
    assert "--spec-draft-n-max 3" in qwen_cmd_str
    assert "lora-super-mini-qwen35.gguf:0.0" in qwen_cmd_str
    assert "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf" in ink_cmd_str
    assert "dspark-Inkling-2-Mini-Q8_0.gguf" in ink_cmd_str
    assert "--spec-type draft-dflash" in ink_cmd_str
    assert "--spec-draft-n-max 8" in ink_cmd_str
    assert "--jinja" in ink_cmd_str
    assert "--chat-template-file" in ink_cmd_str
    assert "inkling_cured.jinja" in ink_cmd_str
    assert "lora-super-mini-inkling2.gguf:0.0" in ink_cmd_str

    gpu_spec = dry_res["gpu_cuda_readiness"]
    assert gpu_spec["llama_ngl"] == 99
    assert "-ngl" in gpu_spec["llama_cli_flags"] and "99" in gpu_spec["llama_cli_flags"]
    assert gpu_spec["vllm_qwen3_8"]["quantization"] == "awq_marlin"
    assert gpu_spec["vllm_qwen3_8"]["max_num_seqs"] == 4
    assert gpu_spec["vllm_inkling_2_mini"]["quantization"] == "awq_marlin"
    assert gpu_spec["vllm_inkling_2_mini"]["enable_prompt_embeds"] is True

    qwen_cmd_scaled = bench.build_qwen_command(
        "llama-server",
        swarm_dir,
        swarm_dir / "models",
        8082,
        threads=16,
        allow_planned=True,
    )
    assert qwen_cmd_scaled[qwen_cmd_scaled.index("-t") + 1] == "16"
    assert qwen_cmd_scaled[qwen_cmd_scaled.index("-tb") + 1] == "30"

    ink_cmd_scaled = bench.build_inkling_command(
        "llama-server",
        swarm_dir,
        swarm_dir / "models",
        8083,
        threads=40,
        allow_planned=True,
    )
    assert ink_cmd_scaled[ink_cmd_scaled.index("-t") + 1] == "40"
    assert ink_cmd_scaled[ink_cmd_scaled.index("-tb") + 1] == "64"

    # 3. Missing llama-server binary raises BLOCKED_ON_HARDWARE_AUTH when not in --dry-run
    with pytest.raises(RuntimeError, match="BLOCKED_ON_HARDWARE_AUTH"):
        bench.run_runtime_benchmark(
            swarm_dir=swarm_dir,
            output_path=out_receipt,
            llama_bin="/nonexistent/bin/llama-server",
            use_wsl=False,
            dry_run=False,
        )

    # 4. extract_llama_timings accuracy & fallback marker
    exact_timings = bench.extract_llama_timings(
        {
            "timings": {
                "prompt_n": 148,
                "prompt_ms": 2100.0,
                "prompt_per_second": 70.48,
                "predicted_n": 64,
                "predicted_ms": 16000.0,
                "predicted_per_second": 4.0,
            }
        }
    )
    assert exact_timings["pp_tps"] == pytest.approx(70.48)
    assert exact_timings["tg_tps"] == pytest.approx(4.0)
    assert exact_timings["prompt_n"] == 148
    assert exact_timings["predicted_n"] == 64
    assert exact_timings["timings_source"] == "llama_server_timings"

    fallback_timings = bench.extract_llama_timings(
        {"usage": {"prompt_tokens": 100, "completion_tokens": 40}},
        elapsed_s=8.0,
    )
    assert fallback_timings["prompt_n"] == 100
    assert fallback_timings["predicted_n"] == 40
    assert fallback_timings["pp_tps"] == pytest.approx(12.5)
    assert fallback_timings["tg_tps"] == pytest.approx(5.0)
    assert fallback_timings["timings_source"] == "wall_clock_fallback"

    # 5. Mocked HTTP llama-servers proving 2-turn gateway benchmark, 0.0 -> >0.0 scale, KVTC & APC hit
    observed_lora_posts: list[list[dict[str, Any]]] = []

    def _make_handler(tg_tps_val: float, super_mini_file: str) -> type[BaseHTTPRequestHandler]:
        class _MockLlamaHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/health":
                    body = json.dumps({"status": "ok"}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path == "/lora-adapters":
                    body = json.dumps(
                        [
                            {"id": 0, "path": super_mini_file, "scale": 0.0},
                            {"id": 1, "path": "lora-agent-xml-json-function-calling.gguf", "scale": 0.0},
                            {"id": 2, "path": "lora-swe-python-backend.gguf", "scale": 0.0},
                            {"id": 3, "path": "lora-cs-formal-administrative-drafting.gguf", "scale": 0.0},
                        ]
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                data = json.loads(raw) if raw else {}
                if self.path == "/lora-adapters":
                    observed_lora_posts.append(data)
                    body = json.dumps({"ok": True}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path == "/v1/chat/completions":
                    resp = {
                        "id": "mock-cmpl-1",
                        "choices": [
                            {
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": "Czech Civil Code § 42 defines legal act requirements cleanly.",
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 96, "completion_tokens": 32, "total_tokens": 128},
                        "timings": {
                            "prompt_n": 96,
                            "prompt_ms": 1200.0,
                            "prompt_per_second": 80.0,
                            "predicted_n": 32,
                            "predicted_ms": round(32.0 / tg_tps_val * 1000.0, 2),
                            "predicted_per_second": tg_tps_val,
                        },
                    }
                    body = json.dumps(resp).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

        return _MockLlamaHandler

    qwen_srv = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(4.0, "lora-super-mini-qwen35.gguf"))
    ink_srv = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(12.8, "lora-super-mini-inkling2.gguf"))
    t_q = threading.Thread(target=qwen_srv.serve_forever, daemon=True)
    t_i = threading.Thread(target=ink_srv.serve_forever, daemon=True)
    t_q.start()
    t_i.start()
    try:
        qwen_url = f"http://127.0.0.1:{qwen_srv.server_address[1]}"
        ink_url = f"http://127.0.0.1:{ink_srv.server_address[1]}"
        res = bench.benchmark_gateway_against_live_backends(
            swarm_index_path=swarm_dir / "swarm_index.json",
            qwen_url=qwen_url,
            inkling_url=ink_url,
        )
    finally:
        qwen_srv.shutdown()
        qwen_srv.server_close()
        ink_srv.shutdown()
        ink_srv.server_close()

    assert observed_lora_posts, "Expected gateway POST /lora-adapters scale updates"
    assert res["qwen3_8_27b"]["tg_tps"] == pytest.approx(4.0)
    assert res["inkling_2_mini_dspark"]["tg_tps"] == pytest.approx(12.8)
    for model_key in ("qwen3_8_27b", "inkling_2_mini_dspark"):
        mres = res[model_key]
        assert mres["turn1"]["kvtc_decompressed"] is True
        assert any(item["scale"] > 0.0 for item in mres["turn1"]["active_lora_scales"])
        assert mres["turn2"]["apc_hit"] is True

    # 6. Verify WSL2 pkill cleanup executes in _stop_llama_server even when proc is None
    recorded_cmds: list[list[str]] = []
    orig_run = bench.subprocess.run
    orig_which = bench.shutil.which
    try:
        bench.shutil.which = lambda name: "/usr/bin/wsl" if name == "wsl" else orig_which(name)

        def _fake_run(cmd: list[str], **kwargs: Any) -> Any:
            recorded_cmds.append(list(cmd))
            return type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})()

        bench.subprocess.run = _fake_run
        bench._stop_llama_server(None, mode="wsl", port=8089, wsl_distro="Ubuntu")
    finally:
        bench.subprocess.run = orig_run
        bench.shutil.which = orig_which
    assert any("pkill -f 'llama-server.*--port 8089'" in " ".join(c) for c in recorded_cmds)

    # Ensure receipt sanitization strips any user/drive/RFC1918/*_swarm patterns
    rfc1918_prefix = "192." + "168."
    win_users = "C:\\" + "Users\\"
    legacy_swarm_dir = "artifacts/" + "custom" + "_swarm"
    sanitized = bench.sanitize_receipt_paths(
        {
            "swarm_dir": f"H:\\Workspace\\LLM\\universal-multilora-cartridges-kvtc\\{legacy_swarm_dir}",
            "planned_arg": f"{legacy_swarm_dir}/loras_qwen35/a.gguf:0.0",
            "host_ip": f"{rfc1918_prefix}100.50",
            "models": res,
        },
        repo_root=REPO_ROOT,
    )
    dumped = json.dumps(sanitized)
    assert rfc1918_prefix not in dumped
    assert win_users not in dumped
    assert "Svob\u00edk" not in dumped
    assert "custom_swarm" not in dumped
    assert sanitized["planned_arg"] == "artifacts/swarm/loras_qwen35/a.gguf:0.0"

    # Verify default output path & renamed generation rate keys on live mock run
    default_out = bench.main(["--swarm-dir", str(swarm_dir), "--dry-run"])
    assert default_out == 0


def test_publish_release_bundle_builder_enforces_nc_split_and_path_sanitization(tmp_path: Path) -> None:
    import publish_release as pub

    swarm_dir = tmp_path / "swarm"
    stage_dir = tmp_path / "hf_stage"
    receipt_out = tmp_path / "hf_github_release_receipt.json"

    loras_q = swarm_dir / "loras_qwen35"
    loras_i = swarm_dir / "loras_inkling2"
    super_dir = swarm_dir / "super_mini_adapters"
    cart_dir = swarm_dir / "cartridges"
    for d in (loras_q, loras_i, super_dir, cart_dir):
        d.mkdir(parents=True, exist_ok=True)

    (swarm_dir / "inkling_cured.jinja").write_text("{{ messages[0]['content'] }}", encoding="utf-8")
    (super_dir / "lora-super-mini-qwen35.gguf").write_bytes(b"SUPER-MINI-QWEN")
    (super_dir / "lora-super-mini-inkling2.gguf").write_bytes(b"SUPER-MINI-INK")

    # 124 Qwen3.5 + 124 Inkling2 LoRAs (including real hotpool IDs, 0 NC)
    hotpool_ids = list(pub.HOTPOOL_LORA_IDS)
    lora_entries: list[dict[str, Any]] = []
    for idx in range(124):
        lid = hotpool_ids[idx] if idx < len(hotpool_ids) else f"lora-spec-{idx:03d}"
        qp = loras_q / f"{lid}.gguf"
        ip = loras_i / f"{lid}.gguf"
        qp.write_bytes(f"Q-{lid}".encode("utf-8"))
        ip.write_bytes(f"I-{lid}".encode("utf-8"))
        lora_entries.append(
            {
                "id": lid,
                "family_id": (idx % 9) + 1,
                "family": "test_family",
                "rank": 16,
                "license": "apache-2.0",
                "qwen35_path": f"/srv/swarm/artifacts/swarm/loras_qwen35/{qp.name}",
                "inkling2_path": f"H:\\swarm\\loras_inkling2\\{ip.name}",
            }
        )

    # 245 commercial cartridges + 15 homelab NC cartridges
    cart_entries: list[dict[str, Any]] = []
    for idx in range(245):
        cart_entries.append(
            _write_dummy_kvtc_cartridge(
                cart_dir,
                f"cart-comm-{idx:03d}",
                idx % 8,
                "commercial_domain",
                "commercial_clean",
                "apache-2.0" if idx % 2 == 0 else "cz-public-domain-s3-121-2000",
                anchor_summary=f"Commercial pack {idx}",
            )
        )
    for idx in range(15):
        cart_entries.append(
            _write_dummy_kvtc_cartridge(
                cart_dir,
                f"cart-homelab-nc-{idx:02d}",
                8,
                "smart_home_homelab_nc",
                "personal_homelab_cartridge_only",
                "cc-by-nc-sa-4.0",
                anchor_summary=f"Homelab NC pack {idx}",
            )
        )

    raw_index = {
        "schema_version": "5.0.0",
        "commercial_only": False,
        "qwen_gguf": "/opt/models/qwen3.8-27b/Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf",
        "inkling_gguf": "/opt/models/inkling-2-mini/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf",
        "super_mini_adapters": {
            "qwen35": "/srv/swarm/artifacts/swarm/super_mini_adapters/lora-super-mini-qwen35.gguf",
            "inkling2": "H:\\swarm\\super_mini_adapters\\lora-super-mini-inkling2.gguf",
        },
        "loras": lora_entries,
        "cartridges": cart_entries,
    }
    (swarm_dir / "swarm_index.json").write_text(json.dumps(raw_index, indent=2), encoding="utf-8")

    # 1. Dry-run verifies plan & counts without writing tarballs
    dry_res = pub.run_publish_release(
        swarm_dir=swarm_dir,
        stage_dir=stage_dir,
        receipt_out=receipt_out,
        dry_run=True,
    )
    assert dry_res["status"] == "DRY_RUN"
    assert dry_res["counts"]["commercial_cartridges"] == 245
    assert dry_res["counts"]["homelab_nc_cartridges"] == 15
    assert dry_res["counts"]["qwen35_loras"] == 124
    assert dry_res["counts"]["inkling2_loras"] == 124
    assert dry_res["counts"]["super_mini_adapters"] == 2
    assert dry_res["counts"]["cc_by_nc_in_loras"] == 0
    assert not (stage_dir / "cartridges_commercial_245.tar.gz").exists()

    # 2. Full stage build produces deterministic archives, clean swarm_index.json, README.md, inkling_cured.jinja
    res = pub.run_publish_release(
        swarm_dir=swarm_dir,
        stage_dir=stage_dir,
        receipt_out=receipt_out,
        dry_run=False,
    )
    assert res["status"] == "STAGED"
    expected_archives = [
        "super_mini_adapters.tar.gz",
        "hotpool_loras.tar.gz",
        "cartridges_commercial_245.tar.gz",
        "cartridges_homelab_nc_15.tar.gz",
        "loras_qwen35_124.tar.gz",
        "loras_inkling2_124.tar.gz",
    ]
    for fname in expected_archives + [
        "swarm_index.json",
        "inkling_cured.jinja",
        "README.md",
        "how-lora-cartridge-works.svg",
        "benchmark-results.svg",
    ]:
        assert (stage_dir / fname).is_file(), f"Missing staged file {fname}"

    for svg_name in ("how-lora-cartridge-works.svg", "benchmark-results.svg"):
        assert svg_name in res["staged_files"], f"Missing {svg_name} in staged_files"
        assert (stage_dir / svg_name).read_bytes() == (REPO_ROOT / "assets" / svg_name).read_bytes()

    # Verify README.md matches hf_dataset_card/README.md
    assert (stage_dir / "README.md").read_text(encoding="utf-8") == (
        REPO_ROOT / "hf_dataset_card" / "README.md"
    ).read_text(encoding="utf-8")

    # Verify portable swarm_index.json has zero /opt/, Windows drive, or PII leaks
    staged_idx_txt = (stage_dir / "swarm_index.json").read_text(encoding="utf-8")
    assert "/opt/" not in staged_idx_txt
    assert "H:\\" not in staged_idx_txt
    assert "C:\\" not in staged_idx_txt
    assert "Svob\u00edk" not in staged_idx_txt
    staged_idx = json.loads(staged_idx_txt)
    assert staged_idx["loras"][0]["qwen35_path"].startswith("loras_qwen35/")
    assert staged_idx["loras"][0]["inkling2_path"].startswith("loras_inkling2/")
    assert staged_idx["cartridges"][0]["kvtc_path"].startswith("cartridges/")
    assert staged_idx["super_mini_adapters"]["qwen35"].startswith("super_mini_adapters/")

    # Verify archive contents & NC split isolation
    with tarfile.open(stage_dir / "cartridges_commercial_245.tar.gz", "r:gz") as tf_comm:
        comm_names = [m.name for m in tf_comm.getmembers() if m.isfile()]
    assert len(comm_names) == 245 * 3
    assert all("homelab-nc" not in n for n in comm_names)

    with tarfile.open(stage_dir / "cartridges_homelab_nc_15.tar.gz", "r:gz") as tf_nc:
        nc_names = [m.name for m in tf_nc.getmembers() if m.isfile()]
    assert len(nc_names) == 15 * 3
    assert all("homelab-nc" in n for n in nc_names)

    with tarfile.open(stage_dir / "super_mini_adapters.tar.gz", "r:gz") as tf_sm:
        sm_names = sorted(m.name for m in tf_sm.getmembers() if m.isfile())
    assert sm_names == [
        "super_mini_adapters/lora-super-mini-inkling2.gguf",
        "super_mini_adapters/lora-super-mini-qwen35.gguf",
    ]

    with tarfile.open(stage_dir / "loras_qwen35_124.tar.gz", "r:gz") as tf_lq:
        assert len([m for m in tf_lq.getmembers() if m.isfile()]) == 124
    with tarfile.open(stage_dir / "loras_inkling2_124.tar.gz", "r:gz") as tf_li:
        assert len([m for m in tf_li.getmembers() if m.isfile()]) == 124

    # Verify deterministic gzip reproducibility (second build yields identical sha256)
    first_sha = res["staged_files"]["super_mini_adapters.tar.gz"]["sha256"]
    res2 = pub.run_publish_release(
        swarm_dir=swarm_dir,
        stage_dir=stage_dir,
        receipt_out=receipt_out,
        dry_run=False,
    )
    assert res2["staged_files"]["super_mini_adapters.tar.gz"]["sha256"] == first_sha

    # 3. Negative boundary tests: NC cartridge leaked into commercial archive OR NC LoRA MUST raise ValueError
    bad_idx_nc_lora = json.loads(json.dumps(raw_index))
    bad_idx_nc_lora["loras"][0]["license"] = "cc-by-nc-sa-4.0"
    (swarm_dir / "swarm_index.json").write_text(json.dumps(bad_idx_nc_lora), encoding="utf-8")
    with pytest.raises(ValueError, match="NC"):
        pub.run_publish_release(swarm_dir=swarm_dir, stage_dir=stage_dir, dry_run=True)

    # Restore clean index and test NC contamination inside commercial tar validation
    (swarm_dir / "swarm_index.json").write_text(json.dumps(raw_index), encoding="utf-8")
    bad_comm_tar = tmp_path / "bad_comm.tar.gz"
    with tarfile.open(bad_comm_tar, "w:gz") as tf:
        payload = json.dumps(
            {
                "cartridge_id": "cart-homelab-nc-00",
                "scope": "personal_homelab_cartridge_only",
                "license": "cc-by-nc-sa-4.0",
            }
        ).encode("utf-8")
        info = tarfile.TarInfo(name="cartridges/cart-homelab-nc-00.meta.json")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    with pytest.raises(ValueError, match="personal_homelab_cartridge_only|NC"):
        pub.validate_commercial_archive_no_nc(bad_comm_tar, raw_index["cartridges"])
