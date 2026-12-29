"""TDD tests for multimodal list content routing in SwarmGateway, AutoOrchestratorMiddleware, and Seppia vision CLI."""
from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from cartridge_forge.kvtc_codec import compress_kv_state, fit_kvtc_pca
from cartridge_forge.swarm_gateway import SwarmGateway
from cartridge_forge.vllm_orchestrator import (
    AutoOrchestratorMiddleware,
    LRUCompositeLoRAManager,
    extract_message_text_and_modality,
    extract_messages_text_and_modality,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _build_multimodal_test_gateway(
    *,
    transport: httpx.BaseTransport | None = None,
    register_kvtc: bool = True,
) -> SwarmGateway:
    cartridge_specs = [
        {
            "id": "cart-p15-crypto-pqc-standards-001",
            "pillar_id": 15,
            "pillar": "applied_crypto_pqc",
            "keywords": ["fips 203", "ml-kem", "ml-kem-768", "x25519", "pqc"],
            "anchor_summary": "NIST FIPS 203 ML-KEM-768 encapsulation key is 1184 bytes.",
        },
        {
            "id": "cart-p16-cloud-iac-k8s-001",
            "pillar_id": 16,
            "pillar": "cloud_iac_k8s",
            "keywords": ["terraform", "hcl", "hashicorp", "iam", "s3", "bucket"],
            "anchor_summary": "Terraform HCL AWS IAM role and S3 bucket policy.",
        },
        {
            "id": "cart-p18-hardware-rtl-eda-cad-001",
            "pillar_id": 18,
            "pillar": "hardware_rtl_eda_cad",
            "keywords": ["systemverilog", "rtl", "axi4", "fpga", "fifo"],
            "anchor_summary": "Synthesizable SystemVerilog RTL synchronous FIFO.",
        },
    ]
    lora_specs = [
        {
            "id": "lora-lang-cs",
            "family_id": 8,
            "family": "czech_inflection_morphology",
            "rank": 16,
            "keywords": ["czech", "cestina", "gramatika", "sklonovani"],
        },
        {
            "id": "lora-sec-applied-crypto-pqc",
            "family_id": 12,
            "family": "applied_crypto_pqc",
            "rank": 16,
            "keywords": ["fips 203", "ml-kem", "x25519mlkem768", "aes-gcm", "pqc"],
        },
        {
            "id": "lora-iac-terraform-rtl-codegen",
            "family_id": 11,
            "family": "iac_terraform_rtl_codegen",
            "rank": 16,
            "keywords": ["terraform", "hcl", "systemverilog", "rtl", "fpga"],
        },
    ]
    mgr = LRUCompositeLoRAManager(lora_specs=lora_specs, max_cpu_loras=16)
    orch = AutoOrchestratorMiddleware(
        lora_manager=mgr,
        cartridge_specs=cartridge_specs,
        lora_min_cosine=0.15,
        cartridge_margin_min=0.05,
        cartridge_baseline_floor=0.05,
    )
    gw = SwarmGateway(
        qwen_backend_url="http://127.0.0.1:8181",
        qwen4_backend_url="http://127.0.0.1:8181",
        inkling_backend_url="http://127.0.0.1:8081",
        orchestrator=orch,
        backend_engine="seppia",
        transport=transport,
    )
    if register_kvtc:
        rng = np.random.default_rng(42)
        cal_kv = rng.standard_normal((16, 16)).astype(np.float32)
        codec = fit_kvtc_pca(cal_kv, target_bits_per_dim=4.0)
        cart_kv = rng.standard_normal((4, 16)).astype(np.float32)
        kvtc_bytes = compress_kv_state(cart_kv, codec)
        for spec in cartridge_specs:
            gw.register_kvtc_cartridge(
                spec["id"],
                kvtc_bytes,
                codec,
                domain_anchor=spec["anchor_summary"],
            )
    return gw


def _make_mock_transport(captured: list[tuple[str, dict[str, Any]]]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if request.method == "GET" and url.endswith("/lora-adapters"):
            return httpx.Response(
                200,
                json={
                    "adapters": [
                        {"id": 0, "name": "lora-lang-cs"},
                        {"id": 1, "name": "lora-sec-applied-crypto-pqc"},
                        {"id": 2, "name": "lora-iac-terraform-rtl-codegen"},
                    ]
                },
            )
        if request.method == "POST" and url.endswith("/lora-adapters"):
            return httpx.Response(200, json={"status": "ok"})
        if request.method == "POST" and url.endswith("/v1/chat/completions"):
            body = json.loads(request.content.decode("utf-8"))
            captured.append((url, body))
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "model": body.get("model", "qwen4-35b-a3b"),
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "ML-KEM-768 key is 1184 bytes."},
                            "finish_reason": "stop",
                        }
                    ],
                },
            )
        return httpx.Response(404, json={"error": "not found"})

    return httpx.MockTransport(handler)


def test_m1_plain_str_regression_parity() -> None:
    captured: list[tuple[str, dict[str, Any]]] = []
    gw = _build_multimodal_test_gateway(transport=_make_mock_transport(captured))

    text, has_vis = extract_message_text_and_modality("Explain FIPS 203 ML-KEM-768")
    assert text == "Explain FIPS 203 ML-KEM-768"
    assert has_vis is False

    status, resp = gw.handle_chat_completions(
        {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "Explain FIPS 203 ML-KEM-768"}],
        }
    )
    assert status == 200
    assert len(captured) == 1
    forwarded = captured[0][1]
    fwd_content = forwarded["messages"][0]["content"]
    assert isinstance(fwd_content, str)
    assert fwd_content.startswith("[Cartridge Context]\n")
    assert "Explain FIPS 203 ML-KEM-768" in fwd_content
    assert resp["_swarm_meta"]["has_visual_input"] is False
    assert "cart-p15-crypto-pqc-standards-001" in resp["_swarm_meta"]["selected_cartridges"]


@pytest.mark.parametrize(
    "model_name",
    ["qwen4-35b-a3b", "qwen3.8-27b", "inkling-2-mini", "custom-generic-model"],
)
def test_m2_multimodal_list_clean_extraction_blocks_base64_pollution_and_preserves_image_url(
    model_name: str,
) -> None:
    captured: list[tuple[str, dict[str, Any]]] = []
    gw = _build_multimodal_test_gateway(transport=_make_mock_transport(captured))

    # Deliberately pack adversarial keywords into the base64 URL string to prove it is never routed on
    polluted_b64 = (
        "data:image/png;base64,"
        + ("terraform_hcl_systemverilog_rtl_fpga_axi4_ahoj_dobry_den_cestina_" * 12)
    )
    image_block = {"type": "image_url", "image_url": {"url": polluted_b64, "detail": "high"}}
    payload = {
        "model": model_name,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Explain FIPS 203 ML-KEM-768 and X25519MLKEM768"},
                    copy.deepcopy(image_block),
                ],
            }
        ],
    }

    routed_direct = gw.orchestrator.route_chat_request(copy.deepcopy(payload))
    assert routed_direct["orchestrator_meta"]["has_visual_input"] is True

    status, resp = gw.handle_chat_completions(payload)
    assert status == 200
    assert len(captured) == 1
    forwarded = captured[0][1]
    fwd_content = forwarded["messages"][0]["content"]

    assert isinstance(fwd_content, list)
    assert len(fwd_content) == 3
    assert fwd_content[0]["type"] == "text"
    assert fwd_content[0]["text"].startswith("[Cartridge Context]\n")
    assert fwd_content[0]["text"].endswith("[/Cartridge Context]\n\n")
    assert fwd_content[1] == {"type": "text", "text": "Explain FIPS 203 ML-KEM-768 and X25519MLKEM768"}
    assert fwd_content[2] == image_block

    meta = resp["_swarm_meta"]
    assert meta["has_visual_input"] is True
    assert meta["kvtc_decompressed"] is True
    assert "cart-p15-crypto-pqc-standards-001" in meta["selected_cartridges"]
    assert "cart-p16-cloud-iac-k8s-001" not in meta["selected_cartridges"]
    assert "cart-p18-hardware-rtl-eda-cad-001" not in meta["selected_cartridges"]
    assert "lora-iac-terraform-rtl-codegen" not in meta["selected_loras"]
    assert "lora-lang-cs" not in meta["selected_loras"]
    assert meta["czech_prompt_detected"] is False


def test_m3_image_only_multimodal_list_no_crash_and_zero_false_triggers() -> None:
    captured: list[tuple[str, dict[str, Any]]] = []
    gw = _build_multimodal_test_gateway(transport=_make_mock_transport(captured))

    image_block = {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64,iVBORw0KGgo_terraform_systemverilog_fips203_ahoj"},
    }
    messages = [{"role": "user", "content": [copy.deepcopy(image_block)]}]

    extracted, has_vis = extract_messages_text_and_modality(messages)
    assert extracted == ""
    assert has_vis is True

    routed_direct = gw.orchestrator.route_chat_request({"model": "qwen4-35b-a3b", "messages": copy.deepcopy(messages)})
    assert routed_direct["orchestrator_meta"]["has_visual_input"] is True
    assert routed_direct["orchestrator_meta"]["selected_cartridges"] == []
    assert routed_direct["orchestrator_meta"]["selected_loras"] == []

    status, resp = gw.handle_chat_completions({"model": "qwen4-35b-a3b", "messages": messages})
    assert status == 200
    assert len(captured) == 1
    fwd_content = captured[0][1]["messages"][0]["content"]
    assert isinstance(fwd_content, list)
    assert fwd_content == [image_block]
    assert resp["_swarm_meta"]["has_visual_input"] is True
    assert resp["_swarm_meta"]["selected_cartridges"] == []
    assert resp["_swarm_meta"]["selected_loras"] == []


def test_m4_multiturn_multimodal_list_idempotent_cartridge_context_and_apc_hit() -> None:
    captured: list[tuple[str, dict[str, Any]]] = []
    gw = _build_multimodal_test_gateway(transport=_make_mock_transport(captured))

    image_block = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    turn1_payload = {
        "model": "qwen4-35b-a3b",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Explain FIPS 203 ML-KEM-768"},
                    copy.deepcopy(image_block),
                ],
            }
        ],
    }
    status1, resp1 = gw.handle_chat_completions(turn1_payload)
    assert status1 == 200
    assert resp1["_swarm_meta"]["apc_hit"] is False
    turn1_fwd_user_content = copy.deepcopy(captured[0][1]["messages"][0]["content"])
    ctx_blocks_t1 = [
        b for b in turn1_fwd_user_content if isinstance(b, dict) and "[Cartridge Context]" in str(b.get("text", ""))
    ]
    assert len(ctx_blocks_t1) == 1

    # Turn 2 sends the already-injected multimodal list plus assistant + follow-up user turn
    turn2_payload = {
        "model": "qwen4-35b-a3b",
        "messages": [
            {"role": "user", "content": copy.deepcopy(turn1_fwd_user_content)},
            {"role": "assistant", "content": "ML-KEM-768 uses 1184-byte encapsulation keys."},
            {"role": "user", "content": "What about ML-KEM-1024?"},
        ],
    }
    status2, resp2 = gw.handle_chat_completions(turn2_payload)
    assert status2 == 200
    assert resp2["_swarm_meta"]["apc_hit"] is True
    assert resp2["_swarm_meta"]["has_visual_input"] is True

    turn2_fwd_user_content = captured[1][1]["messages"][0]["content"]
    ctx_blocks_t2 = [
        b for b in turn2_fwd_user_content if isinstance(b, dict) and "[Cartridge Context]" in str(b.get("text", ""))
    ]
    assert len(ctx_blocks_t2) == 1
    assert turn2_fwd_user_content == turn1_fwd_user_content
    assert image_block in turn2_fwd_user_content


def test_m5_inkling_ephemeral_swa_cartridge_on_multimodal_list() -> None:
    captured: list[tuple[str, dict[str, Any]]] = []
    gw = _build_multimodal_test_gateway(transport=_make_mock_transport(captured), register_kvtc=False)

    salient_lines = [
        "Cluster shard SHARD_EU_07 recorded replica checkpoint offset 19473.",
        "Security audit token C9F4-77A2 validated for primary ingest node.",
    ]
    filler_lines = [
        "Routine telemetry heartbeat check passed without incident across worker pool."
        for _ in range(40)
    ]
    long_text = "\n".join(salient_lines + filler_lines) + "\nQuestion: What are the values?"
    assert len(long_text) > 2400

    image_block = {"type": "image_url", "image_url": {"url": "data:image/png;base64,SWAIMAGE123"}}
    payload = {
        "model": "inkling-2-mini",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": long_text},
                    copy.deepcopy(image_block),
                ],
            }
        ],
    }

    status, resp = gw.handle_chat_completions(payload)
    assert status == 200
    assert resp["_swarm_meta"]["backend"] == "inkling"
    assert resp["_swarm_meta"]["has_visual_input"] is True
    assert resp["_swarm_meta"]["kvtc_decompressed"] is True

    forwarded = captured[0][1]
    user_msg = forwarded["messages"][resp["_swarm_meta"]["first_user_idx"]]
    assert user_msg["prompt_embeds"]["ephemeral_swa"] is True
    fwd_content = user_msg["content"]
    assert isinstance(fwd_content, list)
    assert image_block in fwd_content

    swa_blocks = [
        b
        for b in fwd_content
        if isinstance(b, dict) and "[Cartridge SWA Context]" in str(b.get("text", ""))
    ]
    assert len(swa_blocks) == 1
    assert "SHARD_EU_07" in swa_blocks[0]["text"]
    assert "19473" in swa_blocks[0]["text"]
    assert "[/Cartridge SWA Context]" in swa_blocks[0]["text"]

    # Idempotency check: re-running ephemeral SWA on already-injected multimodal list is a no-op
    assert gw._apply_ephemeral_swa_kvtc_cartridge(forwarded, resp["_swarm_meta"]["first_user_idx"]) is False


def _run_start_local_swarm_dry_run(model_path: Path, vision_mode: str | None = None) -> subprocess.CompletedProcess[str]:
    script = REPO_ROOT / "scripts" / "start_local_swarm.ps1"
    cmd = [
        "powershell.exe",
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(script),
        "-Model",
        "qwen4",
        "-BackendEngine",
        "seppia",
        "-ModelPath",
        str(model_path),
        "-DryRun",
    ]
    if vision_mode is not None:
        cmd.extend(["-VisionMode", vision_mode])
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        cwd=str(REPO_ROOT),
        timeout=30,
    )


def test_m6_start_local_swarm_vision_dynamic_presence_and_opt_out(tmp_path: Path) -> None:
    if sys.platform != "win32":
        pytest.skip("Windows PowerShell boot wrapper test")
    seppia_exe = REPO_ROOT / "runtime_engines" / "seppia-win-v085-sm86" / "seppia.exe"
    if not seppia_exe.exists():
        pytest.skip("seppia.exe not built in runtime_engines/seppia-win-v085-sm86")

    dummy_model = tmp_path / "Qwen4-Test.gguf"
    dummy_model.write_bytes(b"GGUF")

    # 1) Only .part file present -> must NOT match mmproj; omits --vision/--vision-path
    part_file = tmp_path / "mmproj-Q8_0.gguf.part"
    part_file.write_bytes(b"partial")
    proc_absent = _run_start_local_swarm_dry_run(dummy_model)
    assert proc_absent.returncode == 0, proc_absent.stderr
    assert "--vision " not in proc_absent.stdout
    assert "--vision-path" not in proc_absent.stdout
    assert "--quant kv=seal42,drafter=int4" in proc_absent.stdout
    assert "vision=auto" not in proc_absent.stdout

    # 2) mmproj-Q8_0.gguf present + default VisionMode=dynamic -> wires --vision dynamic --vision-path & vision=auto
    mmproj_q8 = tmp_path / "mmproj-Q8_0.gguf"
    mmproj_q8.write_bytes(b"GGUF")
    proc_dyn = _run_start_local_swarm_dry_run(dummy_model)
    assert proc_dyn.returncode == 0, proc_dyn.stderr
    assert "--vision dynamic" in proc_dyn.stdout
    assert "--vision-path" in proc_dyn.stdout
    assert str(mmproj_q8) in proc_dyn.stdout
    assert "--quant kv=seal42,drafter=int4,vision=auto" in proc_dyn.stdout

    # 3) mmproj-Q8_0.gguf present + VisionMode=off -> cleanly disables vision args
    proc_off = _run_start_local_swarm_dry_run(dummy_model, vision_mode="off")
    assert proc_off.returncode == 0, proc_off.stderr
    assert "--vision " not in proc_off.stdout
    assert "--vision-path" not in proc_off.stdout
    assert "--quant kv=seal42,drafter=int4" in proc_off.stdout
    assert "vision=auto" not in proc_off.stdout
