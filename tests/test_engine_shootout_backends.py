"""RED-to-GREEN tests for AD-32: 5-Engine Matrix, StrataBackendPlugin & SwarmGateway routing."""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from typing import Any

import httpx
import pytest

from cartridge_forge.installer import detect_hardware_profile


def _run_asgi(
    app: Any,
    method: str,
    path: str,
    body: bytes = b"",
) -> tuple[int, dict[str, str], bytes]:
    scope: dict[str, Any] = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode("ascii")),
        ],
    }
    sent_chunks: list[dict[str, Any]] = []
    body_sent = False

    async def receive() -> dict[str, Any]:
        nonlocal body_sent
        if not body_sent:
            body_sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        sent_chunks.append(message)

    asyncio.run(app(scope, receive, send))
    start = next(m for m in sent_chunks if m["type"] == "http.response.start")
    headers = {k.decode("latin1").lower(): v.decode("latin1") for k, v in start.get("headers", [])}
    resp_body = b"".join(m.get("body", b"") for m in sent_chunks if m["type"] == "http.response.body")
    return int(start["status"]), headers, resp_body


def test_strata_plugin_registry_urls_capabilities_and_lora_guard() -> None:
    from cartridge_forge.backends import (
        BackendPluginError,
        InferenceBackendPlugin,
        StrataBackendPlugin,
        get_backend_plugin,
    )

    plugin = get_backend_plugin("strata")
    assert isinstance(plugin, InferenceBackendPlugin)
    assert isinstance(plugin, StrataBackendPlugin)
    assert plugin.is_external_only is True
    assert plugin.supports_runtime_lora is True
    assert plugin.chat_url == "http://127.0.0.1:8080/v1/chat/completions"
    assert plugin.health_url == "http://127.0.0.1:8080/health"

    caps = plugin.capabilities()
    assert caps["name"] == "strata"
    assert caps["openai_compatible"] is True
    assert caps["supports_runtime_lora"] is True
    assert caps["chat_url"] == "http://127.0.0.1:8080/v1/chat/completions"
    assert caps["health_url"] == "http://127.0.0.1:8080/health"
    assert caps["lora_endpoint"] == "/lora-adapters"

    applied_default = plugin.set_lora_adapters([{"id": 0, "scale": 0.25}])
    assert applied_default["applied"] is True
    assert applied_default["updates"] == [{"id": 0, "scale": 0.25}]

    # Safe no-op when runtime LoRA is explicitly disabled (stock upstream Strata)
    nolo_plugin = get_backend_plugin("strata", supports_runtime_lora=False)
    assert nolo_plugin.supports_runtime_lora is False
    assert nolo_plugin.capabilities()["lora_endpoint"] is None
    noop_res = nolo_plugin.set_lora_adapters([{"id": 0, "scale": 0.25}])
    assert noop_res["applied"] is False
    assert noop_res["skipped"] is True
    assert noop_res["updates"] == []

    # Explicit capability error when requested strictly on supports_runtime_lora=False
    with pytest.raises(BackendPluginError):
        nolo_plugin.set_lora_adapters([{"id": 0, "scale": 0.25}], raise_on_unsupported=True)

    # Configurable supports_runtime_lora=True
    lora_plugin = get_backend_plugin(
        "strata",
        base_url="http://127.0.0.1:9090/",
        supports_runtime_lora=True,
    )
    assert lora_plugin.supports_runtime_lora is True
    assert lora_plugin.chat_url == "http://127.0.0.1:9090/v1/chat/completions"
    assert lora_plugin.health_url == "http://127.0.0.1:9090/health"
    assert lora_plugin.capabilities()["supports_runtime_lora"] is True
    applied = lora_plugin.set_lora_adapters([{"id": 1, "scale": 0.35}])
    assert applied["applied"] is True
    assert applied["updates"] == [{"id": 1, "scale": 0.35}]

    hw_sm86 = detect_hardware_profile(
        os_name="windows",
        machine="AMD64",
        cpu_flags=["avx", "f16c", "avx2", "fma"],
        gpu_name="NVIDIA Ampere SM86",
        gpu_compute_cap="8.6",
        vram_gb=20.0,
        probe_nvidia=False,
    )
    spec = plugin.build_launch_spec(
        hw_sm86,
        "qwen4-35b-a3b",
        port=8085,
        lora_paths=["swarm/loras_qwen4_35b_a3b/lora-code-polyglot-systems.gguf", "swarm/loras_qwen4_35b_a3b/lora-lang-cs.gguf"],
    )
    assert spec["backend"] == "strata"
    assert spec["chat_url"] == "http://127.0.0.1:8085/v1/chat/completions"
    assert spec["health_url"] == "http://127.0.0.1:8085/health"
    assert spec["supports_runtime_lora"] is True
    assert "--lora-scaled" in spec["args"]
    scaled_idx = spec["args"].index("--lora-scaled")
    assert spec["args"][scaled_idx + 1] == (
        "swarm/loras_qwen4_35b_a3b/lora-code-polyglot-systems.gguf:0.0,"
        "swarm/loras_qwen4_35b_a3b/lora-lang-cs.gguf:0.0"
    )
    with pytest.raises(BackendPluginError):
        plugin.build_launch_spec(hw_sm86, "qwen4-35b-a3b", quantization="nvfp4")

    # Prefix-anchor injection & fail-closed missing user message
    req = plugin.prepare_request(
        {
            "model": "qwen4-35b-a3b",
            "messages": [
                {"role": "system", "content": "Sys"},
                {"role": "user", "content": "Hello"},
            ],
        },
        cartridge_context="Domain context",
    )
    assert "[Cartridge Context]" in req["messages"][1]["content"]
    assert req["plugin_meta"]["backend"] == "strata"
    with pytest.raises(BackendPluginError):
        plugin.prepare_request({"model": "qwen4-35b-a3b", "messages": [{"role": "system", "content": "Sys"}]})


def test_existing_plugins_llama_cpp_and_vllm_no_regression() -> None:
    from cartridge_forge.backends import (
        LlamaCppBackendPlugin,
        VLLMBackendPlugin,
        get_backend_plugin,
        list_backend_plugins,
    )

    assert list_backend_plugins() == ("llama.cpp", "vllm", "tensorrt-llm", "mlx")
    assert isinstance(get_backend_plugin("llama-cpp"), LlamaCppBackendPlugin)
    assert isinstance(get_backend_plugin("llama.cpp"), LlamaCppBackendPlugin)
    assert isinstance(get_backend_plugin("vllm"), VLLMBackendPlugin)


def test_swarm_gateway_backend_engine_and_qwen4_url_routing() -> None:
    from cartridge_forge.swarm_gateway import SwarmGateway

    seen_requests: list[tuple[str, str]] = []

    def mock_handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append((str(request.url), request.method))
        if request.url.path == "/lora-adapters" and request.method == "GET":
            return httpx.Response(
                200,
                json=[
                    {"id": 0, "path": "swarm/super_mini_adapters/lora-super-mini-qwen4-35b-a3b.gguf", "scale": 0.0},
                    {"id": 1, "path": "swarm/loras_qwen4_35b_a3b/lora-code-polyglot-systems.gguf", "scale": 0.0},
                ],
            )
        if request.url.path == "/lora-adapters" and request.method == "POST":
            payload = json.loads(request.content.decode("utf-8"))
            assert isinstance(payload, list)
            return httpx.Response(200, json=payload)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-strata",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "Strata OK"},
                    }
                ],
            },
        )

    gw = SwarmGateway(
        qwen_backend_url="http://127.0.0.1:8080",
        qwen4_backend_url="http://127.0.0.1:8082",
        inkling_backend_url="http://127.0.0.1:8081",
        backend_engine="strata",
        transport=httpx.MockTransport(mock_handler),
    )
    assert gw.backend_engine == "strata"
    assert gw.supports_runtime_lora is True
    assert gw._select_backend("qwen4-35b-a3b") == ("qwen4", "http://127.0.0.1:8082")
    assert gw._select_backend("Qwen4-35B-A3B") == ("qwen4", "http://127.0.0.1:8082")
    assert gw._select_backend("qwen3.8-27b") == ("qwen3.8", "http://127.0.0.1:8080")
    assert gw._select_backend("inkling-2-mini") == ("inkling", "http://127.0.0.1:8081")

    status, resp = gw.handle_chat_completions(
        {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "Say ok"}],
        }
    )
    assert status == 200
    assert resp["_swarm_meta"]["backend"] == "qwen4"
    assert resp["_swarm_meta"]["backend_url"] == "http://127.0.0.1:8082"
    assert resp["_swarm_meta"]["backend_engine"] == "strata"
    assert resp["_swarm_meta"]["supports_runtime_lora"] is True
    assert seen_requests == [
        ("http://127.0.0.1:8082/lora-adapters", "GET"),
        ("http://127.0.0.1:8082/lora-adapters", "POST"),
        ("http://127.0.0.1:8082/v1/chat/completions", "POST"),
    ]

    # Repeated identical LoRA turn hits AD-37 LoRA scale cache (skips POST /lora-adapters!)
    status2, _ = gw.handle_chat_completions(
        {
            "model": "qwen4-35b-a3b",
            "messages": [{"role": "user", "content": "Say ok again"}],
        }
    )
    assert status2 == 200
    assert seen_requests[-2:] == [
        ("http://127.0.0.1:8082/lora-adapters", "GET"),
        ("http://127.0.0.1:8082/v1/chat/completions", "POST"),
    ]

    # /health reports qwen4_backend_url, backend_engine, supports_runtime_lora
    st_h, _, raw_h = _run_asgi(gw, "GET", "/health")
    assert st_h == 200
    health = json.loads(raw_h.decode("utf-8"))
    assert health["qwen4_backend_url"] == "http://127.0.0.1:8082"
    assert health["backend_engine"] == "strata"
    assert health["supports_runtime_lora"] is True

    # Default gateway remains llama-cpp with runtime LoRA enabled
    gw_default = SwarmGateway()
    assert gw_default.backend_engine == "llama-cpp"
    assert gw_default.supports_runtime_lora is True
    assert gw_default.qwen4_backend_url == gw_default.qwen_backend_url

    # Negative: incompatible/unknown engine rejected
    with pytest.raises(ValueError):
        SwarmGateway(backend_engine="basalt")


def test_cli_serve_gateway_accepts_backend_engine_and_qwen4_url(tmp_path: Path) -> None:
    from cartridge_forge.cli import _build_parser, _create_gateway_http_server

    parser = _build_parser()
    args_default = parser.parse_args(["serve-gateway", "--swarm-index", "idx.json"])
    assert args_default.backend_engine == "llama-cpp"
    assert args_default.qwen4_url is None

    for engine in ("llama-cpp", "vllm", "strata", "sglang"):
        args = parser.parse_args(
            [
                "serve-gateway",
                "--swarm-index",
                "idx.json",
                "--backend-engine",
                engine,
                "--qwen4-url",
                "http://127.0.0.1:8082",
            ]
        )
        assert args.backend_engine == engine
        assert args.qwen4_url == "http://127.0.0.1:8082"

    with pytest.raises(SystemExit):
        parser.parse_args(
            ["serve-gateway", "--swarm-index", "idx.json", "--backend-engine", "basalt"]
        )

    idx_path = tmp_path / "swarm_index.json"
    idx_path.write_text(
        json.dumps({"commercial_only": True, "loras": [], "cartridges": []}),
        encoding="utf-8",
    )
    server = _create_gateway_http_server(
        swarm_index_path=idx_path,
        host="127.0.0.1",
        port=0,
        qwen_url="http://127.0.0.1:8080",
        inkling_url="http://127.0.0.1:8081",
        qwen4_url="http://127.0.0.1:8082",
        backend_engine="strata",
    )
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        port = int(server.server_address[1])
        r = httpx.get(f"http://127.0.0.1:{port}/health", timeout=5.0)
        assert r.status_code == 200
        body = r.json()
        assert body["backend_engine"] == "strata"
        assert body["qwen4_backend_url"] == "http://127.0.0.1:8082"
        assert body["supports_runtime_lora"] is True
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=2.0)


def test_engine_compatibility_matrix_and_schema_validation() -> None:
    from cartridge_forge.backends import (
        BackendPluginError,
        get_engine_compatibility_matrix,
        resolve_engine_compatibility,
        validate_engine_compatibility_matrix,
    )

    matrix = get_engine_compatibility_matrix()
    validated = validate_engine_compatibility_matrix(matrix)

    assert validated["llama.cpp"]["status"] == "COMPATIBLE"
    assert validated["llama.cpp"]["runnable"] is True
    assert validated["strata"]["status"] == "COMPATIBLE"
    assert validated["strata"]["runnable"] is True
    assert validated["strata"]["supports_runtime_lora"] is True
    assert validated["vllm"]["status"] == "COMPATIBLE_WSL2"
    assert validated["vllm"]["runnable"] is True

    for blocked in ("wez-engine", "pickle-engine", "basalt"):
        assert validated[blocked]["status"] == "INCOMPATIBLE_SM86"
        assert validated[blocked]["runnable"] is False
        reason = validated[blocked]["blocked_reason"].lower()
        assert "sm_120" in reason or "nvfp4" in reason

    assert resolve_engine_compatibility("llama-cpp")["status"] == "COMPATIBLE"
    assert resolve_engine_compatibility("basalt")["status"] == "INCOMPATIBLE_SM86"

    with pytest.raises(BackendPluginError):
        resolve_engine_compatibility("nonexistent-engine-99")

    # Negative schema checks
    with pytest.raises(BackendPluginError):
        validate_engine_compatibility_matrix({})
    with pytest.raises(BackendPluginError):
        validate_engine_compatibility_matrix(
            {"basalt": {"status": "INCOMPATIBLE_SM86", "runnable": True, "supports_runtime_lora": False, "blocked_reason": "sm_120a"}}
        )
    with pytest.raises(BackendPluginError):
        validate_engine_compatibility_matrix(
            {"strata": {"status": "COMPATIBLE_NO_LORA_YET", "runnable": True, "supports_runtime_lora": True}}
        )
    with pytest.raises(BackendPluginError):
        validate_engine_compatibility_matrix(
            {"basalt": {"status": "INCOMPATIBLE_SM86", "runnable": False, "supports_runtime_lora": False}}
        )


def test_ad38_winner_gate_and_fail_closed_fallback() -> None:
    from cartridge_forge.backends.strata_plugin import evaluate_ad38_winner_gate

    win = evaluate_ad38_winner_gate(
        llama_decode_tps=56.46,
        strata_decode_tps=167.22,
        strata_vram_peak_mib=19323,
        lora_parity_verified=True,
        min_gain_pct=10.0,
        max_vram_mib=19550,
    )
    assert win["winner_engine"] == "strata"
    assert win["gain_pct"] > 190.0
    assert win["fallback_triggered"] is False

    # Fail-closed M4: missing LoRA parity -> keep llama-cpp default
    fb_lora = evaluate_ad38_winner_gate(
        llama_decode_tps=56.46,
        strata_decode_tps=167.22,
        strata_vram_peak_mib=19323,
        lora_parity_verified=False,
    )
    assert fb_lora["winner_engine"] == "llama-cpp"
    assert fb_lora["fallback_triggered"] is True
    assert fb_lora["reason"] == "missing_lora_parity"

    # Fail-closed M4: VRAM spill above ceiling -> keep llama-cpp default
    fb_vram = evaluate_ad38_winner_gate(
        llama_decode_tps=56.46,
        strata_decode_tps=167.22,
        strata_vram_peak_mib=19900,
        lora_parity_verified=True,
        max_vram_mib=19550,
    )
    assert fb_vram["winner_engine"] == "llama-cpp"
    assert fb_vram["fallback_triggered"] is True
    assert fb_vram["reason"] == "strata_vram_exceeded_ceiling"

    # Below 10% gain threshold -> keep llama-cpp default
    fb_gain = evaluate_ad38_winner_gate(
        llama_decode_tps=65.0,
        strata_decode_tps=68.0,
        strata_vram_peak_mib=19000,
        lora_parity_verified=True,
        min_gain_pct=10.0,
    )
    assert fb_gain["winner_engine"] == "llama-cpp"
    assert fb_gain["fallback_triggered"] is False
    assert fb_gain["reason"] == "gain_below_threshold"

