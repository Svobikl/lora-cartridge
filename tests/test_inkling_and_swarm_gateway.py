"""Tests for AD-7 / M3 & M4: Inkling Tool Cure & Dual Swarm Gateway."""

from __future__ import annotations

import asyncio
import copy
import json
from typing import Any

import httpx
import jinja2
import numpy as np
import pytest

from cartridge_forge.swarm_gateway import SwarmGateway
from cartridge_forge.inkling_tool_cure import (
    InklingCureError,
    build_inkling_jinja_patch,
    normalize_inkling_request,
    repair_inkling_tool_output,
)
from cartridge_forge.kvtc_codec import compress_kv_state, fit_kvtc_pca


SAMPLE_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from disk.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "max_lines": {"type": "integer"},
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    }
]


def _run_asgi(
    app: SwarmGateway,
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


class TestInklingRequestNormalizationM3:
    def test_converts_str_arguments_to_dict_fixes_names_and_clamps_effort_temp(self) -> None:
        raw_payload = {
            "model": "inkling-2-mini",
            "temperature": 1.0,
            "reasoning_effort": "high",
            "tools": SAMPLE_TOOLS,
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Read config.yaml"},
                {
                    "role": "assistant",
                    "name": "conflicting_agent_name",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_42",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": '{"path": "config.yaml", "max_lines": 50}',
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_42",
                    "content": "port: 8080",
                },
                {"role": "user", "content": "Now summarize."},
            ],
        }
        snapshot = copy.deepcopy(raw_payload)
        cured = normalize_inkling_request(raw_payload)

        # Caller input must never be mutated
        assert raw_payload == snapshot

        # Bug #1: string arguments -> dict mapping; assistant name conflict resolved; tool name populated
        assistant_msg = cured["messages"][2]
        assert assistant_msg.get("name") in (None, "read_file")
        tc_args = assistant_msg["tool_calls"][0]["function"]["arguments"]
        assert isinstance(tc_args, dict)
        assert tc_args == {"path": "config.yaml", "max_lines": 50}
        assert cured["messages"][3]["name"] == "read_file"

        # Bug #2: effort=0.2 ("low") and temp <= 0.2 + schema guidance
        assert cured["reasoning_effort"] == "low"
        assert cured["temperature"] <= 0.2
        assert "read_file" in cured["messages"][0]["content"]

    def test_repairs_inner_quotes_and_preserves_explicit_none_effort(self) -> None:
        payload = {
            "model": "inkling-2-mini",
            "reasoning_effort": "none",
            "tools": SAMPLE_TOOLS,
            "messages": [
                {"role": "user", "content": "Inspect"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": '{"path": "dir/"sub"/a.py"}',
                            },
                        }
                    ],
                },
            ],
        }
        cured = normalize_inkling_request(payload)
        assert cured["reasoning_effort"] == "none"
        assert cured["temperature"] == 0.15
        assert cured["messages"][0]["role"] == "system"
        assert cured["messages"][2]["tool_calls"][0]["function"]["arguments"] == {
            "path": 'dir/"sub"/a.py'
        }

    def test_rejects_unrecoverable_json_or_non_dict_arguments(self) -> None:
        bad_json_payload = {
            "model": "inkling-2-mini",
            "messages": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": "{not_valid_json"},
                        }
                    ],
                },
            ],
        }
        with pytest.raises(InklingCureError):
            normalize_inkling_request(bad_json_payload)

        non_dict_payload = {
            "model": "inkling-2-mini",
            "messages": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": '["a", "b"]'},
                        }
                    ],
                },
            ],
        }
        with pytest.raises(InklingCureError):
            normalize_inkling_request(non_dict_payload)


class TestInklingOutputRepairM3:
    def test_extracts_raw_content_invoke_tool_json_and_strips_leaked_tags(self) -> None:
        raw_resp = {
            "id": "chatcmpl-1",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": (
                            "<|message_model|><|content_invoke_tool_json|>"
                            '{"name": "read_file", "args": {"path": "src/app.py", "max_lines": 20, "extra_junk": true}}'
                            "<|end_message|><|content_model_end_sampling|>"
                        ),
                    },
                }
            ],
        }
        repaired = repair_inkling_tool_output(raw_resp, declared_tools=SAMPLE_TOOLS)
        choice = repaired["choices"][0]
        assert choice["finish_reason"] == "tool_calls"
        tcs = choice["message"]["tool_calls"]
        assert len(tcs) == 1
        assert tcs[0]["type"] == "function"
        assert tcs[0]["function"]["name"] == "read_file"
        parsed_args = json.loads(tcs[0]["function"]["arguments"])
        assert parsed_args == {"path": "src/app.py", "max_lines": 20}
        assert "<|message_model|>" not in choice["message"]["content"]
        assert "<|content_invoke_tool_json|>" not in choice["message"]["content"]
        assert "<|content_model_end_sampling|>" not in choice["message"]["content"]

    def test_rejects_missing_required_field_wrong_type_and_bad_json(self) -> None:
        missing_req = {
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": '<|content_invoke_tool_json|>{"name": "read_file", "args": {"max_lines": 10}}<|end_message|>',
                    },
                }
            ]
        }
        with pytest.raises(InklingCureError):
            repair_inkling_tool_output(missing_req, declared_tools=SAMPLE_TOOLS)

        wrong_type = {
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {
                                    "name": "read_file",
                                    "arguments": '{"path": "a.py", "max_lines": "twenty"}',
                                },
                            }
                        ],
                    },
                }
            ]
        }
        with pytest.raises(InklingCureError):
            repair_inkling_tool_output(wrong_type, declared_tools=SAMPLE_TOOLS)

        bad_json = {
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "<|content_invoke_tool_json|>{broken<|end_message|>",
                    },
                }
            ]
        }
        with pytest.raises(InklingCureError):
            repair_inkling_tool_output(bad_json, declared_tools=SAMPLE_TOOLS)


class TestInklingJinjaPatchM3:
    def test_preserves_inkling_markers_sets_effort_02_and_avoids_str_args_crash(self) -> None:
        raw_jinja = (
            "{%- set effort = reasoning_effort | default(0.9) -%}\n"
            "<|message_user|>{% if has_img %}<|content_image|>{% endif %}\n"
            "{%- for tc in tool_calls -%}"
            "{%- if tc.function.arguments is string -%}"
            '{{- raise_exception("tool call arguments must be a parsed object") -}}'
            "{%- endif -%}"
            "{{- tc.function.arguments | tojson -}}"
            "{%- endfor -%}"
        )
        patched = build_inkling_jinja_patch(raw_jinja)
        assert "<|message_user|>" in patched
        assert "<|content_image|>" in patched
        assert "0.9" not in patched
        assert "0.2" in patched
        assert "raise_exception" not in patched

        env = jinja2.Environment()
        tmpl = env.from_string(patched)
        rendered_dict = tmpl.render(
            has_img=False,
            tool_calls=[{"function": {"arguments": {"path": "x.py"}}}],
        )
        rendered_str = tmpl.render(
            has_img=False,
            tool_calls=[{"function": {"arguments": '{"path": "x.py"}'}}],
        )
        assert '"path"' in rendered_dict
        assert '"path"' in rendered_str

    def test_rejects_template_missing_inkling_markers(self) -> None:
        with pytest.raises(InklingCureError):
            build_inkling_jinja_patch("{{ messages[0].content }}")

    def test_build_inkling_jinja_patch_zero_think_guard(self) -> None:
        raw_jinja = (
            "{%- set effort = reasoning_effort | default(0.9) -%}\n"
            "<|message_user|>{% if has_img %}<|content_image|>{% endif %}"
            "{{ messages[0].content if messages is defined else '' }}<|end_message|>"
        )
        patched = build_inkling_jinja_patch(raw_jinja)
        tmpl = jinja2.Template(patched)

        rendered_none = tmpl.render(
            add_generation_prompt=True,
            reasoning_effort="none",
            has_img=False,
            messages=[{"role": "user", "content": "hi"}],
        )
        assert rendered_none.endswith(
            "<|message_model|><|content_thinking|><|end_message|><|message_model|><|content_text|>"
        )

        rendered_none_upper = tmpl.render(
            add_generation_prompt=True,
            reasoning_effort=" NONE ",
            has_img=False,
            messages=[{"role": "user", "content": "hi"}],
        )
        assert rendered_none_upper.endswith(
            "<|message_model|><|content_thinking|><|end_message|><|message_model|><|content_text|>"
        )

        rendered_low = tmpl.render(
            add_generation_prompt=True,
            reasoning_effort="low",
            has_img=False,
            messages=[{"role": "user", "content": "hi"}],
        )
        assert "<|message_model|><|content_thinking|><|end_message|><|message_model|><|content_text|>" not in rendered_low


class TestSwarmGatewayM4:
    def test_routes_inkling_8081_with_lora_adapters_kvtc_and_tool_cure(self) -> None:
        recorded_calls: list[tuple[str, str, Any]] = []

        def mock_handler(request: httpx.Request) -> httpx.Response:
            body_json = json.loads(request.content.decode("utf-8")) if request.content else None
            recorded_calls.append((request.method, str(request.url), body_json))

            if request.url.path == "/lora-adapters" and request.method == "GET":
                return httpx.Response(
                    200,
                    json=[
                        {"id": 0, "path": "/models/loras/home-assistant.gguf", "scale": 0.0},
                        {"id": 1, "path": "/models/loras/czech-law.gguf", "scale": 0.0},
                    ],
                )
            if request.url.path == "/lora-adapters" and request.method == "POST":
                return httpx.Response(200, json={"ok": True})
            if request.url.path == "/v1/chat/completions" and request.method == "POST":
                return httpx.Response(
                    200,
                    json={
                        "id": "chatcmpl-ink",
                        "choices": [
                            {
                                "index": 0,
                                "finish_reason": "stop",
                                "message": {
                                    "role": "assistant",
                                    "content": (
                                        "<|message_model|><|content_invoke_tool_json|>"
                                        '{"name": "read_file", "args": {"path": "automations.yaml"}}'
                                        "<|end_message|><|content_model_end_sampling|>"
                                    ),
                                },
                            }
                        ],
                    },
                )
            return httpx.Response(404, json={"error": "not found"})

        # Build a real KVTC-compressed cartridge and register it on the gateway
        rng = np.random.default_rng(7)
        cal_kv = rng.standard_normal((16, 16)).astype(np.float32)
        codec = fit_kvtc_pca(cal_kv, target_bits_per_dim=4.0)
        cart_kv = rng.standard_normal((4, 16)).astype(np.float32)
        kvtc_bytes = compress_kv_state(cart_kv, codec)

        gw = SwarmGateway(
            qwen_backend_url="http://127.0.0.1:8080",
            inkling_backend_url="http://127.0.0.1:8081",
            transport=httpx.MockTransport(mock_handler),
        )
        # Register KVTC compressed cartridge for all Pillar-8 (Home Assistant) cartridges
        for cid, centry in gw.orchestrator._cartridges.items():
            if int(centry["spec"].get("pillar_id", 0)) == 8:
                gw.register_kvtc_cartridge(cid, kvtc_bytes, codec, domain_anchor="home-assistant-zigbee")

        req_payload = {
            "model": "inkling-2-mini",
            "temperature": 1.0,
            "reasoning_effort": "high",
            "tools": SAMPLE_TOOLS,
            "messages": [
                {"role": "system", "content": "Home Assistant assistant."},
                {
                    "role": "user",
                    "content": "Create a Home Assistant Zigbee automation YAML using light.turn_on and ESPHome MQTT.",
                },
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c0",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": '{"path": "configuration.yaml"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "c0", "content": "default_config:"},
                {"role": "user", "content": "Now read automations.yaml"},
            ],
        }

        status, resp = gw.handle_chat_completions(req_payload)
        assert status == 200

        # Routed to :8081
        urls = [u for _, u, _ in recorded_calls]
        assert any(u.startswith("http://127.0.0.1:8081/lora-adapters") for u in urls)
        assert any(u == "http://127.0.0.1:8081/v1/chat/completions" for u in urls)

        # Verify POST /lora-adapters format
        post_lora = next(b for m, u, b in recorded_calls if m == "POST" and u.endswith("/lora-adapters"))
        assert isinstance(post_lora, list)
        assert all(set(item.keys()) == {"id", "scale"} for item in post_lora)
        assert any(item["scale"] > 0.0 for item in post_lora)

        # Verify forwarded /v1/chat/completions had Inkling Cure + prompt_embeds strictly at first_user_idx=1
        chat_body = next(b for m, u, b in recorded_calls if m == "POST" and u.endswith("/v1/chat/completions"))
        assert chat_body["reasoning_effort"] == "low"
        assert chat_body["temperature"] <= 0.2
        assert isinstance(chat_body["messages"][2]["tool_calls"][0]["function"]["arguments"], dict)
        assert "prompt_embeds" in chat_body["messages"][1]
        assert chat_body["messages"][1]["prompt_embeds"]["kvtc_decompressed"] is True
        assert "prompt_embeds" not in chat_body["messages"][-1]

        # Verify repaired output + _swarm_meta
        assert resp["choices"][0]["finish_reason"] == "tool_calls"
        assert resp["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "read_file"
        assert resp["_swarm_meta"]["backend"] == "inkling"
        assert resp["_swarm_meta"]["first_user_idx"] == 1
        assert resp["_swarm_meta"]["kvtc_decompressed"] is True
        assert resp["_swarm_meta"]["inkling_cured"] is True
        assert len(resp["_swarm_meta"]["active_lora_scales"]) >= 1

        # Second turn with same prefix must achieve 100% APC prefix hit
        req_turn2 = copy.deepcopy(req_payload)
        req_turn2["messages"].append({"role": "user", "content": "Verify final YAML."})
        status2, resp2 = gw.handle_chat_completions(req_turn2)
        assert status2 == 200
        assert resp2["_swarm_meta"]["apc_hit"] is True

    def test_routes_qwen38_8080_with_thinking_stop_guard_and_asgi_error_handling(self) -> None:
        def qwen_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/lora-adapters":
                return httpx.Response(200, json=[])
            body = json.loads(request.content.decode("utf-8"))
            assert "</tool_call>" in body["stop"]
            assert body["chat_template_kwargs"]["enable_thinking"] is True
            assert body["reasoning_effort"] != "xhigh"
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-qwen",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "Done."},
                        }
                    ],
                },
            )

        gw = SwarmGateway(transport=httpx.MockTransport(qwen_handler))
        payload = {
            "model": "qwen3.8-27b",
            "reasoning_effort": "xhigh",
            "messages": [{"role": "user", "content": "Explain § 42 Czech law."}],
        }
        status, headers, raw_body = _run_asgi(
            gw, "POST", "/v1/chat/completions", json.dumps(payload).encode("utf-8")
        )
        assert status == 200
        assert "application/json" in headers["content-type"]
        resp = json.loads(raw_body.decode("utf-8"))
        assert resp["_swarm_meta"]["backend"] == "qwen3.8"

        # Health & Models ASGI routes
        st_health, _, body_health = _run_asgi(gw, "GET", "/health")
        assert st_health == 200
        assert json.loads(body_health)["status"] == "ok"

        st_models, _, body_models = _run_asgi(gw, "GET", "/v1/models")
        assert st_models == 200
        model_ids = {m["id"] for m in json.loads(body_models)["data"]}
        assert {"qwen3.8-27b", "inkling-2-mini"}.issubset(model_ids)

        # Negative 400: malformed JSON body
        status_bad, _, _ = _run_asgi(gw, "POST", "/v1/chat/completions", b"{bad-json")
        assert status_bad == 400

        # Negative 400: disable_stop_guard=True
        status_guard, _, _ = _run_asgi(
            gw,
            "POST",
            "/v1/chat/completions",
            json.dumps(
                {
                    "model": "qwen3.8-27b",
                    "disable_stop_guard": True,
                    "messages": [{"role": "user", "content": "hi"}],
                }
            ).encode("utf-8"),
        )
        assert status_guard == 400

    def test_backend_timeout_fails_closed_with_502(self) -> None:
        def timeout_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("backend timed out", request=request)

        gw = SwarmGateway(transport=httpx.MockTransport(timeout_handler))
        status, resp = gw.handle_chat_completions(
            {
                "model": "inkling-2-mini",
                "messages": [{"role": "user", "content": "hi"}],
            }
        )
        assert status == 502
        assert resp["error"]["code"] == 502

    def test_lean_hotpool_lora_dedup_lazy_cartridge_lru_and_irrelevance_guard(self, tmp_path) -> None:
        lora_posts: list[Any] = []
        chat_calls = 0

        def lean_handler(request: httpx.Request) -> httpx.Response:
            nonlocal chat_calls
            if request.url.path == "/lora-adapters" and request.method == "GET":
                return httpx.Response(
                    200,
                    json=[
                        {"id": 0, "path": "/opt/loras/lora-agent-xml-json-function-calling.gguf", "scale": 0.0},
                        {"id": 1, "path": "/opt/loras/lora-swe-python-backend.gguf", "scale": 0.0},
                    ],
                )
            if request.url.path == "/lora-adapters" and request.method == "POST":
                lora_posts.append(json.loads(request.content.decode("utf-8")))
                return httpx.Response(200, json={"ok": True})
            if request.url.path == "/v1/chat/completions":
                chat_calls += 1
                # Simulate proper irrelevance abstention even when reasoning mentions the tool name
                return httpx.Response(
                    200,
                    json={
                        "id": "chatcmpl-irr",
                        "choices": [
                            {
                                "index": 0,
                                "finish_reason": "stop",
                                "message": {
                                    "role": "assistant",
                                    "reasoning_content": "Let me check read_file; it is not relevant to baking bread.",
                                    "content": "To bake sourdough bread, mix flour, water, salt, and starter.",
                                },
                            }
                        ],
                    },
                )
            return httpx.Response(404)

        gw = SwarmGateway(
            transport=httpx.MockTransport(lean_handler),
            default_lora_scale=0.4,
            cartridge_lru_capacity=2,
        )

        # Register 3 lazy disk-backed KVTC cartridges with LRU capacity=2
        rng = np.random.default_rng(19)
        codec = fit_kvtc_pca(rng.standard_normal((16, 16)).astype(np.float32), target_bits_per_dim=4.0)
        codec_path = tmp_path / "c.codec.npz"
        np.savez_compressed(
            codec_path,
            mean=codec["mean"],
            components=codec["components"],
            singular_values=codec["singular_values"],
            variances=codec["variances"],
            bit_allocation=codec["bit_allocation"],
            pc_bounds=codec["pc_bounds"],
            meta_ints=np.asarray([codec["input_dim"], codec["n_retained"]], dtype=np.int64),
            target_bits_per_dim=np.asarray([codec["target_bits_per_dim"]], dtype=np.float64),
        )
        for i in range(3):
            kp = tmp_path / f"c{i}.kvtc"
            kp.write_bytes(compress_kv_state(rng.standard_normal((4, 16)).astype(np.float32), codec))
            gw.register_kvtc_cartridge(f"lazy-{i}", domain_anchor=f"anchor-{i}", kvtc_path=kp, codec_path=codec_path)

        # Startup: zero decompressed cartridges in RAM
        assert len(gw._decompressed_cartridge_lru) == 0
        for i in range(3):
            gw._get_decompressed_cartridge_bf16(f"lazy-{i}")
        # LRU capacity=2 strictly enforced
        assert len(gw._decompressed_cartridge_lru) == 2
        assert "lazy-0" not in gw._decompressed_cartridge_lru

        # Two consecutive tool-bearing requests with identical active LoRAs:
        # 1) Must boost lora-agent-xml-json-function-calling (id=0, scale>0; id=1, scale=0)
        # 2) Must NOT trigger false Plan-and-Halt retry on irrelevance abstention (chat_calls == 1)
        # 3) Second turn with identical active LoRA must skip redundant POST /lora-adapters!
        req = {
            "model": "inkling-2-mini",
            "tools": SAMPLE_TOOLS,
            "max_tokens": 180,
            "messages": [{"role": "user", "content": "How do I bake sourdough bread?"}],
        }
        st1, r1 = gw.handle_chat_completions(req)
        assert st1 == 200
        assert chat_calls == 1
        assert not r1["choices"][0]["message"].get("tool_calls")
        assert len(lora_posts) == 1
        assert lora_posts[0][0]["scale"] > 0.0
        assert lora_posts[0][1]["scale"] == 0.0

        st2, _ = gw.handle_chat_completions(req)
        assert st2 == 200
        assert len(lora_posts) == 1
        assert gw.lora_hotswap_skipped == 1

    def test_parallel_tools_strip_single_tool_call_stop_while_free_chat_keeps_it(self) -> None:
        forwarded_bodies: list[dict[str, Any]] = []

        def capture_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/lora-adapters":
                return httpx.Response(200, json=[])
            body = json.loads(request.content.decode("utf-8"))
            forwarded_bodies.append(body)
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-par",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a.py"}'}},
                                    {"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "b.py"}'}},
                                ],
                            },
                        }
                    ],
                },
            )

        gw = SwarmGateway(transport=httpx.MockTransport(capture_handler))
        st_tool, resp_tool = gw.handle_chat_completions(
            {
                "model": "qwen3.8-27b",
                "tools": SAMPLE_TOOLS,
                "messages": [{"role": "user", "content": "Read both a.py and b.py in parallel."}],
            }
        )
        assert st_tool == 200
        assert len(resp_tool["choices"][0]["message"]["tool_calls"]) == 2
        assert "</tool_call>" not in (forwarded_bodies[-1].get("stop") or [])

        st_chat, _ = gw.handle_chat_completions(
            {
                "model": "qwen3.8-27b",
                "messages": [{"role": "user", "content": "Say hello."}],
            }
        )
        assert st_chat == 200
        assert "</tool_call>" in forwarded_bodies[-1]["stop"]

    def test_bool_temperature_effort_boundaries_and_word_boundary_tool_match(self) -> None:
        from cartridge_forge.inkling_tool_cure import _is_lower_effort

        assert _is_lower_effort(0.0) is True
        assert _is_lower_effort(0.2) is True
        assert _is_lower_effort(-0.01) is False
        assert _is_lower_effort(0.2001) is False
        assert _is_lower_effort(True) is False

        with pytest.raises(InklingCureError):
            normalize_inkling_request(
                {
                    "model": "inkling-2-mini",
                    "temperature": True,
                    "tools": SAMPLE_TOOLS,
                    "messages": [{"role": "user", "content": "hi"}],
                }
            )

        # Short tool name `get` must NOT false-match inside English word `target:`
        short_tools = [{"type": "function", "function": {"name": "get", "parameters": {"type": "object"}}}]
        rec = SwarmGateway._build_recovery_request(
            routed={"messages": [{"role": "user", "content": "hi"}]},
            resp_json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "Summary of target:"},
                    }
                ]
            },
            declared_tools=short_tools,
            target_backend="inkling",
        )
        assert rec is None

    def test_ephemeral_swa_kvtc_cartridge_distills_long_context(self) -> None:
        gw = SwarmGateway()
        salient_lines = [
            "Cluster shard SHARD_EU_07 recorded replica checkpoint offset 19473.",
            "Security audit token C9F4-77A2 validated for primary ingest node.",
        ]
        filler_lines = [
            "Routine telemetry heartbeat check passed without incident across worker pool."
            for _ in range(40)
        ]
        long_prompt = "\n".join(salient_lines + filler_lines) + "\nQuestion: What are the values?"
        assert len(long_prompt) > 2600

        payload = {
            "model": "inkling-2-mini",
            "messages": [{"role": "user", "content": long_prompt}],
        }
        target_backend, _, routed, meta, kvtc_decompressed = gw._prepare_routed_request(payload)
        assert target_backend == "inkling"
        assert kvtc_decompressed is True

        first_user_idx = meta["first_user_idx"]
        user_msg = routed["messages"][first_user_idx]
        content_out = user_msg["content"]
        assert "[Cartridge SWA Context]" in content_out
        assert "[/Cartridge SWA Context]" in content_out
        swa_idx = content_out.index("[Cartridge SWA Context]")
        swa_end_idx = content_out.index("[/Cartridge SWA Context]")
        q_idx = content_out.index("\nQuestion:")
        assert swa_idx < swa_end_idx < q_idx
        assert content_out[swa_end_idx:].startswith("[/Cartridge SWA Context]\n\nQuestion:")
        swa_slice = content_out[swa_idx:swa_end_idx]
        assert "SHARD_EU_07" in swa_slice
        assert "19473" in swa_slice
        assert "C9F4-77A2" in swa_slice

        prompt_embeds = user_msg["prompt_embeds"]
        assert prompt_embeds["kvtc_decompressed"] is True
        assert prompt_embeds["ephemeral_swa"] is True
