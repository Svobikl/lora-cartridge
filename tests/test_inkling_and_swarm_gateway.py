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

        # Bug #2: explicit reasoning_effort="high" preserved, temp <= 0.2 + schema guidance
        assert cured["reasoning_effort"] == "high"
        assert cured["temperature"] <= 0.2
        assert "read_file" in cured["messages"][0]["content"]

        # Omitted reasoning_effort still safely defaults to "low"
        omitted_payload = copy.deepcopy(raw_payload)
        omitted_payload.pop("reasoning_effort", None)
        omitted_cured = normalize_inkling_request(omitted_payload)
        assert omitted_cured["reasoning_effort"] == "low"
        assert omitted_cured["chat_template_kwargs"]["reasoning_effort"] == "low"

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

        # Verify forwarded /v1/chat/completions preserved explicit effort="high" + Inkling Cure + prompt_embeds strictly at first_user_idx=1
        chat_body = next(b for m, u, b in recorded_calls if m == "POST" and u.endswith("/v1/chat/completions"))
        assert chat_body["reasoning_effort"] == "high"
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
            assert body["reasoning_effort"] == "xhigh"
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


class TestUltraTerminalsHotpoolAndRoutingM3:
    def test_centralized_hotpool_and_keywords_contract(self) -> None:
        import sys
        from pathlib import Path

        from cartridge_forge.swarm_gateway import (
            HOTPOOL_LORA_IDS,
            SCIENCE_ROUTING_KEYWORDS,
            ULTRATERMINALS_ROUTING_KEYWORDS,
        )

        repo_root = Path(__file__).resolve().parents[1]
        scripts_dir = str(repo_root / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)

        import benchmark_runtime
        import orchestrate_ab_benchmarks
        import publish_release

        assert len(HOTPOOL_LORA_IDS) == 15
        assert len(HOTPOOL_LORA_IDS) <= 16
        assert len(set(HOTPOOL_LORA_IDS)) == 15
        assert "lora-terminal-ultraterminals-agent" in HOTPOOL_LORA_IDS
        for sci_lid in (
            "lora-sci-terminal-agent",
            "lora-sci-algo-vectorize",
            "lora-sci-stem-reasoning",
            "lora-sci-lean4-formal",
            "lora-sci-bio-chem",
        ):
            assert sci_lid in HOTPOOL_LORA_IDS
        assert SCIENCE_ROUTING_KEYWORDS == (
            "scipy",
            "pysam",
            "samtools",
            "bcftools",
            "astropy",
            "rdkit",
            "scanpy",
            "lean",
            "mathlib",
            "gdal",
            "xarray",
            "Rscript",
        )
        assert ULTRATERMINALS_ROUTING_KEYWORDS == (
            "terminal",
            "bash",
            "docker",
            "cli",
            "shell",
            "permissions",
            "debug",
            "filesystem",
            "harbor",
            "script",
            "patch",
            "fix",
        )
        assert benchmark_runtime.HOTPOOL_LORA_IDS is HOTPOOL_LORA_IDS
        assert orchestrate_ab_benchmarks.HOTPOOL_LORA_IDS is HOTPOOL_LORA_IDS
        assert publish_release.HOTPOOL_LORA_IDS is HOTPOOL_LORA_IDS

    def test_ultraterminals_routing_boost_and_pre_ut_fallback(self, tmp_path) -> None:
        from cartridge_forge.swarm_gateway import HOTPOOL_LORA_IDS
        from cartridge_forge.swarm_trainer import load_swarm_gateway_from_index

        def _build_gateway(include_ut: bool) -> SwarmGateway:
            swarm_dir = tmp_path / ("post_ut" if include_ut else "pre_ut")
            (swarm_dir / "cartridges").mkdir(parents=True, exist_ok=True)
            lora_ids = [
                lid for lid in HOTPOOL_LORA_IDS
                if include_ut or lid != "lora-terminal-ultraterminals-agent"
            ]
            loras_json = [
                {
                    "id": lid,
                    "family_id": (idx % 9) + 1,
                    "family": "terminal_agent" if lid == "lora-terminal-ultraterminals-agent" else "agentic_tool_use",
                    "rank": 16,
                    "keywords": (
                        ["terminal", "bash", "docker", "cli", "shell", "permissions", "filesystem"]
                        if lid == "lora-terminal-ultraterminals-agent"
                        else ["tool_call", "function calling"]
                    ),
                    "qwen35_path": f"loras_qwen35/{lid}.gguf",
                    "inkling2_path": f"loras_inkling2/{lid}.gguf",
                }
                for idx, lid in enumerate(lora_ids)
            ]
            idx_path = swarm_dir / "swarm_index.json"
            idx_path.write_text(
                json.dumps(
                    {
                        "schema_version": "5.0.0",
                        "commercial_only": True,
                        "loras": loras_json,
                        "cartridges": [],
                    }
                ),
                encoding="utf-8",
            )

            mounted_adapters = [
                {"id": 0, "path": "/opt/super/lora-super-mini-qwen35.gguf", "scale": 0.0}
            ] + [
                {"id": i + 1, "path": f"/opt/loras/{lid}.gguf", "scale": 0.0}
                for i, lid in enumerate(HOTPOOL_LORA_IDS)
            ]

            def handler(request: httpx.Request) -> httpx.Response:
                if request.url.path == "/lora-adapters" and request.method == "GET":
                    return httpx.Response(200, json=mounted_adapters)
                if request.url.path == "/lora-adapters" and request.method == "POST":
                    return httpx.Response(200, json={"ok": True})
                if request.url.path == "/v1/chat/completions":
                    return httpx.Response(
                        200,
                        json={
                            "id": "chatcmpl-ut",
                            "choices": [
                                {
                                    "index": 0,
                                    "finish_reason": "stop",
                                    "message": {"role": "assistant", "content": "Done."},
                                }
                            ],
                        },
                    )
                return httpx.Response(404)

            return load_swarm_gateway_from_index(
                idx_path,
                transport=httpx.MockTransport(handler),
                default_lora_scale=0.35,
            )

        gw_post = _build_gateway(include_ut=True)
        st, resp = gw_post.handle_chat_completions(
            {
                "model": "qwen3.8-27b",
                "tools": SAMPLE_TOOLS,
                "messages": [
                    {
                        "role": "user",
                        "content": "Fix permissions in the Docker container filesystem using a bash script.",
                    }
                ],
            }
        )
        assert st == 200
        meta = resp["_swarm_meta"]
        assert "lora-terminal-ultraterminals-agent" in meta["selected_loras"]
        assert "lora-agent-xml-json-function-calling" in meta["selected_loras"]
        active_map = {item["lora_id"]: item["scale"] for item in meta["active_lora_scales"]}
        assert active_map.get("lora-terminal-ultraterminals-agent", 0.0) > 0.0
        assert active_map.get("lora-super-mini-qwen35", 0.0) > 0.0

        # Non-terminal & substring-only prompts must NOT spuriously boost UltraTerminals
        _, _, _, meta_non_ut, _ = gw_post._prepare_routed_request(
            {
                "model": "qwen3.8-27b",
                "messages": [{"role": "user", "content": "Explain client prefix dispatch rules."}],
            }
        )
        assert "lora-terminal-ultraterminals-agent" not in meta_non_ut["selected_loras"]

        # Pre-UltraTerminals 124-LoRA index skips boost gracefully without error
        gw_pre = _build_gateway(include_ut=False)
        st_pre, resp_pre = gw_pre.handle_chat_completions(
            {
                "model": "qwen3.8-27b",
                "messages": [
                    {
                        "role": "user",
                        "content": "Debug the Docker bash shell script.",
                    }
                ],
            }
        )
        assert st_pre == 200
        assert "lora-terminal-ultraterminals-agent" not in resp_pre["_swarm_meta"]["selected_loras"]

    def test_scripts_hotpool_9_vs_10_publish_gte_124_and_privacy(self, tmp_path) -> None:
        import sys
        import tarfile
        from pathlib import Path

        repo_root = Path(__file__).resolve().parents[1]
        scripts_dir = str(repo_root / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)

        import benchmark_runtime
        import orchestrate_ab_benchmarks
        import publish_release
        from cartridge_forge.swarm_gateway import HOTPOOL_LORA_IDS

        # 1. Pre-UT 9-LoRA, Post-UT 10-LoRA, and Science 15-LoRA hotpool disk filtering
        for count in (9, 10, 15):
            s_dir = tmp_path / f"swarm_{count}"
            (s_dir / "super_mini_adapters").mkdir(parents=True, exist_ok=True)
            (s_dir / "loras_qwen35").mkdir(parents=True, exist_ok=True)
            (s_dir / "super_mini_adapters" / "lora-super-mini-qwen35.gguf").write_bytes(b"SM")
            if count == 9:
                active_ids = [
                    lid
                    for lid in HOTPOOL_LORA_IDS
                    if lid != "lora-terminal-ultraterminals-agent" and not lid.startswith("lora-sci-")
                ]
            elif count == 10:
                active_ids = [lid for lid in HOTPOOL_LORA_IDS if not lid.startswith("lora-sci-")]
            else:
                active_ids = list(HOTPOOL_LORA_IDS)
            for lid in active_ids:
                (s_dir / "loras_qwen35" / f"{lid}.gguf").write_bytes(b"LORA")

            mounted = benchmark_runtime._collect_lora_mount_paths(
                s_dir, "loras_qwen35", "lora-super-mini-qwen35.gguf", allow_planned=False
            )
            assert len(mounted) == 1 + count
            arg_str, _ = orchestrate_ab_benchmarks._build_lora_scaled_arg(s_dir / "loras_qwen35")
            assert len(arg_str.split(",")) == count
            has_ut = any("lora-terminal-ultraterminals-agent.gguf" in m for m in mounted)
            assert has_ut is (count >= 10)
            has_sci = any("lora-sci-" in m for m in mounted)
            assert has_sci is (count == 15)

        # 2. publish_release supports >= 124 (125 LoRAs) and packs UT in hotpool_loras.tar.gz
        pub_swarm = tmp_path / "pub_swarm_125"
        pub_stage = tmp_path / "pub_stage_125"
        (pub_swarm / "loras_qwen35").mkdir(parents=True, exist_ok=True)
        (pub_swarm / "loras_inkling2").mkdir(parents=True, exist_ok=True)
        (pub_swarm / "super_mini_adapters").mkdir(parents=True, exist_ok=True)
        (pub_swarm / "cartridges").mkdir(parents=True, exist_ok=True)
        (pub_swarm / "inkling_cured.jinja").write_text("{{ messages[0]['content'] }}", encoding="utf-8")
        (pub_swarm / "super_mini_adapters" / "lora-super-mini-qwen35.gguf").write_bytes(b"SMQ")
        (pub_swarm / "super_mini_adapters" / "lora-super-mini-inkling2.gguf").write_bytes(b"SMI")

        hotpool_list = list(HOTPOOL_LORA_IDS)
        loras_entries: list[dict[str, Any]] = []
        for idx in range(125):
            lid = hotpool_list[idx] if idx < len(hotpool_list) else f"lora-spec-{idx:03d}"
            (pub_swarm / "loras_qwen35" / f"{lid}.gguf").write_bytes(b"Q")
            (pub_swarm / "loras_inkling2" / f"{lid}.gguf").write_bytes(b"I")
            loras_entries.append(
                {
                    "id": lid,
                    "family_id": (idx % 9) + 1,
                    "family": "test",
                    "rank": 16,
                    "license": "apache-2.0",
                    "qwen35_path": f"loras_qwen35/{lid}.gguf",
                    "inkling2_path": f"loras_inkling2/{lid}.gguf",
                }
            )

        from tests.test_local_bench_and_publish import _write_dummy_kvtc_cartridge

        cart_entries: list[dict[str, Any]] = []
        for idx in range(245):
            cart_entries.append(
                _write_dummy_kvtc_cartridge(
                    pub_swarm / "cartridges",
                    f"cart-comm-{idx:03d}",
                    idx % 8,
                    "comm",
                    "commercial_clean",
                    "apache-2.0",
                    anchor_summary="comm",
                )
            )
        for idx in range(15):
            cart_entries.append(
                _write_dummy_kvtc_cartridge(
                    pub_swarm / "cartridges",
                    f"cart-homelab-nc-{idx:02d}",
                    8,
                    "nc",
                    "personal_homelab_cartridge_only",
                    "cc-by-nc-sa-4.0",
                    anchor_summary="nc",
                )
            )

        idx_obj = {
            "schema_version": "5.0.0",
            "commercial_only": False,
            "loras": loras_entries,
            "cartridges": cart_entries,
        }
        (pub_swarm / "swarm_index.json").write_text(json.dumps(idx_obj), encoding="utf-8")

        res = publish_release.run_publish_release(
            swarm_dir=pub_swarm,
            stage_dir=pub_stage,
            receipt_out=tmp_path / "receipt_125.json",
            dry_run=False,
            strict_counts=True,
        )
        assert res["counts"]["qwen35_loras"] == 125
        assert res["counts"]["inkling2_loras"] == 125
        assert res["counts"]["cc_by_nc_in_loras"] == 0
        with tarfile.open(pub_stage / "hotpool_loras.tar.gz", "r:gz") as tf_hp:
            hp_names = {m.name for m in tf_hp.getmembers() if m.isfile()}
        assert "loras_qwen35/lora-terminal-ultraterminals-agent.gguf" in hp_names
        assert "loras_inkling2/lora-terminal-ultraterminals-agent.gguf" in hp_names
        assert len(hp_names) == 2 * len(HOTPOOL_LORA_IDS)

        # Negative: < 124 LoRAs still fails strict_counts
        bad_idx = copy.deepcopy(idx_obj)
        bad_idx["loras"] = loras_entries[:123]
        (pub_swarm / "swarm_index.json").write_text(json.dumps(bad_idx), encoding="utf-8")
        with pytest.raises(ValueError, match="124"):
            publish_release.run_publish_release(
                swarm_dir=pub_swarm,
                stage_dir=pub_stage,
                dry_run=True,
                strict_counts=True,
            )

        # 3. Privacy check on modified source files
        forbidden = (
            "tok" + "/s",
            "dl" + "580",
            "3960" + "x",
            "48" + "80",
            "rtx" + "3080",
        )
        for rel in (
            "src/cartridge_forge/swarm_gateway.py",
            "scripts/benchmark_runtime.py",
            "scripts/orchestrate_ab_benchmarks.py",
            "scripts/publish_release.py",
        ):
            txt = (repo_root / rel).read_text(encoding="utf-8").lower()
            for tok in forbidden:
                assert tok not in txt, f"Forbidden token '{tok}' found in {rel}"


class TestScienceHotpoolRoutingAndPillar9M4:
    def test_all_12_science_keywords_route_loras_and_absent_skips_cleanly(self, tmp_path) -> None:
        from cartridge_forge.swarm_gateway import (
            HOTPOOL_LORA_IDS,
            SCIENCE_ROUTING_KEYWORDS,
        )
        from cartridge_forge.swarm_trainer import load_swarm_gateway_from_index

        def _build_sci_gateway(include_science: bool) -> SwarmGateway:
            swarm_dir = tmp_path / ("with_sci" if include_science else "no_sci")
            (swarm_dir / "cartridges").mkdir(parents=True, exist_ok=True)
            lora_ids = [
                lid
                for lid in HOTPOOL_LORA_IDS
                if include_science or not lid.startswith("lora-sci-")
            ]
            sci_kw_map = {
                "lora-sci-terminal-agent": ["terminal", "bash", "shell", "linux", "cli", "docker", "gdal", "rscript"],
                "lora-sci-algo-vectorize": ["algorithm", "vectorize", "numpy", "scipy", "xarray"],
                "lora-sci-stem-reasoning": ["physics", "chemistry", "astrophysics", "astropy", "cosmology", "stem"],
                "lora-sci-lean4-formal": ["lean 4", "lean4", "mathlib", "mathlib4", "theorem", "proof", "tactic"],
                "lora-sci-bio-chem": ["biology", "chemistry", "rdkit", "pysam", "samtools", "bcftools", "scanpy"],
            }
            loras_json = [
                {
                    "id": lid,
                    "family_id": 10 if lid.startswith("lora-sci-") else (3 if lid.startswith("lora-agent-") else 1),
                    "family": "science" if lid.startswith("lora-sci-") else "agentic_tool_use",
                    "rank": 16,
                    "keywords": sci_kw_map[lid] if lid in sci_kw_map else ["tool_call", "function calling"],
                    "qwen35_path": f"loras_qwen35/{lid}.gguf",
                    "inkling2_path": f"loras_inkling2/{lid}.gguf",
                }
                for idx, lid in enumerate(lora_ids)
            ]
            idx_path = swarm_dir / "swarm_index.json"
            idx_path.write_text(
                json.dumps(
                    {
                        "schema_version": "5.0.0",
                        "commercial_only": True,
                        "loras": loras_json,
                        "cartridges": [],
                    }
                ),
                encoding="utf-8",
            )
            mounted_adapters = [
                {"id": 0, "path": "/opt/super/lora-super-mini-qwen35.gguf", "scale": 0.0}
            ] + [
                {"id": i + 1, "path": f"/opt/loras/{lid}.gguf", "scale": 0.0}
                for i, lid in enumerate(HOTPOOL_LORA_IDS)
            ]

            def handler(request: httpx.Request) -> httpx.Response:
                if request.url.path == "/lora-adapters" and request.method == "GET":
                    return httpx.Response(200, json=mounted_adapters)
                if request.url.path == "/lora-adapters" and request.method == "POST":
                    return httpx.Response(200, json={"ok": True})
                if request.url.path == "/v1/chat/completions":
                    return httpx.Response(
                        200,
                        json={
                            "id": "chatcmpl-sci",
                            "choices": [
                                {
                                    "index": 0,
                                    "finish_reason": "stop",
                                    "message": {"role": "assistant", "content": "Done."},
                                }
                            ],
                        },
                    )
                return httpx.Response(404)

            return load_swarm_gateway_from_index(
                idx_path,
                transport=httpx.MockTransport(handler),
                default_lora_scale=0.35,
            )

        expected_map: dict[str, str] = {
            "scipy": "lora-sci-algo-vectorize",
            "pysam": "lora-sci-bio-chem",
            "samtools": "lora-sci-bio-chem",
            "bcftools": "lora-sci-bio-chem",
            "astropy": "lora-sci-stem-reasoning",
            "rdkit": "lora-sci-bio-chem",
            "scanpy": "lora-sci-bio-chem",
            "lean": "lora-sci-lean4-formal",
            "mathlib": "lora-sci-lean4-formal",
            "gdal": "lora-sci-terminal-agent",
            "xarray": "lora-sci-algo-vectorize",
            "Rscript": "lora-sci-terminal-agent",
        }
        assert tuple(expected_map.keys()) == SCIENCE_ROUTING_KEYWORDS

        gw_sci = _build_sci_gateway(include_science=True)
        for kw, expected_lora in expected_map.items():
            prompt_txt = (
                "Prove this theorem in lean 4 using tactics."
                if kw.lower() == "lean"
                else f"Solve this task using {kw}."
            )
            _, _, routed_sci, meta, _ = gw_sci._prepare_routed_request(
                {
                    "model": "qwen3.8-27b",
                    "tools": SAMPLE_TOOLS,
                    "messages": [{"role": "user", "content": prompt_txt}],
                }
            )
            assert expected_lora in meta["selected_loras"], (
                f"Keyword '{kw}' failed to boost '{expected_lora}': {meta['selected_loras']}"
            )
            assert "lora-agent-xml-json-function-calling" in meta["selected_loras"]
            assert len(meta["selected_loras"]) <= 3
            assert meta["direct_sum_rank"] > 0
            assert routed_sci["model"] != "qwen3.8-27b"

        # Negative: plain English 'lean' without formal-math context does not trigger lora-sci-lean4-formal
        _, _, _, meta_lean_en, _ = gw_sci._prepare_routed_request(
            {
                "model": "qwen3.8-27b",
                "messages": [{"role": "user", "content": "Use lean memory footprint in a lean architecture."}],
            }
        )
        assert "lora-sci-lean4-formal" not in meta_lean_en["selected_loras"]

        # End-to-end scale activation check via handle_chat_completions
        st, resp = gw_sci.handle_chat_completions(
            {
                "model": "qwen3.8-27b",
                "messages": [{"role": "user", "content": "Prove the lemma in Lean with mathlib."}],
            }
        )
        assert st == 200
        active_map = {item["lora_id"]: item["scale"] for item in resp["_swarm_meta"]["active_lora_scales"]}
        assert active_map.get("lora-sci-lean4-formal", 0.0) > 0.0

        # Negative: non-science & substring-only prompts (e.g. 'clean', 'boolean') do not boost science LoRAs
        _, _, _, meta_clean, _ = gw_sci._prepare_routed_request(
            {
                "model": "qwen3.8-27b",
                "messages": [{"role": "user", "content": "Clean the boolean configuration output."}],
            }
        )
        assert not any(lid.startswith("lora-sci-") for lid in meta_clean["selected_loras"])

        # Negative / graceful fallback: pre-science index without lora-sci-* skips cleanly
        gw_no_sci = _build_sci_gateway(include_science=False)
        for kw in SCIENCE_ROUTING_KEYWORDS:
            st_pre, resp_pre = gw_no_sci.handle_chat_completions(
                {
                    "model": "qwen3.8-27b",
                    "messages": [{"role": "user", "content": f"Run pipeline with {kw}."}],
                }
            )
            assert st_pre == 200
            assert not any(
                lid.startswith("lora-sci-") for lid in resp_pre["_swarm_meta"]["selected_loras"]
            )

    def test_pillar9_science_stem_reference_keywords_and_cartridge_ranking(self) -> None:
        from cartridge_forge.swarm_gateway import SCIENCE_ROUTING_KEYWORDS
        from cartridge_forge.swarm_partitioner import build_245_cartridge_taxonomy
        from cartridge_forge.vllm_orchestrator import (
            _CARTRIDGE_PILLAR_KEYWORDS,
            AutoOrchestratorMiddleware,
        )

        assert 9 in _CARTRIDGE_PILLAR_KEYWORDS
        p9_lower = {kw.lower() for kw in _CARTRIDGE_PILLAR_KEYWORDS[9]}
        expected_p9 = {kw.lower() for kw in SCIENCE_ROUTING_KEYWORDS} | {
            "codata",
            "bioconductor",
            "anndata",
            "rasterio",
            "pymatgen",
            "ase",
            "arxiv",
            "openstax",
        }
        assert expected_p9.issubset(p9_lower)

        base_specs = build_245_cartridge_taxonomy(commercial_only=True)
        p9_spec = {
            "id": "cart-p9-sci-test-001",
            "pillar_id": 9,
            "pillar": "science_stem_reference",
            "scope": "commercial_clean",
            "licenses": ["apache-2.0"],
            "datasets": ["scipy", "astropy", "codata"],
        }
        mw = AutoOrchestratorMiddleware(cartridge_specs=base_specs + [p9_spec], commercial_only=True)
        ranked, _ = mw._rank_cartridges("Use scipy and astropy with CODATA constants and xarray.")
        assert ranked[0][0] == "cart-p9-sci-test-001"
        routed = mw.route_chat_request(
            {
                "model": "auto",
                "messages": [
                    {
                        "role": "user",
                        "content": "Use scipy, astropy, xarray, rasterio, pymatgen, and codata constants.",
                    }
                ],
            }
        )
        assert "cart-p9-sci-test-001" in routed["orchestrator_meta"]["selected_cartridges"]


class TestQwen4GatewayM3:
    @pytest.mark.parametrize("effort", ["xhigh", "high", "low", "off"])
    def test_qwen4_backend_selection_str_arguments_to_dict_and_effort_lock(self, effort: str) -> None:
        captured: list[dict[str, Any]] = []

        def qwen4_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/lora-adapters":
                return httpx.Response(200, json=[])
            body = json.loads(request.content.decode("utf-8"))
            captured.append(body)
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-qwen4",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "OK"},
                        }
                    ],
                },
            )

        gw = SwarmGateway(transport=httpx.MockTransport(qwen4_handler))
        assert gw._select_backend("qwen4-35b-a3b")[0] == "qwen4"
        assert gw._select_backend("qwen4")[0] == "qwen4"
        assert gw._select_backend("qwen4exp")[0] == "qwen4"

        payload = {
            "model": "qwen4-35b-a3b",
            "reasoning_effort": effort,
            "tools": SAMPLE_TOOLS,
            "messages": [
                {"role": "user", "content": "Read config"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_q4",
                            "type": "function",
                            "function": {
                                "name": "read_file",
                                "arguments": '{"path": "src/app.py", "max_lines": 10}',
                            },
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_q4", "content": "ok"},
                {"role": "user", "content": "Continue"},
            ],
        }
        status, _, raw = _run_asgi(
            gw, "POST", "/v1/chat/completions", json.dumps(payload).encode("utf-8")
        )
        assert status == 200
        resp = json.loads(raw.decode("utf-8"))
        assert resp["_swarm_meta"]["backend"] == "qwen4"

        fwd = captured[-1]
        tc_args = fwd["messages"][1]["tool_calls"][0]["function"]["arguments"]
        assert isinstance(tc_args, dict)
        assert tc_args == {"path": "src/app.py", "max_lines": 10}
        assert fwd["reasoning_effort"] == effort
        assert fwd["chat_template_kwargs"]["reasoning_effort"] == effort
        assert fwd["chat_template_kwargs"]["enable_thinking"] is (effort != "off")

    def test_qwen4_enable_thinking_false_maps_to_off_and_models_listed(self) -> None:
        captured: list[dict[str, Any]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/lora-adapters":
                return httpx.Response(200, json=[])
            body = json.loads(request.content.decode("utf-8"))
            captured.append(body)
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-q4-off",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "Done."},
                        }
                    ],
                },
            )

        gw = SwarmGateway(transport=httpx.MockTransport(handler))
        for req_payload in (
            {
                "model": "qwen4-35b-a3b",
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "user", "content": "Hello"}],
            },
            {
                "model": "qwen4-35b-a3b",
                "enable_thinking": False,
                "reasoning_effort": "high",
                "messages": [{"role": "user", "content": "Hello"}],
            },
        ):
            st, _, raw = _run_asgi(
                gw, "POST", "/v1/chat/completions", json.dumps(req_payload).encode("utf-8")
            )
            assert st == 200
            resp = json.loads(raw.decode("utf-8"))
            assert resp["_swarm_meta"]["backend"] == "qwen4"
            assert captured[-1]["reasoning_effort"] == "off"
            assert captured[-1]["chat_template_kwargs"]["reasoning_effort"] == "off"
            assert captured[-1]["chat_template_kwargs"]["enable_thinking"] is False

        st_models, _, raw_models = _run_asgi(gw, "GET", "/v1/models")
        assert st_models == 200
        model_ids = {m["id"] for m in json.loads(raw_models)["data"]}
        assert "qwen4-35b-a3b" in model_ids

    def test_qwen4_recovery_and_fail_closed_400_and_502(self) -> None:
        rec = SwarmGateway._build_recovery_request(
            routed={
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "hi"}],
                "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "high"},
            },
            resp_json={
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {"role": "assistant", "content": "", "reasoning_content": "thinking..."},
                    }
                ]
            },
            declared_tools=SAMPLE_TOOLS,
            target_backend="qwen4",
        )
        assert rec is not None
        assert rec["reasoning_effort"] == "off"
        assert rec["chat_template_kwargs"]["reasoning_effort"] == "off"
        assert rec["chat_template_kwargs"]["enable_thinking"] is False

        def upstream_500(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/lora-adapters":
                return httpx.Response(200, json=[])
            return httpx.Response(500, json={"error": "Jinja render crash"})

        gw = SwarmGateway(transport=httpx.MockTransport(upstream_500))

        # Invalid reasoning_effort -> 400
        for bad_effort in ("medium", "none", "minimal", "turbo", 123, True):
            st_bad, err_bad = gw.handle_chat_completions(
                {
                    "model": "qwen4-35b-a3b",
                    "reasoning_effort": bad_effort,
                    "messages": [{"role": "user", "content": "hi"}],
                }
            )
            assert st_bad == 400, f"Expected 400 for effort={bad_effort!r}, got {st_bad}"
            assert err_bad["error"]["code"] == 400

        # Invalid/non-dict tool_calls arguments -> 400
        for bad_args in ("{broken", '["a"]', ""):
            st_args, _ = gw.handle_chat_completions(
                {
                    "model": "qwen4-35b-a3b",
                    "messages": [
                        {"role": "user", "content": "hi"},
                        {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "type": "function",
                                    "function": {"name": "read_file", "arguments": bad_args},
                                }
                            ],
                        },
                    ],
                }
            )
            assert st_args == 400

        # Upstream >= 500 -> 502 fail-closed
        st_502, err_502 = gw.handle_chat_completions(
            {
                "model": "qwen4-35b-a3b",
                "reasoning_effort": "low",
                "messages": [{"role": "user", "content": "hi"}],
            }
        )
        assert st_502 == 502
        assert err_502["error"]["code"] == 502

