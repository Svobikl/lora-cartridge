"""RED-to-GREEN tests for AD-37 / M2: SwarmGateway CUDA-Graph LoRA scale cache & fast-path kwargs."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from cartridge_forge.swarm_gateway import CZECH_LORA_ID, SwarmGateway
from cartridge_forge.swarm_trainer import load_swarm_gateway_from_index


def _run_asgi(
    app: SwarmGateway,
    method: str,
    path: str,
    body: bytes = b"",
) -> tuple[int, dict[str, Any]]:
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
    sent: list[dict[str, Any]] = []
    sent_body = False

    async def receive() -> dict[str, Any]:
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(msg: dict[str, Any]) -> None:
        sent.append(msg)

    asyncio.run(app(scope, receive, send))
    status = int(next(m["status"] for m in sent if m["type"] == "http.response.start"))
    raw = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    return status, json.loads(raw.decode("utf-8"))


def _build_test_index(tmp_path: Path) -> Path:
    swarm_dir = tmp_path / "swarm_graph_cache"
    (swarm_dir / "cartridges").mkdir(parents=True, exist_ok=True)
    idx_path = swarm_dir / "swarm_index.json"
    idx_path.write_text(
        json.dumps(
            {
                "schema_version": "5.0.0",
                "commercial_only": True,
                "loras": [
                    {
                        "id": "lora-code-polyglot-systems",
                        "family_id": 2,
                        "family": "code_systems",
                        "rank": 16,
                        "keywords": ["cmake", "cargo", "clang", "rust"],
                        "qwen35_path": "loras_qwen35/lora-code-polyglot-systems.gguf",
                        "inkling2_path": "loras_inkling2/lora-code-polyglot-systems.gguf",
                    },
                    {
                        "id": "lora-lang-cs",
                        "family_id": 8,
                        "family": "language_czech",
                        "rank": 16,
                        "keywords": ["czech", "cestina", "inflection"],
                        "qwen35_path": "loras_qwen35/lora-lang-cs.gguf",
                        "inkling2_path": "loras_inkling2/lora-lang-cs.gguf",
                    },
                ],
                "cartridges": [],
            }
        ),
        encoding="utf-8",
    )
    return idx_path


def _default_adapters() -> list[dict[str, Any]]:
    return [
        {"id": 0, "path": "/opt/loras/lora-super-mini-qwen35.gguf", "scale": 0.0},
        {"id": 1, "path": "/opt/loras/lora-code-polyglot-systems.gguf", "scale": 0.0},
        {"id": 2, "path": "/opt/loras/lora-lang-cs.gguf", "scale": 0.0},
    ]


class TestGatewayLoraGraphScaleCache:
    def test_sync_and_async_apply_lora_scales_cache_and_tolerance(self, tmp_path: Path) -> None:
        idx_path = _build_test_index(tmp_path)
        adapters = _default_adapters()
        lora_posts: list[tuple[str, list[dict[str, Any]]]] = []
        reverse_order = False

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/lora-adapters" and request.method == "GET":
                payload = list(reversed(adapters)) if reverse_order else list(adapters)
                return httpx.Response(200, json=payload)
            if request.url.path == "/lora-adapters" and request.method == "POST":
                lora_posts.append((str(request.url), json.loads(request.content.decode("utf-8"))))
                return httpx.Response(200, json={"ok": True})
            return httpx.Response(404)

        gw = load_swarm_gateway_from_index(
            idx_path,
            transport=httpx.MockTransport(handler),
            qwen_backend_url="http://127.0.0.1:8080",
            inkling_backend_url="http://127.0.0.1:8081",
            default_lora_scale=0.5,
        )
        gw.configure_backend(qwen4_backend_url="http://127.0.0.1:8082")
        assert hasattr(gw, "_last_applied_lora_scales")
        assert gw._last_applied_lora_scales == {}

        # Sync _apply_lora_scales: 1st call applies, 2nd call (even reordered GET) skips POST
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            active1 = gw._apply_lora_scales(
                client,
                "http://127.0.0.1:8082/",
                ["lora-code-polyglot-systems"],
                czech_detected=False,
            )
            assert len(lora_posts) == 1
            assert gw.lora_hotswap_calls == 1
            assert gw.lora_hotswap_skipped == 0
            assert "http://127.0.0.1:8082" in gw._last_applied_lora_scales
            assert gw._last_applied_lora_scales["http://127.0.0.1:8082"] == pytest.approx(
                {0: 0.2, 1: 0.5, 2: 0.0}
            )
            assert any(item["lora_id"] == "lora-code-polyglot-systems" for item in active1)

            # Reordered adapter list + sub-1e-6 perturbation in cached scale -> still a cache hit
            reverse_order = True
            gw._last_applied_lora_scales["http://127.0.0.1:8082"][1] = 0.5 + 5e-7
            gw._apply_lora_scales(
                client,
                "http://127.0.0.1:8082",
                ["lora-code-polyglot-systems"],
                czech_detected=False,
            )
            assert len(lora_posts) == 1
            assert gw.lora_hotswap_calls == 1
            assert gw.lora_hotswap_skipped == 1

            # Drift > 1e-6 -> must re-POST and update cache
            gw._last_applied_lora_scales["http://127.0.0.1:8082"][1] = 0.5 + 5e-5
            gw._apply_lora_scales(
                client,
                "http://127.0.0.1:8082",
                ["lora-code-polyglot-systems"],
                czech_detected=False,
            )
            assert len(lora_posts) == 2
            assert gw.lora_hotswap_calls == 2
            assert gw._last_applied_lora_scales["http://127.0.0.1:8082"][1] == pytest.approx(0.5)

        # Async _apply_lora_scales_async on a second backend URL keeps per-URL isolation
        async def _check_async() -> None:
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as aclient:
                await gw._apply_lora_scales_async(
                    aclient,
                    "http://127.0.0.1:8081",
                    ["lora-code-polyglot-systems"],
                    czech_detected=False,
                )
                assert len(lora_posts) == 3
                assert "http://127.0.0.1:8081" in gw._last_applied_lora_scales

                # Same scales on :8081 -> skipped
                await gw._apply_lora_scales_async(
                    aclient,
                    "http://127.0.0.1:8081",
                    ["lora-code-polyglot-systems"],
                    czech_detected=False,
                )
                assert len(lora_posts) == 3
                assert gw.lora_hotswap_skipped == 2

                # Scale change on :8081 (Czech enabled) -> POSTs and updates cache
                await gw._apply_lora_scales_async(
                    aclient,
                    "http://127.0.0.1:8081",
                    ["lora-code-polyglot-systems", CZECH_LORA_ID],
                    czech_detected=True,
                )
                assert len(lora_posts) == 4
                assert gw._last_applied_lora_scales["http://127.0.0.1:8081"][2] == pytest.approx(0.45)

        asyncio.run(_check_async())

    def test_asgi_end_to_end_cache_hits_czech_flip_and_error_invalidation(self, tmp_path: Path) -> None:
        idx_path = _build_test_index(tmp_path)
        adapters = _default_adapters()
        lora_posts: list[list[dict[str, Any]]] = []
        fail_lora_post_status: int | None = None
        fail_lora_post_exc: Exception | None = None

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/lora-adapters" and request.method == "GET":
                return httpx.Response(200, json=adapters)
            if request.url.path == "/lora-adapters" and request.method == "POST":
                if fail_lora_post_exc is not None:
                    raise fail_lora_post_exc
                if fail_lora_post_status is not None:
                    return httpx.Response(fail_lora_post_status, json={"error": "apply failed"})
                lora_posts.append(json.loads(request.content.decode("utf-8")))
                return httpx.Response(200, json={"ok": True})
            if request.url.path == "/v1/chat/completions":
                return httpx.Response(
                    200,
                    json={
                        "id": "chatcmpl-cache",
                        "choices": [
                            {
                                "index": 0,
                                "finish_reason": "stop",
                                "message": {"role": "assistant", "content": "OK"},
                            }
                        ],
                    },
                )
            return httpx.Response(404)

        gw = load_swarm_gateway_from_index(
            idx_path,
            transport=httpx.MockTransport(handler),
            default_lora_scale=0.5,
        )
        gw.configure_backend(qwen4_backend_url="http://127.0.0.1:8082")

        # Turn 1: English generic -> POST #1
        st1, _ = _run_asgi(
            gw,
            "POST",
            "/v1/chat/completions",
            json.dumps({"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Say hello."}]}).encode(),
        )
        assert st1 == 200
        assert len(lora_posts) == 1
        assert gw.lora_hotswap_calls == 1
        assert gw.lora_hotswap_skipped == 0

        # Turn 2: Identical English domain -> SKIPPED
        st2, _ = _run_asgi(
            gw,
            "POST",
            "/v1/chat/completions",
            json.dumps({"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Say goodbye."}]}).encode(),
        )
        assert st2 == 200
        assert len(lora_posts) == 1
        assert gw.lora_hotswap_calls == 1
        assert gw.lora_hotswap_skipped == 1

        # Turn 3: Czech prompt flips lora-lang-cs 0.0 -> 0.45 -> POST #2
        st3, r3 = _run_asgi(
            gw,
            "POST",
            "/v1/chat/completions",
            json.dumps(
                {
                    "model": "qwen4-35b-a3b",
                    "messages": [{"role": "user", "content": "Prosím, vysvětli mi to česky."}],
                }
            ).encode(),
        )
        assert st3 == 200
        assert r3["_swarm_meta"]["czech_prompt_detected"] is True
        assert len(lora_posts) == 2
        assert {item["id"]: item["scale"] for item in lora_posts[-1]}[2] == pytest.approx(0.45)

        # Turn 4: Repeated Czech prompt -> SKIPPED
        st4, _ = _run_asgi(
            gw,
            "POST",
            "/v1/chat/completions",
            json.dumps(
                {
                    "model": "qwen4-35b-a3b",
                    "messages": [{"role": "user", "content": "Můžete mi prosím napsat krátký příklad?"}],
                }
            ).encode(),
        )
        assert st4 == 200
        assert len(lora_posts) == 2
        assert gw.lora_hotswap_skipped == 2

        # Turn 5 (Negative): POST /lora-adapters returns HTTP 500 on domain shift -> 502 & clears cache
        fail_lora_post_status = 500
        st5, err5 = _run_asgi(
            gw,
            "POST",
            "/v1/chat/completions",
            json.dumps(
                {
                    "model": "qwen4-35b-a3b",
                    "messages": [{"role": "user", "content": "Explain cmake build targets."}],
                }
            ).encode(),
        )
        assert st5 == 502
        assert err5["error"]["code"] == 502
        assert "http://127.0.0.1:8082" not in gw._last_applied_lora_scales

        # Turn 6: Backend recovers, same prompt as Turn 4 -> MUST retry POST /lora-adapters (not skipped!)
        fail_lora_post_status = None
        st6, _ = _run_asgi(
            gw,
            "POST",
            "/v1/chat/completions",
            json.dumps(
                {
                    "model": "qwen4-35b-a3b",
                    "messages": [{"role": "user", "content": "Můžete mi prosím napsat krátký příklad?"}],
                }
            ).encode(),
        )
        assert st6 == 200
        assert len(lora_posts) == 3
        assert gw.lora_hotswap_calls == 3

        # Turn 7 (Negative): POST /lora-adapters raises transport error -> 502 & clears cache
        fail_lora_post_exc = httpx.ConnectError("connection reset")
        st7, _ = _run_asgi(
            gw,
            "POST",
            "/v1/chat/completions",
            json.dumps(
                {
                    "model": "qwen4-35b-a3b",
                    "messages": [{"role": "user", "content": "Explain cmake build targets."}],
                }
            ).encode(),
        )
        assert st7 == 502
        assert "http://127.0.0.1:8082" not in gw._last_applied_lora_scales

        # Turn 8: Recovers -> MUST re-POST
        fail_lora_post_exc = None
        st8, _ = _run_asgi(
            gw,
            "POST",
            "/v1/chat/completions",
            json.dumps(
                {
                    "model": "qwen4-35b-a3b",
                    "messages": [{"role": "user", "content": "Můžete mi prosím napsat krátký příklad?"}],
                }
            ).encode(),
        )
        assert st8 == 200
        assert len(lora_posts) == 4

    def test_invalidate_lora_scale_cache_and_configure_backend_clear_state(self, tmp_path: Path) -> None:
        idx_path = _build_test_index(tmp_path)
        adapters = _default_adapters()
        lora_posts: list[tuple[str, list[dict[str, Any]]]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/lora-adapters" and request.method == "GET":
                return httpx.Response(200, json=adapters)
            if request.url.path == "/lora-adapters" and request.method == "POST":
                lora_posts.append((str(request.url), json.loads(request.content.decode("utf-8"))))
                return httpx.Response(200, json={"ok": True})
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-inv",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "OK"},
                        }
                    ],
                },
            )

        gw = load_swarm_gateway_from_index(
            idx_path,
            transport=httpx.MockTransport(handler),
            qwen_backend_url="http://127.0.0.1:8080",
            inkling_backend_url="http://127.0.0.1:8081",
        )
        gw.configure_backend(qwen4_backend_url="http://127.0.0.1:8082")
        gw.handle_chat_completions({"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Hi"}]})
        gw.handle_chat_completions({"model": "inkling-2-mini", "messages": [{"role": "user", "content": "Hi"}]})
        assert len(lora_posts) == 2
        assert "http://127.0.0.1:8082" in gw._last_applied_lora_scales
        assert "http://127.0.0.1:8081" in gw._last_applied_lora_scales

        # Selective invalidation clears only :8082, leaving :8081 cached
        gw.invalidate_lora_scale_cache("http://127.0.0.1:8082/")
        assert "http://127.0.0.1:8082" not in gw._last_applied_lora_scales
        assert "http://127.0.0.1:8081" in gw._last_applied_lora_scales

        gw.handle_chat_completions({"model": "inkling-2-mini", "messages": [{"role": "user", "content": "Hi"}]})
        assert len(lora_posts) == 2  # :8081 still cached
        gw.handle_chat_completions({"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Hi"}]})
        assert len(lora_posts) == 3  # :8082 re-posted

        # configure_backend() invalidates all cached backend scales
        gw.configure_backend(qwen4_backend_url="http://127.0.0.1:8082")
        assert gw._last_applied_lora_scales == {}
        gw.handle_chat_completions({"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Hi"}]})
        assert len(lora_posts) == 4

    def test_chat_template_kwargs_and_reasoning_effort_passthrough(self) -> None:
        forwarded: list[dict[str, Any]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/lora-adapters":
                return httpx.Response(200, json=[])
            forwarded.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-kw",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "Done"},
                        }
                    ],
                },
            )

        gw = SwarmGateway(transport=httpx.MockTransport(handler))

        # 1. Explicit chat_template_kwargs={"enable_thinking": False, "clear_thinking": True} on qwen4
        st1, _ = _run_asgi(
            gw,
            "POST",
            "/v1/chat/completions",
            json.dumps(
                {
                    "model": "qwen4-35b-a3b",
                    "reasoning_effort": "off",
                    "chat_template_kwargs": {"enable_thinking": False, "clear_thinking": True},
                    "messages": [{"role": "user", "content": "Reply with 4."}],
                }
            ).encode(),
        )
        assert st1 == 200
        fwd1 = forwarded[-1]
        assert fwd1["reasoning_effort"] == "off"
        assert fwd1["chat_template_kwargs"]["enable_thinking"] is False
        assert fwd1["chat_template_kwargs"]["clear_thinking"] is True
        assert fwd1["chat_template_kwargs"]["reasoning_effort"] == "off"

        # 2. Explicit reasoning_effort="high" + custom chat_template_kwargs preserved
        st2, _ = gw.handle_chat_completions(
            {
                "model": "qwen4-35b-a3b",
                "reasoning_effort": "high",
                "chat_template_kwargs": {"custom_flag": "yes"},
                "messages": [{"role": "user", "content": "Solve."}],
            }
        )
        assert st2 == 200
        fwd2 = forwarded[-1]
        assert fwd2["reasoning_effort"] == "high"
        assert fwd2["chat_template_kwargs"]["enable_thinking"] is True
        assert fwd2["chat_template_kwargs"]["custom_flag"] == "yes"

        # 3. Non-dict chat_template_kwargs fails closed with HTTP 400
        st3, err3 = gw.handle_chat_completions(
            {
                "model": "qwen4-35b-a3b",
                "chat_template_kwargs": ["not", "a", "dict"],
                "messages": [{"role": "user", "content": "Hi"}],
            }
        )
        assert st3 == 400
        assert err3["error"]["code"] == 400

        # 4. qwen3.8 preserves chat_template_kwargs={"enable_thinking": False} and reasoning_effort
        st4, _ = gw.handle_chat_completions(
            {
                "model": "qwen3.8-27b",
                "reasoning_effort": "low",
                "chat_template_kwargs": {"enable_thinking": False, "preserve_me": 7},
                "messages": [{"role": "user", "content": "Hi"}],
            }
        )
        assert st4 == 200
        fwd4 = forwarded[-1]
        assert fwd4["reasoning_effort"] == "low"
        assert fwd4["chat_template_kwargs"]["enable_thinking"] is False
        assert fwd4["chat_template_kwargs"]["preserve_me"] == 7

    def test_direct_sync_and_async_error_and_chat_500_invalidate_cache(self, tmp_path: Path) -> None:
        idx_path = _build_test_index(tmp_path)
        adapters = _default_adapters()
        post_mode = "ok"
        chat_status = 200
        lora_posts = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal lora_posts
            if request.url.path == "/lora-adapters" and request.method == "GET":
                return httpx.Response(200, json=adapters)
            if request.url.path == "/lora-adapters" and request.method == "POST":
                if post_mode == "exc":
                    raise httpx.ConnectError("boom")
                if post_mode == "503":
                    return httpx.Response(503, json={"error": "busy"})
                lora_posts += 1
                return httpx.Response(200, json={"ok": True})
            if request.url.path == "/v1/chat/completions":
                return httpx.Response(
                    chat_status,
                    json={
                        "id": "chatcmpl-err",
                        "choices": [
                            {
                                "index": 0,
                                "finish_reason": "stop",
                                "message": {"role": "assistant", "content": "OK"},
                            }
                        ],
                    },
                )
            return httpx.Response(404)

        gw = load_swarm_gateway_from_index(
            idx_path,
            transport=httpx.MockTransport(handler),
            default_lora_scale=0.5,
        )
        gw.configure_backend(qwen4_backend_url="http://127.0.0.1:8082")

        # Direct sync _apply_lora_scales caches, then invalidates on HTTP 503 and ConnectError
        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            gw._apply_lora_scales(client, "http://127.0.0.1:8082", [], czech_detected=False)
            assert lora_posts == 1
            assert "http://127.0.0.1:8082" in gw._last_applied_lora_scales

            post_mode = "503"
            with pytest.raises(RuntimeError):
                gw._apply_lora_scales(
                    client,
                    "http://127.0.0.1:8082",
                    ["lora-code-polyglot-systems"],
                    czech_detected=False,
                )
            assert "http://127.0.0.1:8082" not in gw._last_applied_lora_scales

        # Direct async _apply_lora_scales_async caches, then invalidates on exception
        async def _check_async_err() -> None:
            nonlocal post_mode
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as aclient:
                post_mode = "ok"
                await gw._apply_lora_scales_async(
                    aclient, "http://127.0.0.1:8082", [], czech_detected=False
                )
                assert lora_posts == 2
                assert "http://127.0.0.1:8082" in gw._last_applied_lora_scales

                post_mode = "exc"
                with pytest.raises(httpx.ConnectError):
                    await gw._apply_lora_scales_async(
                        aclient,
                        "http://127.0.0.1:8082",
                        [CZECH_LORA_ID],
                        czech_detected=True,
                    )
                assert "http://127.0.0.1:8082" not in gw._last_applied_lora_scales

        asyncio.run(_check_async_err())

        # Chat completion HTTP 500 clears cache so post-restart turn re-POSTs /lora-adapters
        post_mode = "ok"
        chat_status = 500
        st_fail, _ = gw.handle_chat_completions(
            {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Hello"}]}
        )
        assert st_fail == 502
        assert lora_posts == 3
        assert "http://127.0.0.1:8082" not in gw._last_applied_lora_scales

        chat_status = 200
        st_ok, _ = gw.handle_chat_completions(
            {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Hello"}]}
        )
        assert st_ok == 200
        assert lora_posts == 4
