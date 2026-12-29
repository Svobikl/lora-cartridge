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


class TestScoreRankedPass2AndZeroFamilyContamination:
    @staticmethod
    def _make_basis_lora(
        dim: int,
        rank: int,
        row_offset: int,
    ) -> tuple[Any, Any]:
        import numpy as np

        eye = np.eye(dim, dtype=np.float32)
        a_mat = np.ascontiguousarray(eye[row_offset : row_offset + rank], dtype=np.float32)
        b_mat = np.zeros((dim, rank), dtype=np.float32)
        b_mat[row_offset : row_offset + rank, :] = 0.05 * np.eye(rank, dtype=np.float32)
        return a_mat, b_mat

    @staticmethod
    def _make_custom_gateway(
        specs: list[dict[str, Any]],
        *,
        max_k: int = 3,
        max_overlap: float = 0.15,
        default_lora_scale: float = 0.5,
        czech_lora_scale: float = 0.45,
        transport: httpx.BaseTransport | None = None,
    ) -> SwarmGateway:
        from cartridge_forge.vllm_orchestrator import (
            AutoOrchestratorMiddleware,
            LRUCompositeLoRAManager,
        )

        mgr = LRUCompositeLoRAManager(
            lora_specs=specs,
            max_cpu_loras=max(16, len(specs) + 2),
            max_k=max_k,
            max_overlap=max_overlap,
        )
        orch = AutoOrchestratorMiddleware(
            lora_manager=mgr,
            cartridge_specs=[],
            lora_min_cosine=0.20,
        )
        gw = SwarmGateway(
            orchestrator=orch,
            default_lora_scale=default_lora_scale,
            czech_lora_scale=czech_lora_scale,
            transport=transport,
        )
        gw.configure_backend(qwen4_backend_url="http://127.0.0.1:8082")
        return gw

    def test_family_id_zero_cross_domain_contamination_m1(self) -> None:
        from cartridge_forge.vllm_orchestrator import _embed_text

        specs = [
            {
                "id": "lora-sci-bio-chem",
                "family_id": 10,
                "family": "science_bio",
                "rank": 16,
                "keywords": ["crispr", "genomics", "polymerase"],
                "centroid": _embed_text("crispr genomics polymerase", dim=1024),
            },
            {
                "id": "lora-legal-common-law-holding-distinction",
                "family_id": 10,
                "family": "legal_holding",
                "rank": 16,
                "keywords": ["holding", "precedent", "stare decisis"],
                "centroid": _embed_text("holding precedent stare decisis", dim=1024),
            },
        ]
        gw = self._make_custom_gateway(specs, default_lora_scale=0.5)
        adapters = [
            {"id": 0, "path": "/opt/loras/lora-super-mini-qwen35.gguf", "scale": 0.0},
            {
                "id": 1,
                "path": "/opt/loras/lora-legal-common-law-holding-distinction.gguf",
                "scale": 0.0,
            },
        ]

        # Even without qualified_ranked_loras and with matching family_id=10,
        # unrelated legal adapter must stay at scale 0.0.
        updates_no_ranked, active_no_ranked = gw._build_lora_scale_updates(
            adapters,
            ["lora-sci-bio-chem"],
        )
        by_id_no_ranked = {item["id"]: item["scale"] for item in updates_no_ranked}
        assert by_id_no_ranked[1] == 0.0
        assert by_id_no_ranked[0] == pytest.approx(0.4)
        assert [a["lora_id"] for a in active_no_ranked] == ["lora-super-mini-qwen35"]

        # With qualified_ranked_loras=["lora-sci-bio-chem"] (also unmounted),
        # unrelated family_id=10 adapter still stays at scale 0.0.
        updates, active = gw._build_lora_scale_updates(
            adapters,
            ["lora-sci-bio-chem"],
            qualified_ranked_loras=["lora-sci-bio-chem"],
        )
        by_id = {item["id"]: item["scale"] for item in updates}
        assert by_id[1] == 0.0
        assert by_id[0] == pytest.approx(0.4)
        assert [a["lora_id"] for a in active] == ["lora-super-mini-qwen35"]

    def test_score_ranked_mounted_fallback_czech_slot_and_orthogonality_m2(self) -> None:
        from cartridge_forge.vllm_orchestrator import _embed_text

        a0, b0 = self._make_basis_lora(dim=64, rank=4, row_offset=0)
        a1, b1 = self._make_basis_lora(dim=64, rank=4, row_offset=4)
        a2, b2 = self._make_basis_lora(dim=64, rank=4, row_offset=8)

        specs = [
            {
                "id": "lora-unmounted-top",
                "family_id": 1,
                "rank": 4,
                "A": a2,
                "B": b2,
                "keywords": ["alpha", "quantum", "photon", "laser"],
                "centroid": _embed_text("alpha quantum photon laser", dim=1024),
            },
            {
                "id": "lora-mounted-second",
                "family_id": 2,
                "rank": 4,
                "A": a0,
                "B": b0,
                "keywords": ["quantum", "photon", "optics"],
                "centroid": _embed_text("quantum photon optics", dim=1024),
            },
            {
                "id": "lora-mounted-conflict",
                "family_id": 3,
                "rank": 4,
                "A": a0,
                "B": b0,
                "keywords": ["conflict", "overlap"],
                "centroid": _embed_text("conflict overlap", dim=1024),
            },
            {
                "id": "lora-mounted-third",
                "family_id": 4,
                "rank": 4,
                "A": a1,
                "B": b1,
                "keywords": ["third", "orthogonal"],
                "centroid": _embed_text("third orthogonal", dim=1024),
            },
        ]

        adapters = [
            {"id": 0, "path": "/opt/loras/lora-super-mini-qwen35.gguf", "scale": 0.0},
            {"id": 1, "path": "/opt/loras/lora-mounted-second.gguf", "scale": 0.0},
            {"id": 2, "path": "/opt/loras/lora-mounted-conflict.gguf", "scale": 0.0},
            {"id": 3, "path": "/opt/loras/lora-mounted-third.gguf", "scale": 0.0},
            {"id": 4, "path": "/opt/loras/lora-lang-cs.gguf", "scale": 0.0},
        ]

        # 1. Score-ranked fallback activates rank-2 mounted adapter; orthogonality skips conflict and selects third.
        gw_k2 = self._make_custom_gateway(specs, max_k=2, default_lora_scale=0.5)
        updates_k2, active_k2 = gw_k2._build_lora_scale_updates(
            adapters,
            ["lora-unmounted-top"],
            czech_detected=False,
            qualified_ranked_loras=[
                "lora-unmounted-top",
                "lora-mounted-second",
                "lora-mounted-conflict",
                "lora-mounted-third",
            ],
        )
        scales_k2 = {item["id"]: item["scale"] for item in updates_k2}
        expected_dual = round(0.5 / (2.0 ** 0.5), 4)
        assert scales_k2[1] == pytest.approx(expected_dual)
        assert scales_k2[2] == 0.0  # rejected by subspace orthogonality against lora-mounted-second
        assert scales_k2[3] == pytest.approx(expected_dual)
        assert scales_k2[4] == 0.0
        assert scales_k2[0] == pytest.approx(0.2)
        assert {a["lora_id"] for a in active_k2} == {
            "lora-super-mini-qwen35",
            "lora-mounted-second",
            "lora-mounted-third",
        }

        # 2. Czech slot reservation with max_k=2 caps domain slots at 1
        updates_cs2, _ = gw_k2._build_lora_scale_updates(
            adapters,
            ["lora-unmounted-top"],
            czech_detected=True,
            qualified_ranked_loras=[
                "lora-unmounted-top",
                "lora-mounted-second",
                "lora-mounted-third",
            ],
        )
        scales_cs2 = {item["id"]: item["scale"] for item in updates_cs2}
        assert scales_cs2[4] == pytest.approx(0.45)
        assert scales_cs2[1] == pytest.approx(0.5)
        assert scales_cs2[3] == 0.0
        assert scales_cs2[0] == pytest.approx(0.2)

        # 3. Tight max_k=1 with mounted Czech LoRA reserves 1 slot -> domain_budget=0
        gw_k1 = self._make_custom_gateway(specs, max_k=1, default_lora_scale=0.5)
        updates_cs1, _ = gw_k1._build_lora_scale_updates(
            adapters,
            ["lora-mounted-second"],
            czech_detected=True,
            qualified_ranked_loras=["lora-mounted-second", "lora-mounted-third"],
        )
        scales_cs1 = {item["id"]: item["scale"] for item in updates_cs1}
        assert scales_cs1[4] == pytest.approx(0.45)
        assert scales_cs1[1] == 0.0
        assert scales_cs1[3] == 0.0
        assert scales_cs1[0] == pytest.approx(0.2)

        # 4. End-to-end sync + async forwarding of qualified_ranked_loras from orchestrator_meta
        posted_scales: list[dict[int, float]] = []
        e2e_adapters = [
            {"id": 0, "path": "/opt/loras/lora-super-mini-qwen35.gguf", "scale": 0.0},
            {"id": 1, "path": "/opt/loras/lora-mounted-second.gguf", "scale": 0.0},
        ]

        def e2e_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/lora-adapters" and request.method == "GET":
                return httpx.Response(200, json=e2e_adapters)
            if request.url.path == "/lora-adapters" and request.method == "POST":
                body = json.loads(request.content.decode("utf-8"))
                posted_scales.append({item["id"]: item["scale"] for item in body})
                return httpx.Response(200, json={"ok": True})
            if request.url.path == "/v1/chat/completions":
                return httpx.Response(
                    200,
                    json={
                        "id": "chatcmpl-ranked",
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

        gw_e2e = self._make_custom_gateway(
            specs[:2],
            max_k=1,
            default_lora_scale=0.5,
            transport=httpx.MockTransport(e2e_handler),
        )
        req_payload = {
            "model": "qwen4-35b-a3b",
            "messages": [
                {
                    "role": "user",
                    "content": "Explain alpha quantum photon laser optics.",
                }
            ],
        }
        _, _, _, routed_meta, _ = gw_e2e._prepare_routed_request(req_payload)
        assert routed_meta["selected_loras"] == ["lora-unmounted-top"]
        assert "lora-mounted-second" in routed_meta["qualified_ranked_loras"]

        st_sync, resp_sync = gw_e2e.handle_chat_completions(req_payload)
        assert st_sync == 200
        assert resp_sync["_swarm_meta"]["selected_loras"] == ["lora-unmounted-top"]
        assert {x["lora_id"]: x["scale"] for x in resp_sync["_swarm_meta"]["active_lora_scales"]}[
            "lora-mounted-second"
        ] == pytest.approx(0.5)
        assert posted_scales[-1][1] == pytest.approx(0.5)

        gw_e2e.invalidate_lora_scale_cache()
        st_async, resp_async = asyncio.run(gw_e2e.ahandle_chat_completions(req_payload))
        assert st_async == 200
        assert resp_async["_swarm_meta"]["selected_loras"] == ["lora-unmounted-top"]
        assert {x["lora_id"]: x["scale"] for x in resp_async["_swarm_meta"]["active_lora_scales"]}[
            "lora-mounted-second"
        ] == pytest.approx(0.5)
        assert posted_scales[-1][1] == pytest.approx(0.5)

    def test_zero_domain_backward_compat_when_qualified_ranked_loras_none_m3(self, tmp_path: Path) -> None:
        idx_path = _build_test_index(tmp_path)
        gw = load_swarm_gateway_from_index(idx_path, default_lora_scale=0.5)
        adapters = _default_adapters()

        updates, active = gw._build_lora_scale_updates(adapters, ["lora-unmounted-only"])
        by_id = {item["id"]: item["scale"] for item in updates}
        assert by_id[0] == pytest.approx(0.4)
        assert by_id[1] == 0.0
        assert by_id[2] == 0.0
        assert [item["lora_id"] for item in active] == ["lora-super-mini-qwen35"]
        assert active[0]["scale"] == pytest.approx(0.4)

