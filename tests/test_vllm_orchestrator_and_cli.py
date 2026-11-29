"""Tests for AD-4 / M3..M5: Direct-Sum LoRA composition, LRU manager, AutoOrchestratorMiddleware & CLI."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cartridge_forge.vllm_orchestrator import (
    AutoOrchestratorMiddleware,
    LRUCompositeLoRAManager,
    OrchestratorError,
    compose_loras_direct_sum,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_JSON = REPO_ROOT / "configs" / "supported_models_v5.json"
DATASETS_JSON = REPO_ROOT / "configs" / "commercial_datasets_v5.json"
BENCHMARKS_JSON = REPO_ROOT / "configs" / "benchmark_matrix_2026.json"


def _run_asgi(
    app: AutoOrchestratorMiddleware,
    method: str,
    path: str,
    body: bytes,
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


class TestDirectSumComposition:
    def test_direct_sum_exact_parity_zero_cross_term_corruption(self) -> None:
        rng = np.random.default_rng(42)
        d_in, d_out = 64, 48
        a1 = rng.standard_normal((8, d_in)).astype(np.float64)
        b1 = rng.standard_normal((d_out, 8)).astype(np.float64)
        a2 = rng.standard_normal((16, d_in)).astype(np.float64)
        b2 = rng.standard_normal((d_out, 16)).astype(np.float64)
        a3 = rng.standard_normal((12, d_in)).astype(np.float64)
        b3 = rng.standard_normal((d_out, 12)).astype(np.float64)

        a_comp, b_comp = compose_loras_direct_sum(
            [("lora-a", a1, b1), ("lora-b", a2, b2), ("lora-c", a3, b3)],
            max_k=3,
            max_rank=48,
        )
        assert a_comp.shape == (36, d_in)
        assert b_comp.shape == (d_out, 36)

        x = rng.standard_normal((d_in, 10)).astype(np.float64)
        expected = (b1 @ a1) @ x + (b2 @ a2) @ x + (b3 @ a3) @ x
        actual = (b_comp @ a_comp) @ x
        max_abs_diff = float(np.max(np.abs(actual - expected)))
        assert max_abs_diff < 1e-6

        # Prove naive addition corrupts via cross terms (B1+B2)(A1+A2)
        a_16 = a1[:8]
        b_16 = b1[:, :8]
        a2_8 = rng.standard_normal((8, d_in)).astype(np.float64)
        b2_8 = rng.standard_normal((d_out, 8)).astype(np.float64)
        naive_out = ((b_16 + b2_8) @ (a_16 + a2_8)) @ x
        exact_2 = (b_16 @ a_16) @ x + (b2_8 @ a2_8) @ x
        assert float(np.max(np.abs(naive_out - exact_2))) > 1.0

    def test_direct_sum_rejects_k_over_3_rank_over_48_and_mismatches(self) -> None:
        rng = np.random.default_rng(7)
        adapters_4 = [
            (f"l{i}", rng.standard_normal((4, 32)), rng.standard_normal((32, 4)))
            for i in range(4)
        ]
        with pytest.raises(OrchestratorError):
            compose_loras_direct_sum(adapters_4, max_k=3, max_rank=48)

        adapters_over_rank = [
            ("l1", rng.standard_normal((24, 32)), rng.standard_normal((32, 24))),
            ("l2", rng.standard_normal((25, 32)), rng.standard_normal((32, 25))),
        ]
        with pytest.raises(OrchestratorError):
            compose_loras_direct_sum(adapters_over_rank, max_k=3, max_rank=48)

        with pytest.raises(OrchestratorError):
            compose_loras_direct_sum([], max_k=3, max_rank=48)

        with pytest.raises(OrchestratorError):
            compose_loras_direct_sum(
                [("bad", rng.standard_normal((8, 32)), rng.standard_normal((32, 16)))],
                max_k=3,
                max_rank=48,
            )


class TestLRUCompositeLoRAManager:
    def test_indexes_124_loras_filters_collinear_and_evicts_lru_without_leak(
        self, tmp_path: Path
    ) -> None:
        mgr = LRUCompositeLoRAManager(
            capacity=64,
            max_cpu_loras=128,
            max_k=3,
            max_rank=48,
            max_overlap=0.70,
            cache_dir=tmp_path / "lora_cache",
        )
        assert mgr.indexed_lora_count == 124

        # Register orthogonal and collinear custom LoRAs on top of 124 (within 128 CPU limit)
        rng = np.random.default_rng(101)
        q, _ = np.linalg.qr(rng.standard_normal((128, 32)))
        a_anchor = q[:, :8].T.astype(np.float32)
        b_anchor = rng.standard_normal((128, 8)).astype(np.float32)
        # Collinear LoRA shares > 95% subspace with anchor
        a_collinear = (a_anchor + 1e-4 * q[:, 8:16].T).astype(np.float32)
        b_collinear = rng.standard_normal((128, 8)).astype(np.float32)
        # Orthogonal LoRA in completely disjoint basis columns
        a_ortho = q[:, 16:24].T.astype(np.float32)
        b_ortho = rng.standard_normal((128, 8)).astype(np.float32)

        mgr.register_lora("custom-anchor", a_anchor, b_anchor)
        mgr.register_lora("custom-collinear", a_collinear, b_collinear)
        mgr.register_lora("custom-ortho", a_ortho, b_ortho)

        selected = mgr.select_orthogonal_loras(
            ["custom-anchor", "custom-collinear", "custom-ortho"], max_k=3
        )
        assert selected == ["custom-anchor", "custom-ortho"]

        # Exceed capacity=64 with 70 unique single-LoRA entries to test LRU eviction
        lora_ids = mgr.list_lora_ids()
        first_entry = mgr.get_or_compose([lora_ids[0]])
        first_path = Path(first_entry["artifact_path"])
        assert first_path.is_file()

        for i in range(1, 64):
            mgr.get_or_compose([lora_ids[i]])
        assert mgr.cache_size == 64

        # Touch lora_ids[0] so it becomes MRU and survives next eviction
        mgr.get_or_compose([lora_ids[0]])
        hits_before = mgr.cache_hits
        assert hits_before >= 1

        # Trigger 6 evictions (indices 1..6 should be evicted, index 0 preserved)
        for i in range(64, 70):
            mgr.get_or_compose([lora_ids[i]])

        assert mgr.cache_size == 64
        assert mgr.eviction_count == 6
        assert first_path.is_file()
        assert len(mgr.active_artifact_paths) == 64
        assert len(list((tmp_path / "lora_cache").glob("*.safetensors"))) == 64

        # Clean close removes remaining files cleanly on Windows
        mgr.close()
        assert mgr.cache_size == 0
        assert len(list((tmp_path / "lora_cache").glob("*.safetensors"))) == 0

    def test_lru_manager_raises_on_k_gt_3_rank_gt_48_and_eviction_breach(
        self, tmp_path: Path
    ) -> None:
        mgr = LRUCompositeLoRAManager(capacity=4, cache_dir=tmp_path / "c")
        ids = mgr.list_lora_ids()
        with pytest.raises(OrchestratorError):
            mgr.select_and_compose(ids[:4], k=4)
        with pytest.raises(OrchestratorError):
            mgr.get_or_compose(ids[:4])

        # Register a rank-32 LoRA; composing two rank-32 LoRAs gives rank=64 > 48
        rng = np.random.default_rng(5)
        mgr.register_lora("r32-a", rng.standard_normal((32, 128)), rng.standard_normal((128, 32)))
        mgr.register_lora("r32-b", rng.standard_normal((32, 128)), rng.standard_normal((128, 32)))
        with pytest.raises(OrchestratorError):
            mgr.get_or_compose(["r32-a", "r32-b"])

        # Simulate eviction invariant breach (exceeding capacity in internal cache)
        for i in range(6):
            mgr._cache[f"corrupt-{i}"] = {"artifact_path": None}
        with pytest.raises(OrchestratorError):
            mgr.get_or_compose([ids[0]])

    def test_register_lora_invalidates_stale_cache_and_validates_centroid_and_init_specs(
        self, tmp_path: Path
    ) -> None:
        rng = np.random.default_rng(77)
        mgr = LRUCompositeLoRAManager(capacity=8, max_rank=48, cache_dir=tmp_path / "re_reg")
        ids = mgr.list_lora_ids()

        a_v1 = rng.standard_normal((8, 128)).astype(np.float32)
        b_v1 = rng.standard_normal((128, 8)).astype(np.float32)
        mgr.register_lora("upd-lora", a_v1, b_v1)
        cached_1 = mgr.get_or_compose(["upd-lora", ids[0]])
        old_artifact = Path(cached_1["artifact_path"])
        assert old_artifact.is_file()
        assert mgr.get_or_compose(["upd-lora", ids[0]])["cache_hit"] is True

        # Re-registering upd-lora must invalidate stale composite cache entries and unlink old artifact
        a_v2 = (a_v1 * 2.5).astype(np.float32)
        b_v2 = (b_v1 * 3.0).astype(np.float32)
        mgr.register_lora("upd-lora", a_v2, b_v2)
        assert not old_artifact.exists()

        cached_2 = mgr.get_or_compose(["upd-lora", ids[0]])
        assert cached_2["cache_hit"] is False
        assert not np.allclose(cached_2["A_comp"], cached_1["A_comp"])

        # Centroid validation in register_lora
        with pytest.raises(OrchestratorError):
            mgr.register_lora("bad-cent-dim", a_v1, b_v1, centroid=np.ones(128))
        with pytest.raises(OrchestratorError):
            bad_c = np.ones(1024)
            bad_c[0] = np.nan
            mgr.register_lora("bad-cent-nan", a_v1, b_v1, centroid=bad_c)

        # __init__ lora_specs validation for rank > max_rank, non-finite weights, and bad centroid
        with pytest.raises(OrchestratorError):
            LRUCompositeLoRAManager(lora_specs=[{"id": "too-big", "rank": 64}], max_rank=48)
        bad_w = np.ones((8, 128), dtype=np.float32)
        bad_w[0, 0] = np.inf
        with pytest.raises(OrchestratorError):
            LRUCompositeLoRAManager(
                lora_specs=[{"id": "nan-spec", "A": bad_w, "B": rng.standard_normal((128, 8))}]
            )
        with pytest.raises(OrchestratorError):
            LRUCompositeLoRAManager(
                lora_specs=[{"id": "bad-c-spec", "rank": 8, "centroid": np.ones((2, 512))}]
            )
        mgr.close()


class TestAutoOrchestratorMiddlewareM4M5:
    def test_m4_three_turn_home_assistant_zigbee_100_percent_apc_hit(self) -> None:
        mw = AutoOrchestratorMiddleware()
        assert mw.lora_manager.indexed_lora_count == 124
        assert mw.indexed_cartridge_count >= 245

        sys_msg = {"role": "system", "content": "You are an expert Home Assistant automation engineer."}
        u1 = {
            "role": "user",
            "content": "Create a Home Assistant Zigbee automation YAML using light.turn_on and ESPHome MQTT.",
        }
        turn1_req = {
            "model": "auto",
            "messages": [sys_msg, u1],
            "reasoning_effort": "xhigh",
            "temperature": 0.0,
            "repetition_penalty": 1.0,
        }
        r1 = mw.route_chat_request(turn1_req)
        meta1 = r1["orchestrator_meta"]

        assert 1 <= len(meta1["selected_loras"]) <= 3
        assert meta1["direct_sum_rank"] <= 48
        assert 1 <= len(meta1["selected_cartridges"]) <= 2
        assert meta1["selected_cartridges"] == sorted(meta1["selected_cartridges"])
        assert meta1["cartridge_margin"] >= 0.15
        assert meta1["first_user_idx"] == 1
        assert "</tool_call>" in r1["stop"]
        assert r1["reasoning_effort"] in {"low", "medium"}
        assert r1["reasoning_effort"] != "xhigh"
        # Anti-loop sampler rewrite on free chat
        assert r1["temperature"] > 0.0
        assert r1["presence_penalty"] >= 0.4

        # prompt_embeds strictly at messages[first_user_idx] with canonical BF16 byte length (2 * K * hidden_size)
        assert "prompt_embeds" in r1["messages"][1]
        assert "prompt_embeds" not in r1["messages"][0]
        pe1 = r1["messages"][1]["prompt_embeds"]
        assert pe1["dtype"] == "bfloat16"
        k_tok, hidden_sz = pe1["shape"]
        raw_bf16 = base64.b64decode(pe1["data_b64"])
        assert len(raw_bf16) == 2 * k_tok * hidden_sz

        # Turn 2: append assistant + second user turn; prompt_embeds MUST stay at messages[1], NOT messages[-1]
        a1 = {"role": "assistant", "content": "Here is the Zigbee automation draft."}
        u2 = {"role": "user", "content": "Add an illuminance below 50 lux condition."}
        r2 = mw.route_chat_request({"model": "auto", "messages": [sys_msg, u1, a1, u2]})
        meta2 = r2["orchestrator_meta"]

        assert meta2["selected_cartridges"] == meta1["selected_cartridges"]
        assert meta2["apc_hit"] is True
        assert "prompt_embeds" in r2["messages"][1]
        assert "prompt_embeds" not in r2["messages"][-1]
        assert r2["messages"][:2] == r1["messages"]

        # Turn 3: append assistant + third user turn with broken tool call quotes
        a2 = {
            "role": "assistant",
            "content": '<tool_call>\n{"name": "edit_file", "arguments": {"path": "automations.yaml", "text": "state = "on""}}\n</tool_call>',
        }
        u3 = {"role": "user", "content": "Verify the final YAML output."}
        r3 = mw.route_chat_request({"model": "auto", "messages": [sys_msg, u1, a1, u2, a2, u3]})
        meta3 = r3["orchestrator_meta"]

        assert meta3["apc_hit"] is True
        assert "prompt_embeds" in r3["messages"][1]
        assert "prompt_embeds" not in r3["messages"][-1]
        assert r3["messages"][:2] == r1["messages"]
        # Verify tool call quote repair ran on turn 3
        repaired_block = r3["messages"][4]["content"].split("<tool_call>", 1)[1].split("</tool_call>", 1)[0].strip()
        assert json.loads(repaired_block)["arguments"]["text"] == 'state = "on"'

    def test_m4_missing_tool_stop_guard_raises_orchestrator_error(self) -> None:
        mw = AutoOrchestratorMiddleware()
        with pytest.raises(OrchestratorError):
            mw.route_chat_request(
                {
                    "model": "auto",
                    "messages": [{"role": "user", "content": "Create a Home Assistant automation"}],
                    "disable_stop_guard": True,
                }
            )

        with pytest.raises(OrchestratorError):
            mw.validate_routed_payload({"stop": ["<|im_end|>"]})

    def test_m5_off_context_quicksort_bypass_and_asgi_http_400_zero_mutation(self) -> None:
        captured_forwarded: list[dict[str, Any]] = []

        async def downstream_app(scope: dict[str, Any], receive: Any, send: Any) -> None:
            chunks: list[bytes] = []
            while True:
                event = await receive()
                if event["type"] == "http.request":
                    chunks.append(event.get("body", b""))
                    if not event.get("more_body", False):
                        break
                else:
                    break
            payload = json.loads(b"".join(chunks).decode("utf-8"))
            captured_forwarded.append(payload)
            out = json.dumps({"ok": True, "forwarded_model": payload["model"]}).encode("utf-8")
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [(b"content-type", b"application/json")],
                }
            )
            await send({"type": "http.response.body", "body": out})

        mw = AutoOrchestratorMiddleware(app=downstream_app)

        # M5 happy path: off-context query -> 0 Cartridges, messages untouched, reasoning_effort="low"
        quicksort_req = {
            "model": "auto",
            "messages": [{"role": "user", "content": "Write quicksort in Python"}],
        }
        status, _, resp_bytes = _run_asgi(
            mw, "POST", "/v1/chat/completions", json.dumps(quicksort_req).encode("utf-8")
        )
        assert status == 200
        assert json.loads(resp_bytes.decode("utf-8"))["ok"] is True
        assert len(captured_forwarded) == 1
        forwarded = captured_forwarded[0]
        meta = forwarded["orchestrator_meta"]

        assert meta["selected_cartridges"] == []
        assert meta["cartridge_margin"] < 0.15
        assert len(meta["selected_loras"]) <= 1
        assert forwarded["reasoning_effort"] == "low"
        assert forwarded["messages"] == quicksort_req["messages"]
        assert "prompt_embeds" not in forwarded["messages"][0]
        assert "</tool_call>" in forwarded["stop"]

        # M5 negative boundary: malformed JSON returns HTTP 400 with ZERO state mutation
        snapshot_before = (
            mw.lora_manager.cache_size,
            mw.lora_manager.cache_hits,
            mw.lora_manager.cache_misses,
            mw.lora_manager.eviction_count,
            mw.request_count,
            len(mw._apc_prefix_cache),
        )
        status_bad, _, body_bad = _run_asgi(
            mw, "POST", "/v1/chat/completions", b'{"model": "auto", "messages": [BAD_JSON'
        )
        assert status_bad == 400
        assert "error" in json.loads(body_bad.decode("utf-8"))
        snapshot_after = (
            mw.lora_manager.cache_size,
            mw.lora_manager.cache_hits,
            mw.lora_manager.cache_misses,
            mw.lora_manager.eviction_count,
            mw.request_count,
            len(mw._apc_prefix_cache),
        )
        assert snapshot_after == snapshot_before


class TestCLISubprocess:
    def _env(self) -> dict[str, str]:
        env = os.environ.copy()
        src_path = str(REPO_ROOT / "src")
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{src_path}{os.pathsep}{existing}" if existing else src_path
        return env

    def test_cli_subcommands_and_verify_all_subprocess(self, tmp_path: Path) -> None:
        env = self._env()

        res_inspect = subprocess.run(
            [sys.executable, "-m", "cartridge_forge.cli", "inspect-model", "--models", str(MODELS_JSON)],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert res_inspect.returncode == 0, res_inspect.stderr
        inspect_data = json.loads(res_inspect.stdout)
        assert set(inspect_data["profiles"].keys()) >= {"qwen3.8-27b", "inkling-2-mini", "qwen4-hybrid-moe"}

        res_part = subprocess.run(
            [
                sys.executable,
                "-m",
                "cartridge_forge.cli",
                "partition-swarm",
                "--datasets",
                str(DATASETS_JSON),
                "--commercial-only",
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert res_part.returncode == 0, res_part.stderr
        part_data = json.loads(res_part.stdout)
        assert part_data["total_loras"] == 124
        assert part_data["total_cartridges"] == 245
        assert part_data["commercial_only"] is True

        res_kvtc = subprocess.run(
            [sys.executable, "-m", "cartridge_forge.cli", "benchmark-kvtc"],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert res_kvtc.returncode == 0, res_kvtc.stderr
        kvtc_data = json.loads(res_kvtc.stdout)
        assert kvtc_data["compression_ratio"] >= 16.0
        assert kvtc_data["cosine_similarity"] >= 0.995

        out_manifest = tmp_path / "verify_all_manifest.json"
        res_verify = subprocess.run(
            [
                sys.executable,
                "-m",
                "cartridge_forge.cli",
                "verify-all",
                "--models",
                str(MODELS_JSON),
                "--datasets",
                str(DATASETS_JSON),
                "--benchmarks",
                str(BENCHMARKS_JSON),
                "--output",
                str(out_manifest),
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert res_verify.returncode == 0, res_verify.stderr
        assert out_manifest.is_file()
        manifest = json.loads(out_manifest.read_text(encoding="utf-8"))
        assert manifest["status"] == "PASS"
        assert manifest["m3_swarm_partition"]["total_loras"] == 124
        assert manifest["m3_swarm_partition"]["total_cartridges_all"] >= 245
        assert manifest["m3_swarm_partition"]["total_cartridges_commercial_only"] == 245
        assert manifest["m3_benchmark_gates"]["pass_pow_4"] == pytest.approx(1.0 / 70.0)
        assert manifest["m4_orchestrator_apc"]["turn_1_to_3_apc_hit"] is True
        assert manifest["m5_off_context_bypass"]["selected_cartridges_count"] == 0
