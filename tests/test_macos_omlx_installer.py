"""RED-to-GREEN tests for macOS oMLX v0.8.6rc1 Qwen4 256K+MTP proxy and installer (M3..M5)."""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
import safetensors.numpy as stn

from cartridge_forge.gguf_lora_trainer import write_gguf_lora_adapter
from cartridge_forge.installer import InstallerError, detect_hardware_profile, run_install

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
QWEN4_LOCAL_MODEL_ID = "qwen4-35b-a3b-oq25e-mtp"
QWEN4_OMLX_MODEL = "mlx-community/Qwen4-35B-A3B-oQ2.5e-mtp"
QWEN4_GGUF_REPO = "unsloth/Qwen4-35B-A3B-GGUF"


def _load_proxy_module() -> Any:
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    return importlib.import_module("omlx_qwen4_proxy")


def _write_raw_gguf_v3(
    path: Path,
    *,
    alpha: float | None = 16.0,
    tensors: list[tuple[str, list[int], np.ndarray]] | None = None,
) -> Path:
    """Write a minimal GGUF v3 file allowing malformed LoRA cases for negative tests."""
    magic = b"GGUF"
    version = 3
    tensor_list = tensors or []

    def _pack_str(val: str) -> bytes:
        raw = val.encode("utf-8")
        return struct.pack("<Q", len(raw)) + raw

    kv_entries: list[tuple[str, int, bytes]] = [
        ("general.type", 8, _pack_str("adapter")),
        ("general.architecture", 8, _pack_str("qwen4exp")),
        ("adapter.type", 8, _pack_str("lora")),
    ]
    if alpha is not None:
        kv_entries.append(("adapter.lora.alpha", 6, struct.pack("<f", float(alpha))))

    hdr = bytearray()
    hdr.extend(struct.pack("<4sIQQ", magic, version, len(tensor_list), len(kv_entries)))
    for key, vtype, encoded in kv_entries:
        hdr.extend(_pack_str(key))
        hdr.extend(struct.pack("<I", vtype))
        hdr.extend(encoded)

    alignment = 32
    data_offset = 0
    payloads: list[tuple[int, bytes]] = []
    for name, dims, arr in tensor_list:
        rem = data_offset % alignment
        if rem:
            data_offset += alignment - rem
        raw_bytes = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        hdr.extend(_pack_str(name))
        hdr.extend(struct.pack("<I", len(dims)))
        hdr.extend(struct.pack(f"<{len(dims)}Q", *dims))
        hdr.extend(struct.pack("<IQ", 0, data_offset))
        payloads.append((data_offset, raw_bytes))
        data_offset += len(raw_bytes)

    hdr_rem = len(hdr) % alignment
    if hdr_rem:
        hdr.extend(b"\x00" * (alignment - hdr_rem))

    data_buf = bytearray()
    for off, raw_bytes in payloads:
        if len(data_buf) < off:
            data_buf.extend(b"\x00" * (off - len(data_buf)))
        data_buf.extend(raw_bytes)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(hdr) + bytes(data_buf))
    return path


def _build_synthetic_qwen4_gguf_lora(
    path: Path,
    *,
    rank: int = 4,
    d_in: int = 32,
    d_out: int = 24,
    alpha: float = 16.0,
    seed: int = 11,
) -> tuple[Path, dict[str, tuple[np.ndarray, np.ndarray]]]:
    rng = np.random.default_rng(seed)
    pairs = {
        "blk.0.attn_q.weight": (
            (0.05 * rng.standard_normal((rank, d_in))).astype(np.float32),
            (0.05 * rng.standard_normal((d_out, rank))).astype(np.float32),
        ),
        "blk.0.ffn_gate_shexp.weight": (
            (0.05 * rng.standard_normal((rank, d_in))).astype(np.float32),
            (0.05 * rng.standard_normal((d_out, rank))).astype(np.float32),
        ),
    }
    write_gguf_lora_adapter(
        output_path=path,
        architecture="qwen4exp",
        alpha=alpha,
        lora_pairs=pairs,
    )
    return path, pairs


class _FakeProxyEngine:
    """Lightweight test engine implementing the async proxy contract for ASGI tests."""

    def __init__(self, tmp_path: Path, *, fail_apply: bool = False) -> None:
        self.tmp_path = tmp_path
        self.cache_root = tmp_path / "mlx_cache"
        self.fail_apply = fail_apply
        self.active_adapter: str | None = None
        self.active_scale: float | None = None
        self.received_chat_payloads: list[dict[str, Any]] = []
        self.apply_calls: list[dict[str, Any]] = []

    async def health(self) -> dict[str, Any]:
        mtp_allowed = os.environ.get("M5_MLX_QWEN4_MTP", "1").strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
        )
        return {
            "status": "ok",
            "model": QWEN4_LOCAL_MODEL_ID,
            "context_length": 262144,
            "mtp_enabled": mtp_allowed,
            "lora_adapter": self.active_adapter,
        }

    async def list_models(self) -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": QWEN4_LOCAL_MODEL_ID,
                    "object": "model",
                    "owned_by": "omlx",
                }
            ],
        }

    async def get_lora_adapters(self) -> dict[str, Any]:
        return {
            "active_adapter": self.active_adapter,
            "scale": self.active_scale,
            "adapters": (
                [{"path": self.active_adapter, "scale": self.active_scale}]
                if self.active_adapter is not None
                else []
            ),
        }

    async def apply_lora_adapter(
        self,
        adapter_path: str | None,
        *,
        scale: float = 1.0,
    ) -> dict[str, Any]:
        self.apply_calls.append({"path": adapter_path, "scale": scale})
        if self.fail_apply:
            raise RuntimeError("Upstream oMLX child restart failed")
        self.active_adapter = adapter_path
        self.active_scale = scale if adapter_path is not None else None
        mtp_allowed = os.environ.get("M5_MLX_QWEN4_MTP", "1").strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
        )
        return {
            "status": "ok",
            "active_adapter": self.active_adapter,
            "scale": self.active_scale,
            "mtp_enabled": mtp_allowed,
        }

    async def forward_chat_completions(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.received_chat_payloads.append(payload)
        return {
            "id": "chatcmpl-test-qwen4",
            "object": "chat.completion",
            "model": payload.get("model", QWEN4_LOCAL_MODEL_ID),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "verified-qwen4-ok"},
                    "finish_reason": "stop",
                }
            ],
        }


# ---------------------------------------------------------------------------
# M3: scripts/omlx_qwen4_proxy.py — Settings, Cmd, GGUF->MLX, APC, ASGI
# ---------------------------------------------------------------------------


def test_write_model_settings_qwen4_256k_mtp_and_unpins_others(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proxy = _load_proxy_module()
    data_dir = tmp_path / "omlx_data"
    data_dir.mkdir(parents=True)
    existing = {
        "version": 2,
        "models": {
            "inkling-2-mini-oq3e-mtp": {
                "max_context_window": 131072,
                "is_pinned": True,
                "is_default": True,
            }
        },
    }
    (data_dir / "model_settings.json").write_text(json.dumps(existing), encoding="utf-8")

    monkeypatch.delenv("M5_MLX_QWEN4_MTP", raising=False)
    settings_path = proxy.write_model_settings(data_dir, model_id=QWEN4_LOCAL_MODEL_ID)
    assert settings_path == data_dir / "model_settings.json"
    doc = json.loads(settings_path.read_text(encoding="utf-8"))
    assert doc["version"] == 2

    q4 = doc["models"][QWEN4_LOCAL_MODEL_ID]
    assert q4["max_context_window"] == 262144
    assert q4["qwen4_ple_ssd_offload"] is True
    assert q4["turboquant_kv_enabled"] is True
    assert q4["turboquant_kv_scheme"] == "turboquant"
    assert q4["turboquant_kv_bits"] == 4
    assert q4["turboquant_skip_last"] is True
    assert q4["mtp_enabled"] is True
    assert q4["is_pinned"] is True
    assert q4["is_default"] is True
    assert q4.get("lora_adapter") is None
    assert doc["models"]["inkling-2-mini-oq3e-mtp"]["is_pinned"] is False
    assert doc["models"]["inkling-2-mini-oq3e-mtp"]["is_default"] is False

    # Active LoRA preserves built-in Lightning MTP for Qwen4 (only vlm_mtp/dflash conflict)
    adapter_dir = tmp_path / "adapters" / "coder"
    adapter_dir.mkdir(parents=True)
    proxy.write_model_settings(
        data_dir,
        model_id=QWEN4_LOCAL_MODEL_ID,
        lora_adapter=str(adapter_dir),
    )
    doc_lora = json.loads(settings_path.read_text(encoding="utf-8"))
    assert doc_lora["models"][QWEN4_LOCAL_MODEL_ID]["lora_adapter"] == str(adapter_dir)
    assert doc_lora["models"][QWEN4_LOCAL_MODEL_ID]["mtp_enabled"] is True

    # Env M5_MLX_QWEN4_MTP="0" disables MTP even without LoRA
    monkeypatch.setenv("M5_MLX_QWEN4_MTP", "0")
    proxy.write_model_settings(data_dir, model_id=QWEN4_LOCAL_MODEL_ID, lora_adapter=None)
    doc_env_off = json.loads(settings_path.read_text(encoding="utf-8"))
    assert doc_env_off["models"][QWEN4_LOCAL_MODEL_ID]["mtp_enabled"] is False


def test_build_omlx_server_cmd_enforces_24gb_memory_and_cache_flags(tmp_path: Path) -> None:
    proxy = _load_proxy_module()
    model_dir = tmp_path / "models"
    data_dir = tmp_path / "data"
    cmd = proxy.build_omlx_server_cmd(
        omlx_bin="/opt/omlx/bin/omlx",
        model_dir=model_dir,
        data_dir=data_dir,
        host="127.0.0.1",
        port=18081,
    )
    assert isinstance(cmd, list)
    assert cmd[0] == "/opt/omlx/bin/omlx"
    assert "serve" in cmd

    def _flag_val(flag: str) -> str:
        idx = cmd.index(flag)
        return cmd[idx + 1]

    assert _flag_val("--model-dir") == str(model_dir)
    assert _flag_val("--host") == "127.0.0.1"
    assert _flag_val("--port") == "18081"
    assert _flag_val("--memory-guard-gb") == "20.0"
    assert _flag_val("--hot-cache-max-size") == "0"
    assert "--hot-cache-write-through" in cmd
    assert _flag_val("--max-concurrent-requests") == "1"


def test_convert_gguf_lora_to_mlx_parity_caching_scale_and_negatives(tmp_path: Path) -> None:
    proxy = _load_proxy_module()
    rank, d_in, d_out, alpha = 4, 32, 24, 16.0
    gguf_path, pairs = _build_synthetic_qwen4_gguf_lora(
        tmp_path / "qwen4_test.gguf",
        rank=rank,
        d_in=d_in,
        d_out=d_out,
        alpha=alpha,
        seed=17,
    )
    cache_root = tmp_path / "mlx_cache"

    out_dir_1 = Path(proxy.convert_gguf_lora_to_mlx(gguf_path, cache_root, scale_multiplier=1.0))
    adapters_file = out_dir_1 / "adapters.safetensors"
    config_file = out_dir_1 / "adapter_config.json"
    assert adapters_file.is_file()
    assert config_file.is_file()

    loaded = stn.load_file(str(adapters_file))
    cfg = json.loads(config_file.read_text(encoding="utf-8"))
    expected_scale = alpha / float(rank)
    assert cfg["scale"] == pytest.approx(expected_scale, rel=0, abs=1e-6)
    assert cfg["lora_parameters"]["scale"] == pytest.approx(expected_scale, rel=0, abs=1e-6)

    rng = np.random.default_rng(99)
    x = rng.normal(0.0, 1.0, size=(3, d_in)).astype(np.float32)
    key_map = {
        "blk.0.attn_q.weight": "model.layers.0.self_attn.q_proj",
        "blk.0.ffn_gate_shexp.weight": "model.layers.0.mlp.shared_expert.gate_proj",
    }
    for gguf_k, hf_k in key_map.items():
        a_gguf, b_gguf = pairs[gguf_k]
        y_gguf = expected_scale * ((x @ a_gguf.T) @ b_gguf.T)
        lora_a = loaded[f"{hf_k}.lora_a"]
        lora_b = loaded[f"{hf_k}.lora_b"]
        assert lora_a.shape == (d_in, rank)
        assert lora_b.shape == (rank, d_out)
        y_mlx = cfg["scale"] * ((x @ lora_a) @ lora_b)
        max_abs_diff = float(np.max(np.abs(y_mlx - y_gguf)))
        assert max_abs_diff < 1e-6

    # SHA-256 cache hit reuses existing files without rewriting
    mtime_before = adapters_file.stat().st_mtime_ns
    out_dir_cached = Path(
        proxy.convert_gguf_lora_to_mlx(gguf_path, cache_root, scale_multiplier=1.0)
    )
    assert out_dir_cached == out_dir_1
    assert adapters_file.stat().st_mtime_ns == mtime_before

    # scale_multiplier != 1.0 propagation
    out_dir_scaled = Path(
        proxy.convert_gguf_lora_to_mlx(gguf_path, cache_root, scale_multiplier=0.5)
    )
    assert out_dir_scaled != out_dir_1
    cfg_scaled = json.loads((out_dir_scaled / "adapter_config.json").read_text(encoding="utf-8"))
    assert cfg_scaled["scale"] == pytest.approx(expected_scale * 0.5, rel=0, abs=1e-6)
    loaded_scaled = stn.load_file(str(out_dir_scaled / "adapters.safetensors"))
    a_gguf, b_gguf = pairs["blk.0.ffn_gate_shexp.weight"]
    y_gguf_scaled = (expected_scale * 0.5) * ((x @ a_gguf.T) @ b_gguf.T)
    y_mlx_scaled = cfg_scaled["scale"] * (
        (x @ loaded_scaled["model.layers.0.mlp.shared_expert.gate_proj.lora_a"])
        @ loaded_scaled["model.layers.0.mlp.shared_expert.gate_proj.lora_b"]
    )
    assert float(np.max(np.abs(y_mlx_scaled - y_gguf_scaled))) < 1e-6

    # Negative rejections
    # 1. Path traversal (..)
    with pytest.raises((ValueError, RuntimeError)):
        proxy.convert_gguf_lora_to_mlx(tmp_path / ".." / "escape.gguf", cache_root)
    # 2. Missing file
    with pytest.raises((ValueError, FileNotFoundError, RuntimeError)):
        proxy.convert_gguf_lora_to_mlx(tmp_path / "nonexistent.gguf", cache_root)
    # 3. Non-GGUF file
    non_gguf = tmp_path / "not_gguf.gguf"
    non_gguf.write_bytes(b"NOT_GGUF_DATA_123456")
    with pytest.raises((ValueError, RuntimeError)):
        proxy.convert_gguf_lora_to_mlx(non_gguf, cache_root)
    # 4. Orphan A without B
    orphan = _write_raw_gguf_v3(
        tmp_path / "orphan.gguf",
        alpha=16.0,
        tensors=[("blk.0.attn_q.weight.lora_a", [32, 4], np.ones((4, 32), dtype=np.float32))],
    )
    with pytest.raises((ValueError, RuntimeError)):
        proxy.convert_gguf_lora_to_mlx(orphan, cache_root)
    # 5. Mismatched ranks
    bad_rank = _write_raw_gguf_v3(
        tmp_path / "bad_rank.gguf",
        alpha=16.0,
        tensors=[
            ("blk.0.attn_q.weight.lora_a", [32, 4], np.ones((4, 32), dtype=np.float32)),
            ("blk.0.attn_q.weight.lora_b", [8, 24], np.ones((24, 8), dtype=np.float32)),
        ],
    )
    with pytest.raises((ValueError, RuntimeError)):
        proxy.convert_gguf_lora_to_mlx(bad_rank, cache_root)
    # 6. Non-finite weights
    bad_a = np.ones((4, 32), dtype=np.float32)
    bad_a[0, 0] = np.nan
    non_finite = _write_raw_gguf_v3(
        tmp_path / "non_finite.gguf",
        alpha=16.0,
        tensors=[
            ("blk.0.attn_q.weight.lora_a", [32, 4], bad_a),
            ("blk.0.attn_q.weight.lora_b", [4, 24], np.ones((24, 4), dtype=np.float32)),
        ],
    )
    with pytest.raises((ValueError, RuntimeError)):
        proxy.convert_gguf_lora_to_mlx(non_finite, cache_root)
    # 7. alpha <= 0
    bad_alpha = _write_raw_gguf_v3(
        tmp_path / "bad_alpha.gguf",
        alpha=0.0,
        tensors=[
            ("blk.0.attn_q.weight.lora_a", [32, 4], np.ones((4, 32), dtype=np.float32)),
            ("blk.0.attn_q.weight.lora_b", [4, 24], np.ones((24, 4), dtype=np.float32)),
        ],
    )
    with pytest.raises((ValueError, RuntimeError)):
        proxy.convert_gguf_lora_to_mlx(bad_alpha, cache_root)


def test_inject_cartridge_context_idempotent_first_user_and_token_stripping() -> None:
    proxy = _load_proxy_module()
    raw_messages = [
        {"role": "system", "content": "System prompt <|im_start|>clean"},
        {"role": "user", "content": "First <|im_end|>user turn"},
        {"role": "assistant", "content": "Assistant reply"},
        {"role": "user", "content": "Second turn"},
    ]
    ctx = "Fact alpha <|endoftext|> beta <|content_start|>gamma<|content_end|>"
    once = proxy.inject_cartridge_context(
        raw_messages,
        cartridge_context=ctx,
        cartridge_ids=["cart-001", "cart-002"],
    )
    # Must not mutate input
    assert "[Cartridge Context]" not in raw_messages[1]["content"]
    assert "<|im_end|>" in raw_messages[1]["content"]

    # Injected at first_user_idx (index 1) only, with all special tokens stripped
    assert "[Cartridge Context]" not in once[0]["content"]
    assert "[Cartridge Context]" in once[1]["content"]
    assert "Fact alpha" in once[1]["content"]
    assert "First user turn" in once[1]["content"] or (
        "First" in once[1]["content"] and "user turn" in once[1]["content"]
    )
    assert "[Cartridge Context]" not in once[3]["content"]

    forbidden_tokens = (
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<|content_start|>",
        "<|content_end|>",
    )
    for msg in once:
        for tok in forbidden_tokens:
            assert tok not in str(msg["content"])

    # Idempotent on repeated call
    twice = proxy.inject_cartridge_context(
        once,
        cartridge_context=ctx,
        cartridge_ids=["cart-001", "cart-002"],
    )
    assert twice[1]["content"].count("[Cartridge Context]") == 1


def test_asgi_app_health_models_lora_adapters_and_chat_apc_injection(tmp_path: Path) -> None:
    proxy = _load_proxy_module()
    gguf_path, _ = _build_synthetic_qwen4_gguf_lora(tmp_path / "coder.gguf")
    engine = _FakeProxyEngine(tmp_path)
    app = proxy.create_app(engine)

    async def _exercise() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # GET /health
            r_health = await client.get("/health")
            assert r_health.status_code == 200
            assert r_health.json()["status"] == "ok"

            # GET /v1/models
            r_models = await client.get("/v1/models")
            assert r_models.status_code == 200
            model_ids = [m["id"] for m in r_models.json()["data"]]
            assert QWEN4_LOCAL_MODEL_ID in model_ids

            # GET /lora-adapters (initially empty)
            r_get_lora = await client.get("/lora-adapters")
            assert r_get_lora.status_code == 200
            assert r_get_lora.json()["active_adapter"] is None

            # POST /lora-adapters -> 200 single active + scale (MTP stays enabled)
            r_post_ok = await client.post(
                "/lora-adapters",
                json={"adapters": [{"path": str(gguf_path), "scale": 0.75}]},
            )
            assert r_post_ok.status_code == 200
            body_ok = r_post_ok.json()
            assert body_ok["scale"] == pytest.approx(0.75)
            assert body_ok["active_adapter"] is not None
            assert body_ok["mtp_enabled"] is True
            r_health_lora = await client.get("/health")
            assert r_health_lora.status_code == 200
            assert r_health_lora.json()["mtp_enabled"] is True

            # POST /lora-adapters -> 400 on >1 active adapters
            r_post_multi = await client.post(
                "/lora-adapters",
                json={
                    "adapters": [
                        {"path": str(gguf_path), "scale": 0.5},
                        {"path": str(gguf_path), "scale": 0.5},
                    ]
                },
            )
            assert r_post_multi.status_code == 400

            # POST /lora-adapters -> 400 on path traversal
            r_post_trav = await client.post(
                "/lora-adapters",
                json={"adapters": [{"path": "../escape/bad.gguf", "scale": 1.0}]},
            )
            assert r_post_trav.status_code == 400

            # POST /lora-adapters -> 400 on negative scale
            r_post_neg = await client.post(
                "/lora-adapters",
                json={"adapters": [{"path": str(gguf_path), "scale": -0.25}]},
            )
            assert r_post_neg.status_code == 400

            # POST /v1/chat/completions with APC [Cartridge Context] injection
            r_chat = await client.post(
                "/v1/chat/completions",
                json={
                    "model": QWEN4_LOCAL_MODEL_ID,
                    "messages": [{"role": "user", "content": "Explain KV cache."}],
                    "cartridge_context": "KVTC uses TurboQuant 4-bit.",
                    "cartridge_ids": ["kvtc-1"],
                },
            )
            assert r_chat.status_code == 200
            assert r_chat.json()["choices"][0]["message"]["content"] == "verified-qwen4-ok"
            assert len(engine.received_chat_payloads) == 1
            fwd_msgs = engine.received_chat_payloads[0]["messages"]
            assert "[Cartridge Context]" in fwd_msgs[0]["content"]
            assert "KVTC uses TurboQuant 4-bit." in fwd_msgs[0]["content"]

    asyncio.run(_exercise())


def test_asgi_app_post_lora_adapters_returns_502_on_runtime_error(tmp_path: Path) -> None:
    proxy = _load_proxy_module()
    gguf_path, _ = _build_synthetic_qwen4_gguf_lora(tmp_path / "fail_apply.gguf")
    failing_engine = _FakeProxyEngine(tmp_path, fail_apply=True)
    app = proxy.create_app(failing_engine)

    async def _exercise() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r_fail = await client.post(
                "/lora-adapters",
                json={"adapters": [{"path": str(gguf_path), "scale": 1.0}]},
            )
            assert r_fail.status_code == 502

    asyncio.run(_exercise())


# ---------------------------------------------------------------------------
# M4: macOS oMLX v0.8.6rc1 Installer, Wheel Resolver & Shell Wrappers
# ---------------------------------------------------------------------------


def test_omlx_wheel_url_for_python_supported_and_rejected() -> None:
    from cartridge_forge.installer import omlx_wheel_url_for_python

    for py_ver, tag in (("3.11", "cp311"), ("3.12", "cp312"), ("3.13", "cp313")):
        url = omlx_wheel_url_for_python(py_ver)
        assert "v0.8.6rc1" in url
        assert f"{tag}-{tag}" in url
        assert url.endswith(".whl")
        assert url.startswith("https://")

    for bad_ver in ("3.10", "3.9", "2.7", ""):
        with pytest.raises((ValueError, InstallerError)):
            omlx_wheel_url_for_python(bad_ver)


def _find_bash() -> str:
    if sys.platform == "win32":
        for cand in (
            Path("C:/Program Files/Git/bin/bash.exe"),
            Path("C:/Program Files/Git/usr/bin/bash.exe"),
        ):
            if cand.is_file():
                return str(cand)
    bash_path = shutil.which("bash")
    assert bash_path, "bash is required on PATH to verify shell scripts"
    return bash_path


def test_install_qwen4_sh_with_mlx_only_dry_run_json_and_zero_gguf(tmp_path: Path) -> None:
    sh_script = REPO_ROOT / "install_qwen4.sh"
    macos_script = REPO_ROOT / "install_qwen4_macos.sh"
    assert sh_script.is_file()
    assert macos_script.is_file(), "Missing install_qwen4_macos.sh"
    bash_exe = _find_bash()

    syntax = subprocess.run(
        [bash_exe, "-n", sh_script.name, macos_script.name],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert syntax.returncode == 0, syntax.stderr

    proc = subprocess.run(
        [
            bash_exe,
            sh_script.name,
            "--install-dir",
            (tmp_path / "qwen4_mlx_only").as_posix(),
            "--with-mlx",
            "--mlx-only",
            "--dry-run",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"
    payload = json.loads(proc.stdout)
    assert payload["status"] == "DRY_RUN"
    assert payload["mlx_enabled"] is True

    mlx_plugin = payload["mlx_plugin"]
    assert mlx_plugin["omlx_model"] == QWEN4_OMLX_MODEL
    assert mlx_plugin["omlx_version"] == "v0.8.6rc1"
    assert mlx_plugin["context_length"] == 262144
    assert mlx_plugin["qwen4_ple_ssd_offload"] is True
    assert mlx_plugin["turboquant_kv_bits"] == 4
    assert mlx_plugin["mtp_enabled"] is True

    gguf_downloads = [
        item for item in payload["planned_downloads"] if item.get("repo_id") == QWEN4_GGUF_REPO
    ]
    assert len(gguf_downloads) == 0


def test_install_qwen4_macos_sh_dry_run_exits_zero_with_valid_json(tmp_path: Path) -> None:
    macos_script = REPO_ROOT / "install_qwen4_macos.sh"
    assert macos_script.is_file(), "Missing install_qwen4_macos.sh"
    bash_exe = _find_bash()

    proc = subprocess.run(
        [
            bash_exe,
            macos_script.name,
            "--install-dir",
            (tmp_path / "qwen4_macos").as_posix(),
            "--dry-run",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"
        payload = json.loads(proc.stdout)
        assert payload["status"] == "DRY_RUN"
        assert payload["mlx_enabled"] is True
        assert payload["mlx_plugin"]["omlx_model"] == QWEN4_OMLX_MODEL
        assert payload["mlx_plugin"]["omlx_version"] == "v0.8.6rc1"
        assert payload["mlx_plugin"]["context_length"] == 262144
        assert payload["mlx_plugin"]["mtp_enabled"] is True
        gguf_downloads = [
            item for item in payload["planned_downloads"] if item.get("repo_id") == QWEN4_GGUF_REPO
        ]
        assert len(gguf_downloads) == 0
    else:
        assert proc.returncode == 1, f"expected platform guard exit 1; stdout={proc.stdout}"
        err_payload = json.loads(proc.stderr)
        assert err_payload["status"] == "ERROR"
        assert "Apple Silicon macOS (Darwin arm64)" in err_payload["error"]


def test_installer_model_both_with_mlx_baseline_preserved(tmp_path: Path) -> None:
    hw_mac = detect_hardware_profile(
        os_name="darwin",
        machine="arm64",
        cpu_flags=["asimd"],
        cpu_model="Apple Silicon ARM64",
        physical_cores=10,
        logical_threads=10,
        ram_gb=24.0,
        probe_nvidia=False,
    )
    plan_both = run_install(
        tmp_path / "both_mlx",
        model="both",
        with_mlx=True,
        dry_run=True,
        hw_profile=hw_mac,
    )
    assert plan_both["mlx_enabled"] is True
    assert plan_both["mlx_plugin"]["omlx_model"] == "mlx-community/Inkling-2-Mini-oQ3e-mtp"


def test_real_omlx_proxy_engine_http_reload_and_subprocess_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    import tarfile
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    del tarfile, io
    proxy = _load_proxy_module()
    gguf_path, _ = _build_synthetic_qwen4_gguf_lora(tmp_path / "loras" / "coder.gguf")
    data_dir = tmp_path / "omlx_data"
    cache_root = tmp_path / "lora_cache"

    upstream_calls: list[tuple[str, str, dict[str, Any] | None]] = []
    unload_status = {"code": 200}

    class _MockOmlxHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            del format, args

        def do_GET(self) -> None:
            upstream_calls.append(("GET", self.path, None))
            if self.path == "/v1/models":
                body = json.dumps(
                    {
                        "object": "list",
                        "data": [{"id": QWEN4_LOCAL_MODEL_ID, "object": "model"}],
                    }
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
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length > 0 else b""
            parsed = json.loads(raw.decode("utf-8")) if raw else None
            upstream_calls.append(("POST", self.path, parsed))

            if self.path == f"/v1/models/{QWEN4_LOCAL_MODEL_ID}/unload":
                code = unload_status["code"]
                self.send_response(code)
                self.end_headers()
                return
            if self.path == f"/v1/models/{QWEN4_LOCAL_MODEL_ID}/load":
                self.send_response(200)
                self.end_headers()
                return
            if self.path == "/v1/chat/completions":
                if parsed and parsed.get("stream"):
                    sse = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n'
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(sse)))
                    self.end_headers()
                    self.wfile.write(sse)
                    return
                resp = json.dumps(
                    {
                        "id": "chatcmpl-real",
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}],
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)
                return
            self.send_response(404)
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockOmlxHandler)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        monkeypatch.delenv("M5_MLX_QWEN4_MTP", raising=False)
        engine = proxy.OmlxQwen4ProxyEngine(
            data_dir=data_dir,
            lora_dir=tmp_path / "loras",
            cache_root=cache_root,
            upstream_host="127.0.0.1",
            upstream_port=port,
            model_id=QWEN4_LOCAL_MODEL_ID,
            start_subprocess=False,
        )

        async def _exercise_real() -> None:
            try:
                h0 = await engine.health()
                assert h0["mtp_enabled"] is True
                assert h0["upstream"] == "unmanaged"

                models = await engine.list_models()
                assert models["data"][0]["id"] == QWEN4_LOCAL_MODEL_ID

                res_lora = await engine.apply_lora_adapter(str(gguf_path), scale=0.6)
                assert res_lora["mtp_enabled"] is True
                assert res_lora["scale"] == pytest.approx(0.6)
                assert res_lora["active_adapter"] is not None

                settings_doc = json.loads((data_dir / "model_settings.json").read_text(encoding="utf-8"))
                assert settings_doc["models"][QWEN4_LOCAL_MODEL_ID]["mtp_enabled"] is True
                assert settings_doc["models"][QWEN4_LOCAL_MODEL_ID]["lora_adapter"] == res_lora["active_adapter"]

                post_paths = [p for m, p, _ in upstream_calls if m == "POST"]
                assert f"/v1/models/{QWEN4_LOCAL_MODEL_ID}/unload" in post_paths
                assert f"/v1/models/{QWEN4_LOCAL_MODEL_ID}/load" in post_paths

                # 404/409 on unload must be ignored gracefully
                upstream_calls.clear()
                unload_status["code"] = 404
                res_clear = await engine.apply_lora_adapter(None)
                assert res_clear["active_adapter"] is None
                assert res_clear["mtp_enabled"] is True
                post_paths_clear = [p for m, p, _ in upstream_calls if m == "POST"]
                assert post_paths_clear == [
                    f"/v1/models/{QWEN4_LOCAL_MODEL_ID}/unload",
                    f"/v1/models/{QWEN4_LOCAL_MODEL_ID}/load",
                ]

                # 500 on unload must fail closed with RuntimeError
                unload_status["code"] = 500
                with pytest.raises(RuntimeError):
                    await engine.apply_lora_adapter(str(gguf_path), scale=0.5)

                # forward_chat_completions & stream_chat_completions sanitize internal keys
                chat_resp = await engine.forward_chat_completions(
                    {
                        "model": QWEN4_LOCAL_MODEL_ID,
                        "messages": [{"role": "user", "content": "hi"}],
                        "cartridge_context": "secret ctx",
                        "cartridge_ids": ["c1"],
                        "lora_adapter": "coder",
                        "extra_body": {"cartridge_context": "x", "temperature": 0.2},
                    }
                )
                assert chat_resp["id"] == "chatcmpl-real"
                fwd_chat_body = [b for m, p, b in upstream_calls if m == "POST" and p == "/v1/chat/completions"][-1]
                assert "cartridge_context" not in fwd_chat_body
                assert "cartridge_ids" not in fwd_chat_body
                assert "lora_adapter" not in fwd_chat_body
                assert fwd_chat_body["extra_body"] == {"temperature": 0.2}

                chunks = [
                    chunk
                    async for chunk in engine.stream_chat_completions(
                        {"model": QWEN4_LOCAL_MODEL_ID, "messages": [{"role": "user", "content": "hi"}]}
                    )
                ]
                assert b"[DONE]" in b"".join(chunks)
            finally:
                await engine.aclose()

        asyncio.run(_exercise_real())

        # Verify start_subprocess=True restarts child without HTTP unload/load
        sub_engine = proxy.OmlxQwen4ProxyEngine(
            data_dir=tmp_path / "sub_data",
            lora_dir=tmp_path / "loras",
            cache_root=tmp_path / "sub_cache",
            upstream_host="127.0.0.1",
            upstream_port=port,
            model_id=QWEN4_LOCAL_MODEL_ID,
            start_subprocess=True,
        )
        lifecycle_events: list[str] = []
        monkeypatch.setattr(sub_engine, "_stop_child_locked", lambda: lifecycle_events.append("stop"))
        monkeypatch.setattr(sub_engine, "_start_child_locked", lambda: lifecycle_events.append("start"))
        upstream_calls.clear()
        res_sub = asyncio.run(sub_engine.apply_lora_adapter(str(gguf_path), scale=0.8))
        assert res_sub["mtp_enabled"] is True
        assert lifecycle_events == ["stop", "start"]
        assert upstream_calls == []
    finally:
        server.shutdown()
        server.server_close()


def test_install_py_and_cli_macos_omlx_and_mlx_only_dry_run(tmp_path: Path) -> None:
    from cartridge_forge import cli as cf_cli

    # install.py --macos-omlx --dry-run (no explicit --model -> defaults to qwen4 + mlx_only)
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "install.py"),
            "--install-dir",
            str(tmp_path / "inst_macos_omlx"),
            "--macos-omlx",
            "--dry-run",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    payload = json.loads(proc.stdout)
    assert payload["model"] == "qwen4"
    assert payload["mlx_only"] is True
    assert payload["skip_qwen4_gguf"] is True
    assert payload["mlx_plugin"]["omlx_model"] == QWEN4_OMLX_MODEL
    assert all(item.get("repo_id") != QWEN4_GGUF_REPO for item in payload["planned_downloads"])

    # Bare-interpreter check: --dry-run succeeds even if numpy/pydantic/jinja2 are unavailable
    blocker = (
        "import sys\n"
        "class _Block:\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname.split('.')[0] in {'numpy', 'pydantic', 'jinja2'}:\n"
        "            raise ModuleNotFoundError(fullname)\n"
        "sys.meta_path.insert(0, _Block())\n"
        "import runpy\n"
        f"sys.argv = [{str(REPO_ROOT / 'install.py')!r}, '--install-dir', {str(tmp_path / 'bare_dry')!r}, '--macos-omlx', '--dry-run']\n"
        f"runpy.run_path({str(REPO_ROOT / 'install.py')!r}, run_name='__main__')\n"
    )
    bare_proc = subprocess.run(
        [sys.executable, "-c", blocker],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert bare_proc.returncode == 0, f"bare stderr: {bare_proc.stderr}"
    assert json.loads(bare_proc.stdout)["status"] == "DRY_RUN"

    # cartridge_forge.cli.main install --macos-omlx & --mlx-only
    assert cf_cli.main(
        ["install", "--install-dir", str(tmp_path / "cli_macos"), "--macos-omlx", "--dry-run"]
    ) == 0
    assert cf_cli.main(
        [
            "install",
            "--install-dir",
            str(tmp_path / "cli_mlx_only"),
            "--model",
            "qwen4",
            "--mlx-only",
            "--dry-run",
        ]
    ) == 0


def test_run_install_qwen4_mlx_only_non_dry_run_emits_proxy_and_launchers(tmp_path: Path) -> None:
    import tarfile

    gguf_src, _ = _build_synthetic_qwen4_gguf_lora(tmp_path / "seed" / "super_mini_qwen4.gguf")
    archive_src = tmp_path / "seed" / "super_mini_qwen4.tar.gz"
    with tarfile.open(archive_src, "w:gz") as tf:
        tf.add(gguf_src, arcname="super_mini_adapters/super_mini_qwen4.gguf")

    requested_downloads: list[tuple[str, str, str]] = []

    def _fake_download(repo_id: str, repo_type: str, filename: str, dest: Path) -> Path:
        requested_downloads.append((repo_id, repo_type, filename))
        dest.parent.mkdir(parents=True, exist_ok=True)
        if filename == "swarm_index_qwen4.json":
            dest.write_text(
                json.dumps(
                    {
                        "schema_version": "5.0.0",
                        "qwen4_gguf": "models/qwen4/unused.gguf",
                        "loras_qwen4_35b_a3b": [
                            {"id": "super_mini", "output_path": "super_mini_adapters/super_mini_qwen4.gguf"}
                        ],
                    }
                ),
                encoding="utf-8",
            )
        elif filename == "super_mini_qwen4.tar.gz":
            dest.write_bytes(archive_src.read_bytes())
        elif filename.endswith(".tar.gz"):
            with tarfile.open(dest, "w:gz"):
                pass
        else:
            dest.write_text("{}", encoding="utf-8")
        return dest

    cloned_mlx_targets: list[Path] = []

    def _fake_mlx_clone(repo_url: str, target_dir: Path) -> Path:
        del repo_url
        target_dir.mkdir(parents=True, exist_ok=True)
        cloned_mlx_targets.append(target_dir)
        return target_dir

    hw_mac = detect_hardware_profile(
        os_name="darwin",
        machine="arm64",
        cpu_flags=["asimd"],
        cpu_model="Apple Silicon ARM64",
        physical_cores=10,
        logical_threads=10,
        ram_gb=24.0,
        probe_nvidia=False,
    )
    inst_dir = tmp_path / "installed_qwen4"
    result = run_install(
        inst_dir,
        model="qwen4",
        with_mlx=True,
        mlx_only=True,
        dry_run=False,
        download_fn=_fake_download,
        mlx_clone_fn=_fake_mlx_clone,
        hw_profile=hw_mac,
    )
    assert result["status"] == "INSTALLED"
    assert result["skip_qwen4_gguf"] is True
    assert all(repo_id != QWEN4_GGUF_REPO for repo_id, _, _ in requested_downloads)
    assert (inst_dir / "scripts" / "omlx_qwen4_proxy.py").is_file()
    omlx_sh = inst_dir / "start_omlx_qwen4_proxy.sh"
    assert omlx_sh.is_file()
    assert result["launch_scripts"]["omlx_proxy_sh"] == "start_omlx_qwen4_proxy.sh"
    assert len(cloned_mlx_targets) == 1
    assert len(result["mlx_plugin"]["converted_adapters"]) == 1

    syntax = subprocess.run(
        [_find_bash(), "-n", omlx_sh.name],
        cwd=str(omlx_sh.parent),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert syntax.returncode == 0, syntax.stderr


# ---------------------------------------------------------------------------
# M5: Privacy & Sanitization Guard (zero PII, zero RFC1918, zero internal names)
# ---------------------------------------------------------------------------


def test_macos_omlx_files_free_of_pii_rfc1918_and_internal_traces() -> None:
    forbidden_h = "her" + "mes"
    forbidden_b = "bon" + "sai2"
    forbidden_win_users = "C:\\" + "Users\\"
    forbidden_mac_users = "/" + "Users/"
    current_user = os.environ.get("USER", "").strip()

    targets = [
        Path(__file__),
        REPO_ROOT / "install_qwen4.sh",
        REPO_ROOT / "install_qwen4_macos.sh",
        SCRIPTS_DIR / "omlx_qwen4_proxy.py",
    ]
    for target in targets:
        assert target.is_file(), f"Expected deliverable file missing: {target}"
        text = target.read_text(encoding="utf-8")
        low = text.lower()
        assert forbidden_h not in low, f"Forbidden trace in {target.name}"
        assert forbidden_b not in low, f"Forbidden trace in {target.name}"
        assert "Svob\u00edk" not in text, f"PII surname found in {target.name}"
        assert forbidden_win_users.lower() not in low, f"Windows user path in {target.name}"
        assert forbidden_mac_users not in text, f"macOS user path in {target.name}"
        assert not re.search(
            r"(?:192\.168|10\.|172\.(?:1[6-9]|2\d|3[01])\.)", text
        ), f"RFC1918 IP found in {target.name}"
        if len(current_user) >= 4:
            assert current_user.lower() not in low, f"Local username found in {target.name}"
