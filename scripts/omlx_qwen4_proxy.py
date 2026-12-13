#!/usr/bin/env python3
"""Standalone pure-ASGI proxy for macOS oMLX v0.8.6rc1 (Qwen4 256K + MTP + LoRA + APC)."""

from __future__ import annotations

import argparse
import asyncio
import copy
import hashlib
import json
import math
import os
import re
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import safetensors.numpy as stn

_GGUF_MAGIC = b"GGUF"
_GGUF_ALIGN_DEFAULT = 32
_GGUF_LORA_PROJ_MAP = {
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "ffn_gate_shexp": "mlp.shared_expert.gate_proj",
    "ffn_up_shexp": "mlp.shared_expert.up_proj",
    "ffn_down_shexp": "mlp.shared_expert.down_proj",
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
}
_GGUF_LORA_TENSOR_RE = re.compile(r"^blk\.(\d+)\.([a-z0-9_]+?)(?:\.weight)?\.lora_([ab])$")
_CARTRIDGE_CONTROL_RE = re.compile(
    r"<\|(?:im_start|im_end|endoftext|content_start|content_end)\|>"
)


def _default_state_root() -> Path:
    env_root = os.environ.get("M5_MLX_HOME", "").strip()
    if env_root:
        return Path(env_root).expanduser()
    return Path.home() / ".local" / "share" / "m5-omlx"


def _validate_no_traversal(raw_path: str | Path) -> None:
    s = str(raw_path)
    if not s.strip():
        raise ValueError("Empty path is not allowed")
    p = Path(s)
    if ".." in p.parts:
        raise ValueError(f"Path traversal ('..') is forbidden: {raw_path}")


def _is_qwen4_mtp_allowed(model_id: str) -> bool:
    if "qwen4" not in str(model_id or "").lower():
        return False
    return os.environ.get("M5_MLX_QWEN4_MTP", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def write_model_settings(
    data_dir: str | Path,
    *,
    model_id: str = "qwen4-35b-a3b-oq25e-mtp",
    context_length: int = 262144,
    lora_adapter: str | None = None,
) -> Path:
    """Atomically persist v2 model_settings.json for oMLX v0.8.6rc1."""
    base_dir = Path(data_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    settings_path = base_dir / "model_settings.json"

    data: dict[str, Any] = {"version": 2, "models": {}}
    if settings_path.exists():
        try:
            loaded = json.loads(settings_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("models"), dict):
                data["models"] = loaded["models"]
        except (OSError, ValueError):
            pass

    models = data["models"]
    for mid, entry in list(models.items()):
        if isinstance(entry, dict) and mid != model_id:
            entry["is_default"] = False
            entry["is_pinned"] = False

    existing = (
        dict(models.get(model_id) or {})
        if isinstance(models.get(model_id), dict)
        else {}
    )
    is_qwen4 = "qwen4" in str(model_id or "").lower()
    qwen4_mtp_allowed = _is_qwen4_mtp_allowed(model_id)

    updates: dict[str, Any] = {
        "max_context_window": int(context_length),
        "mtp_enabled": False,
        "dflash_enabled": False,
        "vlm_mtp_enabled": False,
        "is_pinned": True,
        "is_default": True,
    }
    if is_qwen4:
        updates.update(
            {
                "mtp_enabled": bool(qwen4_mtp_allowed),
                "qwen4_ple_ssd_offload": True,
                "turboquant_kv_enabled": True,
                "turboquant_kv_scheme": "turboquant",
                "turboquant_kv_bits": 4,
                "turboquant_skip_last": True,
            }
        )
    if lora_adapter:
        updates["lora_adapter"] = str(lora_adapter)
    else:
        existing.pop("lora_adapter", None)

    existing.update(updates)
    models[model_id] = existing
    data["version"] = 2

    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=base_dir,
            prefix=".model_settings.",
            suffix=".tmp",
            delete=False,
        ) as tmp_fh:
            temp_path = Path(tmp_fh.name)
            json.dump(data, tmp_fh, indent=2, ensure_ascii=False)
            tmp_fh.flush()
            os.fsync(tmp_fh.fileno())
        os.replace(temp_path, settings_path)
    except Exception:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise
    return settings_path


def build_omlx_server_cmd(
    omlx_bin: str | Path,
    model_dir: str | Path,
    data_dir: str | Path,
    *,
    ssd_cache_dir: str | Path | None = None,
    host: str = "127.0.0.1",
    port: int = 18081,
    memory_guard_gb: str | float | None = None,
    hot_cache_max_size: str | int | None = None,
    max_concurrent_requests: str | int | None = None,
    paged_ssd_cache_max_size: str = "20GB",
) -> list[str]:
    """Build the `omlx serve` command enforcing 24GB unified-memory and cache flags."""
    cmd = [
        str(omlx_bin),
        "serve",
        "--model-dir",
        str(model_dir),
        "--base-path",
        str(data_dir),
        "--host",
        str(host),
        "--port",
        str(int(port)),
        "--headless",
        "--no-hf-cache",
        "--sse-keepalive-mode",
        "chunk",
    ]
    if memory_guard_gb is not None:
        cmd.extend(["--memory-guard-gb", str(memory_guard_gb)])
    else:
        raw_gb = os.environ.get("M5_MLX_MEMORY_GUARD_GB", "").strip()
        raw_tier = os.environ.get("M5_MLX_MEMORY_GUARD", "").strip()
        if raw_gb:
            cmd.extend(["--memory-guard-gb", raw_gb])
        elif raw_tier:
            cmd.extend(["--memory-guard", raw_tier])
        else:
            cmd.extend(["--memory-guard-gb", "20.0"])

    if ssd_cache_dir is not None:
        cmd.extend(
            [
                "--paged-ssd-cache-dir",
                str(ssd_cache_dir),
                "--paged-ssd-cache-max-size",
                str(paged_ssd_cache_max_size),
            ]
        )

    resolved_hot_cache = (
        str(hot_cache_max_size)
        if hot_cache_max_size is not None
        else os.environ.get("M5_MLX_HOT_CACHE", "0").strip() or "0"
    )
    resolved_max_conc = (
        str(max_concurrent_requests)
        if max_concurrent_requests is not None
        else os.environ.get("M5_MLX_MAX_CONCURRENT", "1").strip() or "1"
    )
    cmd.extend(
        [
            "--hot-cache-max-size",
            resolved_hot_cache,
            "--hot-cache-write-through",
            "--max-concurrent-requests",
            resolved_max_conc,
        ]
    )
    return cmd


def _read_gguf_str(fh: Any) -> str:
    raw_len = fh.read(8)
    if len(raw_len) != 8:
        raise ValueError("Truncated GGUF string length")
    (length,) = struct.unpack("<Q", raw_len)
    if length > 1 << 24:
        raise ValueError(f"Implausible GGUF string length: {length}")
    raw = fh.read(length)
    if len(raw) != length:
        raise ValueError("Truncated GGUF string payload")
    return raw.decode("utf-8", errors="strict")


def _read_gguf_kv_val(fh: Any, vtype: int) -> Any:
    scalar_fmts = {
        0: ("<B", 1),
        1: ("<b", 1),
        2: ("<H", 2),
        3: ("<h", 2),
        4: ("<I", 4),
        5: ("<i", 4),
        6: ("<f", 4),
        7: ("<?", 1),
        10: ("<Q", 8),
        11: ("<q", 8),
        12: ("<d", 8),
    }
    if vtype in scalar_fmts:
        fmt, sz = scalar_fmts[vtype]
        raw = fh.read(sz)
        if len(raw) != sz:
            raise ValueError("Truncated GGUF scalar value")
        return struct.unpack(fmt, raw)[0]
    if vtype == 8:
        return _read_gguf_str(fh)
    if vtype == 9:
        hdr = fh.read(12)
        if len(hdr) != 12:
            raise ValueError("Truncated GGUF array header")
        elem_type, count = struct.unpack("<IQ", hdr)
        if count > 1 << 24:
            raise ValueError(f"Implausible GGUF array count: {count}")
        return [_read_gguf_kv_val(fh, elem_type) for _ in range(count)]
    raise ValueError(f"Unsupported GGUF metadata type: {vtype}")


def _validate_scale_multiplier(scale_multiplier: float) -> float:
    if isinstance(scale_multiplier, bool) or not isinstance(scale_multiplier, (int, float)):
        raise ValueError(f"Invalid scale_multiplier: {scale_multiplier!r}")
    scale_mult = float(scale_multiplier)
    if not math.isfinite(scale_mult) or scale_mult <= 0.0:
        raise ValueError(f"scale_multiplier must be positive and finite, got {scale_mult!r}")
    return scale_mult


def _read_gguf_metadata(fh: Any, kv_count: int) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    for _ in range(kv_count):
        k = _read_gguf_str(fh)
        raw_vt = fh.read(4)
        if len(raw_vt) != 4:
            raise ValueError("Truncated GGUF metadata type")
        (vtype,) = struct.unpack("<I", raw_vt)
        metadata[k] = _read_gguf_kv_val(fh, vtype)
    return metadata


def _read_gguf_tensor_infos(fh: Any, tensor_count: int) -> list[tuple[str, list[int], int, int]]:
    tensor_infos: list[tuple[str, list[int], int, int]] = []
    for _ in range(tensor_count):
        t_name = _read_gguf_str(fh)
        raw_nd = fh.read(4)
        if len(raw_nd) != 4:
            raise ValueError("Truncated GGUF tensor ndims")
        (n_dims,) = struct.unpack("<I", raw_nd)
        if n_dims < 1 or n_dims > 8:
            raise ValueError(f"Invalid tensor ndims={n_dims} for {t_name}")
        raw_dims = fh.read(8 * n_dims)
        if len(raw_dims) != 8 * n_dims:
            raise ValueError("Truncated GGUF tensor dims")
        dims = list(struct.unpack(f"<{n_dims}Q", raw_dims))
        raw_to = fh.read(12)
        if len(raw_to) != 12:
            raise ValueError("Truncated GGUF tensor type/offset")
        ggml_type, rel_offset = struct.unpack("<IQ", raw_to)
        tensor_infos.append((t_name, dims, ggml_type, rel_offset))
    return tensor_infos


def _sha256_open_file(fh: Any) -> str:
    sha = hashlib.sha256()
    fh.seek(0)
    while True:
        chunk = fh.read(1 << 20)
        if not chunk:
            break
        sha.update(chunk)
    return sha.hexdigest()


def _decode_gguf_lora_tensor(
    fh: Any,
    data_start: int,
    t_name: str,
    dims: list[int],
    ggml_type: int,
    rel_offset: int,
) -> np.ndarray:
    if len(dims) != 2:
        raise ValueError(f"Expected 2D LoRA tensor for {t_name}, got dims={dims}")
    ne0, ne1 = int(dims[0]), int(dims[1])
    if ne0 <= 0 or ne1 <= 0:
        raise ValueError(f"Invalid empty LoRA tensor dims for {t_name}: {dims}")
    dtype_specs: dict[int, tuple[int, np.dtype | None]] = {
        0: (4, np.dtype("<f4")),
        1: (2, np.dtype("<f2")),
        30: (2, None),
    }
    spec = dtype_specs.get(ggml_type)
    if spec is None:
        raise ValueError(f"Unsupported GGUF LoRA tensor dtype {ggml_type} for {t_name}")
    elem_bytes, np_dtype = spec
    n_bytes = ne0 * ne1 * elem_bytes
    fh.seek(data_start + rel_offset)
    raw_bytes = fh.read(n_bytes)
    if len(raw_bytes) != n_bytes:
        raise ValueError(f"Truncated tensor payload for {t_name}")

    if ggml_type == 30:
        u16 = np.frombuffer(raw_bytes, dtype="<u2").reshape((ne1, ne0))
        arr = (u16.astype(np.uint32) << 16).view(np.float32)
    else:
        arr = np.frombuffer(raw_bytes, dtype=np_dtype).reshape((ne1, ne0)).astype(np.float32)

    transposed = np.ascontiguousarray(arr.T, dtype=np.float32)
    if not np.all(np.isfinite(transposed)):
        raise ValueError(f"Non-finite values detected in LoRA tensor {t_name}")
    return transposed


def _collect_gguf_lora_pairs(
    fh: Any,
    data_start: int,
    tensor_infos: list[tuple[str, list[int], int, int]],
    src: Path,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, str]]:
    pair_parts: dict[str, dict[str, np.ndarray]] = {}
    module_proj_names: dict[str, str] = {}
    for t_name, dims, ggml_type, rel_offset in tensor_infos:
        m = _GGUF_LORA_TENSOR_RE.match(t_name)
        if not m:
            continue
        layer_idx, raw_proj, ab = m.group(1), m.group(2), m.group(3)
        mlx_proj = _GGUF_LORA_PROJ_MAP.get(raw_proj)
        if mlx_proj is None:
            continue
        transposed = _decode_gguf_lora_tensor(fh, data_start, t_name, dims, ggml_type, rel_offset)
        mlx_mod = f"model.layers.{layer_idx}.{mlx_proj}"
        slot = pair_parts.setdefault(mlx_mod, {})
        if ab in slot:
            raise ValueError(f"Duplicate LoRA tensor {mlx_mod}.lora_{ab} in {src}")
        slot[ab] = transposed
        module_proj_names[mlx_mod] = mlx_proj
    if not pair_parts:
        raise ValueError(f"No supported LoRA tensors found in GGUF: {src}")
    return pair_parts, module_proj_names


def _pack_mlx_lora_tensors(
    pair_parts: dict[str, dict[str, np.ndarray]],
    module_proj_names: dict[str, str],
    src: Path,
) -> tuple[dict[str, np.ndarray], int, set[str]]:
    mlx_tensors: dict[str, np.ndarray] = {}
    inferred_rank: int | None = None
    target_modules: set[str] = set()
    for mlx_mod, parts in pair_parts.items():
        if "a" not in parts or "b" not in parts:
            raise ValueError(f"Incomplete LoRA A/B pair for {mlx_mod} in {src}")
        a_mlx, b_mlx = parts["a"], parts["b"]
        if a_mlx.ndim != 2 or b_mlx.ndim != 2:
            raise ValueError(f"Expected 2D LoRA tensors for {mlx_mod}, got {a_mlx.shape} and {b_mlx.shape}")
        rank_a, rank_b = int(a_mlx.shape[1]), int(b_mlx.shape[0])
        if rank_a <= 0 or rank_a != rank_b:
            raise ValueError(f"LoRA rank mismatch for {mlx_mod}: lora_a={a_mlx.shape}, lora_b={b_mlx.shape}")
        if inferred_rank is None:
            inferred_rank = rank_a
        elif rank_a != inferred_rank:
            raise ValueError(f"Inconsistent LoRA rank for {mlx_mod}: expected {inferred_rank}, got {rank_a}")
        mlx_tensors[f"{mlx_mod}.lora_a"] = a_mlx
        mlx_tensors[f"{mlx_mod}.lora_b"] = b_mlx
        target_modules.add(module_proj_names[mlx_mod].rsplit(".", 1)[-1])
    if not mlx_tensors or inferred_rank is None or inferred_rank <= 0:
        raise ValueError(f"No supported LoRA tensors found in GGUF: {src}")
    return mlx_tensors, inferred_rank, target_modules


def _resolve_gguf_lora_alpha(metadata: dict[str, Any], inferred_rank: int) -> float:
    raw_alpha = metadata.get("adapter.lora.alpha")
    if raw_alpha is None:
        alpha_val = float(inferred_rank)
    elif isinstance(raw_alpha, bool) or not isinstance(raw_alpha, (int, float)):
        raise ValueError(f"Invalid adapter.lora.alpha: {raw_alpha!r}")
    else:
        alpha_val = float(raw_alpha)
    if not math.isfinite(alpha_val) or alpha_val <= 0.0:
        raise ValueError(f"adapter.lora.alpha must be positive and finite, got {alpha_val!r}")
    return alpha_val


def _write_mlx_adapter_atomic(
    cache_dir: Path,
    out_weights: Path,
    out_config: Path,
    mlx_tensors: dict[str, np.ndarray],
    cfg: dict[str, Any],
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_w = cache_dir / f".adapters.{os.getpid()}.{threading.get_ident()}.tmp.safetensors"
    tmp_c = cache_dir / f".adapter_config.{os.getpid()}.{threading.get_ident()}.tmp.json"
    try:
        stn.save_file(mlx_tensors, str(tmp_w))
        tmp_c.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp_w, out_weights)
        os.replace(tmp_c, out_config)
    finally:
        tmp_w.unlink(missing_ok=True)
        tmp_c.unlink(missing_ok=True)


def convert_gguf_lora_to_mlx(
    gguf_path: str | Path,
    cache_root: str | Path,
    *,
    scale_multiplier: float = 1.0,
) -> Path:
    """Convert a GGUF v2/v3 LoRA adapter into an oMLX-compatible MLX safetensors directory."""
    _validate_no_traversal(gguf_path)
    _validate_no_traversal(cache_root)
    scale_mult = _validate_scale_multiplier(scale_multiplier)

    src = Path(gguf_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"GGUF LoRA file not found: {gguf_path}")

    with src.open("rb") as fh:
        hdr = fh.read(24)
        if len(hdr) != 24:
            raise ValueError(f"Invalid GGUF header (too short): {src}")
        magic, version, tensor_count, kv_count = struct.unpack("<4sIQQ", hdr)
        if magic != _GGUF_MAGIC or version not in (2, 3) or tensor_count == 0:
            raise ValueError(f"Invalid GGUF LoRA binary: {src}")

        metadata = _read_gguf_metadata(fh, kv_count)
        alignment = int(metadata.get("general.alignment") or _GGUF_ALIGN_DEFAULT)
        if alignment <= 0 or (alignment & (alignment - 1)) != 0:
            alignment = _GGUF_ALIGN_DEFAULT
        tensor_infos = _read_gguf_tensor_infos(fh, tensor_count)
        data_start = ((fh.tell() + alignment - 1) // alignment) * alignment
        digest = _sha256_open_file(fh)

        cache_key = digest if abs(scale_mult - 1.0) <= 1e-12 else f"{digest}-s{scale_mult:.12g}"
        cache_dir = Path(cache_root).expanduser().resolve() / cache_key
        out_weights = cache_dir / "adapters.safetensors"
        out_config = cache_dir / "adapter_config.json"
        if out_weights.is_file() and out_config.is_file():
            return cache_dir

        pair_parts, module_proj_names = _collect_gguf_lora_pairs(fh, data_start, tensor_infos, src)
        mlx_tensors, inferred_rank, target_modules = _pack_mlx_lora_tensors(
            pair_parts, module_proj_names, src
        )

    alpha_val = _resolve_gguf_lora_alpha(metadata, inferred_rank)
    scale_val = (alpha_val / float(inferred_rank)) * scale_mult
    cfg = {
        "fine_tune_type": "lora",
        "num_layers": -1,
        "rank": inferred_rank,
        "alpha": alpha_val,
        "scale": scale_val,
        "lora_parameters": {
            "rank": inferred_rank,
            "alpha": alpha_val,
            "scale": scale_val,
            "dropout": 0.0,
        },
        "target_modules": sorted(target_modules),
    }
    _write_mlx_adapter_atomic(cache_dir, out_weights, out_config, mlx_tensors, cfg)
    return cache_dir


def _strip_control_tokens(text: str) -> str:
    return _CARTRIDGE_CONTROL_RE.sub("", text)


def _sanitize_message_content(msg: dict[str, Any]) -> None:
    content = msg.get("content")
    if isinstance(content, str):
        msg["content"] = _strip_control_tokens(content)
    elif isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                part["text"] = _strip_control_tokens(part["text"])


def _find_first_user_idx(messages: list[dict[str, Any]]) -> int | None:
    for idx, msg in enumerate(messages):
        if isinstance(msg, dict) and msg.get("role") == "user":
            return idx
    return None


def _prepend_cartridge_block(user_msg: dict[str, Any], sanitized: str) -> None:
    block = f"[Cartridge Context]\n{sanitized}\n[/Cartridge Context]"
    content = user_msg.get("content")
    if isinstance(content, list):
        text_joined = "\n".join(
            str(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("type") == "text"
        )
        if "[Cartridge Context]" in text_joined:
            return
        user_msg["content"] = [{"type": "text", "text": block}, *content]
        return

    existing = str(content or "")
    if "[Cartridge Context]" in existing:
        return
    user_msg["content"] = f"{block}\n\n{existing}" if existing else block


def inject_cartridge_context(
    messages: list[dict[str, Any]],
    *,
    cartridge_context: str | None = None,
    cartridge_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Inject sanitized `[Cartridge Context]` idempotently at `messages[first_user_idx]`."""
    del cartridge_ids
    out = copy.deepcopy(messages)
    for msg in out:
        if isinstance(msg, dict):
            _sanitize_message_content(msg)

    if not isinstance(cartridge_context, str):
        return out
    sanitized = _strip_control_tokens(cartridge_context).strip()
    if not sanitized:
        return out

    first_user_idx = _find_first_user_idx(out)
    if first_user_idx is not None:
        _prepend_cartridge_block(out[first_user_idx], sanitized)
    return out


def _is_mlx_adapter_dir(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / "adapter_config.json").is_file()
        and ((path / "adapters.safetensors").is_file() or (path / "adapter_model.safetensors").is_file())
    )


def _scale_existing_mlx_adapter_dir(
    adapter_dir: Path,
    scale_mult: float,
    cache_root: Path,
) -> Path:
    if abs(scale_mult - 1.0) <= 1e-12:
        return adapter_dir.resolve()
    cfg_file = adapter_dir / "adapter_config.json"
    cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    raw_lp = cfg.get("lora_parameters")
    lp = dict(raw_lp) if isinstance(raw_lp, dict) else {}
    base_scale = lp.get("scale", cfg.get("scale"))
    if base_scale is None:
        r = float(lp.get("rank", cfg.get("rank", 1)) or 1)
        a = float(lp.get("alpha", cfg.get("alpha", r)) or r)
        base_scale = a / r
    scaled_val = float(base_scale) * float(scale_mult)
    cfg["scale"] = scaled_val
    lp["scale"] = scaled_val
    cfg["lora_parameters"] = lp

    weights_name = (
        "adapters.safetensors"
        if (adapter_dir / "adapters.safetensors").is_file()
        else "adapter_model.safetensors"
    )
    weights_src = adapter_dir / weights_name
    key_raw = f"{adapter_dir.resolve()}:{weights_src.stat().st_mtime_ns}:{scale_mult:.12g}"
    key_hash = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()[:24]
    cache_dir = cache_root.expanduser().resolve() / f"mlx-dir-{key_hash}-s{scale_mult:.12g}"
    out_cfg = cache_dir / "adapter_config.json"
    out_weights = cache_dir / weights_name
    if out_cfg.is_file() and out_weights.is_file():
        return cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    if not out_weights.exists():
        try:
            os.symlink(weights_src.resolve(), out_weights)
        except OSError:
            shutil.copy2(weights_src, out_weights)
    tmp_c = cache_dir / f".adapter_config.{os.getpid()}.{threading.get_ident()}.tmp.json"
    try:
        tmp_c.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp_c, out_cfg)
    finally:
        tmp_c.unlink(missing_ok=True)
    return cache_dir


def _resolve_adapter_target(
    raw_path: str,
    *,
    scale: float,
    cache_root: Path,
    search_dirs: list[Path] | None = None,
) -> Path:
    _validate_no_traversal(raw_path)
    cleaned = raw_path.strip()
    candidates: list[Path] = []
    direct = Path(cleaned).expanduser()
    candidates.append(direct)
    for base in search_dirs or []:
        candidates.append(base / cleaned)
        if not cleaned.lower().endswith(".gguf"):
            candidates.append(base / f"{cleaned}.gguf")

    for cand in candidates:
        if _is_mlx_adapter_dir(cand):
            return _scale_existing_mlx_adapter_dir(cand, scale, cache_root)
        if cand.is_file() and cand.suffix.lower() == ".gguf":
            return convert_gguf_lora_to_mlx(cand, cache_root, scale_multiplier=scale)

    raise FileNotFoundError(f"LoRA adapter not found or invalid: {raw_path}")


class OmlxQwen4ProxyEngine:
    """Supervises local `omlx serve` and proxies OpenAI/LoRA/APC requests via httpx.AsyncClient."""

    def __init__(
        self,
        *,
        omlx_bin: str | Path | None = None,
        model_dir: str | Path | None = None,
        data_dir: str | Path | None = None,
        ssd_cache_dir: str | Path | None = None,
        lora_dir: str | Path | None = None,
        cache_root: str | Path | None = None,
        upstream_host: str = "127.0.0.1",
        upstream_port: int = 18081,
        model_id: str = "qwen4-35b-a3b-oq25e-mtp",
        context_length: int = 262144,
        startup_timeout_s: float = 180.0,
        request_timeout_s: float = 600.0,
        start_subprocess: bool = True,
    ) -> None:
        root = _default_state_root()
        self.omlx_bin = Path(omlx_bin or os.environ.get("M5_MLX_OMLX_BIN", root / "venv" / "bin" / "omlx"))
        self.model_dir = Path(model_dir or os.environ.get("M5_MLX_MODEL_DIR", root / "models"))
        self.data_dir = Path(data_dir or os.environ.get("M5_MLX_DATA_DIR", root / "data"))
        self.ssd_cache_dir = Path(
            ssd_cache_dir or os.environ.get("M5_MLX_SSD_CACHE_DIR", root / "ssd-cache")
        )
        self.lora_dir = Path(lora_dir or os.environ.get("M5_MLX_LORA_DIR", root / "loras"))
        self.cache_root = Path(
            cache_root or os.environ.get("M5_MLX_LORA_CACHE_DIR", self.data_dir / "lora-cache")
        )
        self.upstream_host = str(upstream_host or "127.0.0.1")
        self.upstream_port = int(upstream_port)
        self.model_id = str(model_id or "qwen4-35b-a3b-oq25e-mtp")
        self.context_length = int(context_length)
        self.startup_timeout_s = float(startup_timeout_s)
        self.request_timeout_s = float(request_timeout_s)
        self.start_subprocess = bool(start_subprocess)

        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self.active_adapter: str | None = None
        self.active_scale: float | None = None
        self._base_url = f"http://{self.upstream_host}:{self.upstream_port}"
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            timeout=httpx.Timeout(
                connect=15.0,
                read=self.request_timeout_s,
                write=30.0,
                pool=15.0,
            ),
        )

    @property
    def search_dirs(self) -> list[Path]:
        dirs = [self.lora_dir]
        extra = os.environ.get("M5_MLX_LORA_DIRS", "").strip()
        if extra:
            for item in extra.split(os.pathsep):
                if item.strip():
                    dirs.append(Path(item.strip()).expanduser())
        return dirs

    @staticmethod
    def _wait_for_port_release(host: str, port: int, timeout_s: float = 15.0) -> None:
        deadline = time.monotonic() + float(timeout_s)
        while time.monotonic() < deadline:
            try:
                with socket.create_connection((host, int(port)), timeout=0.15):
                    pass
            except OSError:
                return
            time.sleep(0.05)

    def _stop_child_locked(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=8.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5.0)
        finally:
            self._wait_for_port_release(self.upstream_host, self.upstream_port, timeout_s=15.0)

    def _wait_upstream_ready_sync(self, timeout_s: float) -> None:
        deadline = time.monotonic() + float(timeout_s)
        last_err: str = "upstream did not respond"
        with httpx.Client(base_url=self._base_url, timeout=5.0) as client:
            while time.monotonic() < deadline:
                if self._proc is not None and self._proc.poll() is not None:
                    raise RuntimeError(f"oMLX server exited early with code {self._proc.returncode}")
                try:
                    resp = client.get("/health")
                    if resp.status_code in (200, 503):
                        return
                    last_err = f"HTTP {resp.status_code}"
                except httpx.HTTPError as exc:
                    last_err = str(exc)
                time.sleep(0.25)
        raise RuntimeError(f"Timed out waiting for oMLX upstream ({last_err})")

    def _warm_model_sync(self, timeout_s: float = 120.0) -> None:
        encoded_id = urllib.parse.quote(self.model_id, safe="")
        with httpx.Client(base_url=self._base_url, timeout=timeout_s) as client:
            resp = client.post(f"/v1/models/{encoded_id}/load")
            if resp.status_code != 200:
                raise RuntimeError(
                    f"oMLX warmup /v1/models/{encoded_id}/load failed HTTP {resp.status_code}: {resp.text}"
                )

    def _start_child_locked(self) -> None:
        write_model_settings(
            self.data_dir,
            model_id=self.model_id,
            context_length=self.context_length,
            lora_adapter=self.active_adapter,
        )
        self.ssd_cache_dir.mkdir(parents=True, exist_ok=True)
        cmd = build_omlx_server_cmd(
            omlx_bin=self.omlx_bin,
            model_dir=self.model_dir,
            data_dir=self.data_dir,
            ssd_cache_dir=self.ssd_cache_dir,
            host=self.upstream_host,
            port=self.upstream_port,
        )
        self._proc = subprocess.Popen(cmd, stdout=None, stderr=None)
        try:
            self._wait_upstream_ready_sync(self.startup_timeout_s)
            self._warm_model_sync(min(self.startup_timeout_s, 120.0))
        except Exception:
            self._stop_child_locked()
            raise

    def start(self) -> None:
        with self._lock:
            if self.start_subprocess:
                self._stop_child_locked()
                self._start_child_locked()

    def shutdown(self) -> None:
        with self._lock:
            self._stop_child_locked()

    async def aclose(self) -> None:
        try:
            await self._client.aclose()
        finally:
            self.shutdown()

    def _reload_model_via_http(self, timeout_s: float = 120.0) -> None:
        encoded_id = urllib.parse.quote(self.model_id, safe="")
        try:
            with httpx.Client(base_url=self._base_url, timeout=timeout_s) as client:
                unload_resp = client.post(f"/v1/models/{encoded_id}/unload")
                if unload_resp.status_code not in (200, 204, 404, 409):
                    raise RuntimeError(
                        f"oMLX /v1/models/{encoded_id}/unload failed HTTP {unload_resp.status_code}: {unload_resp.text}"
                    )
                load_resp = client.post(f"/v1/models/{encoded_id}/load")
                if load_resp.status_code != 200:
                    raise RuntimeError(
                        f"oMLX /v1/models/{encoded_id}/load failed HTTP {load_resp.status_code}: {load_resp.text}"
                    )
        except httpx.HTTPError as exc:
            raise RuntimeError(f"oMLX HTTP model reload failed: {exc}") from exc

    async def health(self) -> dict[str, Any]:
        upstream_status = "unmanaged"
        if self.start_subprocess:
            with self._lock:
                running = self._proc is not None and self._proc.poll() is None
            upstream_status = "running" if running else "stopped"
        return {
            "status": "ok",
            "model": self.model_id,
            "context_length": self.context_length,
            "mtp_enabled": _is_qwen4_mtp_allowed(self.model_id),
            "lora_adapter": self.active_adapter,
            "upstream": upstream_status,
        }

    async def list_models(self) -> dict[str, Any]:
        try:
            resp = await self._client.get("/v1/models", timeout=15.0)
            if resp.status_code == 200:
                payload = resp.json()
                if isinstance(payload, dict) and isinstance(payload.get("data"), list):
                    return payload
        except (httpx.HTTPError, ValueError):
            pass
        return {
            "object": "list",
            "data": [
                {
                    "id": self.model_id,
                    "object": "model",
                    "owned_by": "omlx",
                    "context_length": self.context_length,
                }
            ],
        }

    async def get_lora_adapters(self) -> dict[str, Any]:
        with self._lock:
            active_adapter = self.active_adapter
            active_scale = self.active_scale
        return {
            "active_adapter": active_adapter,
            "scale": active_scale,
            "adapters": (
                [{"path": active_adapter, "scale": active_scale}]
                if active_adapter is not None
                else []
            ),
        }

    def _apply_lora_sync(self, adapter_path: str | None, scale: float) -> dict[str, Any]:
        resolved: str | None = None
        effective_scale: float | None = None
        if adapter_path is not None and scale > 0.0:
            candidate = Path(adapter_path)
            cache_resolved = self.cache_root.expanduser().resolve()
            if _is_mlx_adapter_dir(candidate) and candidate.resolve().parent == cache_resolved:
                resolved = str(candidate.resolve())
            else:
                resolved = str(
                    _resolve_adapter_target(
                        adapter_path,
                        scale=scale,
                        cache_root=self.cache_root,
                        search_dirs=self.search_dirs,
                    )
                )
            effective_scale = float(scale)

        with self._lock:
            changed = resolved != self.active_adapter
            self.active_adapter = resolved
            self.active_scale = effective_scale
            write_model_settings(
                self.data_dir,
                model_id=self.model_id,
                context_length=self.context_length,
                lora_adapter=resolved,
            )
            if self.start_subprocess and (changed or self._proc is None or self._proc.poll() is not None):
                self._stop_child_locked()
                self._start_child_locked()
            elif not self.start_subprocess and changed:
                self._reload_model_via_http(min(self.startup_timeout_s, 120.0))

        return {
            "status": "ok",
            "active_adapter": resolved,
            "scale": effective_scale,
            "mtp_enabled": _is_qwen4_mtp_allowed(self.model_id),
        }

    async def apply_lora_adapter(
        self,
        adapter_path: str | None,
        *,
        scale: float = 1.0,
    ) -> dict[str, Any]:
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(float(scale)):
            raise ValueError(f"Invalid LoRA scale: {scale!r}")
        scale_f = float(scale)
        if scale_f < 0.0:
            raise ValueError(f"LoRA scale must be >= 0, got {scale_f}")
        return await asyncio.to_thread(self._apply_lora_sync, adapter_path, scale_f)

    @staticmethod
    def _sanitize_forward_payload(payload: dict[str, Any]) -> dict[str, Any]:
        forwarded = copy.deepcopy(payload)
        forwarded.pop("cartridge_context", None)
        forwarded.pop("cartridge_ids", None)
        forwarded.pop("lora_adapter", None)
        extra_body = forwarded.get("extra_body")
        if isinstance(extra_body, dict):
            cleaned_extra = {
                k: v
                for k, v in extra_body.items()
                if k not in ("cartridge_context", "cartridge_ids", "lora_adapter")
            }
            if cleaned_extra:
                forwarded["extra_body"] = cleaned_extra
            else:
                forwarded.pop("extra_body", None)
        return forwarded

    async def forward_chat_completions(self, payload: dict[str, Any]) -> dict[str, Any]:
        forwarded = self._sanitize_forward_payload(payload)
        forwarded["stream"] = False
        try:
            resp = await self._client.post("/v1/chat/completions", json=forwarded)
        except httpx.HTTPError as exc:
            raise RuntimeError(f"Upstream oMLX request failed: {exc}") from exc
        if resp.status_code >= 400:
            raise RuntimeError(f"Upstream oMLX returned HTTP {resp.status_code}: {resp.text}")
        return resp.json()

    async def stream_chat_completions(self, payload: dict[str, Any]) -> AsyncIterator[bytes]:
        forwarded = self._sanitize_forward_payload(payload)
        forwarded["stream"] = True
        try:
            async with self._client.stream("POST", "/v1/chat/completions", json=forwarded) as resp:
                if resp.status_code >= 400:
                    body = await resp.aread()
                    raise RuntimeError(
                        f"Upstream oMLX stream returned HTTP {resp.status_code}: {body.decode('utf-8', errors='replace')}"
                    )
                async for chunk in resp.aiter_raw():
                    if chunk:
                        yield chunk
        except httpx.HTTPError as exc:
            raise RuntimeError(f"Upstream oMLX stream failed: {exc}") from exc


async def _read_asgi_body(receive: Any) -> bytes:
    chunks: list[bytes] = []
    while True:
        message = await receive()
        if message["type"] == "http.request":
            chunks.append(message.get("body", b""))
            if not message.get("more_body", False):
                break
        elif message["type"] == "http.disconnect":
            break
    return b"".join(chunks)


async def _send_json(send: Any, status: int, payload: Any) -> None:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": int(status),
            "headers": [
                (b"content-type", b"application/json; charset=utf-8"),
                (b"content-length", str(len(body)).encode("ascii")),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body, "more_body": False})


def _error_payload(message: str, err_type: str = "invalid_request_error") -> dict[str, Any]:
    return {"error": {"message": message, "type": err_type}}


def _extract_lora_items(payload: Any) -> list[Any]:
    if isinstance(payload, dict) and "adapters" in payload:
        items = payload.get("adapters")
    elif isinstance(payload, list):
        items = payload
    elif isinstance(payload, dict) and ("path" in payload or "id" in payload):
        items = [payload]
    else:
        raise ValueError("Payload must include 'adapters' array or adapter object")
    if not isinstance(items, list):
        raise ValueError("'adapters' must be a JSON array")
    return items


def _parse_lora_item(item: Any) -> tuple[str, float] | None:
    if not isinstance(item, dict):
        raise ValueError("Each adapter entry must be a JSON object")
    raw_path = item.get("path") if item.get("path") is not None else item.get("id")
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError("Adapter entry requires non-empty 'path' or 'id'")
    _validate_no_traversal(raw_path)

    raw_scale = item.get("scale", 1.0)
    if (
        isinstance(raw_scale, bool)
        or not isinstance(raw_scale, (int, float))
        or not math.isfinite(float(raw_scale))
    ):
        raise ValueError(f"Invalid LoRA scale: {raw_scale!r}")
    scale_f = float(raw_scale)
    if scale_f < 0.0:
        raise ValueError(f"LoRA scale must be >= 0, got {scale_f}")
    return (raw_path.strip(), scale_f) if scale_f > 0.0 else None


def _parse_and_resolve_lora_payload(
    payload: Any,
    *,
    cache_root: Path,
    search_dirs: list[Path],
) -> tuple[str | None, float]:
    items = _extract_lora_items(payload)
    active: list[tuple[str, float]] = []
    for item in items:
        parsed = _parse_lora_item(item)
        if parsed is not None:
            active.append(parsed)

    if len(active) > 1:
        raise ValueError("At most 1 active LoRA adapter is supported at a time")
    if not active:
        return None, 0.0

    target_raw, target_scale = active[0]
    resolved_dir = _resolve_adapter_target(
        target_raw,
        scale=target_scale,
        cache_root=cache_root,
        search_dirs=search_dirs,
    )
    return str(resolved_dir), target_scale


async def _handle_lifespan(engine: Any, receive: Any, send: Any) -> None:
    while True:
        msg = await receive()
        mtype = msg.get("type")
        if mtype == "lifespan.startup":
            try:
                if hasattr(engine, "start"):
                    await asyncio.to_thread(engine.start)
            except Exception as exc:
                await send({"type": "lifespan.startup.failed", "message": str(exc)})
                return
            await send({"type": "lifespan.startup.complete"})
        elif mtype == "lifespan.shutdown":
            try:
                if hasattr(engine, "aclose"):
                    await engine.aclose()
                elif hasattr(engine, "shutdown"):
                    await asyncio.to_thread(engine.shutdown)
            finally:
                await send({"type": "lifespan.shutdown.complete"})
            return


async def _read_json_body(
    receive: Any, send: Any, *, require_dict: bool = False
) -> tuple[bool, Any]:
    raw_body = await _read_asgi_body(receive)
    try:
        payload = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        await _send_json(send, 400, _error_payload("Invalid JSON body"))
        return False, None
    if require_dict and not isinstance(payload, dict):
        await _send_json(send, 400, _error_payload("Request body must be a JSON object"))
        return False, None
    return True, payload


def _adapter_resolution_context(engine: Any) -> tuple[Path, list[Path]]:
    cache_root = Path(getattr(engine, "cache_root", _default_state_root() / "lora-cache"))
    search_dirs = list(getattr(engine, "search_dirs", []))
    return cache_root, search_dirs


async def _handle_post_lora_adapters(engine: Any, receive: Any, send: Any) -> None:
    ok, payload = await _read_json_body(receive, send)
    if not ok:
        return
    cache_root, search_dirs = _adapter_resolution_context(engine)
    try:
        resolved_path, active_scale = _parse_and_resolve_lora_payload(
            payload, cache_root=cache_root, search_dirs=search_dirs
        )
        result = await engine.apply_lora_adapter(resolved_path, scale=active_scale)
    except (ValueError, FileNotFoundError) as exc:
        await _send_json(send, 400, _error_payload(str(exc)))
        return
    except RuntimeError as exc:
        await _send_json(send, 502, _error_payload(str(exc), "upstream_error"))
        return
    await _send_json(send, 200, result)


async def _apply_request_lora(
    engine: Any, payload: dict[str, Any], extra_body: dict[str, Any], send: Any
) -> bool:
    req_lora = payload.get("lora_adapter")
    if req_lora is None:
        req_lora = extra_body.get("lora_adapter")
    if req_lora is None:
        return True
    if not isinstance(req_lora, str):
        await _send_json(send, 400, _error_payload("lora_adapter must be a string"))
        return False
    if not req_lora.strip():
        return True
    cache_root, search_dirs = _adapter_resolution_context(engine)
    try:
        resolved_path, active_scale = _parse_and_resolve_lora_payload(
            {"adapters": [{"path": req_lora.strip(), "scale": 1.0}]},
            cache_root=cache_root,
            search_dirs=search_dirs,
        )
        await engine.apply_lora_adapter(resolved_path, scale=active_scale)
    except (ValueError, FileNotFoundError) as exc:
        await _send_json(send, 400, _error_payload(str(exc)))
        return False
    except RuntimeError as exc:
        await _send_json(send, 502, _error_payload(str(exc), "upstream_error"))
        return False
    return True


async def _apply_request_cartridge(
    payload: dict[str, Any], extra_body: dict[str, Any], send: Any
) -> dict[str, Any] | None:
    cartridge_ctx = payload.get("cartridge_context") or extra_body.get("cartridge_context")
    if not cartridge_ctx:
        return payload
    messages = payload.get("messages")
    if not isinstance(messages, list):
        await _send_json(send, 400, _error_payload("messages must be a JSON array"))
        return None
    cartridge_ids = payload.get("cartridge_ids") or extra_body.get("cartridge_ids")
    updated = dict(payload)
    updated["messages"] = inject_cartridge_context(
        messages,
        cartridge_context=str(cartridge_ctx),
        cartridge_ids=cartridge_ids if isinstance(cartridge_ids, list) else None,
    )
    return updated


async def _send_sse_start(send: Any) -> None:
    await send(
        {
            "type": "http.response.start",
            "status": 200,
            "headers": [
                (b"content-type", b"text/event-stream; charset=utf-8"),
                (b"cache-control", b"no-cache"),
            ],
        }
    )


async def _handle_chat_stream(engine: Any, payload: dict[str, Any], send: Any) -> None:
    started = False
    try:
        async for chunk in engine.stream_chat_completions(payload):
            if not started:
                await _send_sse_start(send)
                started = True
            await send({"type": "http.response.body", "body": chunk, "more_body": True})
        if not started:
            await _send_sse_start(send)
        await send({"type": "http.response.body", "body": b"", "more_body": False})
    except RuntimeError as exc:
        if not started:
            await _send_json(send, 502, _error_payload(str(exc), "upstream_error"))
            return
        err_sse = (
            f"data: {json.dumps(_error_payload(str(exc), 'upstream_error'))}\n\n"
            "data: [DONE]\n\n"
        ).encode("utf-8")
        await send({"type": "http.response.body", "body": err_sse, "more_body": False})


async def _handle_post_chat_completions(engine: Any, receive: Any, send: Any) -> None:
    ok, payload = await _read_json_body(receive, send, require_dict=True)
    if not ok:
        return
    extra_body = payload.get("extra_body") if isinstance(payload.get("extra_body"), dict) else {}
    if not await _apply_request_lora(engine, payload, extra_body, send):
        return
    prepared = await _apply_request_cartridge(payload, extra_body, send)
    if prepared is None:
        return
    if bool(prepared.get("stream", False)) and hasattr(engine, "stream_chat_completions"):
        await _handle_chat_stream(engine, prepared, send)
        return
    try:
        result = await engine.forward_chat_completions(prepared)
    except ValueError as exc:
        await _send_json(send, 400, _error_payload(str(exc)))
        return
    except RuntimeError as exc:
        await _send_json(send, 502, _error_payload(str(exc), "upstream_error"))
        return
    await _send_json(send, 200, result)


async def _dispatch_http(engine: Any, scope: dict[str, Any], receive: Any, send: Any) -> None:
    method = str(scope.get("method", "GET")).upper()
    path = str(scope.get("path", "/"))
    get_routes = {
        "/health": engine.health,
        "/v1/models": engine.list_models,
        "/api/v1/models": engine.list_models,
        "/lora-adapters": engine.get_lora_adapters,
    }
    if method == "GET" and path in get_routes:
        await _send_json(send, 200, await get_routes[path]())
        return
    if method == "POST" and path == "/lora-adapters":
        await _handle_post_lora_adapters(engine, receive, send)
        return
    if method == "POST" and path in ("/v1/chat/completions", "/api/v1/chat/completions"):
        await _handle_post_chat_completions(engine, receive, send)
        return
    await _send_json(send, 404, _error_payload(f"Route not found: {method} {path}"))


def create_app(engine: Any):
    """Build a pure ASGI 3.0 application wrapping `engine` (no FastAPI/Starlette required)."""

    async def app(scope: dict[str, Any], receive: Any, send: Any) -> None:
        scope_type = scope.get("type")
        if scope_type == "lifespan":
            await _handle_lifespan(engine, receive, send)
            return
        if scope_type == "http":
            await _dispatch_http(engine, scope, receive, send)

    return app


def main(argv: list[str] | None = None) -> int:
    root = _default_state_root()
    parser = argparse.ArgumentParser(
        description="Standalone macOS oMLX v0.8.6rc1 Qwen4 256K+MTP proxy"
    )
    parser.add_argument("--host", default=os.environ.get("M5_MLX_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("M5_MLX_PORT", "8080")))
    parser.add_argument(
        "--omlx-bin",
        default=os.environ.get("M5_MLX_OMLX_BIN", str(root / "venv" / "bin" / "omlx")),
    )
    parser.add_argument(
        "--model-dir",
        default=os.environ.get("M5_MLX_MODEL_DIR", str(root / "models")),
    )
    parser.add_argument(
        "--data-dir",
        default=os.environ.get("M5_MLX_DATA_DIR", str(root / "data")),
    )
    parser.add_argument(
        "--ssd-cache-dir",
        default=os.environ.get("M5_MLX_SSD_CACHE_DIR", str(root / "ssd-cache")),
    )
    parser.add_argument(
        "--lora-dir",
        default=os.environ.get("M5_MLX_LORA_DIR", str(root / "loras")),
    )
    parser.add_argument(
        "--lora-cache-dir",
        default=os.environ.get("M5_MLX_LORA_CACHE_DIR", ""),
    )
    parser.add_argument(
        "--omlx-host",
        default=os.environ.get("M5_MLX_OMLX_HOST", "127.0.0.1"),
    )
    parser.add_argument(
        "--omlx-port",
        type=int,
        default=int(os.environ.get("M5_MLX_OMLX_PORT", "18081")),
    )
    parser.add_argument(
        "--model-id",
        default=os.environ.get("M5_MLX_MODEL_ID", "qwen4-35b-a3b-oq25e-mtp"),
    )
    parser.add_argument(
        "--context-length",
        type=int,
        default=int(os.environ.get("M5_MLX_CONTEXT_LENGTH", "262144")),
    )
    parser.add_argument("--no-subprocess", action="store_true")
    args = parser.parse_args(argv)

    engine = OmlxQwen4ProxyEngine(
        omlx_bin=args.omlx_bin,
        model_dir=args.model_dir,
        data_dir=args.data_dir,
        ssd_cache_dir=args.ssd_cache_dir,
        lora_dir=args.lora_dir,
        cache_root=args.lora_cache_dir or None,
        upstream_host=args.omlx_host,
        upstream_port=args.omlx_port,
        model_id=args.model_id,
        context_length=args.context_length,
        start_subprocess=not args.no_subprocess,
    )
    app = create_app(engine)

    def _handle_signal(_signum: int, _frame: Any) -> None:
        engine.shutdown()
        raise SystemExit(0)

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _handle_signal)
        except Exception:
            pass

    import uvicorn

    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    finally:
        engine.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
