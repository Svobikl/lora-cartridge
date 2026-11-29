"""Cartridges++ specification, entity span weighting, and BF16 composition (AD-1)."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import safetensors
from pydantic import BaseModel, Field, field_validator

_SECTION_RE = re.compile(r"§")
_HEX_RE = re.compile(r"^[-+]?0[xX][0-9a-fA-F_]+$")
_NUMERIC_RE = re.compile(r"^[-+]?(?:\d+(?:[.,_]\d+)*|\.\d+)%?$")
_YAML_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.\-/]*:$")
_DOTTED_ENTITY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)+$")
_SNAKE_ENTITY_RE = re.compile(r"^[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+$")
_CAMEL_OR_ALNUM_ID_RE = re.compile(
    r"^(?:[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*|[A-Z]{2,}[a-z0-9]+[A-Za-z0-9]*|[A-Za-z]+\d+[A-Za-z0-9]*)$"
)

_MIN_REPLAY_RATIO = 0.15
_MAX_K_TOKENS = 512


class CartridgeOrKVTCCodecError(Exception):
    """Raised on Cartridges++ specification, dtype drift, or KVTC codec violations."""


def _normalize_bf16_dtype(dtype: str) -> str:
    if not isinstance(dtype, str) or dtype.strip().lower() not in {"bfloat16", "bf16"}:
        raise CartridgeOrKVTCCodecError(
            f"Canonical Cartridge dtype must be 'bfloat16'/'bf16', got {dtype!r}"
        )
    return "bfloat16"


class SelfStudyPackIR(BaseModel):
    """Validated Cartridges++ self-study training pack contract (AD-1)."""

    pack_id: str
    domain: str
    license: str
    replay_ratio: float = _MIN_REPLAY_RATIO
    k_tokens: int
    hidden_size: int
    dtype: str = "bfloat16"
    samples: list[dict[str, Any] | str] = Field(default_factory=list)
    scope: str = "commercial"

    @field_validator("pack_id", "domain", "license")
    @classmethod
    def _validate_non_empty_str(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise CartridgeOrKVTCCodecError("SelfStudyPackIR identifier fields must be non-empty")
        return stripped

    @field_validator("replay_ratio")
    @classmethod
    def _validate_replay_ratio(cls, value: float) -> float:
        if not np.isfinite(value) or value < _MIN_REPLAY_RATIO or value > 1.0:
            raise CartridgeOrKVTCCodecError(
                f"replay_ratio must be in [{_MIN_REPLAY_RATIO}, 1.0], got {value}"
            )
        return float(value)

    @field_validator("k_tokens")
    @classmethod
    def _validate_k_tokens(cls, value: int) -> int:
        if value < 1 or value > _MAX_K_TOKENS:
            raise CartridgeOrKVTCCodecError(
                f"k_tokens must be in [1, {_MAX_K_TOKENS}], got {value}"
            )
        return int(value)

    @field_validator("hidden_size")
    @classmethod
    def _validate_hidden_size(cls, value: int) -> int:
        if value < 1:
            raise CartridgeOrKVTCCodecError(f"hidden_size must be >= 1, got {value}")
        return int(value)

    @field_validator("dtype")
    @classmethod
    def _validate_dtype(cls, value: str) -> str:
        return _normalize_bf16_dtype(value)


def _is_entity_or_numeric_token(token: str) -> bool:
    stripped = token.strip()
    if not stripped:
        return False
    if _SECTION_RE.search(stripped):
        return True
    if _YAML_KEY_RE.fullmatch(stripped):
        return True
    core = stripped.strip(".,;()[]{}\"'`")
    if not core:
        return False
    return bool(
        _HEX_RE.fullmatch(core)
        or _NUMERIC_RE.fullmatch(core)
        or _DOTTED_ENTITY_RE.fullmatch(core)
        or _SNAKE_ENTITY_RE.fullmatch(core)
        or _CAMEL_OR_ALNUM_ID_RE.fullmatch(core)
    )


def compute_numeric_span_weights(
    tokens: list[str],
    base_weight: float = 1.0,
    entity_weight: float = 3.0,
) -> np.ndarray:
    """Assign entity_weight (3.0) to numeric, §, hex, and YAML/entity identifier spans."""
    if not tokens:
        return np.zeros((0,), dtype=np.float32)
    weights = np.full((len(tokens),), float(base_weight), dtype=np.float32)
    for idx, tok in enumerate(tokens):
        if _is_entity_or_numeric_token(tok):
            weights[idx] = float(entity_weight)
    return weights


def _float32_to_bf16_uint16(arr: np.ndarray) -> np.ndarray:
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    bf16 = ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)
    return bf16


def _bf16_uint16_to_float32(u16: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def compose_cartridges(
    cartridges: list[tuple[str, np.ndarray, str]],
) -> tuple[np.ndarray, str, list[str]]:
    """Validate BF16 dtype, sort strictly by canonical cartridge_id, and concatenate [E_1, E_2]."""
    if not cartridges:
        raise CartridgeOrKVTCCodecError("Cannot compose an empty cartridge list")

    seen_ids: set[str] = set()
    normalized: list[tuple[str, np.ndarray]] = []
    expected_hidden: int | None = None
    expected_arr_dtype: np.dtype[Any] | None = None

    for cid, arr, dtype_tag in cartridges:
        if not isinstance(cid, str) or not cid.strip():
            raise CartridgeOrKVTCCodecError("Cartridge ID must be a non-empty string")
        canon_id = cid.strip()
        if canon_id in seen_ids:
            raise CartridgeOrKVTCCodecError(f"Duplicate cartridge_id in composition: {canon_id!r}")
        seen_ids.add(canon_id)

        _normalize_bf16_dtype(dtype_tag)

        if not isinstance(arr, np.ndarray) or arr.ndim != 2:
            raise CartridgeOrKVTCCodecError(
                f"Cartridge {canon_id!r} embeds must be a 2D numpy.ndarray"
            )
        if arr.shape[0] < 1 or arr.shape[1] < 1:
            raise CartridgeOrKVTCCodecError(
                f"Cartridge {canon_id!r} embeds shape must be non-empty, got {arr.shape}"
            )
        if arr.dtype not in (np.uint16, np.float32):
            raise CartridgeOrKVTCCodecError(
                f"Cartridge {canon_id!r} array dtype drift: expected uint16/float32, got {arr.dtype}"
            )
        if arr.dtype == np.float32 and not np.all(np.isfinite(arr)):
            raise CartridgeOrKVTCCodecError(f"Cartridge {canon_id!r} contains non-finite values")

        if expected_hidden is None:
            expected_hidden = int(arr.shape[1])
            expected_arr_dtype = arr.dtype
        else:
            if int(arr.shape[1]) != expected_hidden:
                raise CartridgeOrKVTCCodecError(
                    f"Hidden size mismatch for {canon_id!r}: {arr.shape[1]} != {expected_hidden}"
                )
            if arr.dtype != expected_arr_dtype:
                raise CartridgeOrKVTCCodecError(
                    f"Array storage dtype mismatch for {canon_id!r}: {arr.dtype} != {expected_arr_dtype}"
                )

        normalized.append((canon_id, arr))

    normalized.sort(key=lambda item: item[0])
    sorted_ids = [item[0] for item in normalized]
    composed = np.ascontiguousarray(np.concatenate([item[1] for item in normalized], axis=0))

    digest = hashlib.sha256()
    for cid in sorted_ids:
        digest.update(cid.encode("utf-8"))
        digest.update(b"\x00")
    digest.update(f"{composed.shape[0]}x{composed.shape[1]}:{composed.dtype.name}".encode("ascii"))
    digest.update(composed.tobytes())

    return composed, digest.hexdigest(), sorted_ids


def save_cartridge_safetensors(
    path: str | Path,
    embeds: np.ndarray,
    cartridge_id: str = "composed",
    dtype_tag: str = "bfloat16",
    metadata: dict[str, str] | None = None,
) -> str:
    """Serialize BF16 prompt_embeds to .safetensors with deterministic handle release."""
    _normalize_bf16_dtype(dtype_tag)
    if not isinstance(embeds, np.ndarray) or embeds.ndim != 2:
        raise CartridgeOrKVTCCodecError("embeds must be a 2D numpy.ndarray")
    if embeds.dtype == np.uint16:
        u16 = np.ascontiguousarray(embeds, dtype=np.uint16)
    elif embeds.dtype == np.float32:
        u16 = _float32_to_bf16_uint16(embeds)
    else:
        raise CartridgeOrKVTCCodecError(
            f"Cannot serialize dtype {embeds.dtype} as canonical BF16 safetensors"
        )

    meta = {"cartridge_id": cartridge_id, "canonical_dtype": "bfloat16"}
    if metadata:
        for k, v in metadata.items():
            meta[str(k)] = str(v)

    spec = safetensors.TensorSpec(
        dtype="bfloat16",
        shape=[int(u16.shape[0]), int(u16.shape[1])],
        data_ptr=u16.ctypes.data,
        data_len=u16.nbytes,
    )
    payload = safetensors.serialize({"prompt_embeds": spec}, metadata=meta)

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fh = open(target, "wb")
    try:
        fh.write(payload)
    finally:
        fh.close()
    return target.as_posix()


def load_cartridge_safetensors(
    path: str | Path,
    as_float32: bool = True,
) -> tuple[np.ndarray, dict[str, str]]:
    """Load BF16 prompt_embeds from .safetensors, releasing file handles inside try/finally."""
    target = Path(path)
    fh = open(target, "rb")
    try:
        raw = fh.read()
    finally:
        fh.close()

    if len(raw) < 8:
        raise CartridgeOrKVTCCodecError(f"Invalid safetensors file: {target.as_posix()}")
    header_len = int.from_bytes(raw[:8], "little")
    if len(raw) < 8 + header_len:
        raise CartridgeOrKVTCCodecError(f"Truncated safetensors header: {target.as_posix()}")
    header = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    meta = {str(k): str(v) for k, v in header.get("__metadata__", {}).items()}

    tensors = dict(safetensors.deserialize(raw))
    if "prompt_embeds" not in tensors:
        raise CartridgeOrKVTCCodecError("Missing 'prompt_embeds' tensor in safetensors payload")
    info = tensors["prompt_embeds"]
    if info["dtype"] != "BF16":
        raise CartridgeOrKVTCCodecError(
            f"Safetensors dtype drift: expected 'BF16', got {info['dtype']!r}"
        )
    shape = tuple(int(dim) for dim in info["shape"])
    u16 = np.frombuffer(info["data"], dtype=np.uint16).reshape(shape).copy()
    if as_float32:
        return _bf16_uint16_to_float32(u16), meta
    return u16, meta
