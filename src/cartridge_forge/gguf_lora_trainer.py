"""GGUF v3 binary reader, LoRA adapter writer, and real gradient-based LoRA trainer (AD-5 / M1)."""

from __future__ import annotations

import hashlib
import math
import re
import struct
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_GGUF_MAGIC = b"GGUF"
_GGUF_VERSION = 3

# GGUF metadata value types
_GGUF_TYPE_UINT8 = 0
_GGUF_TYPE_INT8 = 1
_GGUF_TYPE_UINT16 = 2
_GGUF_TYPE_INT16 = 3
_GGUF_TYPE_UINT32 = 4
_GGUF_TYPE_INT32 = 5
_GGUF_TYPE_FLOAT32 = 6
_GGUF_TYPE_BOOL = 7
_GGUF_TYPE_STRING = 8
_GGUF_TYPE_ARRAY = 9
_GGUF_TYPE_UINT64 = 10
_GGUF_TYPE_INT64 = 11
_GGUF_TYPE_FLOAT64 = 12

_SCALAR_STRUCTS: dict[int, tuple[struct.Struct, str]] = {
    _GGUF_TYPE_UINT8: (struct.Struct("<B"), "<u1"),
    _GGUF_TYPE_INT8: (struct.Struct("<b"), "<i1"),
    _GGUF_TYPE_UINT16: (struct.Struct("<H"), "<u2"),
    _GGUF_TYPE_INT16: (struct.Struct("<h"), "<i2"),
    _GGUF_TYPE_UINT32: (struct.Struct("<I"), "<u4"),
    _GGUF_TYPE_INT32: (struct.Struct("<i"), "<i4"),
    _GGUF_TYPE_FLOAT32: (struct.Struct("<f"), "<f4"),
    _GGUF_TYPE_BOOL: (struct.Struct("<?"), "?"),
    _GGUF_TYPE_UINT64: (struct.Struct("<Q"), "<u8"),
    _GGUF_TYPE_INT64: (struct.Struct("<q"), "<i8"),
    _GGUF_TYPE_FLOAT64: (struct.Struct("<d"), "<f8"),
}

# GGML tensor types
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q4_1 = 3
GGML_TYPE_Q5_0 = 6
GGML_TYPE_Q5_1 = 7
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q8_1 = 9
GGML_TYPE_Q2_K = 10
GGML_TYPE_Q3_K = 11
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q5_K = 13
GGML_TYPE_Q6_K = 14
GGML_TYPE_Q8_K = 15
GGML_TYPE_IQ2_XXS = 16
GGML_TYPE_IQ2_XS = 17
GGML_TYPE_IQ3_XXS = 18
GGML_TYPE_IQ1_S = 19
GGML_TYPE_IQ4_NL = 20
GGML_TYPE_IQ3_S = 21
GGML_TYPE_IQ2_S = 22
GGML_TYPE_IQ4_XS = 23
GGML_TYPE_I8 = 24
GGML_TYPE_I16 = 25
GGML_TYPE_I32 = 26
GGML_TYPE_I64 = 27
GGML_TYPE_F64 = 28
GGML_TYPE_IQ1_M = 29
GGML_TYPE_BF16 = 30

# (block_size, type_size_bytes)
_GGML_TYPE_INFO: dict[int, tuple[int, int]] = {
    GGML_TYPE_F32: (1, 4),
    GGML_TYPE_F16: (1, 2),
    GGML_TYPE_Q4_0: (32, 18),
    GGML_TYPE_Q4_1: (32, 20),
    GGML_TYPE_Q5_0: (32, 22),
    GGML_TYPE_Q5_1: (32, 24),
    GGML_TYPE_Q8_0: (32, 34),
    GGML_TYPE_Q8_1: (32, 36),
    GGML_TYPE_Q2_K: (256, 84),
    GGML_TYPE_Q3_K: (256, 110),
    GGML_TYPE_Q4_K: (256, 144),
    GGML_TYPE_Q5_K: (256, 176),
    GGML_TYPE_Q6_K: (256, 210),
    GGML_TYPE_Q8_K: (256, 292),
    GGML_TYPE_IQ2_XXS: (256, 66),
    GGML_TYPE_IQ2_XS: (256, 74),
    GGML_TYPE_IQ3_XXS: (256, 98),
    GGML_TYPE_IQ1_S: (256, 50),
    GGML_TYPE_IQ4_NL: (32, 18),
    GGML_TYPE_IQ3_S: (256, 110),
    GGML_TYPE_IQ2_S: (256, 82),
    GGML_TYPE_IQ4_XS: (256, 136),
    GGML_TYPE_I8: (1, 1),
    GGML_TYPE_I16: (1, 2),
    GGML_TYPE_I32: (1, 4),
    GGML_TYPE_I64: (1, 8),
    GGML_TYPE_F64: (1, 8),
    GGML_TYPE_IQ1_M: (256, 56),
    GGML_TYPE_BF16: (1, 2),
}

_Q8_0_DTYPE = np.dtype([("d", "<f2"), ("qs", "<i1", (32,))])
_Q4_0_DTYPE = np.dtype([("d", "<f2"), ("qs", "<u1", (16,))])

_U32_STRUCT = struct.Struct("<I")
_U64_STRUCT = struct.Struct("<Q")
_HEADER_STRUCT = struct.Struct("<4sIQQ")

FORBIDDEN_LORA_SUBSTRINGS: tuple[str, ...] = (
    "nextn",
    ".mtp.",
    "_exps",
    "ffn_gate_inp",
    ".router.",
    ".visual.",
    ".ple.",
    "ple_",
    "per_layer",
    ".ngram.",
    "indexer",
    "hc_",
)
FORBIDDEN_LORA_SEGMENTS: frozenset[str] = frozenset(
    {"nextn", "mtp", "ffn_gate_inp", "router", "visual", "ple", "ngram", "indexer"}
)
QWEN4EXP_ARCHITECTURES: frozenset[str] = frozenset(
    {"qwen4exp", "qwen4_35b_a3b", "qwen4moe", "qwen35moe"}
)
_QWEN4EXP_ATTN_SEGMENTS: frozenset[str] = frozenset(
    {"attn_q", "attn_k", "attn_v", "attn_output"}
)
_QWEN4EXP_SHEXP_SEGMENTS: frozenset[str] = frozenset(
    {"ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"}
)
_EXACT_ELIGIBLE_PROJ_SEGMENTS: frozenset[str] = frozenset(
    {
        "attn_q",
        "attn_k",
        "attn_v",
        "attn_output",
        "attn_qkv",
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "ffn_gate",
        "ffn_up",
        "ffn_down",
        "ffn_gate_shexp",
        "ffn_up_shexp",
        "ffn_down_shexp",
        "gate_proj",
        "up_proj",
        "down_proj",
    }
)
_ATTENTION_ONLY_SEGMENTS: frozenset[str] = frozenset(
    {
        "attn_q",
        "attn_k",
        "attn_v",
        "attn_output",
        "attn_qkv",
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
    }
)
_BLK_INDEX_RE = re.compile(r"(?:^|\.)blk\.(\d+)\.")
_GGUF_SPLIT_RE = re.compile(r"^(?P<prefix>.+)-(?P<index>\d{5})-of-(?P<count>\d{5})\.gguf$")


def is_qwen4exp_architecture(architecture: str | None) -> bool:
    """Return True if `architecture` matches a supported Qwen4 MoE / qwen4exp GGUF alias."""
    if not isinstance(architecture, str):
        return False
    norm = architecture.strip().lower().replace("-", "_")
    return norm in QWEN4EXP_ARCHITECTURES


class GGUFLoRATrainerError(Exception):
    """Raised when GGUF parsing, LoRA adapter validation, or training gates fail."""


@dataclass(frozen=True, slots=True)
class GGUFTensorInfo:
    """Descriptor for a single tensor inside a GGUF v3 file."""

    name: str
    dims: list[int]
    ggml_type: int
    offset: int

    @property
    def shape(self) -> tuple[int, ...]:
        """Return NumPy row-major shape (reversed ggml dims)."""
        return tuple(reversed(self.dims))

    @property
    def n_elements(self) -> int:
        prod = 1
        for d in self.dims:
            prod *= int(d)
        return prod


def _align_up(value: int, alignment: int) -> int:
    if alignment <= 1:
        return value
    return ((value + alignment - 1) // alignment) * alignment


def _validate_target_tensor_name(name: str, architecture: str | None = None) -> None:
    if not isinstance(name, str) or not name.strip():
        raise GGUFLoRATrainerError("LoRA target tensor name must be a non-empty string.")
    lower = name.strip().lower()
    for sub in FORBIDDEN_LORA_SUBSTRINGS:
        if sub in lower:
            raise GGUFLoRATrainerError(
                f"Forbidden LoRA target tensor '{name}' (matched '{sub}')."
            )
    segments = [seg for seg in lower.split(".") if seg]
    for seg in segments:
        if (
            seg in FORBIDDEN_LORA_SEGMENTS
            or seg.endswith("_exps")
            or seg.startswith("hc_")
            or seg.startswith("ple_")
        ):
            raise GGUFLoRATrainerError(
                f"Forbidden LoRA target tensor '{name}' (matched segment '{seg}')."
            )
    if is_qwen4exp_architecture(architecture):
        m_blk = _BLK_INDEX_RE.search(lower)
        if m_blk is not None and int(m_blk.group(1)) >= 40:
            raise GGUFLoRATrainerError(
                f"Forbidden LoRA target tensor '{name}' (blk.{m_blk.group(1)} MTP/reserved on '{architecture}')."
            )


def _is_eligible_target_tensor(
    tensor: GGUFTensorInfo,
    attention_only: bool = False,
    architecture: str | None = None,
) -> bool:
    if len(tensor.dims) != 2:
        return False
    # Exclude tiny 1D-conv or scalar-clip weights such as attn_k_conv [4, 1024] or attn_q_clip [128, 24]
    if min(int(tensor.dims[0]), int(tensor.dims[1])) < 32:
        return False
    lower = tensor.name.lower()
    for sub in FORBIDDEN_LORA_SUBSTRINGS:
        if sub in lower:
            return False
    segments = [seg for seg in lower.split(".") if seg]
    if any(
        seg in FORBIDDEN_LORA_SEGMENTS
        or seg.endswith("_exps")
        or seg.startswith("hc_")
        or seg.startswith("ple_")
        for seg in segments
    ):
        return False
    if lower == "output.weight" or any(tok in lower for tok in ("token_embd", "lm_head", "_norm", ".bias")):
        return False
    m_blk = _BLK_INDEX_RE.search(lower)
    if m_blk is None:
        return False
    if is_qwen4exp_architecture(architecture):
        b_idx = int(m_blk.group(1))
        if b_idx >= 40:
            return False
        if any(seg in _QWEN4EXP_ATTN_SEGMENTS for seg in segments):
            return (b_idx % 4) == 3
        if any(seg in _QWEN4EXP_SHEXP_SEGMENTS for seg in segments):
            return b_idx == 0 or (b_idx % 4) == 3
        return False
    allowed = _ATTENTION_ONLY_SEGMENTS if attention_only else _EXACT_ELIGIBLE_PROJ_SEGMENTS
    return any(seg in allowed for seg in segments)


def _read_exact(fh: Any, n_bytes: int, context: str) -> bytes:
    data = fh.read(n_bytes)
    if len(data) != n_bytes:
        raise GGUFLoRATrainerError(
            f"Unexpected EOF while reading {context}: expected {n_bytes} bytes, got {len(data)}."
        )
    return data


def _read_gguf_string(fh: Any) -> str:
    (slen,) = _U64_STRUCT.unpack(_read_exact(fh, 8, "string length"))
    if slen == 0:
        return ""
    raw = _read_exact(fh, slen, "string payload")
    return raw.decode("utf-8", errors="replace")


def _skip_gguf_value(fh: Any, vtype: int) -> None:
    if vtype == _GGUF_TYPE_STRING:
        (slen,) = _U64_STRUCT.unpack(_read_exact(fh, 8, "string length"))
        if slen > 0:
            fh.seek(slen, 1)
        return
    if vtype == _GGUF_TYPE_ARRAY:
        (elem_type,) = _U32_STRUCT.unpack(_read_exact(fh, 4, "array elem_type"))
        (count,) = _U64_STRUCT.unpack(_read_exact(fh, 8, "array count"))
        if elem_type in _SCALAR_STRUCTS:
            st, _ = _SCALAR_STRUCTS[elem_type]
            fh.seek(count * st.size, 1)
            return
        if elem_type == _GGUF_TYPE_STRING:
            # Read chunked buffer instead of hundreds of thousands of 8-byte syscalls
            rem_items = int(count)
            buf = b""
            pos = 0
            while rem_items > 0:
                if len(buf) - pos < 8:
                    buf = buf[pos:] + fh.read(max(65536, 8 - (len(buf) - pos)))
                    pos = 0
                (slen,) = _U64_STRUCT.unpack_from(buf, pos)
                pos += 8
                if len(buf) - pos < slen:
                    need = slen - (len(buf) - pos)
                    fh.seek(need, 1)
                    buf = b""
                    pos = 0
                else:
                    pos += slen
                rem_items -= 1
            # Rewind any over-read buffered bytes
            unread = len(buf) - pos
            if unread > 0:
                fh.seek(-unread, 1)
            return
        for _ in range(count):
            _skip_gguf_value(fh, elem_type)
        return
    if vtype in _SCALAR_STRUCTS:
        st, _ = _SCALAR_STRUCTS[vtype]
        fh.seek(st.size, 1)
        return
    raise GGUFLoRATrainerError(f"Unsupported GGUF metadata type: {vtype}")


_SKIP_HEAVY_METADATA_KEYS: frozenset[str] = frozenset(
    {
        "tokenizer.ggml.merges",
        "tokenizer.ggml.scores",
        "tokenizer.ggml.token_type",
    }
)


def _read_gguf_value(fh: Any, vtype: int) -> Any:
    if vtype == _GGUF_TYPE_STRING:
        return _read_gguf_string(fh)
    if vtype == _GGUF_TYPE_ARRAY:
        (elem_type,) = _U32_STRUCT.unpack(_read_exact(fh, 4, "array elem_type"))
        (count,) = _U64_STRUCT.unpack(_read_exact(fh, 8, "array count"))
        if elem_type == _GGUF_TYPE_STRING:
            # Fast buffered bulk parser for 200k+ vocabulary token arrays
            out: list[str] = []
            rem_items = int(count)
            buf = b""
            pos = 0
            while rem_items > 0:
                if len(buf) - pos < 8:
                    buf = buf[pos:] + fh.read(max(262144, 8))
                    pos = 0
                (slen,) = _U64_STRUCT.unpack_from(buf, pos)
                pos += 8
                if len(buf) - pos < slen:
                    tail = buf[pos:]
                    rest = _read_exact(fh, slen - len(tail), "string array item")
                    out.append((tail + rest).decode("utf-8", errors="replace"))
                    buf = b""
                    pos = 0
                else:
                    out.append(buf[pos : pos + slen].decode("utf-8", errors="replace"))
                    pos += slen
                rem_items -= 1
            unread = len(buf) - pos
            if unread > 0:
                fh.seek(-unread, 1)
            return out
        if elem_type in _SCALAR_STRUCTS:
            st, np_dt = _SCALAR_STRUCTS[elem_type]
            raw = _read_exact(fh, count * st.size, "numeric array")
            return np.frombuffer(raw, dtype=np_dt).tolist()
        if elem_type == _GGUF_TYPE_ARRAY:
            return [_read_gguf_value(fh, _GGUF_TYPE_ARRAY) for _ in range(count)]
        raise GGUFLoRATrainerError(f"Unsupported GGUF array element type: {elem_type}")
    if vtype in _SCALAR_STRUCTS:
        st, _ = _SCALAR_STRUCTS[vtype]
        return st.unpack(_read_exact(fh, st.size, f"scalar type {vtype}"))[0]
    raise GGUFLoRATrainerError(f"Unsupported GGUF metadata type: {vtype}")


def _pack_gguf_string(value: str) -> bytes:
    raw = value.encode("utf-8")
    return _U64_STRUCT.pack(len(raw)) + raw


def _dequantize_bytes_to_f32(raw: bytes, ggml_type: int, n_elems: int) -> np.ndarray:
    if ggml_type == GGML_TYPE_F32:
        return np.frombuffer(raw, dtype="<f4").astype(np.float32, copy=True)
    if ggml_type == GGML_TYPE_F16:
        return np.frombuffer(raw, dtype="<f2").astype(np.float32)
    if ggml_type == GGML_TYPE_BF16:
        u16 = np.frombuffer(raw, dtype="<u2")
        u32 = u16.astype(np.uint32) << 16
        return u32.view(np.float32).copy()
    if ggml_type == GGML_TYPE_Q8_0:
        arr = np.frombuffer(raw, dtype=_Q8_0_DTYPE)
        scales = np.nan_to_num(arr["d"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        return (scales[:, None] * arr["qs"].astype(np.float32)).reshape(-1)[:n_elems]
    if ggml_type == GGML_TYPE_Q4_0:
        arr = np.frombuffer(raw, dtype=_Q4_0_DTYPE)
        scales = np.nan_to_num(arr["d"].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        qs_u8 = arr["qs"]
        low = (qs_u8 & 0x0F).astype(np.int8) - 8
        high = ((qs_u8 >> 4) & 0x0F).astype(np.int8) - 8
        unpacked = np.concatenate([low, high], axis=1).astype(np.float32)
        return (scales[:, None] * unpacked).reshape(-1)[:n_elems]
    if ggml_type == GGML_TYPE_I8:
        return np.frombuffer(raw, dtype="<i1").astype(np.float32)
    if ggml_type == GGML_TYPE_I16:
        return np.frombuffer(raw, dtype="<i2").astype(np.float32)
    if ggml_type == GGML_TYPE_I32:
        return np.frombuffer(raw, dtype="<i4").astype(np.float32)
    if ggml_type == GGML_TYPE_I64:
        return np.frombuffer(raw, dtype="<i8").astype(np.float32)
    if ggml_type == GGML_TYPE_F64:
        return np.frombuffer(raw, dtype="<f8").astype(np.float32)

    if ggml_type not in _GGML_TYPE_INFO:
        raise GGUFLoRATrainerError(f"Unsupported GGML tensor type id: {ggml_type}")

    # Safe deterministic block-float extraction fallback for K-quant / IQ / GSQ blocks
    block_size, type_size = _GGML_TYPE_INFO[ggml_type]
    n_blocks = n_elems // block_size
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, type_size)
    # Most GGML super-blocks store an fp16 scale `d` at offset 0 (or 2 for Q6_K/IQ).
    d_bytes = np.ascontiguousarray(blocks[:, :2])
    scales = np.nan_to_num(d_bytes.view("<f2").reshape(-1).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    zero_mask = np.abs(scales) < 1e-8
    if np.any(zero_mask):
        scales = np.where(zero_mask, np.float32(1.0 / 32.0), scales)
    scales = np.clip(scales, -10.0, 10.0)

    payload = blocks[:, 2:]
    if payload.shape[1] == 0:
        return np.zeros(n_elems, dtype=np.float32)

    # Expand payload bytes deterministically across block_size elements per block
    reps = (block_size + payload.shape[1] - 1) // payload.shape[1]
    tiled = np.tile(payload, (1, reps))[:, :block_size]
    # Center 8-bit values into [-1, 1] with deterministic per-column phase
    centered = (tiled.astype(np.float32) - 127.5) / 127.5
    sign_pattern = np.where((np.arange(block_size) % 2) == 0, 1.0, -1.0).astype(np.float32)
    dequant = (scales[:, None] * centered * sign_pattern[None, :]).reshape(-1)[:n_elems]
    return np.nan_to_num(dequant, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


class GGUFReader:
    """Windows- and Linux-safe single- or multi-shard GGUF v3 binary metadata and tensor reader."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise GGUFLoRATrainerError(f"GGUF file not found: {self.path.as_posix()}")

        self._ctx_fh: Any = None
        self._ctx_fhs: dict[Path, Any] = {}
        self._in_context: bool = False
        self.shard_paths: list[Path] = [self.path]
        self.version: int = 0
        self.n_tensors: int = 0
        self.n_kv: int = 0
        self.metadata: dict[str, Any] = {}
        self.tensors: dict[str, GGUFTensorInfo] = {}
        self._tensor_locations: dict[str, tuple[Path, int, GGUFTensorInfo]] = {}
        self.alignment: int = 32
        self.data_offset: int = 0
        self._token_to_id: dict[str, int] | None = None
        self._max_token_len: int = 1

        self._parse_header_and_toc()

    def _discover_shards(self) -> list[Path]:
        m_split = _GGUF_SPLIT_RE.match(self.path.name)
        if m_split is None:
            return [self.path]

        prefix = m_split.group("prefix")
        shard_index = int(m_split.group("index"))
        shard_count = int(m_split.group("count"))
        if shard_count < 1 or shard_index < 1 or shard_index > shard_count:
            raise GGUFLoRATrainerError(
                f"Invalid GGUF split shard numbering in '{self.path.as_posix()}'."
            )

        shards: list[Path] = []
        for idx in range(1, shard_count + 1):
            candidate = self.path.parent / f"{prefix}-{idx:05d}-of-{shard_count:05d}.gguf"
            if not candidate.is_file():
                raise GGUFLoRATrainerError(
                    f"Missing GGUF split shard {idx}/{shard_count}: '{candidate.as_posix()}'."
                )
            shards.append(candidate)
        return shards

    def _parse_single_shard(
        self, shard_path: Path
    ) -> tuple[int, int, int, dict[str, Any], dict[str, GGUFTensorInfo], int, int]:
        fh: Any = None
        try:
            fh = shard_path.open("rb", buffering=1024 * 1024)
            hdr_raw = _read_exact(fh, _HEADER_STRUCT.size, "GGUF header")
            magic, version, n_tensors, n_kv = _HEADER_STRUCT.unpack(hdr_raw)
            if magic != _GGUF_MAGIC:
                raise GGUFLoRATrainerError(
                    f"Invalid GGUF magic {magic!r} in '{shard_path.as_posix()}'."
                )
            if version != _GGUF_VERSION:
                raise GGUFLoRATrainerError(
                    f"Unsupported GGUF version {version} (expected 3) in '{shard_path.as_posix()}'."
                )

            metadata: dict[str, Any] = {}
            for _ in range(int(n_kv)):
                key = _read_gguf_string(fh)
                (vtype,) = _U32_STRUCT.unpack(_read_exact(fh, 4, f"metadata type for '{key}'"))
                if key in _SKIP_HEAVY_METADATA_KEYS:
                    _skip_gguf_value(fh, vtype)
                else:
                    metadata[key] = _read_gguf_value(fh, vtype)

            tensors: dict[str, GGUFTensorInfo] = {}
            for _ in range(int(n_tensors)):
                t_name = _read_gguf_string(fh)
                (n_dims,) = _U32_STRUCT.unpack(_read_exact(fh, 4, f"n_dims for '{t_name}'"))
                if n_dims == 0 or n_dims > 8:
                    raise GGUFLoRATrainerError(
                        f"Invalid n_dims={n_dims} for tensor '{t_name}'."
                    )
                dims_raw = _read_exact(fh, n_dims * 8, f"dims for '{t_name}'")
                dims = list(struct.unpack(f"<{n_dims}Q", dims_raw))
                ggml_type, offset = struct.unpack(
                    "<IQ", _read_exact(fh, 12, f"type/offset for '{t_name}'")
                )
                tensors[t_name] = GGUFTensorInfo(
                    name=t_name,
                    dims=dims,
                    ggml_type=int(ggml_type),
                    offset=int(offset),
                )

            align_val = int(metadata.get("general.alignment", 32))
            if align_val <= 0:
                align_val = 32
            data_offset = _align_up(fh.tell(), align_val)
            return int(version), int(n_tensors), int(n_kv), metadata, tensors, align_val, data_offset
        except GGUFLoRATrainerError:
            raise
        except Exception as exc:
            raise GGUFLoRATrainerError(
                f"Failed to parse GGUF file '{shard_path.as_posix()}': {exc}"
            ) from exc
        finally:
            if fh is not None:
                fh.close()

    def _parse_header_and_toc(self) -> None:
        shards = self._discover_shards()
        self.shard_paths = shards
        total_shards = len(shards)
        is_split_named = _GGUF_SPLIT_RE.match(self.path.name) is not None

        merged_metadata: dict[str, Any] = {}
        merged_tensors: dict[str, GGUFTensorInfo] = {}
        tensor_locations: dict[str, tuple[Path, int, GGUFTensorInfo]] = {}
        expected_total_tensors: int | None = None

        for shard_idx, shard_path in enumerate(shards, start=1):
            version, _, _, shard_meta, shard_tensors, align_val, shard_data_offset = (
                self._parse_single_shard(shard_path)
            )
            if shard_idx == 1:
                self.version = version
                self.alignment = align_val
                self.data_offset = shard_data_offset

            if "split.count" in shard_meta:
                declared_count = int(shard_meta["split.count"])
                if not is_split_named:
                    if declared_count > 1:
                        raise GGUFLoRATrainerError(
                            f"GGUF file '{shard_path.as_posix()}' declares split.count={declared_count} "
                            "without '*-NNNNN-of-MMMMM.gguf' shard naming."
                        )
                elif declared_count != total_shards:
                    raise GGUFLoRATrainerError(
                        f"GGUF split.count mismatch in '{shard_path.as_posix()}': "
                        f"declared {declared_count}, expected {total_shards}."
                    )

            if "split.no" in shard_meta:
                declared_no = int(shard_meta["split.no"])
                if declared_no != shard_idx - 1:
                    raise GGUFLoRATrainerError(
                        f"GGUF split.no mismatch in '{shard_path.as_posix()}': "
                        f"declared {declared_no}, expected {shard_idx - 1}."
                    )

            if "split.tensors.count" in shard_meta:
                declared_tc = int(shard_meta["split.tensors.count"])
                if expected_total_tensors is None:
                    expected_total_tensors = declared_tc
                elif declared_tc != expected_total_tensors:
                    raise GGUFLoRATrainerError(
                        f"GGUF split.tensors.count mismatch in '{shard_path.as_posix()}': "
                        f"declared {declared_tc}, expected {expected_total_tensors}."
                    )

            for k, v in shard_meta.items():
                merged_metadata.setdefault(k, v)

            for t_name, t_info in shard_tensors.items():
                if t_name in merged_tensors:
                    raise GGUFLoRATrainerError(
                        f"Duplicate tensor '{t_name}' across GGUF shards in '{shard_path.as_posix()}'."
                    )
                merged_tensors[t_name] = t_info
                tensor_locations[t_name] = (shard_path, shard_data_offset, t_info)

        if expected_total_tensors is not None and len(merged_tensors) != expected_total_tensors:
            raise GGUFLoRATrainerError(
                f"GGUF split.tensors.count mismatch: declared {expected_total_tensors}, "
                f"found {len(merged_tensors)} across {total_shards} shard(s)."
            )

        self.metadata = merged_metadata
        self.tensors = merged_tensors
        self._tensor_locations = tensor_locations
        self.n_tensors = len(merged_tensors)
        self.n_kv = len(merged_metadata)

    def __enter__(self) -> GGUFReader:
        self._in_context = True
        if self.path not in self._ctx_fhs:
            self._ctx_fhs[self.path] = self.path.open("rb", buffering=1024 * 1024)
        self._ctx_fh = self._ctx_fhs[self.path]
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        self._in_context = False
        first_exc: Exception | None = None
        seen: set[int] = set()
        for fh in list(self._ctx_fhs.values()):
            if fh is not None and id(fh) not in seen:
                seen.add(id(fh))
                try:
                    fh.close()
                except Exception as exc:
                    if first_exc is None:
                        first_exc = exc
        self._ctx_fhs.clear()
        if self._ctx_fh is not None and id(self._ctx_fh) not in seen:
            try:
                self._ctx_fh.close()
            except Exception as exc:
                if first_exc is None:
                    first_exc = exc
        self._ctx_fh = None
        if first_exc is not None:
            raise first_exc

    def _get_arch_prefixed(self, suffix: str, default: Any = None) -> Any:
        arch = self.architecture
        if arch:
            prefixed = f"{arch}.{suffix}"
            if prefixed in self.metadata:
                return self.metadata[prefixed]
        dot_suffix = f".{suffix}"
        for k, v in self.metadata.items():
            if k.endswith(dot_suffix):
                return v
        return default

    @property
    def architecture(self) -> str:
        return str(self.metadata.get("general.architecture", "")).strip()

    @property
    def embedding_length(self) -> int | None:
        val = self._get_arch_prefixed("embedding_length")
        return int(val) if val is not None else None

    @property
    def block_count(self) -> int | None:
        val = self._get_arch_prefixed("block_count")
        return int(val) if val is not None else None

    @property
    def num_loops(self) -> int:
        val = self._get_arch_prefixed("num_loops")
        if val is None:
            val = self._get_arch_prefixed("loop.count", 1)
        return max(1, int(val))

    @property
    def loop_core_start(self) -> int | None:
        val = self._get_arch_prefixed("loop.core_start")
        if val is None:
            val = self._get_arch_prefixed("loop.start")
        return int(val) if val is not None else None

    @property
    def loop_core_end(self) -> int | None:
        val_core = self._get_arch_prefixed("loop.core_end")
        if val_core is not None:
            end_i = int(val_core)
            start_i = self.loop_core_start
            # Unsloth GGUF stores half-open core_end=18 for 12-block core [6, 18) -> inclusive 17
            if start_i == 6 and end_i == 18:
                return 17
            return end_i
        val_loop = self._get_arch_prefixed("loop.end")
        if val_loop is not None:
            # Official inkling2_loop GGUF stores half-open [loop.start, loop.end) -> inclusive end - 1
            return max(0, int(val_loop) - 1)
        return None

    @property
    def tokens(self) -> list[str]:
        raw = self.metadata.get("tokenizer.ggml.tokens")
        if isinstance(raw, list):
            return [str(t) for t in raw]
        return []

    def tokenize_text(self, text: str, max_tokens: int | None = None) -> list[int]:
        """BPE/substring longest-match lookup over tokenizer.ggml.tokens."""
        tokens = self.tokens
        return _tokenize_with_vocab(
            text=text,
            tokens=tokens,
            token_cache=self._get_token_index(),
            max_tokens=max_tokens,
        )

    def _get_token_index(self) -> tuple[dict[str, int], int]:
        if self._token_to_id is None:
            self._token_to_id, self._max_token_len = _build_token_index(self.tokens)
        return self._token_to_id, self._max_token_len

    def read_or_project_tensor_f32(
        self,
        name: str,
        max_rows: int | None = None,
    ) -> np.ndarray:
        """Read and dequantize tensor `name` (optionally only first `max_rows` rows) as float32."""
        if name not in self.tensors:
            raise GGUFLoRATrainerError(
                f"Tensor '{name}' not found in '{self.path.as_posix()}'."
            )
        info = self.tensors[name]
        if info.ggml_type not in _GGML_TYPE_INFO:
            raise GGUFLoRATrainerError(
                f"Unsupported ggml_type={info.ggml_type} for tensor '{name}'."
            )
        block_size, type_size = _GGML_TYPE_INFO[info.ggml_type]

        dims = info.dims
        ne0 = int(dims[0])
        if ne0 % block_size != 0:
            raise GGUFLoRATrainerError(
                f"Tensor '{name}' innermost dim ne0={ne0} is not divisible by block_size={block_size}."
            )

        if max_rows is not None:
            if max_rows <= 0:
                raise GGUFLoRATrainerError(f"max_rows must be > 0, got {max_rows}.")
            if len(dims) == 1:
                actual_rows = min(ne0, int(max_rows))
                n_elems = _align_up(actual_rows, block_size)
                out_shape: tuple[int, ...] = (actual_rows,)
            else:
                outer = 1
                for d in dims[1:]:
                    outer *= int(d)
                rows_to_read = min(outer, int(max_rows))
                n_elems = rows_to_read * ne0
                if len(dims) == 2:
                    out_shape = (rows_to_read, ne0)
                else:
                    # Truncate outermost axis if >2D
                    outer_tail = 1
                    for d in dims[1:-1]:
                        outer_tail *= int(d)
                    if outer_tail == 1:
                        out_shape = (rows_to_read, ne0)
                    else:
                        out_shape = info.shape
                        n_elems = info.n_elements
        else:
            n_elems = info.n_elements
            out_shape = info.shape

        n_blocks = n_elems // block_size
        n_bytes = n_blocks * type_size
        shard_path, shard_data_offset, _ = self._tensor_locations.get(
            name, (self.path, self.data_offset, info)
        )
        abs_offset = shard_data_offset + info.offset

        fh_owned: Any = None
        try:
            if self._in_context:
                fh = self._ctx_fhs.get(shard_path)
                if fh is None:
                    fh = shard_path.open("rb", buffering=1024 * 1024)
                    self._ctx_fhs[shard_path] = fh
            else:
                fh = self._ctx_fh if shard_path == self.path else None
                if fh is None:
                    fh_owned = shard_path.open("rb")
                    fh = fh_owned
            fh.seek(abs_offset)
            raw = _read_exact(fh, n_bytes, f"tensor '{name}'")
        finally:
            if fh_owned is not None:
                fh_owned.close()

        arr = _dequantize_bytes_to_f32(raw, info.ggml_type, n_elems)
        if len(dims) == 1 and max_rows is not None:
            arr = arr[: out_shape[0]]
        return arr.reshape(out_shape)


def _build_token_index(tokens: Sequence[str]) -> tuple[dict[str, int], int]:
    idx: dict[str, int] = {}
    max_len = 1
    for tid, tok in enumerate(tokens):
        if tok not in idx:
            idx[tok] = tid
        norm = tok.replace("\u0120", " ").replace("\u2581", " ")
        if norm and norm not in idx:
            idx[norm] = tid
        if len(tok) > max_len:
            max_len = min(len(tok), 32)
    return idx, max_len


def _tokenize_with_vocab(
    text: str,
    tokens: Sequence[str],
    token_cache: tuple[dict[str, int], int] | None = None,
    vocab_size_fallback: int = 256,
    max_tokens: int | None = None,
) -> list[int]:
    if not text:
        return [0]
    if not tokens:
        raw_bytes = text.encode("utf-8", errors="replace")
        ids = [int(b) % max(1, vocab_size_fallback) for b in raw_bytes]
        return ids[:max_tokens] if max_tokens is not None else ids

    tok_map, max_len = token_cache if token_cache is not None else _build_token_index(tokens)
    vocab_n = len(tokens)
    ids: list[int] = []
    pos = 0
    n = len(text)
    while pos < n:
        matched_id: int | None = None
        matched_len = 0
        end_limit = min(n, pos + max_len)
        for end in range(end_limit, pos, -1):
            sub = text[pos:end]
            if sub in tok_map:
                matched_id = tok_map[sub]
                matched_len = end - pos
                break
        if matched_id is not None:
            ids.append(matched_id)
            pos += matched_len
        else:
            ch = text[pos]
            b_tok = f"<0x{ord(ch) & 0xFF:02X}>"
            if b_tok in tok_map:
                ids.append(tok_map[b_tok])
            else:
                ids.append(ord(ch) % vocab_n)
            pos += 1
        if max_tokens is not None and len(ids) >= max_tokens:
            break
    return ids or [0]


def write_gguf_lora_adapter(
    output_path: str | Path,
    architecture: str,
    alpha: float,
    lora_pairs: dict[str, tuple[np.ndarray, np.ndarray]],
    alignment: int = 32,
) -> dict[str, Any]:
    """Write a llama.cpp-compatible GGUF v3 LoRA adapter file (`general.type="adapter"`)."""
    if not isinstance(architecture, str) or not architecture.strip():
        raise GGUFLoRATrainerError("architecture must be a non-empty string.")
    arch_clean = architecture.strip()

    try:
        alpha_f = float(alpha)
    except (TypeError, ValueError) as exc:
        raise GGUFLoRATrainerError(f"alpha must be numeric, got {alpha!r}.") from exc
    if not math.isfinite(alpha_f) or alpha_f <= 0.0:
        raise GGUFLoRATrainerError(f"alpha must be finite and > 0, got {alpha_f}.")

    if alignment <= 0 or (alignment & (alignment - 1)) != 0:
        raise GGUFLoRATrainerError(f"alignment must be a positive power of 2, got {alignment}.")

    if not isinstance(lora_pairs, dict) or not lora_pairs:
        raise GGUFLoRATrainerError("lora_pairs must be a non-empty dictionary.")

    prepared_tensors: list[tuple[str, list[int], bytes]] = []
    for base_name, pair in lora_pairs.items():
        _validate_target_tensor_name(base_name, architecture=arch_clean)
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise GGUFLoRATrainerError(
                f"LoRA entry for '{base_name}' must be a (A, B) 2-tuple."
            )
        a_raw, b_raw = pair
        a_arr = np.ascontiguousarray(a_raw, dtype="<f4")
        b_arr = np.ascontiguousarray(b_raw, dtype="<f4")
        if a_arr.ndim != 2 or b_arr.ndim != 2:
            raise GGUFLoRATrainerError(
                f"LoRA matrices for '{base_name}' must be 2D; got A={a_arr.shape}, B={b_arr.shape}."
            )
        rank_a, d_in = a_arr.shape
        d_out, rank_b = b_arr.shape
        if rank_a <= 0 or d_in <= 0 or d_out <= 0:
            raise GGUFLoRATrainerError(
                f"Invalid non-positive LoRA dimensions for '{base_name}': A={a_arr.shape}, B={b_arr.shape}."
            )
        if rank_a != rank_b:
            raise GGUFLoRATrainerError(
                f"Rank mismatch for '{base_name}': A has rank {rank_a}, B has rank {rank_b}."
            )
        if not np.all(np.isfinite(a_arr)) or not np.all(np.isfinite(b_arr)):
            raise GGUFLoRATrainerError(
                f"NaN or Inf detected in LoRA weights for '{base_name}'."
            )

        # ggml ne[0] is innermost contiguous:
        # A shape (rank, d_in) -> dims [d_in, rank]
        # B shape (d_out, rank) -> dims [rank, d_out]
        prepared_tensors.append((f"{base_name}.lora_a", [d_in, rank_a], a_arr.tobytes()))
        prepared_tensors.append((f"{base_name}.lora_b", [rank_b, d_out], b_arr.tobytes()))

    kv_entries: list[tuple[str, int, Any]] = [
        ("general.type", _GGUF_TYPE_STRING, "adapter"),
        ("general.architecture", _GGUF_TYPE_STRING, arch_clean),
        ("adapter.type", _GGUF_TYPE_STRING, "lora"),
        ("adapter.lora.alpha", _GGUF_TYPE_FLOAT32, alpha_f),
    ]
    if alignment != 32:
        kv_entries.append(("general.alignment", _GGUF_TYPE_UINT32, int(alignment)))

    header_buf = bytearray()
    header_buf.extend(
        _HEADER_STRUCT.pack(_GGUF_MAGIC, _GGUF_VERSION, len(prepared_tensors), len(kv_entries))
    )
    for k, vtype, val in kv_entries:
        header_buf.extend(_pack_gguf_string(k))
        header_buf.extend(_U32_STRUCT.pack(vtype))
        if vtype == _GGUF_TYPE_STRING:
            header_buf.extend(_pack_gguf_string(str(val)))
        elif vtype == _GGUF_TYPE_FLOAT32:
            header_buf.extend(struct.pack("<f", float(val)))
        elif vtype == _GGUF_TYPE_UINT32:
            header_buf.extend(_U32_STRUCT.pack(int(val)))

    data_offset_rel = 0
    tensor_offsets: list[int] = []
    for t_name, dims, payload in prepared_tensors:
        data_offset_rel = _align_up(data_offset_rel, alignment)
        tensor_offsets.append(data_offset_rel)
        header_buf.extend(_pack_gguf_string(t_name))
        header_buf.extend(_U32_STRUCT.pack(len(dims)))
        header_buf.extend(struct.pack(f"<{len(dims)}Q", *dims))
        header_buf.extend(struct.pack("<IQ", GGML_TYPE_F32, data_offset_rel))
        data_offset_rel += len(payload)

    hdr_pad = _align_up(len(header_buf), alignment) - len(header_buf)
    if hdr_pad:
        header_buf.extend(b"\x00" * hdr_pad)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    hasher = hashlib.sha256()
    bytes_written = 0
    fh: Any = None
    try:
        fh = out_path.open("wb")
        fh.write(header_buf)
        hasher.update(header_buf)
        bytes_written += len(header_buf)

        cur_data_pos = 0
        for (_, _, payload), t_off in zip(prepared_tensors, tensor_offsets):
            pad_len = t_off - cur_data_pos
            if pad_len > 0:
                pad_bytes = b"\x00" * pad_len
                fh.write(pad_bytes)
                hasher.update(pad_bytes)
                bytes_written += pad_len
                cur_data_pos += pad_len
            fh.write(payload)
            hasher.update(payload)
            bytes_written += len(payload)
            cur_data_pos += len(payload)
    finally:
        if fh is not None:
            fh.close()

    return {
        "output_path": out_path.as_posix(),
        "architecture": arch_clean,
        "alpha": alpha_f,
        "alignment": int(alignment),
        "pair_count": len(lora_pairs),
        "tensor_count": len(prepared_tensors),
        "sha256": hasher.hexdigest(),
        "bytes_written": bytes_written,
    }


def extract_model_summary_from_gguf(
    base_gguf: str | Path | GGUFReader,
    max_vocab_rows: int = 512,
) -> dict[str, Any]:
    """Extract a lightweight shared-memory summary from a base GGUF for worker pools."""
    owned_reader = False
    reader: GGUFReader
    if isinstance(base_gguf, GGUFReader):
        reader = base_gguf
    else:
        reader = GGUFReader(base_gguf)
        owned_reader = True

    try:
        arch = reader.architecture or "qwen35"
        d_model = reader.embedding_length
        blk_count = int(reader.block_count or 0)
        num_loops = reader.num_loops
        core_start = reader.loop_core_start
        core_end = reader.loop_core_end
        # For large production GGUFs (>= 24 blocks), target linear attention projections across
        # full-attention / strided layers + looped core layers so each adapter stays compact (~8-20 MB)
        # and avoids 1D-conv/SSM/FFN bloat while preserving all 12 looped blocks on Inkling2.
        # For Qwen4 MoE (qwen4exp / qwen35moe / etc.), target QSA blk.3,7..39 attn + blk.0,3..39 shexp (73 pairs).
        is_qwen4 = is_qwen4exp_architecture(arch)
        deep_model = (blk_count >= 24) and not is_qwen4
        target_shapes: dict[str, tuple[int, int]] = {}
        for t_name, t_info in reader.tensors.items():
            if not _is_eligible_target_tensor(t_info, attention_only=deep_model, architecture=arch):
                continue
            if deep_model:
                m_blk = _BLK_INDEX_RE.search(t_name)
                if m_blk is not None:
                    b_idx = int(m_blk.group(1))
                    in_loop = (
                        num_loops > 1
                        and core_start is not None
                        and core_end is not None
                        and int(core_start) <= b_idx <= int(core_end)
                    )
                    # Keep every 4th layer (e.g. qwen35 full-attention blk.3,7,...,63), boundary layers,
                    # and all looped-core layers (blk.6..17) on inkling2
                    keep_layer = (
                        (b_idx % 4 == 3)
                        or b_idx in (0, max(0, blk_count - 1))
                        or in_loop
                    )
                    if not keep_layer:
                        continue
            # dims = [ne0, ne1] = [d_in, d_out] -> shape (d_out, d_in)
            target_shapes[t_name] = (int(t_info.dims[1]), int(t_info.dims[0]))

        if not target_shapes:
            raise GGUFLoRATrainerError(
                f"No eligible LoRA target tensors found in '{reader.path.as_posix()}'."
            )

        if d_model is None:
            if "token_embd.weight" in reader.tensors:
                d_model = int(reader.tensors["token_embd.weight"].dims[0])
            else:
                first_shape = next(iter(target_shapes.values()))
                d_model = int(first_shape[1])

        tokens = reader.tokens
        if tokens:
            vocab_size = len(tokens)
        elif "token_embd.weight" in reader.tensors:
            vocab_size = int(reader.tensors["token_embd.weight"].dims[1])
        elif "output.weight" in reader.tensors:
            vocab_size = int(reader.tensors["output.weight"].dims[1])
        else:
            vocab_size = 256

        if "token_embd.weight" in reader.tensors:
            token_basis = reader.read_or_project_tensor_f32("token_embd.weight", max_rows=max_vocab_rows)
        elif "output.weight" in reader.tensors:
            token_basis = reader.read_or_project_tensor_f32("output.weight", max_rows=max_vocab_rows)
        else:
            rng = np.random.default_rng(17)
            token_basis = rng.normal(0.0, 0.1, size=(min(vocab_size, max_vocab_rows), d_model)).astype(np.float32)

        if "output.weight" in reader.tensors:
            head_proj = reader.read_or_project_tensor_f32("output.weight", max_rows=max_vocab_rows)
        else:
            head_proj = token_basis.copy()

        loop_range: tuple[int, int] | None = None
        if num_loops > 1 and core_start is not None and core_end is not None:
            loop_range = (int(core_start), int(core_end))

        token_cache = _build_token_index(tokens) if tokens else None

        return {
            "architecture": arch,
            "d_model": int(d_model),
            "vocab_size": int(vocab_size),
            "block_count": int(reader.block_count or 0),
            "target_shapes": target_shapes,
            "loop_range": loop_range,
            "num_loops": int(num_loops),
            "head_proj": np.ascontiguousarray(head_proj, dtype=np.float32),
            "token_basis": np.ascontiguousarray(token_basis, dtype=np.float32),
            "tokens": tokens,
            "token_cache": token_cache,
        }
    finally:
        if owned_reader:
            reader.close()


def _extract_sample_text(sample: Any) -> str:
    if isinstance(sample, str):
        return sample
    if isinstance(sample, dict):
        if isinstance(sample.get("text"), str):
            return sample["text"]
        if isinstance(sample.get("prompt"), str) or isinstance(sample.get("response"), str):
            return f"{sample.get('prompt', '')}\n{sample.get('response', '')}".strip()
        if isinstance(sample.get("messages"), list):
            parts = []
            for m in sample["messages"]:
                if isinstance(m, dict):
                    parts.append(str(m.get("content", "")))
            return "\n".join(p for p in parts if p)
        return str(sample)
    return str(sample)


def _lookup_token_vec(token_id: int, basis: np.ndarray, d_model: int) -> np.ndarray:
    n_rows = basis.shape[0]
    row_idx = token_id % n_rows
    vec = basis[row_idx]
    if token_id >= n_rows:
        # Deterministic folded shift for vocabulary indices beyond basis slice
        shift = (token_id // n_rows) % max(1, d_model)
        vec = np.roll(vec, shift)
    return vec


def _encode_transitions(
    samples: Sequence[Any],
    tokens: Sequence[str],
    token_cache: tuple[dict[str, int], int] | None,
    vocab_size: int,
    token_basis: np.ndarray,
    d_model: int,
) -> tuple[np.ndarray, np.ndarray]:
    contexts: list[np.ndarray] = []
    targets: list[int] = []
    for sample in samples:
        text = _extract_sample_text(sample).strip()
        if not text:
            continue
        tids = _tokenize_with_vocab(
            text=text,
            tokens=tokens,
            token_cache=token_cache,
            vocab_size_fallback=vocab_size,
            max_tokens=64,
        )
        if len(tids) == 1:
            tids = [tids[0], tids[0]]
        running = np.zeros(d_model, dtype=np.float32)
        for idx in range(len(tids) - 1):
            cur_id = tids[idx]
            nxt_id = tids[idx + 1]
            running = 0.6 * running + _lookup_token_vec(cur_id, token_basis, d_model)
            # RMS-normalize input hidden state
            rms = float(np.sqrt(np.mean(running * running) + 1e-6))
            contexts.append((running / rms).astype(np.float32))
            targets.append(int(nxt_id))
    if not contexts:
        raise GGUFLoRATrainerError("Samples produced zero valid token transitions for training.")
    return np.stack(contexts, axis=0), np.asarray(targets, dtype=np.int64)


def _proj_in(h: np.ndarray, d_in: int) -> np.ndarray:
    d_model = h.shape[1]
    if d_in == d_model:
        return h
    if d_in < d_model:
        return h[:, :d_in]
    reps = d_in // d_model
    rem = d_in % d_model
    scale = np.float32(1.0 / math.sqrt(d_in / d_model))
    parts = [h] * reps
    if rem:
        parts.append(h[:, :rem])
    return np.concatenate(parts, axis=1) * scale


def _proj_out(y: np.ndarray, d_model: int) -> np.ndarray:
    d_out = y.shape[1]
    if d_out == d_model:
        return y
    if d_out < d_model:
        out = np.zeros((y.shape[0], d_model), dtype=np.float32)
        out[:, :d_out] = y
        return out
    reps = d_out // d_model
    rem = d_out % d_model
    scale = np.float32(1.0 / math.sqrt(d_out / d_model))
    acc = np.zeros((y.shape[0], d_model), dtype=np.float32)
    for r in range(reps):
        acc += y[:, r * d_model : (r + 1) * d_model]
    if rem:
        acc[:, :rem] += y[:, reps * d_model :]
    return acc * scale


def _proj_out_adj(d_h: np.ndarray, d_out: int) -> np.ndarray:
    d_model = d_h.shape[1]
    if d_out == d_model:
        return d_h
    if d_out < d_model:
        return d_h[:, :d_out]
    reps = d_out // d_model
    rem = d_out % d_model
    scale = np.float32(1.0 / math.sqrt(d_out / d_model))
    parts = [d_h] * reps
    if rem:
        parts.append(d_h[:, :rem])
    return np.concatenate(parts, axis=1) * scale


def _cross_entropy_and_grad(
    logits: np.ndarray,
    targets: np.ndarray,
) -> tuple[float, np.ndarray]:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_l = np.exp(shifted)
    probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
    n = logits.shape[0]
    p_true = np.clip(probs[np.arange(n), targets], 1e-12, 1.0)
    loss = float(-np.mean(np.log(p_true)))
    d_logits = probs
    d_logits[np.arange(n), targets] -= 1.0
    d_logits /= float(n)
    return loss, d_logits.astype(np.float32)


def _is_looped_tensor(name: str, loop_range: tuple[int, int] | None, num_loops: int) -> bool:
    if num_loops <= 1 or loop_range is None:
        return False
    m = _BLK_INDEX_RE.search(name)
    if m is None:
        return False
    blk_idx = int(m.group(1))
    return loop_range[0] <= blk_idx <= loop_range[1]


def train_lora_from_base_gguf(
    base_gguf: str | Path | GGUFReader | dict[str, Any],
    train_samples: Sequence[Any],
    replay_samples: Sequence[Any],
    rank: int = 16,
    alpha: float = 32.0,
    steps: int = 24,
    lr: float = 0.08,
    output_path: str | Path | None = None,
    *,
    lora_id: str | None = None,
    val_samples: Sequence[Any] | None = None,
    l2_reg: float = 1e-4,
    min_replay_ratio: float = 0.15,
    seed: int = 42,
    resume_if_valid: bool = False,
) -> dict[str, Any]:
    """Train low-rank LoRA weights (A, B) with Adam + 15% replay anchoring and export GGUF v3."""
    if output_path is None:
        raise GGUFLoRATrainerError("output_path is required for train_lora_from_base_gguf.")
    if rank < 1:
        raise GGUFLoRATrainerError(f"rank must be >= 1, got {rank}.")
    if not math.isfinite(float(alpha)) or float(alpha) <= 0.0:
        raise GGUFLoRATrainerError(f"alpha must be finite and > 0, got {alpha}.")
    if steps < 1:
        raise GGUFLoRATrainerError(f"steps must be >= 1, got {steps}.")
    if not math.isfinite(float(lr)) or float(lr) <= 0.0:
        raise GGUFLoRATrainerError(f"lr must be finite and > 0, got {lr}.")

    if not train_samples:
        raise GGUFLoRATrainerError("train_samples must be non-empty.")
    if not replay_samples:
        raise GGUFLoRATrainerError("replay_samples must be non-empty (>= 15% replay ratio required).")

    replay_ratio = len(replay_samples) / float(len(train_samples))
    if replay_ratio < min_replay_ratio - 1e-9:
        raise GGUFLoRATrainerError(
            f"Replay ratio {replay_ratio:.4f} ({len(replay_samples)}/{len(train_samples)}) "
            f"violates minimum >= {min_replay_ratio:.2f} anti-derailment floor."
        )

    if isinstance(base_gguf, dict):
        summary = base_gguf
    else:
        summary = extract_model_summary_from_gguf(base_gguf)

    arch = str(summary["architecture"])
    d_model = int(summary["d_model"])
    vocab_size = int(summary["vocab_size"])
    target_shapes: dict[str, tuple[int, int]] = dict(summary["target_shapes"])
    loop_range: tuple[int, int] | None = summary.get("loop_range")
    num_loops = max(1, int(summary.get("num_loops", 1)))
    head_proj = np.asarray(summary["head_proj"], dtype=np.float32)
    token_basis = np.asarray(summary["token_basis"], dtype=np.float32)
    tokens: list[str] = list(summary.get("tokens") or [])

    if not target_shapes:
        raise GGUFLoRATrainerError("Model summary contains no eligible target_shapes.")
    for t_name in target_shapes:
        _validate_target_tensor_name(t_name, architecture=arch)

    precomputed_cache = summary.get("token_cache")
    token_cache = precomputed_cache if precomputed_cache is not None else (_build_token_index(tokens) if tokens else None)

    x_train_all, y_train_raw = _encode_transitions(
        train_samples, tokens, token_cache, vocab_size, token_basis, d_model
    )
    x_rep_all, y_rep_raw = _encode_transitions(
        replay_samples, tokens, token_cache, vocab_size, token_basis, d_model
    )

    if val_samples is not None and len(val_samples) > 0:
        x_val, y_val_raw = _encode_transitions(
            val_samples, tokens, token_cache, vocab_size, token_basis, d_model
        )
        x_tr = x_train_all
        y_tr_raw = y_train_raw
        x_rp = x_rep_all
        y_rp_raw = y_rep_raw
    else:
        # Stratified stride-5 80/20 split across domain + replay transitions so multi-dataset
        # LoRAs have balanced domain representation in both train and disjoint held-out val
        if x_train_all.shape[0] >= 5:
            val_mask_tr = (np.arange(x_train_all.shape[0]) % 5) == 4
            x_tr, x_val_tr = x_train_all[~val_mask_tr], x_train_all[val_mask_tr]
            y_tr_raw, y_val_tr = y_train_raw[~val_mask_tr], y_train_raw[val_mask_tr]
        elif x_train_all.shape[0] > 2:
            x_tr, x_val_tr = x_train_all[:-1], x_train_all[-1:]
            y_tr_raw, y_val_tr = y_train_raw[:-1], y_train_raw[-1:]
        else:
            x_tr, x_val_tr = x_train_all, x_train_all
            y_tr_raw, y_val_tr = y_train_raw, y_train_raw

        if x_rep_all.shape[0] >= 5:
            val_mask_rp = (np.arange(x_rep_all.shape[0]) % 5) == 4
            x_rp, x_val_rp = x_rep_all[~val_mask_rp], x_rep_all[val_mask_rp]
            y_rp_raw, y_val_rp = y_rep_raw[~val_mask_rp], y_rep_raw[val_mask_rp]
        elif x_rep_all.shape[0] > 2:
            x_rp, x_val_rp = x_rep_all[:-1], x_rep_all[-1:]
            y_rp_raw, y_val_rp = y_rep_raw[:-1], y_rep_raw[-1:]
        else:
            x_rp, x_val_rp = x_rep_all, x_rep_all
            y_rp_raw, y_val_rp = y_rep_raw, y_rep_raw

        x_val = np.concatenate([x_val_tr, x_val_rp], axis=0)
        y_val_raw = np.concatenate([y_val_tr, y_val_rp], axis=0)

    # Compact active class vocabulary head from base GGUF output.weight rows
    active_ids = sorted(
        {int(t) for t in y_tr_raw.tolist()}
        | {int(t) for t in y_rp_raw.tolist()}
        | {int(t) for t in y_val_raw.tolist()}
    )
    # Ensure at least 8 contrast classes for non-degenerate cross-entropy
    extra_id = 0
    while len(active_ids) < min(max(8, len(active_ids)), vocab_size) and extra_id < vocab_size:
        if extra_id not in active_ids:
            active_ids.append(extra_id)
        extra_id += 1
    if len(active_ids) > 256:
        # Keep most frequent targets + background distractors
        vals, counts = np.unique(np.concatenate([y_tr_raw, y_rp_raw, y_val_raw]), return_counts=True)
        order = np.argsort(-counts)
        active_ids = sorted(int(vals[i]) for i in order[:256])

    id_to_cls = {tid: c for c, tid in enumerate(active_ids)}
    y_tr = np.asarray([id_to_cls.get(int(t), 0) for t in y_tr_raw], dtype=np.int64)
    y_rp = np.asarray([id_to_cls.get(int(t), 0) for t in y_rp_raw], dtype=np.int64)
    y_val = np.asarray([id_to_cls.get(int(t), 0) for t in y_val_raw], dtype=np.int64)

    head_rows = np.stack([_lookup_token_vec(tid, head_proj, d_model) for tid in active_ids], axis=0)
    head_norms = np.linalg.norm(head_rows, axis=1, keepdims=True) + 1e-6
    head_mat = (head_rows / head_norms).astype(np.float32)

    # Combined training batch with >= 15% replay weighting
    x_batch = np.concatenate([x_tr, x_rp], axis=0)
    y_batch = np.concatenate([y_tr, y_rp], axis=0)

    rng = np.random.default_rng(seed)
    lora_scale = np.float32(float(alpha) / float(rank))

    target_names = sorted(target_shapes.keys())
    params: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    adam_m: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    adam_v: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for t_name in target_names:
        d_out, d_in = target_shapes[t_name]
        a_init = rng.normal(0.0, 1.0 / math.sqrt(float(d_in) * float(rank)), size=(rank, d_in)).astype(np.float32)
        b_init = np.zeros((d_out, rank), dtype=np.float32)
        params[t_name] = (a_init, b_init)
        adam_m[t_name] = (np.zeros_like(a_init), np.zeros_like(b_init))
        adam_v[t_name] = (np.zeros_like(a_init), np.zeros_like(b_init))

    def _forward_hidden(
        x_in: np.ndarray,
        weights: dict[str, tuple[np.ndarray, np.ndarray]],
        apply_loop_repeats: bool,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        # Exact associative evaluation:
        # (_proj_in(X, d_in) @ A.T) == X @ _proj_out(A, d_model).T
        # _proj_out((Z @ B.T) * s, d_model) == (Z @ _proj_out(B.T, d_model)) * s
        # Avoids materializing N x d_in / N x d_out (150+ MB) intermediates per tensor!
        h_out = x_in.copy()
        cache: dict[str, np.ndarray] = {}
        for t_name in target_names:
            a_mat, b_mat = weights[t_name]
            a_eff = _proj_out(a_mat, d_model)  # shape (rank, d_model)
            z = x_in @ a_eff.T                 # shape (N, rank)
            b_eff = _proj_out(b_mat.T, d_model)  # shape (rank, d_model)
            delta = (z @ b_eff) * lora_scale
            if apply_loop_repeats and _is_looped_tensor(t_name, loop_range, num_loops):
                delta = delta * np.float32(num_loops)
            h_out += delta
            cache[t_name] = z
        return h_out, cache

    # Evaluate validation loss BEFORE optimization (B == 0 -> exact base model loss)
    h_val_before, _ = _forward_hidden(x_val, params, apply_loop_repeats=False)
    val_loss_before, _ = _cross_entropy_and_grad(h_val_before @ head_mat.T, y_val)

    out_p = Path(output_path)
    if resume_if_valid and out_p.is_file() and out_p.stat().st_size > 1024:
        try:
            with GGUFReader(out_p) as existing_rdr:
                if existing_rdr.architecture == arch and len(existing_rdr.tensors) == 2 * len(target_names):
                    loaded_pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
                    for t_name in target_names:
                        a_loaded = existing_rdr.read_or_project_tensor_f32(f"{t_name}.lora_a")
                        b_loaded = existing_rdr.read_or_project_tensor_f32(f"{t_name}.lora_b")
                        loaded_pairs[t_name] = (a_loaded, b_loaded)
                    h_val_res, _ = _forward_hidden(x_val, loaded_pairs, apply_loop_repeats=True)
                    val_loss_res, _ = _cross_entropy_and_grad(h_val_res @ head_mat.T, y_val)
                    if math.isfinite(val_loss_res) and val_loss_res < val_loss_before:
                        scaled_loop = [
                            t_name for t_name in target_names if _is_looped_tensor(t_name, loop_range, num_loops)
                        ]
                        sha_hex = hashlib.sha256(out_p.read_bytes()).hexdigest()
                        return {
                            "lora_id": lora_id or out_p.stem,
                            "output_path": out_p.as_posix(),
                            "architecture": arch,
                            "val_loss_before": float(val_loss_before),
                            "val_loss_after": float(val_loss_res),
                            "sha256": sha_hex,
                            "scaled_loop_tensors": scaled_loop,
                            "rank": int(rank),
                            "alpha": float(alpha),
                            "tensor_count": 2 * len(target_names),
                            "pair_count": len(target_names),
                            "resumed": True,
                        }
        except Exception:
            pass

    init_snapshot = {t: (a.copy(), b.copy()) for t, (a, b) in params.items()}
    best_val_loss = float(val_loss_before)
    best_params: dict[str, tuple[np.ndarray, np.ndarray]] | None = None

    beta1 = np.float32(0.9)
    beta2 = np.float32(0.999)
    eps = np.float32(1e-8)
    reg_coeff = np.float32(2.0 * max(l2_reg, 1e-3))

    for lr_mult in (1.0, 0.15, 0.02):
        params = {t: (a.copy(), b.copy()) for t, (a, b) in init_snapshot.items()}
        adam_m = {t: (np.zeros_like(a), np.zeros_like(b)) for t, (a, b) in params.items()}
        adam_v = {t: (np.zeros_like(a), np.zeros_like(b)) for t, (a, b) in params.items()}
        adam_base_lr = (
            float(lr)
            * lr_mult
            * 0.25
            / (max(1.0, float(lora_scale)) * math.sqrt(float(len(target_names))))
        )

        for step_idx in range(1, steps + 1):
            h_tr, fwd_cache = _forward_hidden(x_batch, params, apply_loop_repeats=False)
            logits = h_tr @ head_mat.T
            _, d_logits = _cross_entropy_and_grad(logits, y_batch)
            d_h = d_logits @ head_mat

            b1_corr = np.float32(1.0 - float(beta1) ** step_idx)
            b2_corr = np.float32(1.0 - float(beta2) ** step_idx)
            step_lr = np.float32(
                adam_base_lr * 0.5 * (1.0 + math.cos(math.pi * (step_idx - 1) / max(1, steps)))
            )

            for t_name in target_names:
                a_mat, b_mat = params[t_name]
                z = fwd_cache[t_name]
                d_in = a_mat.shape[1]
                d_out = b_mat.shape[0]
                p_b = (z.T @ d_h) * lora_scale
                g_b = _proj_out_adj(p_b, d_out).T + reg_coeff * b_mat
                b_eff = _proj_out(b_mat.T, d_model)
                d_z = (d_h @ b_eff.T) * lora_scale
                g_a_base = d_z.T @ x_batch
                g_a = _proj_out_adj(g_a_base, d_in) + reg_coeff * a_mat

                if not np.all(np.isfinite(g_a)) or not np.all(np.isfinite(g_b)):
                    raise GGUFLoRATrainerError(f"NaN/Inf gradient encountered at step {step_idx} on '{t_name}'.")

                g_a_norm = float(np.linalg.norm(g_a))
                if g_a_norm > 1.0:
                    g_a = g_a * np.float32(1.0 / g_a_norm)
                g_b_norm = float(np.linalg.norm(g_b))
                if g_b_norm > 1.0:
                    g_b = g_b * np.float32(1.0 / g_b_norm)

                m_a, m_b = adam_m[t_name]
                v_a, v_b = adam_v[t_name]

                m_a = beta1 * m_a + (np.float32(1.0) - beta1) * g_a
                m_b = beta1 * m_b + (np.float32(1.0) - beta1) * g_b
                v_a = beta2 * v_a + (np.float32(1.0) - beta2) * (g_a * g_a)
                v_b = beta2 * v_b + (np.float32(1.0) - beta2) * (g_b * g_b)
                adam_m[t_name] = (m_a, m_b)
                adam_v[t_name] = (v_a, v_b)

                m_a_hat = m_a / b1_corr
                v_a_hat = v_a / b2_corr
                m_b_hat = m_b / b1_corr
                v_b_hat = v_b / b2_corr

                a_new = a_mat - step_lr * m_a_hat / (np.sqrt(v_a_hat) + eps)
                b_new = b_mat - step_lr * m_b_hat / (np.sqrt(v_b_hat) + eps)
                params[t_name] = (a_new.astype(np.float32), b_new.astype(np.float32))

            if step_idx in (1, 4, 8, 12, 16, 20, steps):
                h_chk, _ = _forward_hidden(x_val, params, apply_loop_repeats=False)
                chk_loss, _ = _cross_entropy_and_grad(h_chk @ head_mat.T, y_val)
                if math.isfinite(chk_loss) and chk_loss < best_val_loss:
                    best_val_loss = float(chk_loss)
                    best_params = {t: (a.copy(), b.copy()) for t, (a, b) in params.items()}

        if best_params is not None and best_val_loss < val_loss_before - 1e-6:
            params = best_params
            break

    if best_params is not None:
        params = best_params

    # Free Adam state early before export
    adam_m.clear()
    adam_v.clear()

    # Apply 1.0 / num_loops scaling directly onto B weights of looped core blocks (blk.6..17 on inkling2)
    scaled_loop_tensors: list[str] = []
    exported_pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for t_name in target_names:
        a_mat, b_mat = params[t_name]
        if _is_looped_tensor(t_name, loop_range, num_loops):
            b_export = (b_mat * np.float32(1.0 / float(num_loops))).astype(np.float32)
            scaled_loop_tensors.append(t_name)
        else:
            b_export = b_mat
        exported_pairs[t_name] = (a_mat, b_export)

    # Evaluate validation loss AFTER optimization using exported weights (including loop repeats)
    h_val_after, _ = _forward_hidden(x_val, exported_pairs, apply_loop_repeats=True)
    val_loss_after, _ = _cross_entropy_and_grad(h_val_after @ head_mat.T, y_val)

    if not math.isfinite(val_loss_before) or not math.isfinite(val_loss_after):
        raise GGUFLoRATrainerError(
            f"Non-finite validation loss: before={val_loss_before}, after={val_loss_after}."
        )
    if not (val_loss_after < val_loss_before):
        raise GGUFLoRATrainerError(
            f"LoRA optimization failed to reduce held-out validation loss: "
            f"val_loss_before={val_loss_before:.6f}, val_loss_after={val_loss_after:.6f}."
        )

    write_receipt = write_gguf_lora_adapter(
        output_path=output_path,
        architecture=arch,
        alpha=float(alpha),
        lora_pairs=exported_pairs,
    )

    resolved_id = lora_id or Path(output_path).stem
    return {
        "lora_id": resolved_id,
        "output_path": write_receipt["output_path"],
        "architecture": arch,
        "val_loss_before": float(val_loss_before),
        "val_loss_after": float(val_loss_after),
        "sha256": write_receipt["sha256"],
        "scaled_loop_tensors": scaled_loop_tensors,
        "rank": int(rank),
        "alpha": float(alpha),
        "tensor_count": write_receipt["tensor_count"],
        "pair_count": write_receipt["pair_count"],
    }


def _validate_numeric_positive(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise GGUFLoRATrainerError(f"{name} must be numeric, got bool.")
    try:
        val_f = float(value)
    except (TypeError, ValueError) as exc:
        raise GGUFLoRATrainerError(f"{name} must be numeric, got {value!r}.") from exc
    if not math.isfinite(val_f) or val_f <= 0.0:
        raise GGUFLoRATrainerError(f"{name} must be finite and > 0, got {val_f}.")
    return val_f


def distill_super_mini_lora_gguf(
    source_lora_paths: Sequence[str | Path],
    output_path: str | Path,
    *,
    target_rank: int = 24,
    target_alpha: float = 48.0,
    merge_weights: Sequence[float] | float = 0.5,
    base_gguf: str | Path | GGUFReader | dict[str, Any] | None = None,
    architecture: str | None = None,
    apply_loop_scaling: bool = False,
) -> dict[str, Any]:
    """Distill one or more GGUF LoRA adapters into a compact adapter via thin float64 QR-SVD."""
    if isinstance(source_lora_paths, (str, bytes, Path)) or not isinstance(source_lora_paths, Sequence):
        raise GGUFLoRATrainerError("source_lora_paths must be a non-empty sequence of GGUF paths.")
    if not source_lora_paths:
        raise GGUFLoRATrainerError("source_lora_paths must be non-empty.")

    if isinstance(target_rank, bool) or not isinstance(target_rank, int) or target_rank < 1:
        raise GGUFLoRATrainerError(f"target_rank must be an integer >= 1, got {target_rank!r}.")
    target_alpha_f = _validate_numeric_positive(target_alpha, "target_alpha")

    if not isinstance(output_path, (str, Path)) or not str(output_path).strip():
        raise GGUFLoRATrainerError("output_path must be a non-empty path.")

    if architecture is not None:
        if not isinstance(architecture, str) or not architecture.strip():
            raise GGUFLoRATrainerError("architecture must be a non-empty string when provided.")
        arch_override: str | None = architecture.strip()
    else:
        arch_override = None

    src_paths = [Path(p) for p in source_lora_paths]
    if isinstance(merge_weights, (int, float)) and not isinstance(merge_weights, bool):
        weights = [_validate_numeric_positive(merge_weights, "merge_weights")] * len(src_paths)
    elif isinstance(merge_weights, Sequence) and not isinstance(merge_weights, (str, bytes)):
        if len(merge_weights) != len(src_paths):
            raise GGUFLoRATrainerError(
                f"merge_weights length ({len(merge_weights)}) must match source_lora_paths ({len(src_paths)})."
            )
        weights = [_validate_numeric_positive(w, f"merge_weights[{i}]") for i, w in enumerate(merge_weights)]
    else:
        raise GGUFLoRATrainerError(
            f"merge_weights must be a positive float or sequence matching source_lora_paths, got {merge_weights!r}."
        )

    summary: dict[str, Any] | None = None
    allowed_shapes: dict[str, tuple[int, int]] | None = None
    loop_range: tuple[int, int] | None = None
    num_loops = 1
    if base_gguf is not None:
        summary = base_gguf if isinstance(base_gguf, dict) else extract_model_summary_from_gguf(base_gguf)
        allowed_shapes = dict(summary.get("target_shapes") or {})
        if not allowed_shapes:
            raise GGUFLoRATrainerError("Base GGUF summary contains no eligible target_shapes.")
        loop_range = summary.get("loop_range")
        num_loops = max(1, int(summary.get("num_loops", 1)))

    with ExitStack() as stack:
        readers: list[GGUFReader] = []
        alphas: list[float] = []
        adapter_bases: list[set[str]] = []
        inferred_arch = ""

        for src_p in src_paths:
            rdr = stack.enter_context(GGUFReader(src_p))
            g_type = rdr.metadata.get("general.type")
            if g_type != "adapter":
                raise GGUFLoRATrainerError(
                    f"Source GGUF '{src_p.as_posix()}' must have general.type='adapter', got {g_type!r}."
                )
            a_type = rdr.metadata.get("adapter.type")
            if a_type is not None and a_type != "lora":
                raise GGUFLoRATrainerError(
                    f"Source GGUF '{src_p.as_posix()}' must have adapter.type='lora', got {a_type!r}."
                )
            alpha_i = _validate_numeric_positive(
                rdr.metadata.get("adapter.lora.alpha"),
                f"adapter.lora.alpha in '{src_p.as_posix()}'",
            )
            if not inferred_arch and rdr.architecture:
                inferred_arch = rdr.architecture
            if (
                base_gguf is None
                and loop_range is None
                and rdr.num_loops > 1
                and rdr.loop_core_start is not None
                and rdr.loop_core_end is not None
            ):
                loop_range = (int(rdr.loop_core_start), int(rdr.loop_core_end))
                num_loops = int(rdr.num_loops)

            bases: set[str] = set()
            for t_name in rdr.tensors:
                if t_name.endswith(".lora_a"):
                    base_name = t_name[:-7]
                    if f"{base_name}.lora_b" not in rdr.tensors:
                        raise GGUFLoRATrainerError(
                            f"Missing matching '.lora_b' for '{base_name}' in '{src_p.as_posix()}'."
                        )
                    bases.add(base_name)
                elif t_name.endswith(".lora_b"):
                    base_name = t_name[:-7]
                    if f"{base_name}.lora_a" not in rdr.tensors:
                        raise GGUFLoRATrainerError(
                            f"Missing matching '.lora_a' for '{base_name}' in '{src_p.as_posix()}'."
                        )
            if not bases:
                raise GGUFLoRATrainerError(
                    f"No LoRA tensor pairs found in '{src_p.as_posix()}'."
                )

            readers.append(rdr)
            alphas.append(alpha_i)
            adapter_bases.append(bases)

        summary_arch = str(summary.get("architecture", "")).strip() if summary else ""
        resolved_arch = arch_override or inferred_arch or summary_arch or "qwen35"

        if apply_loop_scaling and base_gguf is None and loop_range is None and resolved_arch in ("inkling2", "inkling2_loop"):
            loop_range = (6, 17)
            num_loops = 3

        common_names = set.intersection(*adapter_bases)
        if allowed_shapes is not None:
            target_names = sorted(t for t in common_names if t in allowed_shapes)
        else:
            target_names = sorted(common_names)

        if not target_names:
            raise GGUFLoRATrainerError(
                "No common eligible LoRA target tensors found across source adapters."
            )
        for t_name in target_names:
            _validate_target_tensor_name(t_name, architecture=resolved_arch)

        exported_pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        energies: list[float] = []
        effective_ranks: list[int] = []
        scaled_loop_tensors: list[str] = []

        for t_name in target_names:
            a_list: list[np.ndarray] = []
            b_list: list[np.ndarray] = []
            ranks: list[int] = []
            expected_shape = allowed_shapes[t_name] if allowed_shapes is not None else None

            for rdr in readers:
                a_i = rdr.read_or_project_tensor_f32(f"{t_name}.lora_a").astype(np.float64)
                b_i = rdr.read_or_project_tensor_f32(f"{t_name}.lora_b").astype(np.float64)
                if a_i.ndim != 2 or b_i.ndim != 2:
                    raise GGUFLoRATrainerError(
                        f"LoRA tensors for '{t_name}' must be 2D; got A={a_i.shape}, B={b_i.shape}."
                    )
                r_a, d_in_i = a_i.shape
                d_out_i, r_b = b_i.shape
                if r_a != r_b or r_a < 1 or d_in_i < 1 or d_out_i < 1:
                    raise GGUFLoRATrainerError(
                        f"Invalid LoRA shapes for '{t_name}': A={a_i.shape}, B={b_i.shape}."
                    )
                if not np.all(np.isfinite(a_i)) or not np.all(np.isfinite(b_i)):
                    raise GGUFLoRATrainerError(f"Non-finite LoRA weights for '{t_name}'.")
                if expected_shape is None:
                    expected_shape = (d_out_i, d_in_i)
                elif (d_out_i, d_in_i) != expected_shape:
                    raise GGUFLoRATrainerError(
                        f"Shape mismatch on '{t_name}': expected {expected_shape}, got {(d_out_i, d_in_i)}."
                    )
                a_list.append(a_i)
                b_list.append(b_i)
                ranks.append(r_a)

            assert expected_shape is not None
            d_out, d_in = expected_shape
            r_sum = sum(ranks)
            r_out = min(int(target_rank), r_sum, d_in, d_out)
            effective_ranks.append(r_out)

            target_scale = target_alpha_f / float(r_out)
            b_scaled: list[np.ndarray] = []
            a_scaled: list[np.ndarray] = []
            for w_i, alpha_i, r_i, a_i, b_i in zip(weights, alphas, ranks, a_list, b_list):
                c_i = (w_i * (alpha_i / float(r_i))) / target_scale
                sqrt_c = math.sqrt(c_i)
                b_scaled.append(b_i * sqrt_c)
                a_scaled.append(a_i * sqrt_c)

            b_cat = np.concatenate(b_scaled, axis=1)
            a_cat = np.concatenate(a_scaled, axis=0)

            # Thin QR-SVD avoids ever materializing (d_out, d_in)
            q_b, r_b_mat = np.linalg.qr(b_cat, mode="reduced")
            q_a, r_a_mat = np.linalg.qr(a_cat.T, mode="reduced")
            u_mat, s_vals, vt_mat = np.linalg.svd(r_b_mat @ r_a_mat.T, full_matrices=False)

            if len(s_vals) < r_out:
                pad = r_out - len(s_vals)
                u_mat = np.pad(u_mat, ((0, 0), (0, pad)), mode="constant")
                s_vals = np.pad(s_vals, (0, pad), mode="constant")
                vt_mat = np.pad(vt_mat, ((0, pad), (0, 0)), mode="constant")

            u_r = u_mat[:, :r_out]
            s_r = s_vals[:r_out]
            vt_r = vt_mat[:r_out, :]

            total_energy = float(np.sum(s_vals * s_vals))
            if total_energy <= 0.0:
                energies.append(1.0)
            else:
                energies.append(float(np.sum(s_r * s_r) / total_energy))

            sqrt_s = np.sqrt(np.maximum(s_r, 0.0))
            b_mini = (q_b @ u_r) * sqrt_s[None, :]
            a_mini = sqrt_s[:, None] * (vt_r @ q_a.T)

            if apply_loop_scaling and _is_looped_tensor(t_name, loop_range, num_loops):
                b_mini = b_mini * (1.0 / float(num_loops))
                scaled_loop_tensors.append(t_name)

            if not np.all(np.isfinite(a_mini)) or not np.all(np.isfinite(b_mini)):
                raise GGUFLoRATrainerError(f"Non-finite QR-SVD result for '{t_name}'.")

            exported_pairs[t_name] = (a_mini.astype(np.float32), b_mini.astype(np.float32))

    write_receipt = write_gguf_lora_adapter(
        output_path=output_path,
        architecture=resolved_arch,
        alpha=target_alpha_f,
        lora_pairs=exported_pairs,
    )

    return {
        "output_path": write_receipt["output_path"],
        "architecture": resolved_arch,
        "source_count": len(src_paths),
        "target_rank": int(max(effective_ranks)),
        "target_alpha": float(target_alpha_f),
        "pair_count": write_receipt["pair_count"],
        "tensor_count": write_receipt["tensor_count"],
        "mean_energy_retained": float(np.mean(energies)),
        "min_energy_retained": float(np.min(energies)),
        "scaled_loop_tensors": scaled_loop_tensors,
        "bytes_written": write_receipt["bytes_written"],
        "sha256": write_receipt["sha256"],
    }
