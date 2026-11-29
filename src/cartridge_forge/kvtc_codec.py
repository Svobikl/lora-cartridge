"""Pure-NumPy AVX1-safe KVTC (arXiv:2511.01815) SVD/PCA + DP Bit-Allocation Codec (AD-2)."""

from __future__ import annotations

import struct
import zlib
from typing import Any

import numpy as np

from .cartridge_spec import CartridgeOrKVTCCodecError

_MAGIC = b"KV"
_HEADER_FMT = "<2sIIfB"
_HEADER_SIZE = struct.calcsize(_HEADER_FMT)
_CANDIDATE_BITS = (0, 2, 4, 8)


def _validate_2d_finite(arr: np.ndarray, name: str, min_rows: int = 1) -> np.ndarray:
    if not isinstance(arr, np.ndarray) or arr.ndim != 2:
        raise CartridgeOrKVTCCodecError(f"{name} must be a 2D numpy.ndarray")
    if arr.shape[0] < min_rows or arr.shape[1] < 1:
        raise CartridgeOrKVTCCodecError(
            f"{name} shape must have >= {min_rows} rows and >= 1 col, got {arr.shape}"
        )
    if not np.all(np.isfinite(arr)):
        raise CartridgeOrKVTCCodecError(f"{name} contains NaN or Inf values")
    return arr


def _quantize_uniform(values: np.ndarray, bounds: np.ndarray, bits: int) -> np.ndarray:
    levels = (1 << bits) - 1
    scaled = (values / bounds + 1.0) * (0.5 * levels)
    return np.clip(np.round(scaled), 0, levels).astype(np.uint8)


def _dequantize_uniform(q: np.ndarray, bounds: np.ndarray, bits: int) -> np.ndarray:
    levels = float((1 << bits) - 1)
    return (q.astype(np.float32) / levels * 2.0 - 1.0) * bounds


def dp_allocate_bits(
    variances_or_distortions: np.ndarray,
    max_bits: int,
    candidate_bits: tuple[int, ...] = _CANDIDATE_BITS,
) -> np.ndarray:
    """Allocate 8/4/2/0 bits per PC via variance-weighted dynamic programming."""
    if candidate_bits != _CANDIDATE_BITS:
        raise CartridgeOrKVTCCodecError(
            f"Unsupported candidate_bits {candidate_bits}; expected {_CANDIDATE_BITS}"
        )
    arr = np.asarray(variances_or_distortions, dtype=np.float64)
    if arr.ndim == 1:
        p_count = arr.shape[0]
        dist = np.zeros((p_count, len(candidate_bits)), dtype=np.float64)
        for col, bits in enumerate(candidate_bits):
            dist[:, col] = arr if bits == 0 else arr * (2.0 ** (-2.0 * bits))
    elif arr.ndim == 2 and arr.shape[1] == len(candidate_bits):
        dist = arr
        p_count = arr.shape[0]
    else:
        raise CartridgeOrKVTCCodecError(
            "variances_or_distortions must be shape (P,) or (P, 4)"
        )

    if p_count == 0:
        return np.zeros((0,), dtype=np.uint8)
    if max_bits < 0:
        raise CartridgeOrKVTCCodecError(f"max_bits must be >= 0, got {max_bits}")

    max_units = max_bits // 2
    if max_units == 0:
        return np.zeros((p_count,), dtype=np.uint8)

    dp = np.zeros(max_units + 1, dtype=np.float64)
    choices = np.zeros((p_count, max_units + 1), dtype=np.uint8)
    options = ((1, 1), (2, 2), (3, 4))  # (choice_idx, 2-bit units)

    for j in range(p_count):
        new_dp = dp + dist[j, 0]
        ch = np.zeros(max_units + 1, dtype=np.uint8)
        for choice_idx, units in options:
            if units <= max_units:
                cand = dp[:-units] + dist[j, choice_idx]
                better = cand < new_dp[units:]
                new_dp[units:][better] = cand[better]
                ch[units:][better] = choice_idx
        dp = new_dp
        choices[j] = ch

    unit_budget = int(np.argmin(dp))
    alloc = np.zeros(p_count, dtype=np.uint8)
    units_map = (0, 1, 2, 4)
    for j in range(p_count - 1, -1, -1):
        choice_idx = int(choices[j, unit_budget])
        alloc[j] = candidate_bits[choice_idx]
        unit_budget -= units_map[choice_idx]
    return alloc


def fit_kvtc_pca(
    calibration_kv: np.ndarray,
    calibration_ids: set[str] | None = None,
    eval_ids: set[str] | None = None,
    target_bits_per_dim: float = 1.0,
) -> dict[str, Any]:
    """Fit orthogonal SVD/PCA strictly on calibration_kv and DP-allocate 8/4/2/0 bits."""
    if calibration_ids is not None and eval_ids is not None:
        overlap = set(calibration_ids) & set(eval_ids)
        if overlap:
            raise CartridgeOrKVTCCodecError(
                f"Calibration/eval fold overlap detected: {sorted(overlap)[:5]}"
            )

    cal = _validate_2d_finite(calibration_kv, "calibration_kv", min_rows=2)
    if not np.isfinite(target_bits_per_dim) or target_bits_per_dim <= 0.0:
        raise CartridgeOrKVTCCodecError(
            f"target_bits_per_dim must be positive finite, got {target_bits_per_dim}"
        )

    n_cal, dim = cal.shape
    cal_f64 = np.asarray(cal, dtype=np.float64)
    mean = cal_f64.mean(axis=0)
    centered = cal_f64 - mean

    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    variances = (singular_values**2) / max(1, n_cal - 1)
    z_cal = centered @ vt.T
    pc_bounds = np.maximum(np.max(np.abs(z_cal), axis=0), 1e-8)

    p_count = vt.shape[0]
    dist_table = np.zeros((p_count, len(_CANDIDATE_BITS)), dtype=np.float64)
    dist_table[:, 0] = np.mean(z_cal**2, axis=0)
    for col, bits in ((1, 2), (2, 4), (3, 8)):
        q = _quantize_uniform(z_cal, pc_bounds, bits)
        z_hat = _dequantize_uniform(q, pc_bounds, bits)
        dist_table[:, col] = np.mean((z_cal - z_hat) ** 2, axis=0)

    bit_budget = max(0, int(np.floor(target_bits_per_dim * dim)))
    bit_allocation = dp_allocate_bits(dist_table, max_bits=bit_budget)

    return {
        "mean": mean.astype(np.float32),
        "components": vt.astype(np.float32),
        "singular_values": singular_values.astype(np.float32),
        "variances": variances.astype(np.float32),
        "bit_allocation": bit_allocation,
        "pc_bounds": pc_bounds.astype(np.float32),
        "input_dim": int(dim),
        "n_retained": int(np.sum(bit_allocation > 0)),
        "target_bits_per_dim": float(target_bits_per_dim),
        "avx1_safe": True,
    }


def _pack_4bit(q: np.ndarray) -> bytes:
    flat = np.ascontiguousarray(q, dtype=np.uint8).ravel()
    if flat.size == 0:
        return b""
    if flat.size % 2 != 0:
        flat = np.concatenate([flat, np.zeros((1,), dtype=np.uint8)])
    packed = ((flat[0::2] & 0x0F) << 4) | (flat[1::2] & 0x0F)
    return packed.tobytes()


def _unpack_4bit(buf: bytes, count: int) -> np.ndarray:
    if count == 0:
        return np.zeros((0,), dtype=np.uint8)
    packed = np.frombuffer(buf, dtype=np.uint8)
    out = np.empty(packed.size * 2, dtype=np.uint8)
    out[0::2] = (packed >> 4) & 0x0F
    out[1::2] = packed & 0x0F
    return out[:count]


def _pack_2bit(q: np.ndarray) -> bytes:
    flat = np.ascontiguousarray(q, dtype=np.uint8).ravel()
    if flat.size == 0:
        return b""
    rem = flat.size % 4
    if rem != 0:
        flat = np.concatenate([flat, np.zeros((4 - rem,), dtype=np.uint8)])
    packed = (
        ((flat[0::4] & 0x03) << 6)
        | ((flat[1::4] & 0x03) << 4)
        | ((flat[2::4] & 0x03) << 2)
        | (flat[3::4] & 0x03)
    )
    return packed.tobytes()


def _unpack_2bit(buf: bytes, count: int) -> np.ndarray:
    if count == 0:
        return np.zeros((0,), dtype=np.uint8)
    packed = np.frombuffer(buf, dtype=np.uint8)
    out = np.empty(packed.size * 4, dtype=np.uint8)
    out[0::4] = (packed >> 6) & 0x03
    out[1::4] = (packed >> 4) & 0x03
    out[2::4] = (packed >> 2) & 0x03
    out[3::4] = packed & 0x03
    return out[:count]


def compress_kv_state(kv_state: np.ndarray, codec: dict[str, Any]) -> bytes:
    """Project kv_state into PCA basis, quantize per DP bit-widths, pack, and zlib-compress."""
    arr = _validate_2d_finite(kv_state, "kv_state", min_rows=1)
    dim = int(codec["input_dim"])
    if arr.shape[1] != dim:
        raise CartridgeOrKVTCCodecError(
            f"kv_state feature dim {arr.shape[1]} != codec input_dim {dim}"
        )

    n_rows = int(arr.shape[0])
    bits = np.asarray(codec["bit_allocation"], dtype=np.uint8)
    idx_ret = np.where(bits > 0)[0]

    x_f32 = np.asarray(arr, dtype=np.float32)
    centered = x_f32 - codec["mean"]

    if idx_ret.size == 0:
        alpha = 1.0
        packed = b""
    else:
        vt_ret = codec["components"][idx_ret]
        bounds_ret = codec["pc_bounds"][idx_ret]
        z_ret = centered @ vt_ret.T
        max_ratio = float(np.max(np.abs(z_ret) / bounds_ret))
        alpha = max(1.0, max_ratio)

        idx8 = np.where(bits == 8)[0]
        idx4 = np.where(bits == 4)[0]
        idx2 = np.where(bits == 2)[0]

        chunks: list[bytes] = []
        for idx_group, bw in ((idx8, 8), (idx4, 4), (idx2, 2)):
            if idx_group.size == 0:
                continue
            z_grp = centered @ codec["components"][idx_group].T
            b_grp = codec["pc_bounds"][idx_group] * alpha
            q_grp = _quantize_uniform(z_grp, b_grp, bw)
            if bw == 8:
                chunks.append(np.ascontiguousarray(q_grp, dtype=np.uint8).tobytes())
            elif bw == 4:
                chunks.append(_pack_4bit(q_grp))
            else:
                chunks.append(_pack_2bit(q_grp))
        packed = b"".join(chunks)

    compressed_body = zlib.compress(packed, level=6)
    dtype_code = 1 if arr.dtype == np.float16 else 0
    header = struct.pack(_HEADER_FMT, _MAGIC, n_rows, dim, float(alpha), dtype_code)
    return header + compressed_body


def decompress_kv_state(payload: bytes, codec: dict[str, Any]) -> np.ndarray:
    """Unpack zlib + bit-packed quantized PCs and reconstruct via V^T + mean."""
    if not isinstance(payload, (bytes, bytearray)) or len(payload) < _HEADER_SIZE:
        raise CartridgeOrKVTCCodecError("Corrupted or truncated KVTC payload header")

    magic, n_rows, dim, alpha, _dtype_code = struct.unpack(_HEADER_FMT, payload[:_HEADER_SIZE])
    if magic != _MAGIC:
        raise CartridgeOrKVTCCodecError(f"Invalid KVTC magic header: {magic!r}")
    if int(dim) != int(codec["input_dim"]):
        raise CartridgeOrKVTCCodecError(
            f"KVTC payload dim {dim} != codec input_dim {codec['input_dim']}"
        )
    if n_rows < 1 or not np.isfinite(alpha) or alpha <= 0.0:
        raise CartridgeOrKVTCCodecError("Invalid KVTC metadata in payload header")

    try:
        packed = zlib.decompress(payload[_HEADER_SIZE:])
    except zlib.error as exc:
        raise CartridgeOrKVTCCodecError(f"Corrupted zlib stream in KVTC payload: {exc}") from exc

    bits = np.asarray(codec["bit_allocation"], dtype=np.uint8)
    idx8 = np.where(bits == 8)[0]
    idx4 = np.where(bits == 4)[0]
    idx2 = np.where(bits == 2)[0]

    n8 = n_rows * int(idx8.size)
    n4_bytes = (n_rows * int(idx4.size) + 1) // 2
    n2_bytes = (n_rows * int(idx2.size) + 3) // 4
    expected_len = n8 + n4_bytes + n2_bytes
    if len(packed) != expected_len:
        raise CartridgeOrKVTCCodecError(
            f"KVTC unpacked byte count mismatch: got {len(packed)}, expected {expected_len}"
        )

    recon = np.broadcast_to(codec["mean"], (n_rows, int(dim))).astype(np.float32).copy()
    offset = 0

    if idx8.size > 0:
        q8 = np.frombuffer(packed[offset : offset + n8], dtype=np.uint8).reshape(
            n_rows, int(idx8.size)
        )
        offset += n8
        z8 = _dequantize_uniform(q8, codec["pc_bounds"][idx8] * alpha, 8)
        recon += z8 @ codec["components"][idx8]

    if idx4.size > 0:
        q4 = _unpack_4bit(packed[offset : offset + n4_bytes], n_rows * int(idx4.size)).reshape(
            n_rows, int(idx4.size)
        )
        offset += n4_bytes
        z4 = _dequantize_uniform(q4, codec["pc_bounds"][idx4] * alpha, 4)
        recon += z4 @ codec["components"][idx4]

    if idx2.size > 0:
        q2 = _unpack_2bit(packed[offset : offset + n2_bytes], n_rows * int(idx2.size)).reshape(
            n_rows, int(idx2.size)
        )
        z2 = _dequantize_uniform(q2, codec["pc_bounds"][idx2] * alpha, 2)
        recon += z2 @ codec["components"][idx2]

    return recon


def evaluate_kvtc_roundtrip(kv_state: np.ndarray, codec: dict[str, Any]) -> dict[str, Any]:
    """Compress and decompress kv_state, returning ratio, cosine similarity, and byte metrics."""
    payload = compress_kv_state(kv_state, codec)
    recon = decompress_kv_state(payload, codec)

    raw_bytes = int(kv_state.nbytes)
    compressed_bytes = int(len(payload))
    compression_ratio = float(raw_bytes / compressed_bytes) if compressed_bytes > 0 else 0.0

    ref = np.asarray(kv_state, dtype=np.float64).ravel()
    rec = np.asarray(recon, dtype=np.float64).ravel()
    norm_ref = float(np.linalg.norm(ref))
    norm_rec = float(np.linalg.norm(rec))
    if norm_ref == 0.0 and norm_rec == 0.0:
        cosine = 1.0
    elif norm_ref == 0.0 or norm_rec == 0.0:
        cosine = 0.0
    else:
        cosine = float(np.dot(ref, rec) / (norm_ref * norm_rec))

    mse = float(np.mean((ref - rec) ** 2))
    return {
        "shape": [int(kv_state.shape[0]), int(kv_state.shape[1])],
        "raw_bytes": raw_bytes,
        "compressed_bytes": compressed_bytes,
        "compression_ratio": compression_ratio,
        "cosine_similarity": cosine,
        "mse": mse,
    }
