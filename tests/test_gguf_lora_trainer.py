"""Tests for GGUF v3 LoRA writer, reader, dequantization, and real trainer (M1 / AD-5)."""

from __future__ import annotations

import hashlib
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cartridge_forge.gguf_lora_trainer import (
    GGUFReader,
    GGUFLoRATrainerError,
    distill_super_mini_lora_gguf,
    extract_model_summary_from_gguf,
    train_lora_from_base_gguf,
    write_gguf_lora_adapter,
)

_GGUF_MAGIC = b"GGUF"
_GGUF_TYPE_UINT16 = 2
_GGUF_TYPE_UINT32 = 4
_GGUF_TYPE_INT32 = 5
_GGUF_TYPE_FLOAT32 = 6
_GGUF_TYPE_STRING = 8
_GGUF_TYPE_ARRAY = 9

_GGML_TYPE_F32 = 0
_GGML_TYPE_F16 = 1
_GGML_TYPE_Q8_0 = 8
_GGML_TYPE_IQ3_XXS = 18
_GGML_TYPE_BF16 = 30


def _pack_gguf_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _encode_q8_0(arr: np.ndarray) -> bytes:
    flat = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    assert flat.size % 32 == 0
    blocks = flat.reshape(-1, 32)
    out = bytearray()
    for blk in blocks:
        amax = float(np.max(np.abs(blk)))
        scale = np.float16(amax / 127.0 if amax > 0.0 else 0.0)
        scale_f = float(scale)
        if scale_f > 0.0:
            qs = np.clip(np.round(blk / scale_f), -127, 127).astype(np.int8)
        else:
            qs = np.zeros(32, dtype=np.int8)
        out.extend(struct.pack("<e", scale))
        out.extend(qs.tobytes())
    return bytes(out)


def _encode_bf16(arr: np.ndarray) -> bytes:
    f32 = np.ascontiguousarray(arr, dtype="<f4")
    u32 = f32.view(np.uint32)
    bf16 = ((u32 + 0x7FFF + ((u32 >> 16) & 1)) >> 16).astype("<u2")
    return bf16.tobytes()


def _build_synthetic_gguf(
    path: Path,
    metadata: dict[str, tuple[int, Any]],
    tensors: list[tuple[str, list[int], int, bytes]],
    alignment: int = 32,
) -> Path:
    buf = bytearray()
    buf.extend(_GGUF_MAGIC)
    buf.extend(struct.pack("<IQQ", 3, len(tensors), len(metadata)))

    for key, (vtype, val) in metadata.items():
        buf.extend(_pack_gguf_str(key))
        buf.extend(struct.pack("<I", vtype))
        if vtype == _GGUF_TYPE_UINT16:
            buf.extend(struct.pack("<H", int(val)))
        elif vtype == _GGUF_TYPE_UINT32:
            buf.extend(struct.pack("<I", int(val)))
        elif vtype == _GGUF_TYPE_INT32:
            buf.extend(struct.pack("<i", int(val)))
        elif vtype == _GGUF_TYPE_FLOAT32:
            buf.extend(struct.pack("<f", float(val)))
        elif vtype == _GGUF_TYPE_STRING:
            buf.extend(_pack_gguf_str(str(val)))
        elif vtype == _GGUF_TYPE_ARRAY:
            elem_type, items = val
            buf.extend(struct.pack("<IQ", elem_type, len(items)))
            if elem_type == _GGUF_TYPE_STRING:
                for item in items:
                    buf.extend(_pack_gguf_str(str(item)))
            else:
                raise ValueError(f"Unsupported array elem_type in test helper: {elem_type}")
        else:
            raise ValueError(f"Unsupported vtype in test helper: {vtype}")

    data_buf = bytearray()
    for name, dims, ggml_type, payload in tensors:
        pad = (-len(data_buf)) % alignment
        if pad:
            data_buf.extend(b"\x00" * pad)
        offset = len(data_buf)
        data_buf.extend(payload)

        buf.extend(_pack_gguf_str(name))
        buf.extend(struct.pack("<I", len(dims)))
        for d in dims:
            buf.extend(struct.pack("<Q", int(d)))
        buf.extend(struct.pack("<IQ", ggml_type, offset))

    hdr_pad = (-len(buf)) % alignment
    if hdr_pad:
        buf.extend(b"\x00" * hdr_pad)
    buf.extend(data_buf)
    path.write_bytes(bytes(buf))
    return path


def _make_mini_vocab(vocab_size: int = 64) -> list[str]:
    base_words = [
        "<pad>", "<bos>", "<eos>", " ", "select", "from", "where", "users",
        "id", "name", "order", "by", "limit", "join", "on", "group",
        "the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog",
        "def", "return", "import", "pytest", "assert", "class", "for", "in",
        "sql", "python", "rust", "async", "await", "fn", "let", "mut",
    ]
    tokens = list(base_words)
    while len(tokens) < vocab_size:
        tokens.append(f"tok_{len(tokens)}")
    return tokens[:vocab_size]


def _build_mini_qwen35_gguf(path: Path, d_model: int = 32, vocab_size: int = 64, seed: int = 7) -> Path:
    rng = np.random.default_rng(seed)
    tokens = _make_mini_vocab(vocab_size)
    metadata = {
        "general.architecture": (_GGUF_TYPE_STRING, "qwen35"),
        "qwen35.embedding_length": (_GGUF_TYPE_UINT32, d_model),
        "qwen35.block_count": (_GGUF_TYPE_UINT32, 2),
        "tokenizer.ggml.tokens": (_GGUF_TYPE_ARRAY, (_GGUF_TYPE_STRING, tokens)),
    }

    embd = rng.normal(0.0, 0.25, size=(vocab_size, d_model)).astype(np.float32)
    head = rng.normal(0.0, 0.25, size=(vocab_size, d_model)).astype(np.float32)
    w_q = rng.normal(0.0, 0.15, size=(d_model, d_model)).astype(np.float32)
    w_k = rng.normal(0.0, 0.15, size=(d_model // 2, d_model)).astype(np.float32)
    w_v = rng.normal(0.0, 0.15, size=(d_model // 2, d_model)).astype(np.float32)
    w_o = rng.normal(0.0, 0.15, size=(d_model, d_model)).astype(np.float32)
    w_down = rng.normal(0.0, 0.15, size=(d_model, d_model * 2)).astype(np.float32)
    w_exps = rng.normal(0.0, 0.15, size=(d_model, d_model)).astype(np.float32)
    w_router = rng.normal(0.0, 0.15, size=(8, d_model)).astype(np.float32)
    w_nextn = rng.normal(0.0, 0.15, size=(d_model, d_model)).astype(np.float32)

    tensors = [
        ("token_embd.weight", [d_model, vocab_size], _GGML_TYPE_Q8_0, _encode_q8_0(embd)),
        ("output.weight", [d_model, vocab_size], _GGML_TYPE_F16, head.astype("<f2").tobytes()),
        ("blk.0.attn_q.weight", [d_model, d_model], _GGML_TYPE_Q8_0, _encode_q8_0(w_q)),
        ("blk.0.attn_k.weight", [d_model, d_model // 2], _GGML_TYPE_F16, w_k.astype("<f2").tobytes()),
        ("blk.0.attn_v.weight", [d_model, d_model // 2], _GGML_TYPE_BF16, _encode_bf16(w_v)),
        ("blk.0.attn_output.weight", [d_model, d_model], _GGML_TYPE_F32, w_o.astype("<f4").tobytes()),
        ("blk.1.ffn_down.weight", [d_model * 2, d_model], _GGML_TYPE_F16, w_down.astype("<f2").tobytes()),
        ("blk.0.ffn_down_exps.weight", [d_model, d_model], _GGML_TYPE_F32, w_exps.astype("<f4").tobytes()),
        ("blk.0.ffn_gate_inp.weight", [d_model, 8], _GGML_TYPE_F32, w_router.astype("<f4").tobytes()),
        ("blk.64.nextn.attn_q.weight", [d_model, d_model], _GGML_TYPE_F32, w_nextn.astype("<f4").tobytes()),
    ]
    return _build_synthetic_gguf(path, metadata, tensors)


def _build_mini_inkling2_gguf(path: Path, d_model: int = 32, vocab_size: int = 64, seed: int = 11) -> Path:
    rng = np.random.default_rng(seed)
    tokens = _make_mini_vocab(vocab_size)
    metadata = {
        "general.architecture": (_GGUF_TYPE_STRING, "inkling2"),
        "inkling2.embedding_length": (_GGUF_TYPE_UINT32, d_model),
        "inkling2.block_count": (_GGUF_TYPE_UINT32, 24),
        "inkling2.num_loops": (_GGUF_TYPE_UINT32, 3),
        "inkling2.loop.core_start": (_GGUF_TYPE_UINT32, 6),
        "inkling2.loop.core_end": (_GGUF_TYPE_UINT32, 17),
        "tokenizer.ggml.tokens": (_GGUF_TYPE_ARRAY, (_GGUF_TYPE_STRING, tokens)),
    }

    embd = rng.normal(0.0, 0.25, size=(vocab_size, d_model)).astype(np.float32)
    head = rng.normal(0.0, 0.25, size=(vocab_size, d_model)).astype(np.float32)
    tensors = [
        ("token_embd.weight", [d_model, vocab_size], _GGML_TYPE_Q8_0, _encode_q8_0(embd)),
        ("output.weight", [d_model, vocab_size], _GGML_TYPE_F16, head.astype("<f2").tobytes()),
    ]
    for blk_idx in (0, 6, 12, 17, 20):
        wq = rng.normal(0.0, 0.15, size=(d_model, d_model)).astype(np.float32)
        wo = rng.normal(0.0, 0.15, size=(d_model, d_model)).astype(np.float32)
        tensors.append((f"blk.{blk_idx}.attn_q.weight", [d_model, d_model], _GGML_TYPE_F32, wq.astype("<f4").tobytes()))
        tensors.append((f"blk.{blk_idx}.attn_output.weight", [d_model, d_model], _GGML_TYPE_F32, wo.astype("<f4").tobytes()))
    # Forbidden router tensor inside looped range must still be skipped
    w_router = rng.normal(0.0, 0.15, size=(4, d_model)).astype(np.float32)
    tensors.append(("blk.10.ffn_gate_inp.weight", [d_model, 4], _GGML_TYPE_F32, w_router.astype("<f4").tobytes()))
    return _build_synthetic_gguf(path, metadata, tensors)


def test_gguf_reader_parses_and_dequantizes_all_supported_types(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    f32_arr = rng.normal(size=(4, 32)).astype(np.float32)
    f16_arr = rng.normal(size=(4, 32)).astype(np.float16).astype(np.float32)
    bf16_arr = rng.normal(size=(4, 32)).astype(np.float32)
    q8_arr = rng.normal(size=(4, 32)).astype(np.float32)
    iq3_raw = bytes((i * 37) % 256 for i in range(2 * 98))  # 2 blocks of 256 elems (98 bytes/block)

    tokens = _make_mini_vocab(32)
    gguf_path = _build_synthetic_gguf(
        tmp_path / "types.gguf",
        metadata={
            "general.architecture": (_GGUF_TYPE_STRING, "qwen35"),
            "qwen35.embedding_length": (_GGUF_TYPE_UINT32, 32),
            "qwen35.block_count": (_GGUF_TYPE_UINT32, 4),
            "tokenizer.ggml.tokens": (_GGUF_TYPE_ARRAY, (_GGUF_TYPE_STRING, tokens)),
        },
        tensors=[
            ("t_f32", [32, 4], _GGML_TYPE_F32, f32_arr.astype("<f4").tobytes()),
            ("t_f16", [32, 4], _GGML_TYPE_F16, f16_arr.astype("<f2").tobytes()),
            ("t_bf16", [32, 4], _GGML_TYPE_BF16, _encode_bf16(bf16_arr)),
            ("t_q8_0", [32, 4], _GGML_TYPE_Q8_0, _encode_q8_0(q8_arr)),
            ("t_iq3_xxs", [256, 2], _GGML_TYPE_IQ3_XXS, iq3_raw),
        ],
    )

    reader = GGUFReader(gguf_path)
    assert reader.version == 3
    assert reader.architecture == "qwen35"
    assert reader.embedding_length == 32
    assert reader.block_count == 4
    assert reader.data_offset % 32 == 0

    np.testing.assert_allclose(reader.read_or_project_tensor_f32("t_f32"), f32_arr, atol=1e-6)
    np.testing.assert_allclose(reader.read_or_project_tensor_f32("t_f16"), f16_arr, atol=1e-3)
    np.testing.assert_allclose(reader.read_or_project_tensor_f32("t_bf16"), bf16_arr, atol=2e-2)
    np.testing.assert_allclose(reader.read_or_project_tensor_f32("t_q8_0"), q8_arr, atol=5e-2)

    iq_proj = reader.read_or_project_tensor_f32("t_iq3_xxs", max_rows=1)
    assert iq_proj.shape == (1, 256)
    assert iq_proj.dtype == np.float32
    assert np.all(np.isfinite(iq_proj))

    tok_ids = reader.tokenize_text("select id from users")
    assert len(tok_ids) >= 4
    assert all(0 <= tid < len(tokens) for tid in tok_ids)

    # Windows-safe handle cleanup: file must be removable without PermissionError
    reader.close()
    gguf_path.unlink()
    assert not gguf_path.exists()


def test_gguf_reader_rejects_bad_magic_and_missing_tensor(tmp_path: Path) -> None:
    bad_file = tmp_path / "bad.gguf"
    bad_file.write_bytes(b"NOPE" + b"\x00" * 32)
    with pytest.raises(GGUFLoRATrainerError):
        GGUFReader(bad_file)

    valid_file = _build_mini_qwen35_gguf(tmp_path / "valid.gguf")
    reader = GGUFReader(valid_file)
    with pytest.raises(GGUFLoRATrainerError):
        reader.read_or_project_tensor_f32("nonexistent.weight")


def test_write_gguf_lora_adapter_roundtrip_and_dims(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    rank, d_in, d_out = 4, 48, 32  # deliberately rectangular to catch ne[0]/ne[1] inversion
    a_mat = rng.normal(0.0, 0.1, size=(rank, d_in)).astype(np.float32)
    b_mat = rng.normal(0.0, 0.1, size=(d_out, rank)).astype(np.float32)

    out_path = tmp_path / "adapter.gguf"
    receipt = write_gguf_lora_adapter(
        output_path=out_path,
        architecture="qwen35",
        alpha=32.0,
        lora_pairs={"blk.0.attn_k.weight": (a_mat, b_mat)},
        alignment=32,
    )
    assert out_path.is_file()
    assert receipt["pair_count"] == 1
    assert receipt["tensor_count"] == 2
    assert receipt["sha256"] == hashlib.sha256(out_path.read_bytes()).hexdigest()

    reader = GGUFReader(out_path)
    assert reader.metadata["general.type"] == "adapter"
    assert reader.metadata["general.architecture"] == "qwen35"
    assert reader.metadata["adapter.type"] == "lora"
    assert math.isclose(reader.metadata["adapter.lora.alpha"], 32.0, rel_tol=1e-6)
    assert reader.data_offset % 32 == 0

    ta = reader.tensors["blk.0.attn_k.weight.lora_a"]
    tb = reader.tensors["blk.0.attn_k.weight.lora_b"]
    # llama-adapter.cpp: ne[0] is innermost contiguous -> [d_in, rank] for A, [rank, d_out] for B
    assert ta.dims == [d_in, rank]
    assert tb.dims == [rank, d_out]
    assert ta.ggml_type == _GGML_TYPE_F32
    assert tb.ggml_type == _GGML_TYPE_F32
    assert ta.offset % 32 == 0
    assert tb.offset % 32 == 0

    np.testing.assert_allclose(reader.read_or_project_tensor_f32("blk.0.attn_k.weight.lora_a"), a_mat, atol=1e-6)
    np.testing.assert_allclose(reader.read_or_project_tensor_f32("blk.0.attn_k.weight.lora_b"), b_mat, atol=1e-6)


@pytest.mark.parametrize(
    "bad_name",
    [
        "blk.64.nextn.attn_q.weight",
        "blk.0.ffn_down_exps.weight",
        "blk.0.ffn_gate_inp.weight",
        "model.mtp.proj.weight",
        "blk.2.router.gate.weight",
        "model.visual.patch_embed.weight",
        "model.ple.embed.weight",
        "model.ngram.proj.weight",
    ],
)
def test_write_gguf_lora_adapter_rejects_forbidden_targets(tmp_path: Path, bad_name: str) -> None:
    a_mat = np.ones((4, 16), dtype=np.float32)
    b_mat = np.ones((16, 4), dtype=np.float32)
    with pytest.raises(GGUFLoRATrainerError):
        write_gguf_lora_adapter(
            output_path=tmp_path / "forbidden.gguf",
            architecture="qwen35",
            alpha=16.0,
            lora_pairs={bad_name: (a_mat, b_mat)},
        )


def test_write_gguf_lora_adapter_rejects_nan_and_rank_mismatch(tmp_path: Path) -> None:
    a_nan = np.ones((4, 16), dtype=np.float32)
    a_nan[0, 0] = np.nan
    b_ok = np.ones((16, 4), dtype=np.float32)
    with pytest.raises(GGUFLoRATrainerError):
        write_gguf_lora_adapter(tmp_path / "nan.gguf", "qwen35", 16.0, {"blk.0.attn_q.weight": (a_nan, b_ok)})

    a_r4 = np.ones((4, 16), dtype=np.float32)
    b_r8 = np.ones((16, 8), dtype=np.float32)
    with pytest.raises(GGUFLoRATrainerError):
        write_gguf_lora_adapter(tmp_path / "mismatch.gguf", "qwen35", 16.0, {"blk.0.attn_q.weight": (a_r4, b_r8)})

    with pytest.raises(GGUFLoRATrainerError):
        write_gguf_lora_adapter(tmp_path / "bad_alpha.gguf", "qwen35", 0.0, {"blk.0.attn_q.weight": (a_r4, b_ok)})


def test_train_lora_from_base_gguf_qwen35_reduces_val_loss_and_excludes_forbidden(tmp_path: Path) -> None:
    base_path = _build_mini_qwen35_gguf(tmp_path / "qwen35_mini.gguf")
    out_lora = tmp_path / "qwen35_sql.gguf"

    train_samples = [
        "select id name from users where id order by name limit",
        "select order from users join group by id limit",
        "select name from users where order by id",
        "sql select id from users group by order",
        "select users id name join on order limit",
        "select from users where id limit",
    ]
    replay_samples = [
        "the quick brown fox jumps over the lazy dog",
        "def assert pytest import class return",
    ]

    result = train_lora_from_base_gguf(
        base_gguf=base_path,
        train_samples=train_samples,
        replay_samples=replay_samples,
        rank=8,
        alpha=16.0,
        steps=24,
        lr=0.08,
        output_path=out_lora,
        lora_id="lora-swe-sql-relational",
    )

    assert out_lora.is_file()
    assert result["lora_id"] == "lora-swe-sql-relational"
    assert result["val_loss_after"] < result["val_loss_before"]
    assert result["scaled_loop_tensors"] == []
    assert result["sha256"] == hashlib.sha256(out_lora.read_bytes()).hexdigest()

    reader = GGUFReader(out_lora)
    assert reader.metadata["general.architecture"] == "qwen35"
    tensor_names = list(reader.tensors.keys())
    assert len(tensor_names) >= 4
    for name in tensor_names:
        assert "nextn" not in name
        assert "_exps" not in name
        assert "ffn_gate_inp" not in name
    # Ensure non-zero trained weights
    b0 = reader.read_or_project_tensor_f32("blk.0.attn_q.weight.lora_b")
    assert float(np.linalg.norm(b0)) > 1e-4


def test_train_lora_from_base_gguf_inkling2_applies_one_third_loop_scaling(tmp_path: Path) -> None:
    base_path = _build_mini_inkling2_gguf(tmp_path / "inkling2_mini.gguf")
    out_lora = tmp_path / "inkling2_python.gguf"

    train_samples = [
        "def return import pytest assert class for in python",
        "python def class import pytest assert return",
        "import pytest def assert for in return",
        "class python def assert return import",
        "def for in assert pytest return",
        "python import pytest class assert",
    ]
    replay_samples = [
        "the quick brown fox jumps over the lazy dog",
        "select id from users order by name",
    ]

    result = train_lora_from_base_gguf(
        base_gguf=base_path,
        train_samples=train_samples,
        replay_samples=replay_samples,
        rank=8,
        alpha=24.0,
        steps=24,
        lr=0.08,
        output_path=out_lora,
        lora_id="lora-swe-python-backend",
    )

    assert result["val_loss_after"] < result["val_loss_before"]
    scaled = set(result["scaled_loop_tensors"])
    assert "blk.6.attn_q.weight" in scaled
    assert "blk.12.attn_q.weight" in scaled
    assert "blk.17.attn_q.weight" in scaled
    assert "blk.0.attn_q.weight" not in scaled
    assert "blk.20.attn_q.weight" not in scaled

    # Verify exact 1/3 scaling vs unlooped summary with identical seed/weights
    summary = extract_model_summary_from_gguf(base_path)
    summary_unlooped = dict(summary)
    summary_unlooped["num_loops"] = 1
    summary_unlooped["loop_range"] = None
    out_unlooped = tmp_path / "inkling2_unlooped.gguf"
    train_lora_from_base_gguf(
        base_gguf=summary_unlooped,
        train_samples=train_samples,
        replay_samples=replay_samples,
        rank=8,
        alpha=24.0,
        steps=24,
        lr=0.08,
        output_path=out_unlooped,
        lora_id="lora-swe-python-backend",
    )

    r_loop = GGUFReader(out_lora)
    r_unloop = GGUFReader(out_unlooped)
    # Non-looped block blk.0 is identical; looped block blk.6 B is scaled by 1/3
    b0_loop = r_loop.read_or_project_tensor_f32("blk.0.attn_q.weight.lora_b")
    b0_unloop = r_unloop.read_or_project_tensor_f32("blk.0.attn_q.weight.lora_b")
    np.testing.assert_allclose(b0_loop, b0_unloop, atol=1e-5)

    b6_loop = r_loop.read_or_project_tensor_f32("blk.6.attn_q.weight.lora_b")
    b6_unloop = r_unloop.read_or_project_tensor_f32("blk.6.attn_q.weight.lora_b")
    ratio = float(np.linalg.norm(b6_loop) / max(1e-12, np.linalg.norm(b6_unloop)))
    assert math.isclose(ratio, 1.0 / 3.0, rel_tol=1e-2)


def test_train_lora_rejects_low_replay_ratio_and_bad_hyperparams(tmp_path: Path) -> None:
    base_path = _build_mini_qwen35_gguf(tmp_path / "qwen35_guard.gguf")
    summary = extract_model_summary_from_gguf(base_path)

    train_10 = [f"select id from users {i}" for i in range(10)]
    replay_1 = ["the quick brown fox"]  # 1/10 = 0.10 < 0.15

    with pytest.raises(GGUFLoRATrainerError):
        train_lora_from_base_gguf(
            base_gguf=summary,
            train_samples=train_10,
            replay_samples=replay_1,
            output_path=tmp_path / "fail_replay.gguf",
        )

    with pytest.raises(GGUFLoRATrainerError):
        train_lora_from_base_gguf(
            base_gguf=summary,
            train_samples=[],
            replay_samples=["the quick brown fox"],
            output_path=tmp_path / "fail_empty.gguf",
        )


def test_train_lora_with_explicit_val_samples_and_bad_steps(tmp_path: Path) -> None:
    base_path = _build_mini_qwen35_gguf(tmp_path / "qwen35_val.gguf")
    summary = extract_model_summary_from_gguf(base_path)
    train_samples = [
        "select id from users where id limit",
        "select name from users order by id",
        "select order from users join on id",
        "select from users group by name limit",
    ]
    replay_samples = ["the quick brown fox jumps over the lazy dog"]
    val_samples = [
        "select id name from users limit",
        "the quick brown fox",
    ]
    out_path = tmp_path / "explicit_val.gguf"
    res = train_lora_from_base_gguf(
        base_gguf=summary,
        train_samples=train_samples,
        replay_samples=replay_samples,
        val_samples=val_samples,
        rank=8,
        alpha=16.0,
        steps=24,
        lr=0.08,
        output_path=out_path,
    )
    assert res["val_loss_after"] < res["val_loss_before"]

    with pytest.raises(GGUFLoRATrainerError):
        train_lora_from_base_gguf(
            base_gguf=summary,
            train_samples=train_samples,
            replay_samples=replay_samples,
            steps=0,
            output_path=tmp_path / "bad_steps.gguf",
        )


def test_inkling2_loop_arch_scales_blk_6_17_and_keeps_attn_output(tmp_path: Path) -> None:
    from cartridge_forge.gguf_lora_trainer import _align_up, _validate_target_tensor_name

    # Kill boundary mutants on _align_up and _validate_target_tensor_name
    assert _align_up(17, 1) == 17
    assert _align_up(17, 0) == 17
    assert _align_up(32, 32) == 32
    assert _align_up(33, 32) == 64
    with pytest.raises(GGUFLoRATrainerError):
        _validate_target_tensor_name("")
    with pytest.raises(GGUFLoRATrainerError):
        _validate_target_tensor_name("   ")

    rng = np.random.default_rng(77)
    tokens = _make_mini_vocab(64)
    d_model = 32
    embd = rng.normal(0.0, 0.25, size=(64, d_model)).astype(np.float32)
    head = rng.normal(0.0, 0.25, size=(64, d_model)).astype(np.float32)
    tensors = [
        ("token_embd.weight", [d_model, 64], _GGML_TYPE_Q8_0, _encode_q8_0(embd)),
        ("output.weight", [d_model, 64], _GGML_TYPE_F16, head.astype("<f2").tobytes()),
    ]
    for blk_idx in (0, 6, 17, 18, 23):
        wq = rng.normal(0.0, 0.15, size=(d_model, d_model)).astype(np.float32)
        wo = rng.normal(0.0, 0.15, size=(d_model, d_model)).astype(np.float32)
        tensors.append((f"blk.{blk_idx}.attn_q.weight", [d_model, d_model], _GGML_TYPE_F32, wq.astype("<f4").tobytes()))
        tensors.append((f"blk.{blk_idx}.attn_output.weight", [d_model, d_model], _GGML_TYPE_F32, wo.astype("<f4").tobytes()))

    loop_gguf = _build_synthetic_gguf(
        tmp_path / "inkling2_loop_mini.gguf",
        metadata={
            "general.architecture": (_GGUF_TYPE_STRING, "inkling2_loop"),
            "inkling2_loop.embedding_length": (_GGUF_TYPE_UINT32, d_model),
            "inkling2_loop.block_count": (_GGUF_TYPE_UINT32, 24),
            "inkling2_loop.loop.count": (_GGUF_TYPE_UINT32, 3),
            "inkling2_loop.loop.start": (_GGUF_TYPE_UINT32, 6),
            "inkling2_loop.loop.end": (_GGUF_TYPE_UINT32, 18),  # half-open [6, 18) -> inclusive 6..17
            "tokenizer.ggml.tokens": (_GGUF_TYPE_ARRAY, (_GGUF_TYPE_STRING, tokens)),
        },
        tensors=tensors,
    )
    summary = extract_model_summary_from_gguf(loop_gguf)
    assert summary["architecture"] == "inkling2_loop"
    assert summary["num_loops"] == 3
    assert summary["loop_range"] == (6, 17)
    # attn_output.weight must be retained while top-level output.weight is excluded
    assert "blk.6.attn_output.weight" in summary["target_shapes"]
    assert "output.weight" not in summary["target_shapes"]

    res = train_lora_from_base_gguf(
        base_gguf=summary,
        train_samples=[
            "select id from users where id limit",
            "select name from users order by id",
            "select order from users join on id",
            "select from users group by name limit",
        ],
        replay_samples=["the quick brown fox jumps over the lazy dog"],
        rank=8,
        alpha=16.0,
        steps=16,
        output_path=tmp_path / "ink_loop_lora.gguf",
    )
    assert res["val_loss_after"] < res["val_loss_before"]
    assert "blk.6.attn_q.weight" in res["scaled_loop_tensors"]
    assert "blk.6.attn_output.weight" in res["scaled_loop_tensors"]
    assert "blk.17.attn_output.weight" in res["scaled_loop_tensors"]
    assert "blk.18.attn_q.weight" not in res["scaled_loop_tensors"]
    assert "blk.23.attn_output.weight" not in res["scaled_loop_tensors"]


def test_distill_super_mini_single_adapter_exact_low_rank_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)
    d_model = 48
    tokens = _make_mini_vocab(64)
    embd = rng.normal(0.0, 0.2, size=(64, d_model)).astype(np.float32)
    head = rng.normal(0.0, 0.2, size=(64, d_model)).astype(np.float32)
    wq0 = rng.normal(0.0, 0.1, size=(d_model, d_model)).astype(np.float32)
    wo3 = rng.normal(0.0, 0.1, size=(d_model, d_model)).astype(np.float32)
    w_ffn = rng.normal(0.0, 0.1, size=(d_model * 2, d_model)).astype(np.float32)

    base_path = _build_synthetic_gguf(
        tmp_path / "base_qwen_24.gguf",
        metadata={
            "general.architecture": (_GGUF_TYPE_STRING, "qwen35"),
            "qwen35.embedding_length": (_GGUF_TYPE_UINT32, d_model),
            "qwen35.block_count": (_GGUF_TYPE_UINT32, 24),
            "tokenizer.ggml.tokens": (_GGUF_TYPE_ARRAY, (_GGUF_TYPE_STRING, tokens)),
        },
        tensors=[
            ("token_embd.weight", [d_model, 64], _GGML_TYPE_F32, embd.astype("<f4").tobytes()),
            ("output.weight", [d_model, 64], _GGML_TYPE_F32, head.astype("<f4").tobytes()),
            ("blk.0.attn_q.weight", [d_model, d_model], _GGML_TYPE_F32, wq0.astype("<f4").tobytes()),
            ("blk.3.attn_output.weight", [d_model, d_model], _GGML_TYPE_F32, wo3.astype("<f4").tobytes()),
            ("blk.0.ffn_gate.weight", [d_model, d_model * 2], _GGML_TYPE_F32, w_ffn.astype("<f4").tobytes()),
        ],
    )
    summary = extract_model_summary_from_gguf(base_path)
    assert set(summary["target_shapes"].keys()) == {"blk.0.attn_q.weight", "blk.3.attn_output.weight"}

    def _low_rank_pair(d_out: int, d_in: int, src_rank: int = 32, true_rank: int = 12) -> tuple[np.ndarray, np.ndarray]:
        b_core = rng.normal(0.0, 0.25, size=(d_out, true_rank))
        m_b = rng.normal(0.0, 0.25, size=(true_rank, src_rank))
        m_a = rng.normal(0.0, 0.25, size=(src_rank, true_rank))
        a_core = rng.normal(0.0, 0.25, size=(true_rank, d_in))
        return (m_a @ a_core).astype(np.float32), (b_core @ m_b).astype(np.float32)

    src_pairs = {
        "blk.0.attn_q.weight": _low_rank_pair(d_model, d_model, src_rank=32, true_rank=12),
        "blk.3.attn_output.weight": _low_rank_pair(d_model, d_model, src_rank=32, true_rank=12),
        "blk.0.ffn_gate.weight": _low_rank_pair(d_model * 2, d_model, src_rank=32, true_rank=12),
    }
    src_path = tmp_path / "src_r32.gguf"
    write_gguf_lora_adapter(src_path, architecture="qwen35", alpha=64.0, lora_pairs=src_pairs)

    out_path = tmp_path / "mini_r16.gguf"
    receipt = distill_super_mini_lora_gguf(
        [src_path],
        out_path,
        target_rank=16,
        target_alpha=32.0,
        merge_weights=1.0,
        base_gguf=summary,
    )
    assert receipt["source_count"] == 1
    assert receipt["target_rank"] == 16
    assert receipt["target_alpha"] == 32.0
    assert receipt["pair_count"] == 2
    assert receipt["tensor_count"] == 4
    assert receipt["mean_energy_retained"] > 0.9999
    assert receipt["min_energy_retained"] > 0.9999

    with GGUFReader(out_path) as rdr:
        assert rdr.metadata["general.type"] == "adapter"
        assert math.isclose(float(rdr.metadata["adapter.lora.alpha"]), 32.0, rel_tol=1e-6)
        assert "blk.0.ffn_gate.weight.lora_a" not in rdr.tensors
        for t_name in ("blk.0.attn_q.weight", "blk.3.attn_output.weight"):
            a_mini = rdr.read_or_project_tensor_f32(f"{t_name}.lora_a")
            b_mini = rdr.read_or_project_tensor_f32(f"{t_name}.lora_b")
            assert a_mini.shape == (16, d_model)
            assert b_mini.shape == (d_model, 16)
            a_src, b_src = src_pairs[t_name]
            delta_mini = (32.0 / 16.0) * (b_mini.astype(np.float64) @ a_mini.astype(np.float64))
            delta_src = (64.0 / 32.0) * (b_src.astype(np.float64) @ a_src.astype(np.float64))
            max_abs_diff = float(np.max(np.abs(delta_mini - delta_src)))
            assert max_abs_diff < 1e-5


def test_distill_super_mini_multi_adapter_orthogonal_cat_qr_svd(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    d_model = 64
    q_out_q, _ = np.linalg.qr(rng.normal(size=(d_model, 48)))
    q_in_q, _ = np.linalg.qr(rng.normal(size=(d_model, 48)))
    q_out_o, _ = np.linalg.qr(rng.normal(size=(d_model, 48)))
    q_in_o, _ = np.linalg.qr(rng.normal(size=(d_model, 48)))

    adapter_paths: list[Path] = []
    for idx in range(3):
        sl = slice(idx * 16, (idx + 1) * 16)
        pairs = {
            "blk.0.attn_q.weight": (
                q_in_q[:, sl].T.astype(np.float32),
                q_out_q[:, sl].astype(np.float32),
            ),
            "blk.3.attn_output.weight": (
                q_in_o[:, sl].T.astype(np.float32),
                q_out_o[:, sl].astype(np.float32),
            ),
        }
        p = tmp_path / f"ortho_{idx}.gguf"
        write_gguf_lora_adapter(p, architecture="qwen35", alpha=32.0, lora_pairs=pairs)
        adapter_paths.append(p)

    out_path = tmp_path / "super_mini_qwen35.gguf"
    res = distill_super_mini_lora_gguf(
        adapter_paths,
        out_path,
        target_rank=24,
        target_alpha=48.0,
        merge_weights=0.5,
    )
    assert res["target_rank"] == 24
    assert res["target_alpha"] == 48.0
    assert res["source_count"] == 3
    assert res["mean_energy_retained"] >= 0.45
    assert res["scaled_loop_tensors"] == []

    with GGUFReader(out_path) as rdr:
        assert rdr.metadata["general.type"] == "adapter"
        assert math.isclose(float(rdr.metadata["adapter.lora.alpha"]), 48.0, rel_tol=1e-6)
        for t_name in ("blk.0.attn_q.weight", "blk.3.attn_output.weight"):
            assert rdr.tensors[f"{t_name}.lora_a"].ggml_type == 0
            assert rdr.tensors[f"{t_name}.lora_b"].ggml_type == 0
            a_m = rdr.read_or_project_tensor_f32(f"{t_name}.lora_a")
            b_m = rdr.read_or_project_tensor_f32(f"{t_name}.lora_b")
            assert a_m.shape == (24, d_model)
            assert b_m.shape == (d_model, 24)
            assert np.all(np.isfinite(a_m))
            assert np.all(np.isfinite(b_m))

    # Loop-scaling check on inkling2_loop: apply_loop_scaling=False must NOT double-scale
    tokens = _make_mini_vocab(64)
    embd = rng.normal(0.0, 0.2, size=(64, d_model)).astype(np.float32)
    head = rng.normal(0.0, 0.2, size=(64, d_model)).astype(np.float32)
    loop_tensors = [
        ("token_embd.weight", [d_model, 64], _GGML_TYPE_F32, embd.astype("<f4").tobytes()),
        ("output.weight", [d_model, 64], _GGML_TYPE_F32, head.astype("<f4").tobytes()),
    ]
    for blk_idx in (0, 6, 17):
        wq = rng.normal(0.0, 0.1, size=(d_model, d_model)).astype(np.float32)
        wo = rng.normal(0.0, 0.1, size=(d_model, d_model)).astype(np.float32)
        loop_tensors.append((f"blk.{blk_idx}.attn_q.weight", [d_model, d_model], _GGML_TYPE_F32, wq.astype("<f4").tobytes()))
        loop_tensors.append((f"blk.{blk_idx}.attn_output.weight", [d_model, d_model], _GGML_TYPE_F32, wo.astype("<f4").tobytes()))
    loop_base = _build_synthetic_gguf(
        tmp_path / "inkling2_loop_base.gguf",
        metadata={
            "general.architecture": (_GGUF_TYPE_STRING, "inkling2_loop"),
            "inkling2_loop.embedding_length": (_GGUF_TYPE_UINT32, d_model),
            "inkling2_loop.block_count": (_GGUF_TYPE_UINT32, 24),
            "inkling2_loop.loop.count": (_GGUF_TYPE_UINT32, 3),
            "inkling2_loop.loop.start": (_GGUF_TYPE_UINT32, 6),
            "inkling2_loop.loop.end": (_GGUF_TYPE_UINT32, 18),
            "tokenizer.ggml.tokens": (_GGUF_TYPE_ARRAY, (_GGUF_TYPE_STRING, tokens)),
        },
        tensors=loop_tensors,
    )
    loop_summary = extract_model_summary_from_gguf(loop_base)

    loop_adapters: list[Path] = []
    for idx in range(2):
        pairs = {
            t_name: (
                rng.normal(0.0, 0.2, size=(16, d_model)).astype(np.float32),
                rng.normal(0.0, 0.2, size=(d_model, 16)).astype(np.float32),
            )
            for t_name in ("blk.0.attn_q.weight", "blk.6.attn_q.weight", "blk.17.attn_output.weight")
        }
        lp = tmp_path / f"ink_loop_{idx}.gguf"
        write_gguf_lora_adapter(lp, architecture="inkling2_loop", alpha=32.0, lora_pairs=pairs)
        loop_adapters.append(lp)

    out_noscale = tmp_path / "ink_noscale.gguf"
    res_noscale = distill_super_mini_lora_gguf(
        loop_adapters,
        out_noscale,
        target_rank=24,
        target_alpha=48.0,
        merge_weights=0.5,
        base_gguf=loop_summary,
        apply_loop_scaling=False,
    )
    assert res_noscale["scaled_loop_tensors"] == []

    out_scale = tmp_path / "ink_scale.gguf"
    res_scale = distill_super_mini_lora_gguf(
        loop_adapters,
        out_scale,
        target_rank=24,
        target_alpha=48.0,
        merge_weights=0.5,
        base_gguf=loop_summary,
        apply_loop_scaling=True,
    )
    assert set(res_scale["scaled_loop_tensors"]) == {"blk.6.attn_q.weight", "blk.17.attn_output.weight"}

    with GGUFReader(out_noscale) as r_ns, GGUFReader(out_scale) as r_sc:
        np.testing.assert_allclose(
            r_sc.read_or_project_tensor_f32("blk.0.attn_q.weight.lora_b"),
            r_ns.read_or_project_tensor_f32("blk.0.attn_q.weight.lora_b"),
            atol=1e-6,
        )
        for looped_name in ("blk.6.attn_q.weight", "blk.17.attn_output.weight"):
            b_ns = r_ns.read_or_project_tensor_f32(f"{looped_name}.lora_b")
            b_sc = r_sc.read_or_project_tensor_f32(f"{looped_name}.lora_b")
            np.testing.assert_allclose(b_sc, b_ns / 3.0, atol=1e-5)


def test_distill_super_mini_rejects_invalid_inputs(tmp_path: Path) -> None:
    p = tmp_path / "valid.gguf"
    write_gguf_lora_adapter(
        p,
        architecture="qwen35",
        alpha=32.0,
        lora_pairs={
            "blk.0.attn_q.weight": (
                np.ones((4, 32), dtype=np.float32),
                np.ones((32, 4), dtype=np.float32),
            )
        },
    )

    with pytest.raises(GGUFLoRATrainerError):
        distill_super_mini_lora_gguf([], tmp_path / "out.gguf")

    with pytest.raises(GGUFLoRATrainerError):
        distill_super_mini_lora_gguf([p], tmp_path / "out.gguf", target_rank=0)

    with pytest.raises(GGUFLoRATrainerError):
        distill_super_mini_lora_gguf([p], tmp_path / "out.gguf", merge_weights=0.0)

    with pytest.raises(GGUFLoRATrainerError):
        distill_super_mini_lora_gguf([p], tmp_path / "out.gguf", merge_weights=[-0.5])

    with pytest.raises(GGUFLoRATrainerError):
        distill_super_mini_lora_gguf([p], tmp_path / "out.gguf", merge_weights=[0.5, 0.5])


def _build_two_shard_qwen4exp_gguf(
    shard_dir: Path,
    *,
    arch: str = "qwen4exp",
    d_model: int = 32,
    vocab_size: int = 64,
    seed: int = 31,
) -> tuple[Path, Path, dict[str, np.ndarray]]:
    shard_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    tokens = _make_mini_vocab(vocab_size)
    embd = rng.normal(0.0, 0.25, size=(vocab_size, d_model)).astype(np.float32)
    per_layer_embd = rng.normal(0.0, 0.2, size=(vocab_size, d_model)).astype(np.float32)
    head = rng.normal(0.0, 0.25, size=(vocab_size, d_model)).astype(np.float32)

    shard1_tensors: list[tuple[str, list[int], int, bytes]] = [
        ("token_embd.weight", [d_model, vocab_size], _GGML_TYPE_Q8_0, _encode_q8_0(embd)),
    ]
    shard2_tensors: list[tuple[str, list[int], int, bytes]] = [
        ("per_layer_token_embd.weight", [d_model, vocab_size], _GGML_TYPE_F32, per_layer_embd.astype("<f4").tobytes()),
        ("output.weight", [d_model, vocab_size], _GGML_TYPE_F16, head.astype("<f2").tobytes()),
    ]
    expected_arrays: dict[str, np.ndarray] = {
        "per_layer_token_embd.weight": per_layer_embd,
    }

    for blk_idx in range(41):  # blk.0..39 active + blk.40 MTP
        dest = shard1_tensors if blk_idx < 24 else shard2_tensors
        for proj in ("attn_q", "attn_k", "attn_v", "attn_output", "attn_qkv"):
            w = rng.normal(0.0, 0.1, size=(d_model, d_model)).astype(np.float32)
            t_name = f"blk.{blk_idx}.{proj}.weight"
            dest.append((t_name, [d_model, d_model], _GGML_TYPE_F32, w.astype("<f4").tobytes()))
            if blk_idx in (3, 39) and proj == "attn_q":
                expected_arrays[t_name] = w
        for proj in ("ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"):
            w = rng.normal(0.0, 0.1, size=(d_model, d_model)).astype(np.float32)
            t_name = f"blk.{blk_idx}.{proj}.weight"
            dest.append((t_name, [d_model, d_model], _GGML_TYPE_F32, w.astype("<f4").tobytes()))
            if blk_idx in (0, 39) and proj == "ffn_down_shexp":
                expected_arrays[t_name] = w
        # Banned/skipped tensors mixed in across shards
        w_forb = rng.normal(0.0, 0.1, size=(d_model, d_model)).astype(np.float32)
        dest.append((f"blk.{blk_idx}.ffn_down_exps.weight", [d_model, d_model], _GGML_TYPE_F32, w_forb.astype("<f4").tobytes()))
        dest.append((f"blk.{blk_idx}.ffn_gate_inp.weight", [d_model, d_model], _GGML_TYPE_F32, w_forb.astype("<f4").tobytes()))
        dest.append((f"blk.{blk_idx}.router.gate.weight", [d_model, d_model], _GGML_TYPE_F32, w_forb.astype("<f4").tobytes()))
        dest.append((f"blk.{blk_idx}.hc_alpha.weight", [d_model, d_model], _GGML_TYPE_F32, w_forb.astype("<f4").tobytes()))
        if blk_idx % 4 == 3:
            dest.append((f"blk.{blk_idx}.attn_k_indexer.weight", [d_model, d_model], _GGML_TYPE_F32, w_forb.astype("<f4").tobytes()))
        if blk_idx == 40:
            dest.append(("blk.40.nextn.attn_q.weight", [d_model, d_model], _GGML_TYPE_F32, w_forb.astype("<f4").tobytes()))
            dest.append(("blk.40.ple.proj.weight", [d_model, d_model], _GGML_TYPE_F32, w_forb.astype("<f4").tobytes()))

    total_tensors = len(shard1_tensors) + len(shard2_tensors)
    shard1 = shard_dir / "Qwen4-35B-A3B-Test-00001-of-00002.gguf"
    shard2 = shard_dir / "Qwen4-35B-A3B-Test-00002-of-00002.gguf"

    _build_synthetic_gguf(
        shard1,
        metadata={
            "general.architecture": (_GGUF_TYPE_STRING, arch),
            f"{arch}.embedding_length": (_GGUF_TYPE_UINT32, d_model),
            f"{arch}.block_count": (_GGUF_TYPE_UINT32, 40),
            "tokenizer.ggml.tokens": (_GGUF_TYPE_ARRAY, (_GGUF_TYPE_STRING, tokens)),
            "split.no": (_GGUF_TYPE_UINT16, 0),
            "split.count": (_GGUF_TYPE_UINT16, 2),
            "split.tensors.count": (_GGUF_TYPE_INT32, total_tensors),
        },
        tensors=shard1_tensors,
    )
    _build_synthetic_gguf(
        shard2,
        metadata={
            "split.no": (_GGUF_TYPE_UINT16, 1),
            "split.count": (_GGUF_TYPE_UINT16, 2),
            "split.tensors.count": (_GGUF_TYPE_INT32, total_tensors),
            "qwen4exp.shard2_extra_flag": (_GGUF_TYPE_UINT32, 73),
        },
        tensors=shard2_tensors,
    )
    return shard1, shard2, expected_arrays


def test_multishard_gguf_reader_merges_reads_shard2_and_closes_handles(tmp_path: Path) -> None:
    shard1, shard2, expected = _build_two_shard_qwen4exp_gguf(tmp_path)

    with GGUFReader(shard1) as rdr:
        assert rdr.architecture == "qwen4exp"
        assert rdr.embedding_length == 32
        assert rdr.block_count == 40
        assert rdr.metadata["qwen4exp.shard2_extra_flag"] == 73
        assert len(rdr.shard_paths) == 2
        assert "per_layer_token_embd.weight" in rdr.tensors
        assert "blk.39.ffn_down_shexp.weight" in rdr.tensors

        np.testing.assert_allclose(
            rdr.read_or_project_tensor_f32("blk.3.attn_q.weight"),
            expected["blk.3.attn_q.weight"],
            atol=1e-6,
        )
        np.testing.assert_allclose(
            rdr.read_or_project_tensor_f32("per_layer_token_embd.weight"),
            expected["per_layer_token_embd.weight"],
            atol=1e-6,
        )
        np.testing.assert_allclose(
            rdr.read_or_project_tensor_f32("blk.39.ffn_down_shexp.weight"),
            expected["blk.39.ffn_down_shexp.weight"],
            atol=1e-6,
        )

    # Opening via shard2 directly without context manager and closing manually
    rdr2 = GGUFReader(shard2)
    np.testing.assert_allclose(
        rdr2.read_or_project_tensor_f32("blk.39.attn_q.weight"),
        expected["blk.39.attn_q.weight"],
        atol=1e-6,
    )
    rdr2.close()

    # Windows-safe: both shard handles must be closed so both can be unlinked
    shard1.unlink()
    shard2.unlink()
    assert not shard1.exists() and not shard2.exists()


def test_multishard_gguf_reader_fails_closed_on_missing_or_mismatched_shards(tmp_path: Path) -> None:
    # 1. Missing shard 2
    s1_dir = tmp_path / "missing"
    s1_dir.mkdir()
    s1, s2, _ = _build_two_shard_qwen4exp_gguf(s1_dir)
    s2.unlink()
    with pytest.raises(GGUFLoRATrainerError):
        GGUFReader(s1)

    # 2. split.count mismatch
    s2_dir = tmp_path / "bad_count"
    s2_dir.mkdir()
    p1 = s2_dir / "Bad-00001-of-00002.gguf"
    p2 = s2_dir / "Bad-00002-of-00002.gguf"
    arr = np.ones((32, 32), dtype=np.float32)
    _build_synthetic_gguf(
        p1,
        metadata={
            "general.architecture": (_GGUF_TYPE_STRING, "qwen4exp"),
            "split.no": (_GGUF_TYPE_UINT16, 0),
            "split.count": (_GGUF_TYPE_UINT16, 2),
            "split.tensors.count": (_GGUF_TYPE_INT32, 2),
        },
        tensors=[("blk.3.attn_q.weight", [32, 32], _GGML_TYPE_F32, arr.tobytes())],
    )
    _build_synthetic_gguf(
        p2,
        metadata={
            "split.no": (_GGUF_TYPE_UINT16, 1),
            "split.count": (_GGUF_TYPE_UINT16, 3),  # mismatch
            "split.tensors.count": (_GGUF_TYPE_INT32, 2),
        },
        tensors=[("blk.7.attn_q.weight", [32, 32], _GGML_TYPE_F32, arr.tobytes())],
    )
    with pytest.raises(GGUFLoRATrainerError):
        GGUFReader(p1)

    # 3. split.tensors.count mismatch
    s3_dir = tmp_path / "bad_tcount"
    s3_dir.mkdir()
    p1b = s3_dir / "BadT-00001-of-00002.gguf"
    p2b = s3_dir / "BadT-00002-of-00002.gguf"
    _build_synthetic_gguf(
        p1b,
        metadata={
            "general.architecture": (_GGUF_TYPE_STRING, "qwen4exp"),
            "split.no": (_GGUF_TYPE_UINT16, 0),
            "split.count": (_GGUF_TYPE_UINT16, 2),
            "split.tensors.count": (_GGUF_TYPE_INT32, 99),
        },
        tensors=[("blk.3.attn_q.weight", [32, 32], _GGML_TYPE_F32, arr.tobytes())],
    )
    _build_synthetic_gguf(
        p2b,
        metadata={
            "split.no": (_GGUF_TYPE_UINT16, 1),
            "split.count": (_GGUF_TYPE_UINT16, 2),
            "split.tensors.count": (_GGUF_TYPE_INT32, 99),
        },
        tensors=[("blk.7.attn_q.weight", [32, 32], _GGML_TYPE_F32, arr.tobytes())],
    )
    with pytest.raises(GGUFLoRATrainerError):
        GGUFReader(p1b)

    # 4. Single non-split filename declaring split.count > 1
    nonsplit = tmp_path / "nonsplit.gguf"
    _build_synthetic_gguf(
        nonsplit,
        metadata={
            "general.architecture": (_GGUF_TYPE_STRING, "qwen4exp"),
            "split.count": (_GGUF_TYPE_UINT16, 2),
        },
        tensors=[("blk.3.attn_q.weight", [32, 32], _GGML_TYPE_F32, arr.tobytes())],
    )
    with pytest.raises(GGUFLoRATrainerError):
        GGUFReader(nonsplit)


@pytest.mark.parametrize("arch_alias", ["qwen4exp", "qwen4_35b_a3b", "qwen4moe", "qwen35moe"])
def test_qwen4exp_aliases_select_exact_73_pairs_and_skip_forbidden(
    tmp_path: Path, arch_alias: str
) -> None:
    shard1, _, _ = _build_two_shard_qwen4exp_gguf(tmp_path / arch_alias, arch=arch_alias)
    summary = extract_model_summary_from_gguf(shard1)
    assert summary["architecture"] == arch_alias

    expected_targets: set[str] = set()
    for b_idx in range(3, 40, 4):  # 3,7,11,15,19,23,27,31,35,39 (10 blocks * 4 = 40)
        for proj in ("attn_q", "attn_k", "attn_v", "attn_output"):
            expected_targets.add(f"blk.{b_idx}.{proj}.weight")
    for b_idx in (0, *range(3, 40, 4)):  # 0 + 10 blocks = 11 blocks * 3 = 33
        for proj in ("ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"):
            expected_targets.add(f"blk.{b_idx}.{proj}.weight")

    assert len(expected_targets) == 73
    assert set(summary["target_shapes"].keys()) == expected_targets

    # Verify train + distill succeed on 2-shard qwen4exp summary
    out_lora = tmp_path / f"{arch_alias}_lora.gguf"
    res = train_lora_from_base_gguf(
        base_gguf=summary,
        train_samples=[
            "select id name from users where id order by name limit",
            "select order from users join group by id limit",
            "select name from users where order by id",
            "sql select id from users group by order",
        ],
        replay_samples=["the quick brown fox jumps over the lazy dog"],
        rank=16,
        alpha=32.0,
        steps=12,
        lr=0.08,
        output_path=out_lora,
    )
    assert res["pair_count"] == 73
    assert res["val_loss_after"] < res["val_loss_before"]


@pytest.mark.parametrize(
    "bad_tensor",
    [
        "blk.3.attn_k_indexer.weight",
        "blk.0.hc_alpha.weight",
        "blk.40.ple.proj.weight",
        "blk.40.nextn.attn_q.weight",
        "blk.40.attn_q.weight",
        "blk.40.ffn_gate_shexp.weight",
        "blk.0.ffn_down_exps.weight",
        "blk.0.router.gate.weight",
        "blk.0.ffn_gate_inp.weight",
    ],
)
def test_qwen4exp_rejects_forbidden_targets_fail_closed(tmp_path: Path, bad_tensor: str) -> None:
    a_mat = np.ones((4, 32), dtype=np.float32)
    b_mat = np.ones((32, 4), dtype=np.float32)
    with pytest.raises(GGUFLoRATrainerError):
        write_gguf_lora_adapter(
            output_path=tmp_path / "bad_qwen4.gguf",
            architecture="qwen4exp",
            alpha=16.0,
            lora_pairs={bad_tensor: (a_mat, b_mat)},
        )


def test_qwen4exp_missing_eligible_targets_raises_error(tmp_path: Path) -> None:
    arr = np.ones((32, 32), dtype=np.float32)
    only_forbidden = tmp_path / "only_forbidden_qwen4.gguf"
    _build_synthetic_gguf(
        only_forbidden,
        metadata={
            "general.architecture": (_GGUF_TYPE_STRING, "qwen4exp"),
            "qwen4exp.embedding_length": (_GGUF_TYPE_UINT32, 32),
            "qwen4exp.block_count": (_GGUF_TYPE_UINT32, 41),
        },
        tensors=[
            ("blk.40.attn_q.weight", [32, 32], _GGML_TYPE_F32, arr.tobytes()),
            ("blk.3.attn_k_indexer.weight", [32, 32], _GGML_TYPE_F32, arr.tobytes()),
            ("blk.0.ffn_down_exps.weight", [32, 32], _GGML_TYPE_F32, arr.tobytes()),
        ],
    )
    with pytest.raises(GGUFLoRATrainerError):
        extract_model_summary_from_gguf(only_forbidden)


