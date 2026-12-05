"""RED-to-GREEN tests for UltraTerminals commercial-clean extractor, LoRA trainer & QR-SVD re-distillation (AD-13 / AD-14 / M1 / M2)."""

from __future__ import annotations

import json
import math
import os
import struct
import subprocess
import sys
import tarfile
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cartridge_forge.gguf_lora_trainer import (
    GGUFReader,
    GGUFLoRATrainerError,
    write_gguf_lora_adapter,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASETS_CFG = REPO_ROOT / "configs" / "commercial_datasets_v5.json"

_GGUF_MAGIC = b"GGUF"
_GGUF_TYPE_UINT32 = 4
_GGUF_TYPE_STRING = 8
_GGUF_TYPE_ARRAY = 9
_GGML_TYPE_F32 = 0


def _pack_gguf_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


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
        if vtype == _GGUF_TYPE_UINT32:
            buf.extend(struct.pack("<I", int(val)))
        elif vtype == _GGUF_TYPE_STRING:
            buf.extend(_pack_gguf_str(str(val)))
        elif vtype == _GGUF_TYPE_ARRAY:
            elem_type, items = val
            buf.extend(struct.pack("<IQ", elem_type, len(items)))
            for item in items:
                buf.extend(_pack_gguf_str(str(item)))
        else:
            raise ValueError(f"Unsupported vtype: {vtype}")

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
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))
    return path


def _make_mini_vocab(vocab_size: int = 64) -> list[str]:
    base_words = [
        "<pad>", "<bos>", "<eos>", " ", "bash", "docker", "chmod", "grep",
        "find", "sed", "awk", "curl", "python", "pytest", "git", "diff",
        "patch", "ls", "cat", "echo", "mkdir", "rm", "cp", "mv",
        "#!/bin/bash", "set", "-e", "harbor", "terminal", "exit", "status", "ok",
    ]
    vocab = list(base_words)
    while len(vocab) < vocab_size:
        vocab.append(f"tok_{len(vocab)}")
    return vocab[:vocab_size]


def _write_tar_gz(path: Path, files: dict[str, bytes]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as tf:
        for member_name, payload in files.items():
            ti = tarfile.TarInfo(name=member_name)
            ti.size = len(payload)
            tf.addfile(ti, BytesIO(payload))
    return path


def _make_ultraterminals_dataset(root: Path, rows: list[dict[str, Any]], bundles: dict[str, dict[str, bytes]]) -> Path:
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = data_dir / "tasks.jsonl"
    jsonl_path.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n",
        encoding="utf-8",
    )
    bundles_dir = root / "bundles"
    bundles_dir.mkdir(parents=True, exist_ok=True)
    for b_name, files in bundles.items():
        _write_tar_gz(bundles_dir / b_name, files)
    return root


def test_commercial_datasets_v5_registers_ultraterminals_under_gap_supplemental() -> None:
    cfg = json.loads(DATASETS_CFG.read_text(encoding="utf-8"))
    assert len(cfg["sources"]) == 124
    assert cfg["summary"]["total_sources"] == 124

    gap = cfg["gap_supplemental_sources"]
    matches = [entry for entry in gap if entry.get("id") == "harness-hub/UltraTerminals"]
    assert len(matches) == 1
    ut = matches[0]
    assert ut["manifest_key"] == "harness-hub__UltraTerminals"
    assert ut["license"] == "apache-2.0"
    assert ut["role"] == "lora_train"
    assert ut["lora_families"] == [3]


def test_extract_ultraterminals_training_corpus_filters_and_untars(tmp_path: Path) -> None:
    from cartridge_forge.ultraterminals_adapter import extract_ultraterminals_training_corpus

    clean_licenses = ["Apache-2.0", "MIT", "BSD-3-Clause", "ISC", "CC-BY-4.0", "0BSD", "Unlicense"]
    rows: list[dict[str, Any]] = []
    bundles: dict[str, dict[str, bytes]] = {}

    for idx, lic in enumerate(clean_licenses):
        tid = f"ut_clean_{idx}"
        rows.append(
            {
                "task_id": tid,
                "instruction": f"bash docker grep find terminal patch fix task {idx}",
                "bundle_path": f"bundles/{tid}.tar.gz",
                "training_admissible": True,
                "usage": "train",
                "source_license": lic,
            }
        )
        bundles[f"{tid}.tar.gz"] = {
            f"{tid}/solution/solve.sh": f"#!/bin/bash\nset -e\necho ok_{idx}\n".encode("utf-8"),
        }

    bad_specs = [
        ("bad_not_admissible", False, "train", "Apache-2.0"),
        ("bad_quarantine", True, "quarantine_only", "Apache-2.0"),
        ("bad_nc", True, "train", "CC-BY-NC-4.0"),
        ("bad_nc_sa", True, "train", "CC-BY-NC-SA-4.0"),
        ("bad_gpl", True, "train", "GPL-3.0"),
        ("bad_agpl", True, "train", "AGPL-3.0"),
        ("bad_lgpl", True, "train", "LGPL-2.1"),
        ("bad_sspl", True, "train", "SSPL-1.0"),
        ("bad_empty_lic", True, "train", ""),
        ("bad_missing_lic", True, "train", None),
    ]
    for tid, adm, usage, lic in bad_specs:
        row: dict[str, Any] = {
            "task_id": tid,
            "instruction": f"should be rejected {tid}",
            "bundle_path": f"bundles/{tid}.tar.gz",
            "training_admissible": adm,
            "usage": usage,
        }
        if lic is not None:
            row["source_license"] = lic
        rows.append(row)
        bundles[f"{tid}.tar.gz"] = {
            "solution/solve.sh": f"#!/bin/bash\necho forbidden_{tid}\n".encode("utf-8"),
        }

    ds_dir = _make_ultraterminals_dataset(tmp_path / "ut_ds", rows, bundles)
    res = extract_ultraterminals_training_corpus(ds_dir)

    assert res["admissible_count"] == 7
    assert res["total_rows"] == 17
    assert res["rejected_count"] == 10
    assert res["nc_count"] == 0
    assert len(res["samples"]) == 7
    assert len(res["train_texts"]) == 7
    extracted_ids = {s["task_id"] for s in res["samples"]}
    assert extracted_ids == {f"ut_clean_{i}" for i in range(7)}
    for s in res["samples"]:
        assert "echo ok_" in s["solution"]
        assert "bash docker grep" in s["instruction"]
        assert "forbidden_" not in s["text"]


@pytest.mark.parametrize(
    "evil_member",
    ["../escape.sh", "../../etc/passwd", "/etc/shadow"],
)
def test_extract_ultraterminals_rejects_path_traversal(tmp_path: Path, evil_member: str) -> None:
    from cartridge_forge.ultraterminals_adapter import extract_ultraterminals_training_corpus

    ds_dir = _make_ultraterminals_dataset(
        tmp_path / "ut_traversal",
        rows=[
            {
                "task_id": "ut_evil",
                "instruction": "fix permissions",
                "bundle_path": "bundles/evil.tar.gz",
                "training_admissible": True,
                "usage": "train",
                "source_license": "MIT",
            }
        ],
        bundles={
            "evil.tar.gz": {
                evil_member: b"#!/bin/bash\nid\n",
                "solution/solve.sh": b"#!/bin/bash\necho ok\n",
            }
        },
    )
    with pytest.raises(ValueError, match="Unsafe|traversal|absolute"):
        extract_ultraterminals_training_corpus(ds_dir)


def test_extract_ultraterminals_rejects_empty_corpus(tmp_path: Path) -> None:
    from cartridge_forge.ultraterminals_adapter import extract_ultraterminals_training_corpus

    ds_dir = _make_ultraterminals_dataset(
        tmp_path / "ut_empty",
        rows=[
            {
                "task_id": "only_nc",
                "instruction": "bash task",
                "bundle_path": "bundles/only_nc.tar.gz",
                "training_admissible": True,
                "usage": "train",
                "source_license": "CC-BY-NC-4.0",
            },
            {
                "task_id": "only_gpl",
                "instruction": "docker task",
                "bundle_path": "bundles/only_gpl.tar.gz",
                "training_admissible": True,
                "usage": "train",
                "source_license": "GPL-3.0",
            },
            {
                "task_id": "only_quarantine",
                "instruction": "eval task",
                "bundle_path": "bundles/only_quarantine.tar.gz",
                "training_admissible": True,
                "usage": "quarantine_only",
                "source_license": "Apache-2.0",
            },
        ],
        bundles={
            "only_nc.tar.gz": {"solution/solve.sh": b"#!/bin/bash\necho 1\n"},
            "only_gpl.tar.gz": {"solution/solve.sh": b"#!/bin/bash\necho 2\n"},
            "only_quarantine.tar.gz": {"solution/solve.sh": b"#!/bin/bash\necho 3\n"},
        },
    )
    with pytest.raises(ValueError, match="empty"):
        extract_ultraterminals_training_corpus(ds_dir)


def _make_mini_base_models(tmp_path: Path, d_model: int = 48) -> tuple[Path, Path]:
    rng = np.random.default_rng(123)
    tokens = _make_mini_vocab(64)
    embd = rng.normal(0.0, 0.2, size=(64, d_model)).astype(np.float32)
    head = rng.normal(0.0, 0.2, size=(64, d_model)).astype(np.float32)

    qwen_tensors = [
        ("token_embd.weight", [d_model, 64], _GGML_TYPE_F32, embd.astype("<f4").tobytes()),
        ("output.weight", [d_model, 64], _GGML_TYPE_F32, head.astype("<f4").tobytes()),
    ]
    ink_tensors = list(qwen_tensors)

    for blk_idx in (0, 6, 17, 18, 23):
        wq = rng.normal(0.0, 0.1, size=(d_model, d_model)).astype(np.float32)
        wo = rng.normal(0.0, 0.1, size=(d_model, d_model)).astype(np.float32)
        qwen_tensors.append((f"blk.{blk_idx}.attn_q.weight", [d_model, d_model], _GGML_TYPE_F32, wq.astype("<f4").tobytes()))
        qwen_tensors.append((f"blk.{blk_idx}.attn_output.weight", [d_model, d_model], _GGML_TYPE_F32, wo.astype("<f4").tobytes()))
        ink_tensors.append((f"blk.{blk_idx}.attn_q.weight", [d_model, d_model], _GGML_TYPE_F32, wq.astype("<f4").tobytes()))
        ink_tensors.append((f"blk.{blk_idx}.attn_output.weight", [d_model, d_model], _GGML_TYPE_F32, wo.astype("<f4").tobytes()))

    qwen_path = _build_synthetic_gguf(
        tmp_path / "base_qwen35.gguf",
        metadata={
            "general.architecture": (_GGUF_TYPE_STRING, "qwen35"),
            "qwen35.embedding_length": (_GGUF_TYPE_UINT32, d_model),
            "qwen35.block_count": (_GGUF_TYPE_UINT32, 24),
            "tokenizer.ggml.tokens": (_GGUF_TYPE_ARRAY, (_GGUF_TYPE_STRING, tokens)),
        },
        tensors=qwen_tensors,
    )
    ink_path = _build_synthetic_gguf(
        tmp_path / "base_inkling2_loop.gguf",
        metadata={
            "general.architecture": (_GGUF_TYPE_STRING, "inkling2_loop"),
            "inkling2_loop.embedding_length": (_GGUF_TYPE_UINT32, d_model),
            "inkling2_loop.block_count": (_GGUF_TYPE_UINT32, 24),
            "inkling2_loop.loop.count": (_GGUF_TYPE_UINT32, 3),
            "inkling2_loop.loop.start": (_GGUF_TYPE_UINT32, 6),
            "inkling2_loop.loop.end": (_GGUF_TYPE_UINT32, 18),
            "tokenizer.ggml.tokens": (_GGUF_TYPE_ARRAY, (_GGUF_TYPE_STRING, tokens)),
        },
        tensors=ink_tensors,
    )
    return qwen_path, ink_path


def _low_rank_lora_pairs(
    rng: np.random.Generator,
    tensor_names: list[str],
    d_model: int,
    declared_rank: int,
    true_rank: int,
    loop_scale_blocks: set[int] | None = None,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for t_name in tensor_names:
        b_core = rng.normal(0.0, 0.3, size=(d_model, true_rank))
        m_b = rng.normal(0.0, 0.3, size=(true_rank, declared_rank))
        m_a = rng.normal(0.0, 0.3, size=(declared_rank, true_rank))
        a_core = rng.normal(0.0, 0.3, size=(true_rank, d_model))
        a_mat = (m_a @ a_core).astype(np.float32)
        b_mat = (b_core @ m_b).astype(np.float32)
        if loop_scale_blocks is not None:
            blk = int(t_name.split(".")[1])
            if blk in loop_scale_blocks:
                b_mat = (b_mat / 3.0).astype(np.float32)
        pairs[t_name] = (a_mat, b_mat)
    return pairs


def _setup_swarm_workspace(tmp_path: Path, d_model: int = 48, full_rank_noise: bool = False) -> dict[str, Any]:
    from cartridge_forge.ultraterminals_adapter import DEFAULT_INKLING_SPECIALIST_IDS

    qwen_base, ink_base = _make_mini_base_models(tmp_path, d_model=d_model)
    target_names = [
        f"blk.{blk}.{proj}.weight"
        for blk in (0, 6, 17, 18, 23)
        for proj in ("attn_q", "attn_output")
    ]

    swarm_dir = tmp_path / "swarm"
    (swarm_dir / "loras_qwen35").mkdir(parents=True, exist_ok=True)
    (swarm_dir / "loras_inkling2").mkdir(parents=True, exist_ok=True)
    (swarm_dir / "super_mini_adapters").mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(777)
    qwen_super_src = tmp_path / "Qwen3.8-27B-super-adapter-lora-F16.gguf"
    if full_rank_noise:
        # High-entropy rank-32 matrices where top-24 captures < 80% Frobenius energy
        q_pairs = {
            t: (
                np.linalg.qr(rng.normal(size=(d_model, 36)))[0][:, :36].T.astype(np.float32),
                np.linalg.qr(rng.normal(size=(d_model, 36)))[0][:, :36].astype(np.float32),
            )
            for t in target_names
        }
        write_gguf_lora_adapter(qwen_super_src, architecture="qwen35", alpha=72.0, lora_pairs=q_pairs)
    else:
        q_pairs = _low_rank_lora_pairs(rng, target_names, d_model, declared_rank=32, true_rank=8)
        write_gguf_lora_adapter(qwen_super_src, architecture="qwen35", alpha=64.0, lora_pairs=q_pairs)

    spec_paths: list[Path] = []
    for idx, lid in enumerate(DEFAULT_INKLING_SPECIALIST_IDS):
        sp = swarm_dir / "loras_inkling2" / f"{lid}.gguf"
        if full_rank_noise:
            i_pairs = {
                t: (
                    np.linalg.qr(rng.normal(size=(d_model, 16)))[0][:, :16].T.astype(np.float32),
                    np.linalg.qr(rng.normal(size=(d_model, 16)))[0][:, :16].astype(np.float32),
                )
                for t in target_names
            }
        else:
            i_pairs = _low_rank_lora_pairs(
                rng,
                target_names,
                d_model,
                declared_rank=16,
                true_rank=3,
                loop_scale_blocks={6, 17},
            )
        write_gguf_lora_adapter(sp, architecture="inkling2_loop", alpha=32.0, lora_pairs=i_pairs)
        spec_paths.append(sp)

    # Pre-seed 124 LoRA entries in swarm_index.json
    loras = [{"id": f"lora-base-{i:03d}", "family_id": 1, "family": "base", "rank": 16, "qwen35": {}, "inkling2": {}, "licenses": ["apache-2.0"]} for i in range(124)]
    swarm_index_path = swarm_dir / "swarm_index.json"
    swarm_index_path.write_text(
        json.dumps(
            {
                "schema_version": "5.0.0",
                "commercial_only": True,
                "loras": loras,
                "cartridges": [],
                "super_mini_adapters": {
                    "qwen35": "super_mini_adapters/lora-super-mini-qwen35.gguf",
                    "inkling2": "super_mini_adapters/lora-super-mini-inkling2.gguf",
                },
                "summary": {
                    "qwen35_loras_trained": 124,
                    "inkling2_loras_trained": 124,
                    "cc_by_nc_in_loras": 0,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Seed placeholder super-mini files to verify atomic non-overwrite on failure
    (swarm_dir / "super_mini_adapters" / "lora-super-mini-qwen35.gguf").write_bytes(b"SENTINEL_QWEN")
    (swarm_dir / "super_mini_adapters" / "lora-super-mini-inkling2.gguf").write_bytes(b"SENTINEL_INK")

    # Build UltraTerminals corpus
    rows = []
    bundles = {}
    for i in range(6):
        tid = f"ut_{i:02d}"
        rows.append(
            {
                "task_id": tid,
                "instruction": f"bash docker grep find sed patch fix terminal task {i}",
                "bundle_path": f"bundles/{tid}.tar.gz",
                "training_admissible": True,
                "usage": "train",
                "source_license": "Apache-2.0" if i % 2 == 0 else "MIT",
            }
        )
        bundles[f"{tid}.tar.gz"] = {
            "solution/solve.sh": f"#!/bin/bash\nset -e\npytest && echo ok_{i}\n".encode("utf-8"),
        }
    ds_dir = _make_ultraterminals_dataset(tmp_path / "ut_ds", rows, bundles)

    replay = [
        "bash ls cat echo python ok",
        "docker find grep sed patch ok",
    ]
    return {
        "ds_dir": ds_dir,
        "swarm_dir": swarm_dir,
        "swarm_index_path": swarm_index_path,
        "qwen_base": qwen_base,
        "ink_base": ink_base,
        "qwen_super_src": qwen_super_src,
        "spec_paths": spec_paths,
        "replay": replay,
    }


def test_train_ultraterminals_lora_and_redistill_happy_path(tmp_path: Path) -> None:
    from cartridge_forge.ultraterminals_adapter import (
        ULTRATERMINALS_FAMILY,
        ULTRATERMINALS_LORA_ID,
        train_ultraterminals_lora_and_redistill,
    )

    ws = _setup_swarm_workspace(tmp_path, d_model=48, full_rank_noise=False)
    receipt = train_ultraterminals_lora_and_redistill(
        dataset_dir=ws["ds_dir"],
        swarm_dir=ws["swarm_dir"],
        qwen_base_gguf=ws["qwen_base"],
        inkling_base_gguf=ws["ink_base"],
        qwen_super_adapter_gguf=ws["qwen_super_src"],
        inkling_specialist_paths=ws["spec_paths"],
        replay_samples=ws["replay"],
        rank=16,
        alpha=32.0,
        steps=16,
    )

    assert receipt["status"] == "PASS"
    assert receipt["lora_id"] == ULTRATERMINALS_LORA_ID
    assert receipt["qwen35_train"]["val_loss_after"] < receipt["qwen35_train"]["val_loss_before"]
    assert receipt["inkling2_train"]["val_loss_after"] < receipt["inkling2_train"]["val_loss_before"]
    assert "blk.6.attn_q.weight" in receipt["inkling2_train"]["scaled_loop_tensors"]
    assert "blk.17.attn_output.weight" in receipt["inkling2_train"]["scaled_loop_tensors"]
    assert "blk.0.attn_q.weight" not in receipt["inkling2_train"]["scaled_loop_tensors"]
    assert "blk.18.attn_q.weight" not in receipt["inkling2_train"]["scaled_loop_tensors"]

    assert receipt["qwen35_super_mini"]["target_rank"] == 24
    assert receipt["qwen35_super_mini"]["mean_energy_retained"] >= 0.85
    assert receipt["inkling2_super_mini"]["target_rank"] == 24
    assert receipt["inkling2_super_mini"]["mean_energy_retained"] >= 0.80

    qwen_ut_gguf = ws["swarm_dir"] / "loras_qwen35" / f"{ULTRATERMINALS_LORA_ID}.gguf"
    ink_ut_gguf = ws["swarm_dir"] / "loras_inkling2" / f"{ULTRATERMINALS_LORA_ID}.gguf"
    qwen_sm_gguf = ws["swarm_dir"] / "super_mini_adapters" / "lora-super-mini-qwen35.gguf"
    ink_sm_gguf = ws["swarm_dir"] / "super_mini_adapters" / "lora-super-mini-inkling2.gguf"
    for p in (qwen_ut_gguf, ink_ut_gguf, qwen_sm_gguf, ink_sm_gguf):
        assert p.is_file()
        with GGUFReader(p) as rdr:
            assert rdr.metadata["general.type"] == "adapter"

    with GGUFReader(ink_sm_gguf) as rdr:
        assert rdr.architecture == "inkling2_loop"
        assert math.isclose(float(rdr.metadata["adapter.lora.alpha"]), 48.0, rel_tol=1e-6)
        a0 = rdr.read_or_project_tensor_f32("blk.0.attn_q.weight.lora_a")
        b0 = rdr.read_or_project_tensor_f32("blk.0.attn_q.weight.lora_b")
        a6 = rdr.read_or_project_tensor_f32("blk.6.attn_q.weight.lora_a")
        b6 = rdr.read_or_project_tensor_f32("blk.6.attn_q.weight.lora_b")
        d0 = float(np.linalg.norm(b0 @ a0))
        d6 = float(np.linalg.norm(b6 @ a6))
        # blk.6 delta is ~1/3-scaled (not 1.0 unscaled and not 1/9 double-scaled)
        assert 0.15 * d0 < d6 < 0.55 * d0

    updated_idx = json.loads(ws["swarm_index_path"].read_text(encoding="utf-8"))
    assert len(updated_idx["loras"]) == 125
    assert updated_idx["summary"]["qwen35_loras_trained"] == 125
    assert updated_idx["summary"]["inkling2_loras_trained"] == 125
    assert updated_idx["summary"]["cc_by_nc_in_loras"] == 0
    last = updated_idx["loras"][-1]
    assert last["id"] == ULTRATERMINALS_LORA_ID
    assert last["family"] == ULTRATERMINALS_FAMILY
    assert "apache-2.0" in last["licenses"]
    assert "mit" in last["licenses"]


def test_train_ultraterminals_rejects_bad_spectral_energy_and_bad_replay(tmp_path: Path) -> None:
    from cartridge_forge.ultraterminals_adapter import train_ultraterminals_lora_and_redistill

    ws = _setup_swarm_workspace(tmp_path / "bad_energy", d_model=48, full_rank_noise=True)
    with pytest.raises(GGUFLoRATrainerError, match="spectral energy|energy"):
        train_ultraterminals_lora_and_redistill(
            dataset_dir=ws["ds_dir"],
            swarm_dir=ws["swarm_dir"],
            qwen_base_gguf=ws["qwen_base"],
            inkling_base_gguf=ws["ink_base"],
            qwen_super_adapter_gguf=ws["qwen_super_src"],
            inkling_specialist_paths=ws["spec_paths"],
            replay_samples=ws["replay"],
            steps=8,
        )
    # Existing super-mini files and 124-entry index must remain untouched on failure
    assert (ws["swarm_dir"] / "super_mini_adapters" / "lora-super-mini-qwen35.gguf").read_bytes() == b"SENTINEL_QWEN"
    assert len(json.loads(ws["swarm_index_path"].read_text(encoding="utf-8"))["loras"]) == 124

    # Insufficient replay (< 15% of 6 -> 0 samples) must fail closed
    ws_rep = _setup_swarm_workspace(tmp_path / "bad_replay", d_model=48, full_rank_noise=False)
    with pytest.raises(GGUFLoRATrainerError, match="(?i)replay"):
        train_ultraterminals_lora_and_redistill(
            dataset_dir=ws_rep["ds_dir"],
            swarm_dir=ws_rep["swarm_dir"],
            qwen_base_gguf=ws_rep["qwen_base"],
            inkling_base_gguf=ws_rep["ink_base"],
            qwen_super_adapter_gguf=ws_rep["qwen_super_src"],
            inkling_specialist_paths=ws_rep["spec_paths"],
            replay_samples=[],
            steps=8,
        )


def test_ultraterminals_cli_entrypoint(tmp_path: Path) -> None:
    ds_dir = _make_ultraterminals_dataset(
        tmp_path / "cli_ut",
        rows=[
            {
                "task_id": "cli_01",
                "instruction": "inspect docker logs",
                "bundle_path": "bundles/cli_01.tar.gz",
                "training_admissible": True,
                "usage": "train",
                "source_license": "Apache-2.0",
            },
            {
                "task_id": "cli_02_nc",
                "instruction": "nc skip",
                "bundle_path": "bundles/cli_02_nc.tar.gz",
                "training_admissible": True,
                "usage": "train",
                "source_license": "CC-BY-NC-4.0",
            },
        ],
        bundles={
            "cli_01.tar.gz": {"solution/solve.sh": b"#!/bin/bash\ndocker logs app\n"},
            "cli_02_nc.tar.gz": {"solution/solve.sh": b"#!/bin/bash\necho bad\n"},
        },
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "cartridge_forge.ultraterminals_adapter",
            "extract",
            "--dataset-dir",
            ds_dir.as_posix(),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["admissible_count"] == 1
    assert payload["nc_count"] == 0
    assert payload["licenses"] == ["apache-2.0"]


def test_train_ultraterminals_qwen4_only_and_redistill_preserves_existing_models(
    tmp_path: Path,
) -> None:
    from cartridge_forge.ultraterminals_adapter import (
        ULTRATERMINALS_LORA_ID,
        train_ultraterminals_lora_and_redistill,
    )
    from tests.test_gguf_lora_trainer import _build_two_shard_qwen4exp_gguf

    d_model = 64
    shard1, _, _ = _build_two_shard_qwen4exp_gguf(
        tmp_path / "qwen4_model", d_model=d_model, arch="qwen4_35b_a3b"
    )
    swarm_dir = tmp_path / "swarm"
    (swarm_dir / "loras_qwen4_35b_a3b").mkdir(parents=True, exist_ok=True)
    (swarm_dir / "super_mini_adapters").mkdir(parents=True, exist_ok=True)

    # Build a synthetic low-rank baseline Qwen4 Super-Mini (r=24) using 73 eligible pairs
    from cartridge_forge.gguf_lora_trainer import extract_model_summary_from_gguf

    summary = extract_model_summary_from_gguf(shard1)
    rng = np.random.default_rng(909)
    q4_pairs = _low_rank_lora_pairs(
        rng,
        sorted(summary["target_shapes"].keys()),
        d_model,
        declared_rank=24,
        true_rank=6,
    )
    q4_super_src = tmp_path / "baseline_qwen4_super_mini.gguf"
    write_gguf_lora_adapter(
        q4_super_src, architecture="qwen4_35b_a3b", alpha=48.0, lora_pairs=q4_pairs
    )

    loras = [
        {
            "id": f"lora-base-{i:03d}",
            "family_id": 1,
            "family": "base",
            "rank": 16,
            "qwen35": {},
            "inkling2": {},
            "qwen4_35b_a3b": {},
            "licenses": ["apache-2.0"],
        }
        for i in range(124)
    ]
    swarm_index_path = swarm_dir / "swarm_index.json"
    swarm_index_path.write_text(
        json.dumps(
            {
                "schema_version": "5.0.0",
                "commercial_only": True,
                "loras": loras,
                "cartridges": [],
                "super_mini_adapters": {
                    "qwen35": "super_mini_adapters/lora-super-mini-qwen35.gguf",
                    "inkling2": "super_mini_adapters/lora-super-mini-inkling2.gguf",
                    "qwen4_35b_a3b": "super_mini_adapters/lora-super-mini-qwen4-35b-a3b.gguf",
                },
                "summary": {
                    "qwen35_loras_trained": 124,
                    "inkling2_loras_trained": 124,
                    "qwen4_35b_a3b_loras_trained": 124,
                    "cc_by_nc_in_loras": 0,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    rows = [
        {
            "task_id": f"ut_{i:02d}",
            "instruction": f"bash docker grep find sed patch fix terminal task {i}",
            "bundle_path": f"bundles/ut_{i:02d}.tar.gz",
            "training_admissible": True,
            "usage": "train",
            "source_license": "Apache-2.0",
        }
        for i in range(6)
    ]
    bundles = {
        f"ut_{i:02d}.tar.gz": {
            "solution/solve.sh": f"#!/bin/bash\nset -e\npytest && echo ok_{i}\n".encode("utf-8")
        }
        for i in range(6)
    }
    ds_dir = _make_ultraterminals_dataset(tmp_path / "ut_ds", rows, bundles)
    replay = ["bash ls cat echo python ok", "docker find grep sed patch ok"]

    receipt = train_ultraterminals_lora_and_redistill(
        dataset_dir=ds_dir,
        swarm_dir=swarm_dir,
        qwen4_base_gguf=shard1,
        qwen4_super_adapter_gguf=q4_super_src,
        replay_samples=replay,
        rank=16,
        alpha=32.0,
        steps=12,
        qwen4_min_energy=0.80,
    )
    assert receipt["status"] == "PASS"
    assert receipt["qwen4_35b_a3b_train"]["val_loss_after"] < receipt["qwen4_35b_a3b_train"]["val_loss_before"]
    assert receipt["qwen4_35b_a3b_super_mini"]["target_rank"] == 24
    assert receipt["qwen4_35b_a3b_super_mini"]["mean_energy_retained"] >= 0.80

    q4_ut_gguf = swarm_dir / "loras_qwen4_35b_a3b" / f"{ULTRATERMINALS_LORA_ID}.gguf"
    q4_sm_gguf = swarm_dir / "super_mini_adapters" / "lora-super-mini-qwen4-35b-a3b.gguf"
    assert q4_ut_gguf.is_file()
    assert q4_sm_gguf.is_file()

    updated_idx = json.loads(swarm_index_path.read_text(encoding="utf-8"))
    assert len(updated_idx["loras"]) == 125
    assert updated_idx["summary"]["qwen4_35b_a3b_loras_trained"] == 125
    assert updated_idx["super_mini_adapters"]["qwen35"] == "super_mini_adapters/lora-super-mini-qwen35.gguf"
    assert updated_idx["super_mini_adapters"]["inkling2"] == "super_mini_adapters/lora-super-mini-inkling2.gguf"
    assert updated_idx["super_mini_adapters"]["qwen4_35b_a3b"] == "super_mini_adapters/lora-super-mini-qwen4-35b-a3b.gguf"

    # Negative: low spectral energy (< 0.80) fails closed without overwriting sentinel
    bad_sm_src = tmp_path / "bad_q4_sm.gguf"
    bad_pairs = {
        t: (
            np.linalg.qr(rng.normal(size=(d_model, 36)))[0][:, :36].T.astype(np.float32),
            np.linalg.qr(rng.normal(size=(d_model, 36)))[0][:, :36].astype(np.float32),
        )
        for t in sorted(summary["target_shapes"].keys())
    }
    write_gguf_lora_adapter(bad_sm_src, architecture="qwen4_35b_a3b", alpha=72.0, lora_pairs=bad_pairs)
    q4_sm_gguf.write_bytes(b"SENTINEL_Q4")
    with pytest.raises(GGUFLoRATrainerError, match="spectral energy|energy"):
        train_ultraterminals_lora_and_redistill(
            dataset_dir=ds_dir,
            swarm_dir=swarm_dir,
            qwen4_base_gguf=shard1,
            qwen4_super_adapter_gguf=bad_sm_src,
            replay_samples=replay,
            steps=6,
            qwen4_min_energy=0.80,
        )
    assert q4_sm_gguf.read_bytes() == b"SENTINEL_Q4"
