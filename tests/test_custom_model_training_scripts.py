"""Tests for universal dataset fetcher, custom-model training CLI, and dataset catalog docs."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

_GGUF_MAGIC = b"GGUF"
_GGUF_TYPE_UINT32 = 4
_GGUF_TYPE_STRING = 8
_GGUF_TYPE_ARRAY = 9


def _pack_str(val: str) -> bytes:
    raw = val.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _write_synthetic_gguf(
    path: Path,
    *,
    architecture: str,
    d_model: int = 32,
    n_layers: int = 2,
    extra_meta: dict[str, tuple[int, Any]] | None = None,
    split_total: int = 1,
    split_index: int = 0,
) -> Path:
    rng = np.random.default_rng(1234 + split_index)
    vocab = ["<unk>", "def", "return", "sql", "select", "from", "where", "json"]
    tokens_packed = b"".join(_pack_str(t) for t in vocab)

    metadata: list[tuple[str, int, bytes]] = [
        ("general.architecture", _GGUF_TYPE_STRING, _pack_str(architecture)),
        (f"{architecture}.embedding_length", _GGUF_TYPE_UINT32, struct.pack("<I", d_model)),
        (f"{architecture}.block_count", _GGUF_TYPE_UINT32, struct.pack("<I", n_layers)),
        (
            "tokenizer.ggml.tokens",
            _GGUF_TYPE_ARRAY,
            struct.pack("<IQ", _GGUF_TYPE_STRING, len(vocab)) + tokens_packed,
        ),
    ]
    if extra_meta:
        for k, (vt, v) in extra_meta.items():
            if vt == _GGUF_TYPE_UINT32:
                metadata.append((k, vt, struct.pack("<I", int(v))))
            elif vt == _GGUF_TYPE_STRING:
                metadata.append((k, vt, _pack_str(str(v))))

    tensors: list[tuple[str, list[int], np.ndarray]] = []
    if split_index == 0:
        emb = rng.normal(0.0, 0.1, size=(len(vocab), d_model)).astype(np.float32)
        out_w = rng.normal(0.0, 0.1, size=(len(vocab), d_model)).astype(np.float32)
        tensors.append(("token_embd.weight", [d_model, len(vocab)], emb))
        tensors.append(("output.weight", [d_model, len(vocab)], out_w))

    for blk in range(n_layers):
        if split_total > 1 and (blk % split_total) != split_index:
            continue
        if architecture in {"qwen4exp", "qwen4_35b_a3b", "qwen4moe", "qwen35moe"}:
            if blk % 4 == 3 or blk == 0:
                tensors.append(
                    (
                        f"blk.{blk}.ffn_gate_shexp.weight",
                        [d_model, d_model],
                        rng.normal(0.0, 0.05, size=(d_model, d_model)).astype(np.float32),
                    )
                )
            if blk % 4 == 3:
                tensors.append(
                    (
                        f"blk.{blk}.attn_q.weight",
                        [d_model, d_model],
                        rng.normal(0.0, 0.05, size=(d_model, d_model)).astype(np.float32),
                    )
                )
        else:
            tensors.append(
                (
                    f"blk.{blk}.attn_q.weight",
                    [d_model, d_model],
                    rng.normal(0.0, 0.05, size=(d_model, d_model)).astype(np.float32),
                )
            )
            tensors.append(
                (
                    f"blk.{blk}.attn_v.weight",
                    [d_model, d_model],
                    rng.normal(0.0, 0.05, size=(d_model, d_model)).astype(np.float32),
                )
            )

    buf = bytearray()
    buf.extend(_GGUF_MAGIC)
    buf.extend(struct.pack("<IQQ", 3, len(tensors), len(metadata)))
    for k, vt, raw_v in metadata:
        buf.extend(_pack_str(k))
        buf.extend(struct.pack("<I", vt))
        buf.extend(raw_v)

    data_chunks: list[bytes] = []
    rel_off = 0
    for t_name, dims, arr in tensors:
        pad = (-rel_off) % 32
        if pad:
            data_chunks.append(b"\x00" * pad)
            rel_off += pad
        buf.extend(_pack_str(t_name))
        buf.extend(struct.pack("<I", len(dims)))
        buf.extend(struct.pack(f"<{len(dims)}Q", *dims))
        buf.extend(struct.pack("<IQ", 0, rel_off))
        raw_t = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        data_chunks.append(raw_t)
        rel_off += len(raw_t)

    hdr_pad = (-len(buf)) % 32
    if hdr_pad:
        buf.extend(b"\x00" * hdr_pad)
    for chunk in data_chunks:
        buf.extend(chunk)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))
    return path


def _subproc_env() -> dict[str, str]:
    env = os.environ.copy()
    src_path = str(REPO_ROOT / "src")
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_path}{os.pathsep}{existing}" if existing else src_path
    return env


class TestFetchAllDatasetsCLI:
    def test_fetch_all_datasets_list_urls_basic_and_scientific_full(self, tmp_path: Path) -> None:
        script = REPO_ROOT / "scripts" / "fetch_all_datasets.py"
        assert script.is_file()

        res_basic = subprocess.run(
            [
                sys.executable,
                str(script),
                "--profile",
                "basic",
                "--list-urls",
                "--dry-run",
                "--output-root",
                str(tmp_path / "ds_basic"),
            ],
            cwd=str(REPO_ROOT),
            env=_subproc_env(),
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert res_basic.returncode == 0, res_basic.stderr
        assert "https://huggingface.co/datasets/" in res_basic.stdout
        assert "https://github.com/" in res_basic.stdout
        assert "apache-2.0" in res_basic.stdout.lower()

        res_sci = subprocess.run(
            [
                sys.executable,
                str(script),
                "--profile",
                "scientific_full",
                "--list-urls",
                "--dry-run",
                "--json",
                "--output-root",
                str(tmp_path / "ds_sci"),
            ],
            cwd=str(REPO_ROOT),
            env=_subproc_env(),
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert res_sci.returncode == 0, res_sci.stderr
        payload = json.loads(res_sci.stdout)
        assert payload["profile"] == "scientific_full"
        assert payload["total_count"] == 179  # 124 base + 36 science + 1 UltraTerminals + 18 code_polyglot
        assert payload["cc_by_nc_in_loras"] == 0
        ids = {row["id"] for row in payload["datasets"]}
        assert "harness-hub/UltraTerminals" in ids
        assert "nvidia/Nemotron-Terminal-Corpus" in ids
        for row in payload["datasets"]:
            assert row["url"].startswith("https://")
            assert row["license"]
            assert row["role"]

    def test_fetch_all_datasets_blocks_cc_by_nc_in_lora_sources(self, tmp_path: Path) -> None:
        bad_registry = tmp_path / "bad_datasets.json"
        bad_registry.write_text(
            json.dumps(
                {
                    "schema_version": "5.0.0",
                    "sources": [
                        {
                            "id": "example/nc-leak",
                            "manifest_key": "example__nc-leak",
                            "bucket": "huggingface",
                            "local_path": "datasets/huggingface/example__nc-leak",
                            "license": "cc-by-nc-4.0",
                            "role": "lora_train",
                        }
                    ],
                    "science_expansion_sources": [],
                    "gap_supplemental_sources": [],
                }
            ),
            encoding="utf-8",
        )
        res = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "fetch_all_datasets.py"),
                "--registry",
                str(bad_registry),
                "--list-urls",
                "--dry-run",
                "--output-root",
                str(tmp_path / "ds_bad"),
            ],
            cwd=str(REPO_ROOT),
            env=_subproc_env(),
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert res.returncode != 0


class TestTrainCustomModelCLI:
    @pytest.mark.parametrize(
        ("arch", "expected_family", "n_layers", "extra_meta"),
        [
            ("llama", "generic", 4, None),
            ("qwen35", "qwen35", 4, None),
            (
                "inkling2_loop",
                "inkling2_loop",
                20,
                {
                    "inkling2_loop.num_loops": (_GGUF_TYPE_UINT32, 3),
                    "inkling2_loop.loop.core_start": (_GGUF_TYPE_UINT32, 6),
                    "inkling2_loop.loop.core_end": (_GGUF_TYPE_UINT32, 18),
                },
            ),
            ("qwen4exp", "qwen4exp", 8, None),
        ],
    )
    def test_train_custom_model_dry_run_autodetects_architectures(
        self,
        tmp_path: Path,
        arch: str,
        expected_family: str,
        n_layers: int,
        extra_meta: dict[str, tuple[int, Any]] | None,
    ) -> None:
        gguf_path = _write_synthetic_gguf(
            tmp_path / f"model_{arch}.gguf",
            architecture=arch,
            n_layers=n_layers,
            extra_meta=extra_meta,
        )
        res = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "train_custom_model.py"),
                "--base-gguf",
                str(gguf_path),
                "--datasets-root",
                str(tmp_path / "datasets"),
                "--output-dir",
                str(tmp_path / f"out_{arch}"),
                "--profile",
                "scientific_full",
                "--workers",
                "4",
                "--distill-super-mini",
                "--dry-run",
            ],
            cwd=str(REPO_ROOT),
            env=_subproc_env(),
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert res.returncode == 0, res.stderr
        data = json.loads(res.stdout)
        assert data["status"] == "DRY_RUN"
        assert data["detected_architecture"] == arch
        assert data["model_family"] == expected_family
        assert data["profile"] == "scientific_full"
        assert data["distill_super_mini"] is True
        assert data["target_tensor_count"] > 0
        assert data["planned_loras"] >= 130
        assert data["planned_cartridges"] >= 257

    def test_train_custom_model_missing_gguf_fails_closed(self, tmp_path: Path) -> None:
        res = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "train_custom_model.py"),
                "--base-gguf",
                str(tmp_path / "does_not_exist.gguf"),
                "--datasets-root",
                str(tmp_path / "datasets"),
                "--output-dir",
                str(tmp_path / "out_err"),
                "--dry-run",
            ],
            cwd=str(REPO_ROOT),
            env=_subproc_env(),
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert res.returncode != 0


class TestTrainYourOwnModelDoc:
    def test_train_your_own_model_doc_contains_all_dataset_urls(self) -> None:
        doc_path = REPO_ROOT / "docs" / "en" / "TRAIN_YOUR_OWN_MODEL.md"
        assert doc_path.is_file()
        content = doc_path.read_text(encoding="utf-8")
        assert "scripts/fetch_all_datasets.py" in content
        assert "scripts/train_custom_model.py" in content
        assert "https://huggingface.co/datasets/harness-hub/UltraTerminals" in content
        assert "https://huggingface.co/datasets/nvidia/Nemotron-Terminal-Corpus" in content

        reg = json.loads((REPO_ROOT / "configs" / "commercial_datasets_v5.json").read_text(encoding="utf-8"))
        for entry in reg["sources"] + reg["science_expansion_sources"]:
            assert entry["id"] in content, f"Dataset {entry['id']} missing from TRAIN_YOUR_OWN_MODEL.md"
