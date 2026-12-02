"""Tests for AD-6 / AD-8 / M2: Swarm Trainer (MeMo QA + KVTC + LoRA) and CLI."""

from __future__ import annotations

import gzip
import json
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from cartridge_forge import cli
from cartridge_forge.swarm_gateway import SwarmGateway
from cartridge_forge.swarm_trainer import (
    build_memo_anchor_summary,
    distill_single_cartridge,
    load_dataset_records,
    load_swarm_gateway_from_index,
    synthesize_memo_reflection_qa,
    train_all_swarm,
)
from cartridge_forge.gguf_lora_trainer import GGUFReader
from cartridge_forge.trajectory_ir import SwarmPartitionOrBenchmarkError
from tests.test_gguf_lora_trainer import (
    _build_mini_inkling2_gguf,
    _build_mini_qwen35_gguf,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_DATASETS_JSON = REPO_ROOT / "configs" / "commercial_datasets_v5.json"


def _write_mini_datasets_tree(root: Path) -> Path:
    """Populate a compact multi-format datasets tree covering shards, parquet, docs, and NC/eval."""
    # 1. huggingface_shards .jsonl.gz
    shards_dir = root / "huggingface_shards"
    shards_dir.mkdir(parents=True, exist_ok=True)
    shard_rows = [
        {"prompt": "Select users order by id", "response": "SELECT id, name FROM users ORDER BY id LIMIT 10;"},
        {"text": "async def fetch_data(): return await client.get('/items')"},
        {"instruction": "Verify CVE-2024-41110 patch", "output": "Upgrade docker engine to 27.1.1 and enforce ASVS-4.0."},
        {"messages": [{"role": "user", "content": "Check SunSpec 40071"}, {"role": "assistant", "content": "Register 40071 holds AC power in W."}]},
    ]
    with gzip.open(shards_dir / "Muennighoff__natural-instructions.jsonl.gz", "wt", encoding="utf-8") as gz:
        for row in shard_rows:
            gz.write(json.dumps(row) + "\n")

    # 2. huggingface raw parquet + jsonl + csv + txt
    tulu_dir = root / "huggingface" / "allenai__tulu-3-sft-mixture"
    tulu_dir.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "prompt": [
                "Write a Python pytest for async handler",
                "Explain § 42 of Czech Civil Code 89/2012 Sb.",
                "Configure light.turn_on in automations.yaml",
                "Query postgres table users where id = 5",
            ],
            "response": [
                "def test_async_handler(): assert True",
                "Section § 42 defines legal capacity and statutory limits.",
                "Use service light.turn_on with entity_id light.kitchen.",
                "SELECT id, name FROM users WHERE id = 5;",
            ],
        }
    )
    pq.write_table(table, tulu_dir / "train-00000.parquet")

    orca_dir = root / "huggingface" / "Open-Orca__SlimOrca-Dedup"
    orca_dir.mkdir(parents=True, exist_ok=True)
    (orca_dir / "data.jsonl").write_text(
        "\n".join(
            json.dumps({"text": f"Select id from users limit {i + 1} with python rust async"})
            for i in range(6)
        )
        + "\n",
        encoding="utf-8",
    )

    dolly_dir = root / "huggingface" / "databricks__databricks-dolly-15k"
    dolly_dir.mkdir(parents=True, exist_ok=True)
    (dolly_dir / "dolly.csv").write_text(
        "instruction,response\n"
        "Summarize python async,Use async def and await for non-blocking I/O.\n"
        "Explain rust borrow checker,Rust enforces ownership rules at compile time.\n",
        encoding="utf-8",
    )

    # 3. github_schemas (YAML + JSON)
    ha_dir = root / "github_schemas" / "home-assistant__core-services"
    ha_dir.mkdir(parents=True, exist_ok=True)
    (ha_dir / "services.yaml").write_text(
        "turn_on:\n"
        "  description: Turn on light.turn_on target entity.\n"
        "  fields:\n"
        "    brightness_pct:\n"
        "      example: 80\n"
        "    transition:\n"
        "      example: 2\n",
        encoding="utf-8",
    )
    (ha_dir / "schema.json").write_text(
        json.dumps({"service": "light.turn_on", "domain": "light", "port": 8123}),
        encoding="utf-8",
    )

    # 4. ml_docs (RST + MD)
    np_dir = root / "ml_docs" / "numpy"
    np_dir.mkdir(parents=True, exist_ok=True)
    (np_dir / "linalg.rst").write_text(
        "Linear Algebra (numpy.linalg)\n"
        "=============================\n\n"
        "Use numpy.linalg.svd(a, full_matrices=False) for AVX1-safe SVD decomposition.\n",
        encoding="utf-8",
    )

    # 5. tech_docs (MD commercial + NC homelab)
    vllm_dir = root / "tech_docs" / "vllm"
    vllm_dir.mkdir(parents=True, exist_ok=True)
    (vllm_dir / "apc.md").write_text(
        "# Automatic Prefix Caching\n\n"
        "APC caches prefix blocks when prompt_embeds stays anchored at first_user_idx.\n",
        encoding="utf-8",
    )

    esphome_nc_dir = root / "tech_docs" / "esphome-docs"
    esphome_nc_dir.mkdir(parents=True, exist_ok=True)
    (esphome_nc_dir / "modbus.md").write_text(
        "# ESPHome Modbus Controller\n\n"
        "Read SunSpec register 40071 and publish to light.turn_on MQTT topic.\n",
        encoding="utf-8",
    )

    # 6. Czech law parquet/jsonl for pillar 1
    law_dir = root / "huggingface" / "endomorphosis__ipfs_czechia_laws"
    law_dir.mkdir(parents=True, exist_ok=True)
    (law_dir / "laws.jsonl").write_text(
        "\n".join(
            json.dumps(
                {
                    "text": (
                        f"Zakon c. 89/2012 Sb., § {40 + i} upravuje pravni jednani a lhutu {14 + i} dnu "
                        "pri uzavreni smlouvy dle § 1724."
                    )
                }
            )
            for i in range(6)
        )
        + "\n",
        encoding="utf-8",
    )

    return root


class TestLoadDatasetRecordsM2:
    def test_loads_jsonl_gz_shards_parquet_csv_and_docs(self, tmp_path: Path) -> None:
        ds_root = _write_mini_datasets_tree(tmp_path / "datasets")

        shard_recs = load_dataset_records(
            ds_root,
            {"manifest_key": "Muennighoff__natural-instructions", "bucket": "huggingface", "license": "apache-2.0", "role": "lora_train"},
            max_records=10,
            target="lora",
        )
        assert len(shard_recs) == 4
        assert any("CVE-2024-41110" in r for r in shard_recs)
        assert any("40071" in r for r in shard_recs)

        pq_recs = load_dataset_records(
            ds_root,
            {"manifest_key": "allenai__tulu-3-sft-mixture", "bucket": "huggingface", "license": "odc-by", "role": "lora_train"},
            max_records=10,
            target="lora",
        )
        assert len(pq_recs) == 4
        assert any("89/2012" in r for r in pq_recs)

        csv_recs = load_dataset_records(
            ds_root,
            {"manifest_key": "databricks__databricks-dolly-15k", "bucket": "huggingface", "license": "cc-by-sa-3.0", "role": "lora_train"},
            max_records=10,
            target="lora",
        )
        assert len(csv_recs) == 2
        assert any("borrow checker" in r for r in csv_recs)

        schema_recs = load_dataset_records(
            ds_root,
            {"manifest_key": "home-assistant__core-services", "bucket": "github_schemas", "license": "apache-2.0", "role": "cartridge_commercial"},
            max_records=10,
            target="cartridge_commercial",
        )
        assert len(schema_recs) >= 1
        assert any("light.turn_on" in r for r in schema_recs)

        ml_recs = load_dataset_records(
            ds_root,
            {"manifest_key": "numpy", "bucket": "ml_docs", "license": "bsd-3-clause", "role": "cartridge_commercial"},
            max_records=10,
            target="cartridge_commercial",
        )
        assert len(ml_recs) >= 1
        assert any("numpy.linalg.svd" in r for r in ml_recs)

    def test_rejects_eval_only_and_nc_license_for_lora_or_commercial_cartridge(self, tmp_path: Path) -> None:
        ds_root = _write_mini_datasets_tree(tmp_path / "datasets")

        eval_entry = {
            "id": "TIGER-Lab/MMLU-Pro",
            "manifest_key": "TIGER-Lab__MMLU-Pro",
            "bucket": "huggingface",
            "license": "mit",
            "role": "eval_only",
        }
        with pytest.raises(SwarmPartitionOrBenchmarkError):
            load_dataset_records(ds_root, eval_entry, target="lora")
        with pytest.raises(SwarmPartitionOrBenchmarkError):
            load_dataset_records(ds_root, eval_entry, target="homelab_cartridge")

        nc_entry = {
            "id": "esphome-docs",
            "manifest_key": "esphome-docs",
            "bucket": "tech_docs",
            "license": "cc-by-nc-sa-4.0",
            "role": "personal_homelab_cartridge_only",
        }
        with pytest.raises(SwarmPartitionOrBenchmarkError):
            load_dataset_records(ds_root, nc_entry, target="lora")
        with pytest.raises(SwarmPartitionOrBenchmarkError):
            load_dataset_records(ds_root, nc_entry, target="cartridge_commercial")

        # Allowed only when explicitly targeting homelab_cartridge
        nc_recs = load_dataset_records(ds_root, nc_entry, target="homelab_cartridge")
        assert any("40071" in r for r in nc_recs)


class TestMeMoReflectionAndCartridgeDistillationM2:
    def test_synthesize_memo_reflection_qa_extracts_salient_entities_and_anchor(self) -> None:
        docs = [
            "Pursuant to § 1724 of Act 89/2012 Sb., register 40071 (0x9C87) reports inverter output.",
            "In automations.yaml, call light.turn_on via set_brightness(entity_id, 80) after CVE-2024-41110 mitigation.",
            "Cross-check § 1724 compliance against register 40071 and light.turn_on safety interlock.",
        ]
        pairs = synthesize_memo_reflection_qa(docs, domain="industrial_energy_legal", max_pairs=6)
        assert isinstance(pairs, list)
        assert 1 <= len(pairs) <= 6
        all_entities: set[str] = set()
        for pair in pairs:
            assert isinstance(pair["question"], str) and pair["question"].strip()
            assert isinstance(pair["answer"], str) and pair["answer"].strip()
            assert isinstance(pair["entities"], list) and len(pair["entities"]) >= 1
            all_entities.update(pair["entities"])

        assert any("40071" in e for e in all_entities)
        assert any("§" in e or "1724" in e for e in all_entities)
        assert any("light.turn_on" in e or "CVE-2024-41110" in e for e in all_entities)

        anchor = build_memo_anchor_summary(docs, pairs, domain="industrial_energy_legal", max_chars=1200)
        assert 1 <= len(anchor) <= 1200
        assert "40071" in anchor

    def test_distill_single_cartridge_enforces_kvtc_and_writes_meta_with_centroid(self, tmp_path: Path) -> None:
        spec = {
            "id": "cart-p6-industrial-001",
            "pillar_id": 6,
            "pillar": "industrial_energy_fve_modbus_vms",
            "scope": "commercial_clean",
            "licenses": ["apache-2.0"],
            "datasets": ["sunspec/models"],
        }
        texts = [
            "SunSpec register 40071 (0x9C87) defines AC power W under § 12.",
            "Modbus TCP port 502 reads inverter status from register 40072.",
            "Home Assistant service light.turn_on triggers visual alert on fault.",
            "Victron dbus_modbustcp maps unit_id 100 to battery voltage 52.4 V.",
        ]
        replay = [
            "Select id, name from users order by id.",
            "def parse_yaml(path): return {}",
        ]
        out_dir = tmp_path / "cartridges"
        receipt = distill_single_cartridge(
            spec=spec,
            texts=texts,
            replay_texts=replay,
            d_model=256,
            k_tokens=16,
            output_dir=out_dir,
        )

        assert receipt["compression_ratio"] >= 16.0
        assert receipt["cosine_similarity"] >= 0.995
        assert receipt["dtype"] == "bfloat16"
        assert receipt["replay_ratio"] >= 0.15
        assert receipt["entity_span_count"] >= 1

        kvtc_path = out_dir / "cart-p6-industrial-001.kvtc"
        meta_path = out_dir / "cart-p6-industrial-001.meta.json"
        assert kvtc_path.is_file()
        assert meta_path.is_file()

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert meta["scope"] == "commercial_clean"
        assert meta["license"] == "apache-2.0"
        assert len(meta["reflection_qa_pairs"]) >= 1
        assert 1 <= len(meta["anchor_summary"]) <= 1200
        assert len(meta["centroid"]) == 1024
        assert abs(float(np.linalg.norm(np.asarray(meta["centroid"], dtype=np.float64))) - 1.0) < 1e-5

        # Negative: replay < 0.15 or empty texts must raise SwarmPartitionOrBenchmarkError
        with pytest.raises(SwarmPartitionOrBenchmarkError):
            distill_single_cartridge(spec, texts=texts * 5, replay_texts=["one"], output_dir=out_dir)
        with pytest.raises(SwarmPartitionOrBenchmarkError):
            distill_single_cartridge(spec, texts=[], replay_texts=replay, output_dir=out_dir)


class TestTrainAllSwarmAndGatewayIntegrationM2:
    def test_parallel_train_all_swarm_and_gateway_load(self, tmp_path: Path) -> None:
        qwen_gguf = _build_mini_qwen35_gguf(tmp_path / "mini_qwen35.gguf", d_model=32, vocab_size=64)
        inkling_gguf = _build_mini_inkling2_gguf(tmp_path / "mini_inkling2.gguf", d_model=32, vocab_size=64)

        out_dir = tmp_path / "swarm_out"
        receipt = train_all_swarm(
            datasets_registry=REAL_DATASETS_JSON,
            datasets_root=REPO_ROOT / "datasets",
            qwen_gguf=qwen_gguf,
            inkling_gguf=inkling_gguf,
            output_dir=out_dir,
            workers=2,
            commercial_only=False,
            max_loras=4,
            max_cartridges=6,
            rank=8,
            steps=12,
        )

        assert receipt["status"] == "PASS"
        assert receipt["cc_by_nc_in_loras"] == 0
        assert receipt["qwen35_loras_trained"] == 4
        assert receipt["inkling2_loras_trained"] == 4
        assert receipt["total_cartridges_distilled"] == 6
        assert receipt["all_loras_loss_dropped"] is True
        assert receipt["min_kvtc_compression_ratio"] >= 16.0
        assert receipt["min_kvtc_cosine_similarity"] >= 0.995

        # Verify actual trained GGUF LoRAs on disk
        for lora_rec in receipt["loras"]:
            assert lora_rec["qwen35"]["val_loss_after"] < lora_rec["qwen35"]["val_loss_before"]
            assert lora_rec["inkling2"]["val_loss_after"] < lora_rec["inkling2"]["val_loss_before"]
            assert len(lora_rec["inkling2"]["scaled_loop_tensors"]) > 0
            q_reader = GGUFReader(lora_rec["qwen35"]["output_path"])
            assert q_reader.architecture == "qwen35"
            q_reader.close()
            i_reader = GGUFReader(lora_rec["inkling2"]["output_path"])
            assert i_reader.architecture == "inkling2"
            i_reader.close()

        swarm_index_path = out_dir / "swarm_index.json"
        assert swarm_index_path.is_file()

        # Load swarm_index.json directly into SwarmGateway and route a chat request
        def mock_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/lora-adapters" and request.method == "GET":
                return httpx.Response(200, json=[])
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-test",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "Analyzed."},
                        }
                    ],
                },
            )

        gw = load_swarm_gateway_from_index(
            swarm_index_path,
            transport=httpx.MockTransport(mock_handler),
        )
        assert isinstance(gw, SwarmGateway)
        assert gw.orchestrator.lora_manager.indexed_lora_count == 4
        assert gw.orchestrator.indexed_cartridge_count == 6
        assert len(gw._kvtc_cartridges) == 6

        status, chat_resp = gw.handle_chat_completions(
            {
                "model": "qwen3.8-27b",
                "messages": [{"role": "user", "content": "Explain § 42 Czech law and statute."}],
            }
        )
        assert status == 200
        assert chat_resp["_swarm_meta"]["backend"] == "qwen3.8"

    def test_commercial_only_excludes_homelab_nc_cartridges(self, tmp_path: Path) -> None:
        from cartridge_forge.swarm_partitioner import build_245_cartridge_taxonomy

        all_specs = build_245_cartridge_taxonomy(REAL_DATASETS_JSON, commercial_only=False)
        comm_specs = build_245_cartridge_taxonomy(REAL_DATASETS_JSON, commercial_only=True)
        assert len(all_specs) == 260
        assert len(comm_specs) == 245

        # Run dry-run CLI with and without --commercial-only to confirm 260 vs 245
        out_all = tmp_path / "dry_all"
        rc_all = cli.main(
            [
                "train-swarm",
                "--datasets",
                str(REAL_DATASETS_JSON),
                "--datasets-root",
                str(REPO_ROOT / "datasets"),
                "--output-dir",
                str(out_all),
                "--dry-run",
            ]
        )
        assert rc_all == 0
        plan_all = json.loads((out_all / "dry_run_plan.json").read_text(encoding="utf-8"))
        assert plan_all["total_loras"] == 124
        assert plan_all["total_cartridges"] == 260
        assert plan_all["homelab_nc_cartridges"] == 15

        out_comm = tmp_path / "dry_comm"
        rc_comm = cli.main(
            [
                "train-swarm",
                "--datasets",
                str(REAL_DATASETS_JSON),
                "--datasets-root",
                str(REPO_ROOT / "datasets"),
                "--output-dir",
                str(out_comm),
                "--commercial-only",
                "--dry-run",
            ]
        )
        assert rc_comm == 0
        plan_comm = json.loads((out_comm / "dry_run_plan.json").read_text(encoding="utf-8"))
        assert plan_comm["total_loras"] == 124
        assert plan_comm["total_cartridges"] == 245
        assert plan_comm["homelab_nc_cartridges"] == 0

    def test_cli_mini_run_and_serve_gateway_http_bridge(self, tmp_path: Path) -> None:
        qwen_gguf = _build_mini_qwen35_gguf(tmp_path / "qwen.gguf", d_model=32, vocab_size=64)
        inkling_gguf = _build_mini_inkling2_gguf(tmp_path / "ink.gguf", d_model=32, vocab_size=64)
        out_dir = tmp_path / "cli_swarm"

        rc = cli.main(
            [
                "train-swarm",
                "--datasets",
                str(REAL_DATASETS_JSON),
                "--datasets-root",
                str(REPO_ROOT / "datasets"),
                "--qwen-gguf",
                str(qwen_gguf),
                "--inkling-gguf",
                str(inkling_gguf),
                "--output-dir",
                str(out_dir),
                "--workers",
                "2",
                "--max-loras",
                "2",
                "--max-cartridges",
                "2",
                "--rank",
                "8",
                "--steps",
                "10",
            ]
        )
        assert rc == 0
        swarm_index_path = out_dir / "swarm_index.json"
        assert swarm_index_path.is_file()

        # Start stdlib HTTP gateway server on ephemeral port 0 and probe /health + /v1/models
        server = cli._create_gateway_http_server(
            swarm_index_path=swarm_index_path,
            host="127.0.0.1",
            port=0,
            qwen_url="http://127.0.0.1:8080",
            inkling_url="http://127.0.0.1:8081",
        )
        bound_port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            # Brief poll until ready
            with httpx.Client(timeout=5.0) as client:
                r_health = client.get(f"http://127.0.0.1:{bound_port}/health")
                assert r_health.status_code == 200
                h_data = r_health.json()
                assert h_data["status"] == "ok"
                assert h_data["indexed_loras"] == 2
                assert h_data["indexed_cartridges"] == 2

                r_models = client.get(f"http://127.0.0.1:{bound_port}/v1/models")
                assert r_models.status_code == 200
                assert any(m["id"] == "inkling-2-mini" for m in r_models.json()["data"])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)


def _build_mini_inkling2_loop_gguf(path: Path, d_model: int = 32, vocab_size: int = 64, seed: int = 19) -> Path:
    """Build a synthetic inkling2_loop GGUF with half-open loop.start=6, loop.end=18 (blk.6..17)."""
    import struct
    from tests.test_gguf_lora_trainer import (
        _GGML_TYPE_F16,
        _GGML_TYPE_F32,
        _GGML_TYPE_Q8_0,
        _GGUF_TYPE_ARRAY,
        _GGUF_TYPE_STRING,
        _GGUF_TYPE_UINT32,
        _build_synthetic_gguf,
        _encode_q8_0,
        _make_mini_vocab,
    )

    rng = np.random.default_rng(seed)
    tokens = _make_mini_vocab(vocab_size)
    metadata = {
        "general.architecture": (_GGUF_TYPE_STRING, "inkling2_loop"),
        "inkling2_loop.embedding_length": (_GGUF_TYPE_UINT32, d_model),
        "inkling2_loop.block_count": (_GGUF_TYPE_UINT32, 24),
        "inkling2_loop.num_loops": (_GGUF_TYPE_UINT32, 3),
        "inkling2_loop.loop.start": (_GGUF_TYPE_UINT32, 6),
        "inkling2_loop.loop.end": (_GGUF_TYPE_UINT32, 18),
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
    return _build_synthetic_gguf(path, metadata, tensors)


def _write_mini_science_registry_and_tree(base_dir: Path) -> tuple[Path, Path]:
    """Create a synthetic registry extending commercial_datasets_v5.json with science_expansion_sources + files."""
    base_reg = json.loads(REAL_DATASETS_JSON.read_text(encoding="utf-8"))
    ds_root = _write_mini_datasets_tree(base_dir / "datasets")
    for extra_slug in (
        "HuggingFaceTB__smoltalk2",
        "allenai__tulu-3-sft-personas-instruction-following",
        "justicedao__ipfs_czechia_laws_ir",
    ):
        extra_dir = ds_root / "huggingface" / extra_slug
        extra_dir.mkdir(parents=True, exist_ok=True)
        (extra_dir / "data.jsonl").write_text(
            "\n".join(
                json.dumps({"prompt": f"Base task {i}", "response": f"Base answer {i} for {extra_slug}."})
                for i in range(6)
            )
            + "\n",
            encoding="utf-8",
        )

    sci_sources = [
        # 5 Science LoRA datasets (13 repos)
        ("nvidia/Nemotron-Terminal-Corpus", "huggingface", "apache-2.0", "lora_train",
         "bash -c 'find /var/log -name *.log | xargs grep -n ERROR' && docker ps --format '{{.Names}}'"),
        ("open-thoughts/OpenThoughts-Agent-SFT-100K", "huggingface", "apache-2.0", "lora_train",
         "Inspect filesystem permissions with stat and chmod 0755 before running pytest in harbor."),
        ("Kwai-Klear/SWE-smith-mini_swe_agent_plus-trajectories-66k", "huggingface", "mit", "lora_train",
         "Apply git diff patch to fix ValueError in parser and verify unit test passes."),
        ("westenfelder/NL2SH-ALFA", "huggingface", "mit", "lora_train",
         "Translate natural language into bash command: tar -czf backup.tar.gz ./src"),
        ("nvidia/OpenCodeReasoning-2", "huggingface", "cc-by-4.0", "lora_train",
         "Vectorize pairwise L2 distance using numpy broadcasting and scipy.spatial.distance."),
        ("nvidia/Nemotron-Science-v1", "huggingface", "cc-by-4.0", "lora_train",
         "Compute adiabatic compression work W = n*R*T*ln(V2/V1) using R = 8.314462618 J mol^-1 K^-1."),
        ("nvidia/OpenScienceReasoning-2", "huggingface", "cc-by-4.0", "lora_train",
         "Derive Hubble parameter H(z) from Friedmann equation using astropy.cosmology.Planck18."),
        ("open-thoughts/OpenThoughts3-1.2M", "huggingface", "apache-2.0", "lora_train",
         "Evaluate eigenvalue spectrum of symmetric tridiagonal Hamiltonian via scipy.linalg.eigh_tridiagonal."),
        ("project-numina/NuminaMath-LEAN", "huggingface", "apache-2.0", "lora_train",
         "theorem add_comm_nat (a b : Nat) : a + b = b + a := by omega"),
        ("Goedel-LM/RL_dataset_V2", "huggingface", "apache-2.0", "lora_train",
         "lemma norm_nonneg (x : Real) : 0 <= |x| := by exact abs_nonneg x"),
        ("mathlib-initiative/mathlib-tactics", "huggingface", "apache-2.0", "lora_train",
         "Use simp, ring, linarith, and positivity tactics from Mathlib.Tactic to close proof goals."),
        ("jablonkagroup/chempile-instruction", "huggingface", "mit", "lora_train",
         "Compute molecular weight and LogP from SMILES CC(=O)Oc1ccccc1C(=O)O with rdkit.Chem.Descriptors."),
        ("zjunlp/Mol-Instructions", "huggingface", "cc-by-4.0", "lora_train",
         "Analyze FASTA sequence alignment and GC content using Bio.SeqUtils.gc_fraction."),
        # 12 Pillar-9 Cartridge sources
        ("scipy", "sci_docs", "bsd-3-clause", "cartridge_commercial",
         "scipy.linalg.svd(a, full_matrices=False) and scipy.stats.ttest_ind(a, b, equal_var=False)."),
        ("astropy", "sci_docs", "bsd-3-clause", "cartridge_commercial",
         "astropy.cosmology.Planck18.luminosity_distance(z=1.5) and astropy.units.Mpc conversion."),
        ("scanpy", "sci_docs", "bsd-3-clause", "cartridge_commercial",
         "scanpy.pp.normalize_total(adata, target_sum=1e4); scanpy.tl.leiden(adata, resolution=0.5)."),
        ("anndata", "sci_docs", "bsd-3-clause", "cartridge_commercial",
         "anndata.AnnData(X=counts, obs=cell_meta, var=gene_meta) stores single-cell matrices."),
        ("biopython", "sci_docs", "bsd-3-clause", "cartridge_commercial",
         "Bio.SeqIO.parse('reads.fasta', 'fasta') iterates biological sequence records."),
        ("rdkit", "sci_docs", "bsd-3-clause", "cartridge_commercial",
         "rdkit.Chem.MolFromSmiles('CCO') builds molecular graphs; Descriptors.MolWt computes mass."),
        ("samtools", "sci_docs", "mit", "cartridge_commercial",
         "samtools view -bS -q 30 aln.sam | samtools sort -o aln.sorted.bam && samtools index aln.sorted.bam."),
        ("bcftools", "sci_docs", "mit", "cartridge_commercial",
         "bcftools mpileup -Ou -f ref.fa aln.sorted.bam | bcftools call -mv -Oz -o calls.vcf.gz."),
        ("pysam", "sci_docs", "mit", "cartridge_commercial",
         "pysam.AlignmentFile('aln.sorted.bam', 'rb').fetch('chr1', 1000, 2000) reads BAM alignments."),
        ("gdal", "sci_docs", "mit", "cartridge_commercial",
         "osgeo.gdal.Open('dem.tif') reads GeoTIFF raster bands and affine GeoTransform."),
        ("rasterio", "sci_docs", "bsd-3-clause", "cartridge_commercial",
         "rasterio.open('scene.tif') reads CRS EPSG:4326 and windowed GeoTIFF arrays."),
        ("xarray", "sci_docs", "apache-2.0", "cartridge_commercial",
         "xarray.open_dataset('climate.nc').sel(lat=slice(-30, 30)).mean(dim='time')."),
        ("pymatgen", "sci_docs", "mit", "cartridge_commercial",
         "pymatgen.core.Structure.from_file('POSCAR') parses crystal lattice parameters and sites."),
        ("ase", "sci_docs", "mit", "cartridge_commercial",
         "ase.io.read('traj.xyz') builds Atoms objects with lattice vectors in Angstrom."),
        ("r-bioconductor", "sci_docs", "mit", "cartridge_commercial",
         "Rscript -e 'library(DESeq2); DESeqDataSetFromMatrix(countData, colData, ~ condition)'."),
        ("mathlib4", "sci_docs", "apache-2.0", "cartridge_commercial",
         "Mathlib.Analysis.NormedSpace defines BanachSpace and continuous linear maps in Lean 4."),
        ("nist-codata", "sci_docs", "cc0-1.0", "cartridge_commercial",
         "speed of light in vacuum 299792458 m s^-1; Planck constant 6.62607015e-34 J Hz^-1; elementary charge 1.602176634e-19 C."),
        ("crumb/openstax-text", "huggingface", "cc-by-4.0", "cartridge_commercial",
         "OpenStax University Physics: Gauss law relates electric flux to enclosed charge Q / epsilon_0."),
        ("common-pile/libretexts", "huggingface", "cc-by-4.0", "cartridge_commercial",
         "LibreTexts Chemistry: Gibbs free energy dG = dH - T * dS determines spontaneity."),
        ("dougiefresh/manpages", "huggingface", "mit", "cartridge_commercial",
         "man 1 awk: awk -F',' '{sum+=$3} END {print sum}' processes delimited scientific tables."),
        ("R2MED/Bioinformatics", "huggingface", "cc-by-4.0", "cartridge_commercial",
         "R2MED Bioinformatics retrieval passage on CRISPR-Cas9 off-target scoring and RNA-seq normalization."),
        ("common-pile/stackexchange_filtered", "huggingface", "cc-by-sa-4.0", "cartridge_commercial",
         "StackExchange scicomp/bioinformatics/physics Q&A on sparse solver preconditioning and BAM indexing."),
        ("common-pile/arxiv_papers_filtered", "huggingface", "cc-by-4.0", "cartridge_commercial",
         "arXiv physics/astro-ph/math: symplectic integrators preserve phase-space volume in N-body simulations."),
    ]

    expansion_entries: list[dict[str, Any]] = []
    for ds_id, bucket, lic, role, sample_text in sci_sources:
        mkey = ds_id.replace("/", "__")
        rel_dir = f"datasets/{bucket}/{mkey}"
        entry = {
            "id": ds_id,
            "manifest_key": mkey,
            "bucket": bucket,
            "local_path": rel_dir,
            "license": lic,
            "role": role,
            "scope": "commercial_clean",
        }
        expansion_entries.append(entry)

        target_dir = ds_root / bucket / mkey
        target_dir.mkdir(parents=True, exist_ok=True)
        if ds_id == "nist-codata":
            (target_dir / "allascii.txt").write_text(
                "\n".join(
                    [
                        f"{sample_text} Boltzmann constant 1.380649e-23 J K^-1 Avogadro 6.02214076e23 mol^-1 #{i}"
                        for i in range(12)
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
        elif bucket == "sci_docs":
            (target_dir / "reference.md").write_text(
                "\n\n".join(f"## Section {i}\n\n{sample_text} param_{i} = {100 + i}" for i in range(10)) + "\n",
                encoding="utf-8",
            )
        else:
            (target_dir / "data.jsonl").write_text(
                "\n".join(
                    json.dumps({"prompt": f"Science task {i} for {ds_id}", "response": f"{sample_text} step_{i}"})
                    for i in range(12)
                )
                + "\n",
                encoding="utf-8",
            )

    base_reg["science_expansion_sources"] = expansion_entries
    reg_path = base_dir / "commercial_datasets_science_test.json"
    reg_path.write_text(json.dumps(base_reg, indent=2), encoding="utf-8")
    return reg_path, ds_root


class TestScienceExpansionM3M4:
    def test_build_science_lora_and_cartridge_specs_and_reject_bad_licenses(self, tmp_path: Path) -> None:
        from cartridge_forge.swarm_partitioner import (
            build_124_lora_taxonomy,
            build_245_cartridge_taxonomy,
            build_science_cartridge_specs,
            build_science_lora_specs,
        )

        reg_path, _ = _write_mini_science_registry_and_tree(tmp_path)

        # Existing 124 / 260 taxonomies remain 100% unchanged
        assert len(build_124_lora_taxonomy(reg_path)) == 124
        assert len(build_245_cartridge_taxonomy(reg_path, commercial_only=False)) == 260

        sci_loras = build_science_lora_specs(reg_path)
        assert [s["id"] for s in sci_loras] == [
            "lora-sci-terminal-agent",
            "lora-sci-algo-vectorize",
            "lora-sci-stem-reasoning",
            "lora-sci-lean4-formal",
            "lora-sci-bio-chem",
        ]
        for spec in sci_loras:
            assert spec["rank"] == 16
            assert spec["alpha"] == 32
            assert spec["scope"] == "commercial_clean"
            assert spec["replay_ratio"] >= 0.15
            assert all("nc" not in lic.lower() for lic in spec["licenses"])

        sci_carts = build_science_cartridge_specs(reg_path)
        assert [c["id"] for c in sci_carts] == [
            "cart-p9-sci-001-scipy-linalg-stats",
            "cart-p9-sci-002-astropy-cosmology",
            "cart-p9-sci-003-scanpy-anndata",
            "cart-p9-sci-004-biopython-rdkit",
            "cart-p9-sci-005-samtools-bcftools-pysam",
            "cart-p9-sci-006-gdal-rasterio-xarray",
            "cart-p9-sci-007-pymatgen-ase",
            "cart-p9-sci-008-r-bioconductor-mathlib4",
            "cart-p9-sci-009-nist-codata-constants",
            "cart-p9-sci-010-openstax-libretexts-manpages",
            "cart-p9-sci-011-r2med-stackexchange13",
            "cart-p9-sci-012-arxiv-physics-astro-math",
        ]
        for cspec in sci_carts:
            assert cspec["pillar_id"] == 9
            assert cspec["pillar"] == "science_stem_reference"
            assert cspec["scope"] == "commercial_clean"
            assert cspec["entity_span_weight"] == 3.0
            assert cspec["replay_ratio"] >= 0.15

        # Negative M1/M3: GPL, CC-BY-ND, CC-BY-NC, or eval_only must fail closed
        for bad_field, bad_val in (
            ("license", "gpl-3.0"),
            ("license", "cc-by-nd-4.0"),
            ("license", "cc-by-nc-4.0"),
            ("role", "eval_only"),
        ):
            bad_reg = json.loads(reg_path.read_text(encoding="utf-8"))
            bad_reg["science_expansion_sources"][0][bad_field] = bad_val
            bad_path = tmp_path / f"bad_lora_{bad_field}_{bad_val}.json"
            bad_path.write_text(json.dumps(bad_reg), encoding="utf-8")
            with pytest.raises(SwarmPartitionOrBenchmarkError):
                build_science_lora_specs(bad_path)

            bad_reg2 = json.loads(reg_path.read_text(encoding="utf-8"))
            for item in bad_reg2["science_expansion_sources"]:
                if item["id"] == "scipy":
                    item[bad_field] = bad_val
                    break
            bad_cpath = tmp_path / f"bad_cart_{bad_field}_{bad_val}.json"
            bad_cpath.write_text(json.dumps(bad_reg2), encoding="utf-8")
            with pytest.raises(SwarmPartitionOrBenchmarkError):
                build_science_cartridge_specs(bad_cpath)

    def test_codata_numeric_span_weighting_and_distillation(self, tmp_path: Path) -> None:
        from cartridge_forge.swarm_trainer import _compute_science_aware_span_weights

        tokens = ["Planck", "constant", "6.62607015e-34", "J", "Hz^-1", "scipy.linalg.svd", "unit"]
        weights = _compute_science_aware_span_weights(tokens)
        assert float(weights[2]) == 3.0  # 6.62607015e-34 scientific notation
        assert float(weights[4]) == 3.0  # Hz^-1 CODATA unit exponent
        assert float(weights[5]) == 3.0  # scipy.linalg.svd API span
        assert float(weights[0]) == 1.0

        spec = {
            "id": "cart-p9-sci-009-nist-codata-constants",
            "pillar_id": 9,
            "pillar": "science_stem_reference",
            "scope": "commercial_clean",
            "licenses": ["cc0-1.0"],
            "datasets": ["nist-codata"],
            "keywords": ["codata", "nist", "planck", "boltzmann"],
        }
        texts = [
            "Planck constant h = 6.62607015e-34 J Hz^-1 (exact CODATA 2022).",
            "Elementary charge e = 1.602176634e-19 C; Boltzmann k = 1.380649e-23 J K^-1.",
            "Speed of light in vacuum c = 299792458 m s^-1; Avogadro N_A = 6.02214076e23 mol^-1.",
            "Gravitational constant G = 6.67430e-11 m^3 kg^-1 s^-2 under NIST SI definition.",
        ]
        replay = ["SELECT id FROM users;", "def f(x): return x + 1"]
        receipt = distill_single_cartridge(
            spec=spec,
            texts=texts,
            replay_texts=replay,
            d_model=256,
            k_tokens=16,
            output_dir=tmp_path / "cartridges",
        )
        assert receipt["compression_ratio"] >= 16.0
        assert receipt["cosine_similarity"] >= 0.995
        assert receipt["entity_span_count"] >= 6

    def test_train_science_expansion_additive_no_clobber_and_inkling_loop_scaling(self, tmp_path: Path) -> None:
        from cartridge_forge.swarm_trainer import train_science_expansion

        reg_path, ds_root = _write_mini_science_registry_and_tree(tmp_path)
        qwen_gguf = _build_mini_qwen35_gguf(tmp_path / "mini_qwen35.gguf", d_model=32, vocab_size=64)
        inkling_gguf = _build_mini_inkling2_loop_gguf(tmp_path / "mini_inkling2_loop.gguf", d_model=32, vocab_size=64)

        out_dir = tmp_path / "swarm_out"
        # First seed an existing swarm_index.json (2 base LoRAs + 2 base Cartridges)
        base_receipt = train_all_swarm(
            datasets_registry=reg_path,
            datasets_root=ds_root,
            qwen_gguf=qwen_gguf,
            inkling_gguf=inkling_gguf,
            output_dir=out_dir,
            workers=1,
            max_loras=2,
            max_cartridges=2,
            rank=16,
            steps=10,
        )
        assert base_receipt["status"] == "PASS"
        base_idx = json.loads((out_dir / "swarm_index.json").read_text(encoding="utf-8"))
        base_lora_ids = [r["id"] for r in base_idx["loras"]]
        base_cart_ids = [c["id"] for c in base_idx["cartridges"]]
        assert len(base_lora_ids) == 2
        assert len(base_cart_ids) == 2

        # Run additive science expansion
        sci_receipt = train_science_expansion(
            datasets_registry=reg_path,
            datasets_root=ds_root,
            qwen_gguf=qwen_gguf,
            inkling_gguf=inkling_gguf,
            output_dir=out_dir,
            workers=2,
            rank=16,
            alpha=32.0,
            steps=10,
        )
        assert sci_receipt["status"] == "PASS"
        assert sci_receipt["science_loras_trained"] == 5
        assert sci_receipt["qwen35_loras_trained"] == 5
        assert sci_receipt["inkling2_loras_trained"] == 5
        assert sci_receipt["science_cartridges_distilled"] == 12
        assert sci_receipt["cc_by_nc_in_loras"] == 0
        assert sci_receipt["all_loras_loss_dropped"] is True
        assert sci_receipt["min_kvtc_compression_ratio"] >= 16.0
        assert sci_receipt["min_kvtc_cosine_similarity"] >= 0.995

        for lora_rec in sci_receipt["loras"]:
            assert lora_rec["rank"] == 16
            assert lora_rec["qwen35"]["val_loss_after"] < lora_rec["qwen35"]["val_loss_before"]
            assert lora_rec["inkling2"]["val_loss_after"] < lora_rec["inkling2"]["val_loss_before"]
            assert lora_rec["inkling2"]["architecture"] == "inkling2_loop"
            scaled = lora_rec["inkling2"]["scaled_loop_tensors"]
            assert len(scaled) > 0
            assert all(any(f"blk.{b}." in t for b in range(6, 18)) for t in scaled)

        # Verify swarm_index.json preserved base LoRAs & Cartridges without clobbering
        merged_idx = json.loads((out_dir / "swarm_index.json").read_text(encoding="utf-8"))
        merged_lora_ids = [r["id"] for r in merged_idx["loras"]]
        merged_cart_ids = [c["id"] for c in merged_idx["cartridges"]]
        assert merged_lora_ids[:2] == base_lora_ids
        assert len(merged_lora_ids) == 7
        assert merged_cart_ids[:2] == base_cart_ids
        assert len(merged_cart_ids) == 14

        # Verify SwarmGateway loads merged index cleanly
        gw = load_swarm_gateway_from_index(out_dir / "swarm_index.json")
        assert gw.orchestrator.lora_manager.indexed_lora_count == 7
        assert gw.orchestrator.indexed_cartridge_count == 14
        assert len(gw._kvtc_cartridges) == 14

        # Verify dry-run CLI flag on swarm_trainer
        from cartridge_forge import swarm_trainer

        dry_rc = swarm_trainer.main(
            [
                "--science-expansion",
                "--datasets",
                str(reg_path),
                "--datasets-root",
                str(ds_root),
                "--output-dir",
                str(tmp_path / "sci_dry"),
                "--dry-run",
            ]
        )
        assert dry_rc == 0
        dry_plan = json.loads((tmp_path / "sci_dry" / "science_dry_run_plan.json").read_text(encoding="utf-8"))
        assert dry_plan["status"] == "DRY_RUN"
        assert dry_plan["science_loras"] == 5
        assert dry_plan["science_cartridges"] == 12

        # Negative M3: unlooped inkling2_loop GGUF (missing num_loops>1 / loop_range) and invalid rank/workers fail closed
        from cartridge_forge.gguf_lora_trainer import GGUFLoRATrainerError
        from tests.test_gguf_lora_trainer import (
            _GGML_TYPE_F16,
            _GGML_TYPE_F32,
            _GGML_TYPE_Q8_0,
            _GGUF_TYPE_ARRAY,
            _GGUF_TYPE_STRING,
            _GGUF_TYPE_UINT32,
            _build_synthetic_gguf,
            _encode_q8_0,
            _make_mini_vocab,
        )

        rng = np.random.default_rng(77)
        tokens = _make_mini_vocab(64)
        bad_ink = _build_synthetic_gguf(
            tmp_path / "bad_inkling_noloop.gguf",
            metadata={
                "general.architecture": (_GGUF_TYPE_STRING, "inkling2_loop"),
                "inkling2_loop.embedding_length": (_GGUF_TYPE_UINT32, 32),
                "inkling2_loop.block_count": (_GGUF_TYPE_UINT32, 24),
                "inkling2_loop.num_loops": (_GGUF_TYPE_UINT32, 1),
                "tokenizer.ggml.tokens": (_GGUF_TYPE_ARRAY, (_GGUF_TYPE_STRING, tokens)),
            },
            tensors=[
                ("token_embd.weight", [32, 64], _GGML_TYPE_Q8_0, _encode_q8_0(rng.normal(0, 0.2, (64, 32)).astype(np.float32))),
                ("output.weight", [32, 64], _GGML_TYPE_F16, rng.normal(0, 0.2, (64, 32)).astype(np.float16).tobytes()),
                ("blk.6.attn_q.weight", [32, 32], _GGML_TYPE_F32, rng.normal(0, 0.1, (32, 32)).astype("<f4").tobytes()),
            ],
        )
        with pytest.raises(GGUFLoRATrainerError):
            train_science_expansion(
                datasets_registry=reg_path,
                datasets_root=ds_root,
                qwen_gguf=qwen_gguf,
                inkling_gguf=bad_ink,
                output_dir=tmp_path / "bad_out",
                workers=1,
            )
        with pytest.raises(SwarmPartitionOrBenchmarkError):
            train_science_expansion(
                datasets_registry=reg_path,
                datasets_root=ds_root,
                output_dir=tmp_path / "bad_out",
                rank=0,
            )
