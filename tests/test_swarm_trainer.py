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
