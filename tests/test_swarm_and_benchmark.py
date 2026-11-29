"""Automated tests for M3: 124-LoRA & 245+-Cartridge partitioner, Trajectory IR, and 2026 benchmark gates."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cartridge_forge.benchmark_gap_suite import (
    compute_ece_10bin,
    compute_pass_pow_k,
    detect_terminal_panic_loop,
    hash_eval_text,
    scan_eval_contamination,
)
from cartridge_forge.swarm_partitioner import (
    build_124_lora_taxonomy,
    build_245_cartridge_taxonomy,
    filter_orthogonal_subspaces,
)
from cartridge_forge.trajectory_ir import (
    CanonicalTrajectoryIR,
    SwarmPartitionOrBenchmarkError,
    repair_tool_call_quotes,
    transpile_trajectory,
    verify_dataset_license,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = REPO_ROOT / "configs" / "commercial_datasets_v5.json"
MANIFEST_PATH = REPO_ROOT / "datasets" / "DOWNLOAD_MANIFEST.json"


class TestCommercialDatasetsRegistry:
    def test_registry_covers_all_82_hf_and_42_non_hf_sources(self) -> None:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))

        sources = registry["sources"]
        hf_sources = [s for s in sources if s["bucket"] == "huggingface"]
        non_hf_sources = [s for s in sources if s["bucket"] != "huggingface"]

        assert len(hf_sources) == 82
        assert len(non_hf_sources) == 42
        assert len(sources) == 124

        manifest_keys = set()
        for bucket_name, bucket_data in manifest["buckets"].items():
            for ds_key in bucket_data["datasets"]:
                manifest_keys.add((bucket_name, ds_key))

        registry_keys = {(s["bucket"], s["manifest_key"]) for s in sources}
        assert registry_keys == manifest_keys

    def test_registry_isolates_nc_homelab_and_eval_only_quarantine(self) -> None:
        registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        by_key = {s["manifest_key"]: s for s in registry["sources"]}

        for nc_key in ("home-assistant-docs", "home-assistant-dev-docs", "esphome-docs"):
            entry = by_key[nc_key]
            assert entry["license"] == "cc-by-nc-sa-4.0"
            assert entry["role"] == "personal_homelab_cartridge_only"

        for eval_key in ("TIGER-Lab__MMLU-Pro", "google__frames-benchmark"):
            entry = by_key[eval_key]
            assert entry["role"] == "eval_only"


class TestTrajectoryIRAndLicenseGates:
    def test_verify_dataset_license_happy_and_negative_gates(self) -> None:
        apache_entry = {"id": "ToolACE", "license": "apache-2.0", "role": "lora_train"}
        assert verify_dataset_license(apache_entry, target="lora") is True
        assert verify_dataset_license(apache_entry, target="cartridge_commercial") is True

        homelab_nc = {
            "id": "esphome-docs",
            "license": "cc-by-nc-sa-4.0",
            "role": "personal_homelab_cartridge_only",
        }
        assert verify_dataset_license(homelab_nc, target="homelab_cartridge") is True

        with pytest.raises(SwarmPartitionOrBenchmarkError):
            verify_dataset_license(homelab_nc, target="lora")

        with pytest.raises(SwarmPartitionOrBenchmarkError):
            verify_dataset_license(homelab_nc, target="cartridge_commercial")

        eval_entry = {"id": "TIGER-Lab/MMLU-Pro", "license": "mit", "role": "eval_only"}
        for target in ("lora", "cartridge_commercial", "homelab_cartridge"):
            with pytest.raises(SwarmPartitionOrBenchmarkError):
                verify_dataset_license(eval_entry, target=target)

    def test_repair_tool_call_quotes_json_and_xml(self) -> None:
        broken_json = '{"name": "edit_file", "arguments": {"old_str": "print("hello")", "new_str": "print("world")"}}'
        repaired_json = repair_tool_call_quotes(broken_json)
        parsed = json.loads(repaired_json)
        assert parsed["name"] == "edit_file"
        assert parsed["arguments"]["old_str"] == 'print("hello")'
        assert parsed["arguments"]["new_str"] == 'print("world")'

        broken_wrapped = (
            '<tool_call>\n'
            '{"name": "replace", "arguments": {"path": "a.py", "text": "x = "ok""}}\n'
            '</tool_call>'
        )
        repaired_wrapped = repair_tool_call_quotes(broken_wrapped)
        inner = repaired_wrapped.split("<tool_call>", 1)[1].split("</tool_call>", 1)[0].strip()
        assert json.loads(inner)["arguments"]["text"] == 'x = "ok"'

        already_valid = '{"name": "read_file", "arguments": {"path": "README.md"}}'
        assert json.loads(repair_tool_call_quotes(already_valid))["arguments"]["path"] == "README.md"

        nested_code_quotes = '{"name": "edit_file", "arguments": {"old_str": "d = {"a": "1"}", "new_str": "d = {"b": "2"}"}}'
        parsed_nested = json.loads(repair_tool_call_quotes(nested_code_quotes))
        assert parsed_nested["arguments"]["old_str"] == 'd = {"a": "1"}'
        assert parsed_nested["arguments"]["new_str"] == 'd = {"b": "2"}'

    def test_transpile_trajectory_all_dialects(self) -> None:
        ir = CanonicalTrajectoryIR(
            trajectory_id="ha-zigbee-001",
            system_prompt="You control Home Assistant safely.",
            reasoning_effort="low",
            messages=[
                {"role": "user", "content": "Turn on kitchen light"},
                {
                    "role": "assistant",
                    "content": "",
                    "thinking": "Use light.turn_on on kitchen.",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "name": "hass_call_service",
                            "arguments": {"domain": "light", "service": "turn_on", "entity_id": "light.kitchen"},
                        }
                    ],
                },
                {"role": "tool", "name": "hass_call_service", "tool_call_id": "call_1", "content": '{"status": "ok"}'},
            ],
        )

        qwen_out = transpile_trajectory(ir, dialect="qwen_xml")
        assert "<tool_call>" in qwen_out
        assert "<function=hass_call_service>" in qwen_out
        assert "<parameter=entity_id>" in qwen_out
        assert "<tool_response>" in qwen_out

        json_out = transpile_trajectory(ir, dialect="json_tools")
        assert '"name": "hass_call_service"' in json_out

        inkling_out = transpile_trajectory(ir, dialect="inkling_loop")
        assert "hass_call_service" in inkling_out

        with pytest.raises(SwarmPartitionOrBenchmarkError):
            transpile_trajectory(ir, dialect="unsupported_dialect")


class TestSwarmPartitioner:
    def test_build_124_lora_taxonomy_commercial_clean(self) -> None:
        loras = build_124_lora_taxonomy(REGISTRY_PATH)
        assert len(loras) == 124
        assert len({item["id"] for item in loras}) == 124

        ids = {item["id"] for item in loras}
        expected_cures_and_ha = {
            "lora-code-diff-search-replace",
            "lora-qwen-concise-nothink-agent",
            "lora-qwen-concise-math-stem",
            "lora-antislop-natural-prose",
            "lora-home-assistant-service-calls",
            "lora-home-assistant-yaml-jinja",
            "lora-home-assistant-intents-cs-en",
            "lora-esphome-mqtt-matter-iot",
        }
        assert expected_cures_and_ha.issubset(ids)

        for spec in loras:
            assert spec["replay_ratio"] >= 0.15
            assert all("nc" not in lic.lower() for lic in spec["licenses"])
            assert "eval_only" not in spec["roles"]
            assert "personal_homelab_cartridge_only" not in spec["roles"]

    def test_build_124_lora_taxonomy_rejects_nc_or_eval_leak(self, tmp_path: Path) -> None:
        registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        for src in registry["sources"]:
            if src["manifest_key"] == "cassanof__CodeEditSearch":
                src["license"] = "cc-by-nc-sa-4.0"
                break
        bad_reg = tmp_path / "bad_nc.json"
        bad_reg.write_text(json.dumps(registry), encoding="utf-8")

        with pytest.raises(SwarmPartitionOrBenchmarkError):
            build_124_lora_taxonomy(bad_reg)

        registry2 = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        for src in registry2["sources"]:
            if src["manifest_key"] == "Team-ACE__ToolACE":
                src["role"] = "eval_only"
                break
        bad_eval = tmp_path / "bad_eval.json"
        bad_eval.write_text(json.dumps(registry2), encoding="utf-8")

        with pytest.raises(SwarmPartitionOrBenchmarkError):
            build_124_lora_taxonomy(bad_eval)

    def test_build_245_cartridge_taxonomy_homelab_split(self) -> None:
        all_carts = build_245_cartridge_taxonomy(REGISTRY_PATH, commercial_only=False)
        assert len(all_carts) >= 245

        homelab_packs = [c for c in all_carts if c["scope"] == "personal_homelab_cartridge_only"]
        assert len(homelab_packs) == 15
        assert all(any("cc-by-nc" in lic for lic in c["licenses"]) for c in homelab_packs)

        comm_carts = build_245_cartridge_taxonomy(REGISTRY_PATH, commercial_only=True)
        assert len(comm_carts) >= 240
        assert all(c["scope"] == "commercial_clean" for c in comm_carts)
        assert all(all("cc-by-nc" not in lic for lic in c["licenses"]) for c in comm_carts)

    def test_filter_orthogonal_subspaces_svd_greedy(self) -> None:
        rng = np.random.default_rng(42)
        q, _ = np.linalg.qr(rng.normal(size=(64, 12)))
        m1 = q[:, 0:4]
        m2_collinear = q[:, 0:4] @ rng.normal(size=(4, 4))  # exact same subspace -> overlap 1.0
        m3_ortho = q[:, 4:8]
        m4_ortho = q[:, 8:12]

        selected = filter_orthogonal_subspaces(
            [
                ("lora-a", m1),
                ("lora-collinear", m2_collinear),
                ("lora-b", m3_ortho),
                ("lora-c", m4_ortho),
            ],
            max_overlap=0.70,
            max_k=3,
        )
        assert selected == ["lora-a", "lora-b", "lora-c"]

        with pytest.raises(SwarmPartitionOrBenchmarkError):
            filter_orthogonal_subspaces([("a", np.ones((8, 2))), ("b", np.ones((16, 2)))])

    def test_filter_orthogonal_subspaces_wide_matrices_preserve_ambient_dim(self) -> None:
        rng = np.random.default_rng(99)
        q, _ = np.linalg.qr(rng.normal(size=(8, 8)))
        # m < n (ambient embed_dim=8, cols=12 > 8): spans first 2D subspace in R^8
        wide_a = q[:, 0:2] @ rng.normal(size=(2, 12))
        # Collinear wide matrix in same 2D subspace of R^8
        wide_collinear = q[:, 0:2] @ rng.normal(size=(2, 16))
        # Orthogonal matrix in R^8 with m >= n (8, 3) and m < n (8, 10)
        ortho_b = q[:, 2:5]
        ortho_c = q[:, 5:8] @ rng.normal(size=(3, 10))

        selected = filter_orthogonal_subspaces(
            [
                ("wide-a", wide_a),
                ("wide-collinear", wide_collinear),
                ("ortho-b", ortho_b),
                ("ortho-c", ortho_c),
            ],
            max_overlap=0.70,
            max_k=3,
        )
        assert selected == ["wide-a", "ortho-b", "ortho-c"]

        # Mismatched ambient dimensions across wide/tall orientations must raise
        with pytest.raises(SwarmPartitionOrBenchmarkError):
            filter_orthogonal_subspaces(
                [("wide-8", rng.normal(size=(8, 12))), ("wide-12", rng.normal(size=(12, 16)))]
            )


class TestBenchmarkGapSuite:
    def test_compute_pass_pow_k(self) -> None:
        assert compute_pass_pow_k(n=8, c=4, k=4) == pytest.approx(1.0 / 70.0, rel=1e-12)
        assert compute_pass_pow_k(n=8, c=2, k=4) == 0.0
        assert compute_pass_pow_k(n=8, c=8, k=4) == 1.0

        with pytest.raises(SwarmPartitionOrBenchmarkError):
            compute_pass_pow_k(n=4, c=5, k=2)
        with pytest.raises(SwarmPartitionOrBenchmarkError):
            compute_pass_pow_k(n=4, c=2, k=5)

    def test_compute_ece_10bin(self) -> None:
        # Bin [0.8, 0.9]: 2 samples, conf=[0.85, 0.85], acc=[1.0, 0.0] -> |0.5 - 0.85| = 0.35
        # Bin [0.1, 0.2]: 2 samples, conf=[0.15, 0.15], acc=[0.0, 0.0] -> |0.0 - 0.15| = 0.15
        # ECE = 0.5 * 0.35 + 0.5 * 0.15 = 0.25
        conf = np.array([0.85, 0.85, 0.15, 0.15])
        acc = np.array([1.0, 0.0, 0.0, 0.0])
        assert compute_ece_10bin(conf, acc, n_bins=10) == pytest.approx(0.25, abs=1e-12)

        with pytest.raises(SwarmPartitionOrBenchmarkError):
            compute_ece_10bin(np.array([1.2]), np.array([1.0]))

    def test_detect_terminal_panic_loop(self) -> None:
        clean = detect_terminal_panic_loop(["ls -la", "git status", "pytest tests/"], threshold=3)
        assert clean["loop_detected"] is False
        assert clean["max_streak"] == 1

        looping = detect_terminal_panic_loop(
            ["ls -la", "grep -rn foo src/", "grep -rn foo src/", "grep -rn  foo  src/", "pwd"],
            threshold=3,
        )
        assert looping["loop_detected"] is True
        assert looping["max_streak"] == 3
        assert looping["repeated_command"] == "grep -rn foo src/"

    def test_scan_eval_contamination(self) -> None:
        eval_item = "Question: What is the capital of Moravia in MMLU-Pro?"
        eval_hashes = {hash_eval_text(eval_item)}

        clean = scan_eval_contamination(["Normal training prompt about FastAPI."], eval_hashes)
        assert clean["contaminated"] is False
        assert clean["matched_hashes"] == []

        with pytest.raises(SwarmPartitionOrBenchmarkError):
            scan_eval_contamination(
                ["Normal training prompt.", "  question:   what is the capital of moravia in mmlu-pro? "],
                eval_hashes,
            )
