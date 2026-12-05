"""M1..M3 RED-to-GREEN tests for capability-named polyglot code LoRAs & Pillar-10 KVTC cartridges."""

from __future__ import annotations

import copy
import json
import os
import re
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

import httpx
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from tests.test_gguf_lora_trainer import (
    _build_mini_inkling2_gguf,
    _build_mini_qwen35_gguf,
    _build_two_shard_qwen4exp_gguf,
)

REAL_REGISTRY_PATH = REPO_ROOT / "configs" / "commercial_datasets_v5.json"

EXPECTED_HF_DATASETS: tuple[str, ...] = (
    "ByteDance-Seed/Multi-SWE-RL",
    "nuprl/MultiPL-E",
    "nebius/SWE-rebench-V2",
    "internlm/SWE-Fixer-Train-110K",
    "JetBrains-Research/diff-xyz",
    "SWE-bench/SWE-smith-trajectories",
    "R2E-Gym/R2E-Gym-Subset",
    "SWE-Gym/SWE-Gym",
)

EXPECTED_LORA_IDS: tuple[str, ...] = (
    "lora-code-polyglot-systems",
    "lora-code-polyglot-web-jvm",
    "lora-code-concise-diff-apply",
    "lora-code-python-multihunk",
)

EXPECTED_CARTRIDGE_IDS: tuple[str, ...] = (
    "cart-p10-dev-001-cpp-cmake-guidelines",
    "cart-p10-dev-002-rust-cargo-reference",
    "cart-p10-dev-003-go-stdlib-cobra",
    "cart-p10-dev-004-typescript-handbook",
    "cart-p10-dev-005-java-jackson-mockito",
    "cart-p10-dev-006-clang-gitdiff-diagnostics",
)

PILLAR10_TOKENS: tuple[str, ...] = (
    "cmake",
    "googletest",
    "cargo",
    "borrow",
    "cobra",
    "tsconfig",
    "mockito",
    "jackson",
    "clang",
    "gitdiff",
)


def _subproc_env() -> dict[str, str]:
    env = os.environ.copy()
    src_path = str(REPO_ROOT / "src")
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_path}{os.pathsep}{existing}" if existing else src_path
    return env


def _write_mini_polyglot_datasets_tree(root: Path) -> Path:
    """Create a compact local dataset tree covering replay, 4 polyglot LoRAs, and 6 Pillar-10 cartridges."""
    tulu_dir = root / "huggingface" / "allenai__tulu-3-sft-mixture"
    tulu_dir.mkdir(parents=True, exist_ok=True)
    (tulu_dir / "replay.jsonl").write_text(
        "\n".join(
            json.dumps(
                {
                    "prompt": f"Select id from users order by name limit {i + 1}",
                    "response": f"SELECT id, name FROM users ORDER BY name LIMIT {i + 1};",
                }
            )
            for i in range(16)
        )
        + "\n",
        encoding="utf-8",
    )

    registry = json.loads(REAL_REGISTRY_PATH.read_text(encoding="utf-8"))
    poly_entries = list(registry.get("code_polyglot_expansion_sources") or [])

    snippets: dict[str, str] = {
        "ByteDance-Seed__Multi-SWE-RL": "cmake googletest cargo rust borrow cobra clang diff patch",
        "nuprl__MultiPL-E": "typescript tsconfig java mockito jackson rust golang cpp",
        "nebius__SWE-rebench-V2": "python pytest multihunk traceback localization diff",
        "internlm__SWE-Fixer-Train-110K": "unified diff gitdiff hunk patch apply search replace",
        "JetBrains-Research__diff-xyz": "gitdiff udiff search replace multihunk edit apply",
        "SWE-bench__SWE-smith-trajectories": "python pytest multihunk fix repository patch",
        "R2E-Gym__R2E-Gym-Subset": "python pytest patch verification multihunk",
        "SWE-Gym__SWE-Gym": "python bugfix pytest unified diff multihunk",
        "cmake-docs": "cmake target_link_libraries CMakeLists.txt find_package cxx_std_20",
        "cpp-guidelines-gtest": "CppCoreGuidelines gsl::not_null googletest EXPECT_EQ TEST_F",
        "rust-cargo-docs": "Cargo.toml cargo test cargo build workspace dependencies crate",
        "rust-reference-docs": "rust borrow checker lifetime 'static impl Trait mut reference",
        "golang-stdlib-docs": "golang go.mod context.Context goroutine errgroup sync.Mutex",
        "cobra-cli-docs": "cobra.Command Use Short RunE PersistentFlags Execute cobra",
        "typescript-handbook": "tsconfig.json strictNullChecks TypeScript interface generics tsc",
        "java-jackson-mockito": "ObjectMapper readValue jackson mockito when verify @Mock",
        "llvm-clang-docs": "clang -Wall -Werror -fsanitize=address llvm diagnostics AST",
        "go-gitdiff-docs": "gitdiff Parse unified diff TextFragment LineOp hunk header",
    }

    for entry in poly_entries:
        rel_path = Path(entry["local_path"])
        sub_parts = rel_path.parts[1:] if rel_path.parts and rel_path.parts[0] == "datasets" else rel_path.parts
        target_dir = root.joinpath(*sub_parts)
        target_dir.mkdir(parents=True, exist_ok=True)
        mkey = str(entry["manifest_key"])
        snippet = snippets.get(mkey, f"{mkey} polyglot systems code")

        if entry.get("role") == "lora_train":
            rows = [
                {
                    "prompt": f"Solve {mkey} task {i}: {snippet}",
                    "response": f"--- a/src/mod_{i}.py\n+++ b/src/mod_{i}.py\n@@ -1,2 +1,2 @@\n-old_{i}()\n+new_{i}()  # {snippet}",
                }
                for i in range(12)
            ]
            (target_dir / "train.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n",
                encoding="utf-8",
            )
        else:
            doc_lines = [f"# {mkey} Reference"] + [
                f"Rule {i}: {snippet} with flag --check={100 + i} and symbol fn_{i}(x={i})."
                for i in range(1, 12)
            ]
            (target_dir / "guide.md").write_text("\n\n".join(doc_lines) + "\n", encoding="utf-8")

    return root


class TestRegistryLicenseAndAntiContaminationM1:
    def test_registry_has_8_hf_and_10_doc_sources_with_zero_nc_gpl_or_eval_ids(self) -> None:
        import fetch_code_polyglot_datasets as fetcher

        assert REAL_REGISTRY_PATH.is_file()
        data = json.loads(REAL_REGISTRY_PATH.read_text(encoding="utf-8"))

        # Preserve existing 124 base + 36 science untouched
        assert len(data["sources"]) == 124
        assert len(data["science_expansion_sources"]) == 36

        entries = data["code_polyglot_expansion_sources"]
        assert len(entries) == 18

        hf_entries = [e for e in entries if e.get("bucket") == "huggingface"]
        doc_entries = [e for e in entries if e.get("bucket") == "dev_docs"]
        assert len(hf_entries) == 8
        assert len(doc_entries) == 10
        assert {e["id"] for e in hf_entries} == set(EXPECTED_HF_DATASETS)

        for entry in entries:
            ds_id = str(entry["id"])
            assert "Multi-SWE-bench_trajs" not in ds_id
            assert entry["role"] in {"lora_train", "cartridge_commercial"}
            assert fetcher.verify_dataset_license(entry.get("license"), ds_id) is True
            for extra in entry.get("extra_repos") or []:
                assert fetcher.verify_dataset_license(extra.get("license"), extra["id"]) is True

    def test_rejects_banned_trajs_gpl_epl_bsl_nc_and_strips_contaminated_rows(
        self, tmp_path: Path
    ) -> None:
        import fetch_code_polyglot_datasets as fetcher

        # M1 fail-closed: Multi-SWE-bench_trajs, GPL, EPL, BSL, CC-BY-NC -> ValueError
        with pytest.raises(ValueError, match="banned"):
            fetcher.verify_dataset_license("apache-2.0", "ByteDance-Seed/Multi-SWE-bench_trajs")

        for bad_repo in ("git/git", "junit-team/junit5", "catchorg/Catch2"):
            with pytest.raises(ValueError, match="banned"):
                fetcher.verify_dataset_license("mit", bad_repo)

        for bad_lic in ("cc-by-nc-4.0", "gpl-3.0", "gpl-2.0", "agpl-3.0", "epl-2.0", "bsl-1.0", ""):
            with pytest.raises(ValueError):
                fetcher.verify_dataset_license(bad_lic, "org/clean-repo")

        # Anti-contamination filter strips rows matching instance_id OR (repo, base_commit)
        q_lite = tmp_path / "swe_bench_lite.jsonl"
        q_lite.write_text(
            json.dumps({"instance_id": "django__django-10914", "repo": "django/django", "base_commit": "abc111"})
            + "\n",
            encoding="utf-8",
        )
        q_multi = tmp_path / "multi_swe_bench_mini.jsonl"
        q_multi.write_text(
            json.dumps({"instance_id": "rust-lang__cargo-999", "repo": "rust-lang/cargo", "base_commit": "deadbeef"})
            + "\n",
            encoding="utf-8",
        )
        quarantine = fetcher.load_quarantine_index([q_lite, q_multi])

        candidate_rows = [
            {"instance_id": "django__django-10914", "repo": "django/django", "base_commit": "other", "license": "bsd-3-clause"},
            {"instance_id": "unrelated_id_same_commit", "repo": "rust-lang/cargo", "base_commit": "deadbeef", "license": "mit"},
            {"instance_id": "banned_catch2", "repo": "catchorg/Catch2", "base_commit": "123", "license": "bsl-1.0"},
            {"instance_id": "gpl_row", "repo": "foo/bar", "base_commit": "456", "license": "gpl-3.0"},
            {"instance_id": "clean__repo-42", "repo": "fmtlib/fmt", "base_commit": "clean999", "license": "mit"},
        ]
        kept, stats = fetcher.filter_contaminated_rows(candidate_rows, quarantine)
        assert [r["instance_id"] for r in kept] == ["clean__repo-42"]
        assert stats["quarantine_stripped"] == 2
        assert stats["license_or_repo_stripped"] == 2

    def test_cli_dry_run_and_fetch_all_scientific_full_list_urls(self, tmp_path: Path) -> None:
        import fetch_code_polyglot_datasets as fetcher

        rc = fetcher.main(
            [
                "--dry-run",
                "--output-root",
                str(tmp_path),
                "--registry",
                str(REAL_REGISTRY_PATH),
                "--max-gb",
                "45.0",
            ]
        )
        assert rc == 0
        manifest_path = tmp_path / "datasets" / "dev_docs" / "code_polyglot_fetch_manifest.json"
        assert manifest_path.is_file()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["dry_run"] is True
        assert manifest["entry_count"] == 18
        assert re.fullmatch(r"[0-9a-f]{64}", manifest["manifest_sha256"])

        # Budget overflow fails closed
        assert (
            fetcher.main(
                [
                    "--dry-run",
                    "--output-root",
                    str(tmp_path),
                    "--registry",
                    str(REAL_REGISTRY_PATH),
                    "--max-gb",
                    "1.0",
                ]
            )
            == 1
        )

        # fetch_all_datasets --profile scientific_full --list-urls includes code_polyglot_expansion_sources
        res = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "fetch_all_datasets.py"),
                "--profile",
                "scientific_full",
                "--list-urls",
                "--dry-run",
                "--json",
                "--output-root",
                str(tmp_path / "all_ds"),
            ],
            cwd=str(REPO_ROOT),
            env=_subproc_env(),
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert res.returncode == 0, res.stderr
        payload = json.loads(res.stdout)
        ids = {row["id"] for row in payload["datasets"]}
        assert set(EXPECTED_HF_DATASETS).issubset(ids)
        assert "cmake-docs" in ids
        assert "llvm-clang-docs" in ids


class TestPartitionerAndAdditiveTrainerM2:
    def test_partitioner_builds_4_loras_6_pillar10_cartridges_and_fails_on_dup_or_nc(
        self, tmp_path: Path
    ) -> None:
        from cartridge_forge.swarm_partitioner import (
            build_code_polyglot_cartridge_specs,
            build_code_polyglot_lora_specs,
        )

        lora_specs = build_code_polyglot_lora_specs(REAL_REGISTRY_PATH)
        cart_specs = build_code_polyglot_cartridge_specs(REAL_REGISTRY_PATH)

        assert len(lora_specs) == 4
        assert tuple(s["id"] for s in lora_specs) == EXPECTED_LORA_IDS
        for sp in lora_specs:
            assert sp["rank"] == 16
            assert sp["alpha"] == 32
            assert sp["replay_ratio"] >= 0.15
            assert sp["scope"] == "commercial_clean"

        assert len(cart_specs) == 6
        assert tuple(s["id"] for s in cart_specs) == EXPECTED_CARTRIDGE_IDS
        for csp in cart_specs:
            assert csp["pillar_id"] == 10
            assert csp["pillar"] == "polyglot_systems_dev"
            assert csp["entity_span_weight"] == pytest.approx(3.0)
            assert csp["scope"] == "commercial_clean"

        # Negative: NC license in registry -> ValueError
        bad_reg = copy.deepcopy(json.loads(REAL_REGISTRY_PATH.read_text(encoding="utf-8")))
        bad_reg["code_polyglot_expansion_sources"][0]["license"] = "cc-by-nc-4.0"
        bad_reg_path = tmp_path / "bad_nc_reg.json"
        bad_reg_path.write_text(json.dumps(bad_reg), encoding="utf-8")
        with pytest.raises(ValueError):
            build_code_polyglot_lora_specs(bad_reg_path)

        # Negative: duplicate cartridge/source ID -> ValueError
        dup_reg = copy.deepcopy(json.loads(REAL_REGISTRY_PATH.read_text(encoding="utf-8")))
        dup_entry = copy.deepcopy(dup_reg["code_polyglot_expansion_sources"][-1])
        dup_reg["code_polyglot_expansion_sources"].append(dup_entry)
        dup_reg_path = tmp_path / "dup_reg.json"
        dup_reg_path.write_text(json.dumps(dup_reg), encoding="utf-8")
        with pytest.raises(ValueError, match="Duplicate"):
            build_code_polyglot_cartridge_specs(dup_reg_path)

    def test_additive_trainer_across_all_3_models_and_delta_packaging(self, tmp_path: Path) -> None:
        import publish_release as pub
        from cartridge_forge.gguf_lora_trainer import GGUFReader
        from cartridge_forge.swarm_trainer import train_code_polyglot_expansion

        ds_root = _write_mini_polyglot_datasets_tree(tmp_path / "datasets")
        qwen_gguf = _build_mini_qwen35_gguf(tmp_path / "qwen35.gguf")
        ink_gguf = _build_mini_inkling2_gguf(tmp_path / "inkling2.gguf")
        qwen4_shard1, _, _ = _build_two_shard_qwen4exp_gguf(tmp_path / "qwen4", d_model=32, arch="qwen4_35b_a3b")

        out_dir = tmp_path / "swarm"
        (out_dir / "cartridges").mkdir(parents=True, exist_ok=True)

        # Seed 130 existing LoRAs and 272 existing cartridges (including 6 delta LoRAs + 12 P9 carts)
        existing_loras: list[dict[str, Any]] = []
        delta_6 = [
            "lora-terminal-ultraterminals-agent",
            "lora-sci-terminal-agent",
            "lora-sci-algo-vectorize",
            "lora-sci-stem-reasoning",
            "lora-sci-lean4-formal",
            "lora-sci-bio-chem",
        ]
        for sub in ("loras_qwen35", "loras_inkling2", "loras_qwen4_35b_a3b"):
            (out_dir / sub).mkdir(parents=True, exist_ok=True)
        for i in range(130):
            lid = delta_6[i] if i < 6 else f"lora-base-{i:03d}"
            for sub in ("loras_qwen35", "loras_inkling2", "loras_qwen4_35b_a3b"):
                (out_dir / sub / f"{lid}.gguf").write_bytes(b"GGUF")
            existing_loras.append(
                {
                    "id": lid,
                    "family_id": 2,
                    "family": "base",
                    "rank": 16,
                    "keywords": ["base"],
                    "licenses": ["apache-2.0"],
                    "qwen35_path": f"loras_qwen35/{lid}.gguf",
                    "inkling2_path": f"loras_inkling2/{lid}.gguf",
                    "qwen4_35b_a3b_path": f"loras_qwen4_35b_a3b/{lid}.gguf",
                }
            )

        existing_carts: list[dict[str, Any]] = []
        for i in range(272):
            cid = f"cart-p9-sci-{i + 1:03d}" if i < 12 else f"cart-p1-base-{i:03d}"
            pid = 9 if i < 12 else 1
            (out_dir / "cartridges" / f"{cid}.kvtc").write_bytes(b"KVTC")
            (out_dir / "cartridges" / f"{cid}.codec.npz").write_bytes(b"NPZ")
            (out_dir / "cartridges" / f"{cid}.meta.json").write_text(
                json.dumps({"cartridge_id": cid, "pillar_id": pid, "scope": "commercial_clean", "license": "apache-2.0"}),
                encoding="utf-8",
            )
            existing_carts.append(
                {
                    "id": cid,
                    "pillar_id": pid,
                    "pillar": "science_stem_reference" if pid == 9 else "czech_eu_legislation",
                    "scope": "commercial_clean",
                    "license": "apache-2.0",
                    "kvtc_path": f"cartridges/{cid}.kvtc",
                    "codec_path": f"cartridges/{cid}.codec.npz",
                    "meta_path": f"cartridges/{cid}.meta.json",
                    "anchor_summary": "existing anchor",
                }
            )

        idx_path = out_dir / "swarm_index.json"
        idx_path.write_text(
            json.dumps(
                {
                    "schema_version": "5.0.0",
                    "commercial_only": True,
                    "loras": existing_loras,
                    "cartridges": existing_carts,
                    "summary": {},
                }
            ),
            encoding="utf-8",
        )

        # CLI --dry-run check
        dry_rc = subprocess.run(
            [
                sys.executable,
                "-m",
                "cartridge_forge.swarm_trainer",
                "--code-polyglot-expansion",
                "--datasets",
                str(REAL_REGISTRY_PATH),
                "--datasets-root",
                str(ds_root),
                "--output-dir",
                str(tmp_path / "dry_out"),
                "--dry-run",
            ],
            cwd=str(REPO_ROOT),
            env=_subproc_env(),
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert dry_rc.returncode == 0, dry_rc.stderr
        dry_json = json.loads(dry_rc.stdout)
        assert dry_json["status"] == "DRY_RUN"
        assert dry_json["code_polyglot_loras"] == 4
        assert dry_json["code_polyglot_cartridges"] == 6

        # Train all 3 models (qwen35, inkling2_loop, qwen4_35b_a3b) + 6 Pillar-10 cartridges
        res = train_code_polyglot_expansion(
            datasets_registry=REAL_REGISTRY_PATH,
            datasets_root=ds_root,
            qwen_gguf=qwen_gguf,
            inkling_gguf=ink_gguf,
            qwen4_gguf=qwen4_shard1,
            output_dir=out_dir,
            swarm_index_path=idx_path,
            workers=1,
            rank=16,
            alpha=32.0,
            steps=12,
            resume_if_valid=False,
        )
        assert res["status"] == "PASS"
        assert res["code_polyglot_loras_trained"] == 4
        assert res["qwen35_loras_trained"] == 4
        assert res["inkling2_loras_trained"] == 4
        assert res["qwen4_35b_a3b_loras_trained"] == 4
        assert res["code_polyglot_cartridges_distilled"] == 6
        assert res["total_indexed_loras"] == 134
        assert res["total_indexed_cartridges"] == 278
        assert res["min_kvtc_compression_ratio"] >= 16.0
        assert res["min_kvtc_cosine_similarity"] >= 0.995
        assert res["cc_by_nc_in_loras"] == 0

        for rec in res["loras"]:
            assert rec["qwen35"]["val_loss_after"] < rec["qwen35"]["val_loss_before"]
            assert rec["inkling2"]["val_loss_after"] < rec["inkling2"]["val_loss_before"]
            assert rec["qwen4_35b_a3b"]["val_loss_after"] < rec["qwen4_35b_a3b"]["val_loss_before"]
            scaled = set(rec["inkling2"]["scaled_loop_tensors"])
            assert scaled and all(6 <= int(re.search(r"blk\.(\d+)\.", t).group(1)) <= 17 for t in scaled)  # type: ignore[union-attr]
            with GGUFReader(rec["qwen4_35b_a3b"]["output_path"]) as rdr:
                assert float(rdr.metadata.get("adapter.lora.alpha", 0.0)) == pytest.approx(32.0)

        # Reuse cartridges pass + publish_release delta expansion folds all 10 delta LoRAs + 18 cartridges into science_ultraterminals_expansion.tar.gz
        delta_stage = tmp_path / "delta_stage"
        delta_res = pub.run_delta_expansion_stage(
            swarm_dir=out_dir,
            stage_dir=delta_stage,
            receipt_out=tmp_path / "delta_receipt.json",
            dry_run=False,
        )
        assert delta_res["counts"]["delta_pillar9_cartridges"] == 12
        assert delta_res["counts"]["delta_pillar10_cartridges"] == 6
        assert delta_res["counts"]["delta_qwen35_loras"] == 10
        assert delta_res["counts"]["delta_inkling2_loras"] == 10
        assert delta_res["counts"]["delta_qwen4_loras"] == 10
        with tarfile.open(delta_stage / "science_ultraterminals_expansion.tar.gz", "r:gz") as tf:
            names = {m.name for m in tf.getmembers() if m.isfile()}
        assert "loras_qwen4_35b_a3b/lora-code-polyglot-systems.gguf" in names
        assert "loras_inkling2/lora-code-concise-diff-apply.gguf" in names
        assert "cartridges/cart-p10-dev-002-rust-cargo-reference.kvtc" in names


class TestGatewayPillar10RoutingM3:
    def test_routes_all_10_pillar10_tokens_and_preserves_hotpool_le_16(self, tmp_path: Path) -> None:
        from cartridge_forge.swarm_gateway import (
            CODE_POLYGLOT_ROUTING_KEYWORDS,
            HOTPOOL_LORA_IDS,
        )
        from cartridge_forge.swarm_trainer import (
            load_swarm_gateway_from_index,
            train_code_polyglot_expansion,
        )
        from cartridge_forge.vllm_orchestrator import _CARTRIDGE_PILLAR_KEYWORDS

        assert len(HOTPOOL_LORA_IDS) <= 16
        assert 10 in _CARTRIDGE_PILLAR_KEYWORDS
        assert set(PILLAR10_TOKENS).issubset(set(CODE_POLYGLOT_ROUTING_KEYWORDS))

        ds_root = _write_mini_polyglot_datasets_tree(tmp_path / "datasets")
        qwen4_shard1, _, _ = _build_two_shard_qwen4exp_gguf(tmp_path / "q4", d_model=32, arch="qwen4_35b_a3b")
        out_dir = tmp_path / "gw_swarm"
        (out_dir / "cartridges").mkdir(parents=True, exist_ok=True)

        # Seed 20 Pillar-1 base cartridges so median similarity reflects a multi-pillar index
        base_carts: list[dict[str, Any]] = []
        for i in range(20):
            cid = f"cart-p1-base-{i:03d}"
            (out_dir / "cartridges" / f"{cid}.meta.json").write_text(
                json.dumps({"cartridge_id": cid, "anchor_summary": "Czech civil law § 42"}),
                encoding="utf-8",
            )
            (out_dir / "cartridges" / f"{cid}.kvtc").write_bytes(b"KVTC")
            (out_dir / "cartridges" / f"{cid}.codec.npz").write_bytes(b"NPZ")
            base_carts.append(
                {
                    "id": cid,
                    "pillar_id": 1,
                    "pillar": "czech_eu_legislation",
                    "scope": "commercial_clean",
                    "license": "apache-2.0",
                    "kvtc_path": f"cartridges/{cid}.kvtc",
                    "codec_path": f"cartridges/{cid}.codec.npz",
                    "meta_path": f"cartridges/{cid}.meta.json",
                    "anchor_summary": "Czech civil law",
                }
            )
        (out_dir / "swarm_index.json").write_text(
            json.dumps({"schema_version": "5.0.0", "commercial_only": True, "loras": [], "cartridges": base_carts}),
            encoding="utf-8",
        )

        res = train_code_polyglot_expansion(
            datasets_registry=REAL_REGISTRY_PATH,
            datasets_root=ds_root,
            qwen4_gguf=qwen4_shard1,
            output_dir=out_dir,
            workers=1,
            steps=10,
            resume_if_valid=False,
        )

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/lora-adapters" and request.method == "GET":
                return httpx.Response(200, json=[])
            return httpx.Response(
                200,
                json={"choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]},
            )

        gw = load_swarm_gateway_from_index(res["swarm_index_path"], transport=httpx.MockTransport(handler))

        expected_cart_map = {
            "cmake": "cart-p10-dev-001-cpp-cmake-guidelines",
            "googletest": "cart-p10-dev-001-cpp-cmake-guidelines",
            "cargo": "cart-p10-dev-002-rust-cargo-reference",
            "borrow": "cart-p10-dev-002-rust-cargo-reference",
            "cobra": "cart-p10-dev-003-go-stdlib-cobra",
            "tsconfig": "cart-p10-dev-004-typescript-handbook",
            "mockito": "cart-p10-dev-005-java-jackson-mockito",
            "jackson": "cart-p10-dev-005-java-jackson-mockito",
            "clang": "cart-p10-dev-006-clang-gitdiff-diagnostics",
            "gitdiff": "cart-p10-dev-006-clang-gitdiff-diagnostics",
        }
        for tok, expected_cid in expected_cart_map.items():
            _, _, _, meta, _ = gw._prepare_routed_request(
                {
                    "model": "qwen4-35b-a3b",
                    "messages": [{"role": "user", "content": f"Fix build issue involving {tok} configuration."}],
                }
            )
            assert any(lid.startswith("lora-code-") for lid in meta["selected_loras"]), (
                f"Token '{tok}' failed to route lora-code-*: {meta['selected_loras']}"
            )
            assert expected_cid in meta["selected_cartridges"], (
                f"Token '{tok}' failed to route '{expected_cid}': {meta['selected_cartridges']} (margin={meta.get('cartridge_margin')})"
            )
            assert len(meta["selected_loras"]) <= 3

        # Negative: unrelated prompt does not false-trigger Pillar-10 or lora-code-*
        _, _, _, non_code_meta, _ = gw._prepare_routed_request(
            {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "Summarize the quarterly budget meeting notes."}],
            }
        )
        assert not any(lid.startswith("lora-code-") for lid in non_code_meta["selected_loras"])
        assert not any(cid.startswith("cart-p10-dev-") for cid in non_code_meta["selected_cartridges"])

    def test_fetcher_streaming_quarantine_resume_cache_and_reuse_super_mini(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        import types
        import fetch_code_polyglot_datasets as fetcher
        from cartridge_forge.swarm_trainer import train_code_polyglot_expansion

        # 1. Mocked HF multi-config/multi-split streaming + quarantine stripping + resume cache
        mini_reg = {
            "schema_version": "5.0.0",
            "code_polyglot_expansion_sources": [
                {
                    "id": "ByteDance-Seed/Multi-SWE-RL",
                    "manifest_key": "ByteDance-Seed__Multi-SWE-RL",
                    "bucket": "huggingface",
                    "local_path": "datasets/huggingface/ByteDance-Seed__Multi-SWE-RL",
                    "license": "apache-2.0",
                    "role": "lora_train",
                    "source_type": "hf_dataset",
                    "row_license_filter": True,
                    "max_rows": 50,
                    "estimated_gb": 0.1,
                }
            ],
        }
        reg_p = tmp_path / "mini_reg.json"
        reg_p.write_text(json.dumps(mini_reg), encoding="utf-8")
        q_p = tmp_path / "quarantine.jsonl"
        q_p.write_text(
            json.dumps({"instance_id": "swe__leak-1", "repo": "org/a", "base_commit": "c1"}) + "\n",
            encoding="utf-8",
        )

        class FakeInfo:
            card_data = types.SimpleNamespace(license="other")
            siblings: list[Any] = []

        class FakeHfApi:
            def dataset_info(self, ds_id: str) -> Any:
                return FakeInfo()

        def fake_load_dataset(ds_id: str, name: str | None = None, split: str = "train", streaming: bool = True) -> Any:
            return iter(
                [
                    {"instance_id": "swe__leak-1", "repo": "org/a", "base_commit": "c1", "license": "mit", "text": "leak"},
                    {"instance_id": "gpl__bad-2", "repo": "git/git", "base_commit": "c2", "license": "gpl-2.0", "text": "bad"},
                    {"instance_id": "clean__ok-3", "repo": "fmtlib/fmt", "base_commit": "c3", "license": "mit", "text": "ok"},
                ]
            )

        monkeypatch.setitem(
            sys.modules,
            "huggingface_hub",
            types.SimpleNamespace(HfApi=FakeHfApi, snapshot_download=lambda **kw: None),
        )
        monkeypatch.setitem(
            sys.modules,
            "datasets",
            types.SimpleNamespace(
                get_dataset_config_names=lambda ds_id: ["default"],
                get_dataset_split_names=lambda ds_id, cfg: ["test"],
                load_dataset=fake_load_dataset,
            ),
        )

        fetch_res = fetcher.run_fetch(
            registry_path=reg_p,
            output_root=tmp_path,
            dry_run=False,
            quarantine_paths=[q_p],
        )
        assert fetch_res["quarantine_stripped_total"] == 1
        assert fetch_res["license_or_repo_stripped_total"] == 1
        out_jsonl = tmp_path / "datasets" / "huggingface" / "ByteDance-Seed__Multi-SWE-RL" / "default__test.jsonl"
        lines = out_jsonl.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 1 and "clean__ok-3" in lines[0]

        # Second run hits resume cache without calling load_dataset again
        monkeypatch.setitem(
            sys.modules,
            "datasets",
            types.SimpleNamespace(
                get_dataset_config_names=lambda ds_id: (_ for _ in ()).throw(AssertionError("Should use cache")),
                get_dataset_split_names=lambda ds_id, cfg: ["test"],
                load_dataset=fake_load_dataset,
            ),
        )
        cached_res = fetcher.run_fetch(
            registry_path=reg_p,
            output_root=tmp_path,
            dry_run=False,
            quarantine_paths=[q_p],
        )
        assert cached_res["status"] == "ok"

        # 2. Reuse cartridges + redistill Qwen4 Super-Mini
        ds_root = _write_mini_polyglot_datasets_tree(tmp_path / "poly_ds")
        q4_shard1, _, _ = _build_two_shard_qwen4exp_gguf(tmp_path / "q4_sm", d_model=32, arch="qwen4_35b_a3b")
        out_first = tmp_path / "swarm_first"
        res_first = train_code_polyglot_expansion(
            datasets_registry=REAL_REGISTRY_PATH,
            datasets_root=ds_root,
            qwen4_gguf=q4_shard1,
            output_dir=out_first,
            workers=1,
            steps=8,
            resume_if_valid=False,
        )
        assert res_first["code_polyglot_cartridges_distilled"] == 6

        out_reuse = tmp_path / "swarm_reuse"
        res_reuse = train_code_polyglot_expansion(
            datasets_registry=REAL_REGISTRY_PATH,
            datasets_root=ds_root,
            qwen4_gguf=q4_shard1,
            output_dir=out_reuse,
            workers=1,
            steps=8,
            reuse_cartridges_dir=out_first / "cartridges",
            redistill_qwen4_super_mini=True,
            qwen4_min_energy=0.80,
            resume_if_valid=False,
        )
        assert res_reuse["reused_cartridges_count"] == 6
        assert res_reuse["qwen4_35b_a3b_super_mini"]["target_rank"] == 24
        assert res_reuse["qwen4_35b_a3b_super_mini"]["mean_energy_retained"] >= 0.80

        # 3. Hygiene check: zero hardware SKUs, private hostnames, throughput strings, RFC1918, or lint suppressions
        forbidden_re = re.compile(
            r"(?:" + "dl" + "580|" + "396" + "0x|" + "48" + "80|" + "rtx" + r"\s*3080|" + "tok" + "/s|" + r"#\s*" + "noqa)",
            re.IGNORECASE,
        )
        rfc1918_re = re.compile(
            r"\b(?:192\.168\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[0-1])\.\d{1,3}\.\d{1,3})\b"
        )
        for rel in (
            "configs/commercial_datasets_v5.json",
            "scripts/fetch_code_polyglot_datasets.py",
            "scripts/fetch_all_datasets.py",
            "scripts/publish_release.py",
            "src/cartridge_forge/swarm_partitioner.py",
            "src/cartridge_forge/swarm_trainer.py",
            "src/cartridge_forge/swarm_gateway.py",
            "src/cartridge_forge/vllm_orchestrator.py",
            "src/cartridge_forge/trajectory_ir.py",
            "tests/test_code_polyglot_expansion.py",
        ):
            txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
            assert not forbidden_re.search(txt), f"Forbidden token or noqa in {rel}"
            assert not rfc1918_re.search(txt), f"RFC1918 IP leaked in {rel}"
