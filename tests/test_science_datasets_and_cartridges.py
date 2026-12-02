"""Comprehensive M1..M5 test suite for Terminal-Bench-Science 0.1 datasets, LoRAs, KVTC cartridges, and Harbor runner."""

from __future__ import annotations

import copy
import json
import re
import sys
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from cartridge_forge.gguf_lora_trainer import (  # noqa: E402
    GGUFReader,
    GGUFLoRATrainerError,
    train_lora_from_base_gguf,
)
from cartridge_forge.swarm_gateway import (  # noqa: E402
    HOTPOOL_LORA_IDS,
    SCIENCE_ROUTING_KEYWORDS,
)
from cartridge_forge.swarm_partitioner import (  # noqa: E402
    build_science_cartridge_specs,
    build_science_lora_specs,
)
from cartridge_forge.swarm_trainer import (  # noqa: E402
    _compute_science_aware_span_weights,
    load_swarm_gateway_from_index,
    train_science_expansion,
)
from cartridge_forge.trajectory_ir import (  # noqa: E402
    SwarmPartitionOrBenchmarkError,
    verify_dataset_license as verify_ir_license,
)
from cartridge_forge.vllm_orchestrator import (  # noqa: E402
    _CARTRIDGE_PILLAR_KEYWORDS,
    compose_loras_direct_sum,
)
from tests.test_gguf_lora_trainer import (  # noqa: E402
    _build_mini_inkling2_gguf,
    _build_mini_qwen35_gguf,
    _build_synthetic_gguf,
    _encode_q8_0,
    _make_mini_vocab,
    _GGML_TYPE_F16,
    _GGML_TYPE_F32,
    _GGML_TYPE_Q8_0,
    _GGUF_TYPE_ARRAY,
    _GGUF_TYPE_STRING,
    _GGUF_TYPE_UINT32,
)

REAL_REGISTRY_PATH = REPO_ROOT / "configs" / "commercial_datasets_v5.json"
TB_SCIENCE_MANIFEST_PATH = REPO_ROOT / "configs" / "tb_science_manifest.json"


def _write_mini_science_datasets_tree(root: Path) -> Path:
    """Populate a compact multi-source science datasets tree covering replay, 5 LoRAs, and 12 cartridges."""
    # Replay pool (commercial_clean)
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
    sci_entries = list(registry.get("science_expansion_sources") or [])

    domain_snippets: dict[str, str] = {
        "nvidia__Nemotron-Terminal-Corpus": "bash terminal docker harbor pytest grep awk sed pipeline",
        "open-thoughts__OpenThoughts-Agent-SFT-100K": "python async shell subprocess stdout stderr exit_code",
        "Kwai-Klear__SWE-smith-mini_swe_agent_plus-trajectories-66k": "git diff patch pytest traceback debug",
        "westenfelder__NL2SH-ALFA": "find xargs tar gzip chmod chown systemctl bash",
        "nvidia__OpenCodeReasoning-2": "scipy.linalg.svd numpy vectorize algorithm cpp complexity",
        "nvidia__Nemotron-Science-v1": "astropy cosmology planck18 physics chemistry thermodynamics",
        "nvidia__OpenScienceReasoning-2": "hamiltonian eigenvalue entropy boltzmann 1.380649e-23",
        "open-thoughts__OpenThoughts3-1.2M": "math integral differential equation conservation momentum",
        "project-numina__NuminaMath-LEAN": "theorem lean4 mathlib ring simp linarith omega proof",
        "Goedel-LM__RL_dataset_V2": "lemma tactic induction rw exact apply mathlib4",
        "mathlib-initiative__mathlib-tactics": "tactic norm_num field_simp aesop lean4",
        "jablonkagroup__chempile-instruction": "rdkit smiles molecule molwt bio python reaction",
        "zjunlp__Mol-Instructions": "protein sequence smiles rdkit binding affinity",
        "scipy": "scipy.linalg.svd scipy.optimize.minimize sparse csr_matrix 1.5e-8",
        "astropy": "astropy.coordinates.SkyCoord astropy.cosmology.Planck18 units kpc",
        "scanpy": "scanpy.pp.pca scanpy.tl.leiden scRNA-seq umap clustering",
        "anndata": "anndata.AnnData obs var layers sparse matrix",
        "biopython": "Bio.SeqIO fasta sequence alignment translation",
        "rdkit": "rdkit.Chem.MolFromSmilesDescriptors TanimotoSimilarity MolWt",
        "samtools": "samtools sort index flagstat bam cram alignment",
        "bcftools": "bcftools mpileup call filter vcf bcf",
        "pysam": "pysam.AlignmentFile fetch pileup cigar bam",
        "gdal": "gdalwarp gdal_translate EPSG:4326 GeoTIFF projection",
        "rasterio": "rasterio.open reproject window transform crs",
        "xarray": "xarray.open_dataset netcdf coords groupby anomaly",
        "pymatgen": "pymatgen.core.Structure POSCAR CIF bandgap",
        "ase": "ase.io.read ase.optimize.BFGS atoms energy",
        "r-bioconductor": "Rscript DESeq2 GenomicRanges SummarizedExperiment bioconductor",
        "mathlib4-docs": "Mathlib4 Lean4 tactic ring_nf simp_all linarith",
        "nist-codata": (
            "CODATA 2022 Planck constant h = 6.62607015e-34 J*Hz^-1; "
            "Boltzmann constant k = 1.380649e-23 J*K^-1; "
            "Avogadro constant N_A = 6.02214076e23 mol^-1."
        ),
        "crumb__openstax-text": "OpenStax physics calculus thermodynamics wave equation",
        "common-pile__libretexts": "LibreTexts chemistry equilibrium stoichiometry quantum",
        "dougiefresh__manpages": "manpages bash grep find awk sort sed permissions",
        "R2MED__Bioinformatics": "R2MED bioinformatics differential expression pathway",
        "common-pile__stackexchange_filtered": "stackexchange scicomp bioinformatics physics astronomy stats",
        "common-pile__arxiv_papers_filtered": "arxiv astro-ph hep-th math.AG theorem proof",
    }

    for entry in sci_entries:
        rel_path = Path(entry["local_path"])
        # Map datasets/... -> root/...
        sub_parts = rel_path.parts[1:] if rel_path.parts and rel_path.parts[0] == "datasets" else rel_path.parts
        target_dir = root.joinpath(*sub_parts)
        target_dir.mkdir(parents=True, exist_ok=True)
        mkey = str(entry["manifest_key"])
        snippet = domain_snippets.get(mkey, f"{mkey} science reference python")

        if entry.get("role") == "lora_train":
            rows = [
                {
                    "prompt": f"Solve {mkey} task {i}: {snippet}",
                    "response": f"def solve_{i}(): return '{snippet}'  # step {i} id={i + 10}",
                }
                for i in range(12)
            ]
            (target_dir / "train.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n",
                encoding="utf-8",
            )
        else:
            doc_lines = [f"# {mkey} Reference Guide"] + [
                f"Section {i}: {snippet} with threshold 1.{i}5e-6 and call fn_{i}(x={100 + i})."
                for i in range(1, 12)
            ]
            (target_dir / "reference.md").write_text("\n\n".join(doc_lines) + "\n", encoding="utf-8")

    return root


class TestRegistryAndLicenseGateM1:
    def test_commercial_registry_preserves_124_base_and_clean_science_expansion(self) -> None:
        import fetch_science_datasets

        assert REAL_REGISTRY_PATH.is_file()
        data = json.loads(REAL_REGISTRY_PATH.read_text(encoding="utf-8"))

        base_sources = data["sources"]
        assert len(base_sources) == 124

        sci_sources = data["science_expansion_sources"]
        assert len(sci_sources) >= 30

        banned_markers = ("megascience", "chempile-education", "chempile-paper", "camel-ai")
        for entry in sci_sources:
            ds_id = str(entry["id"])
            role = str(entry["role"]).lower()
            assert role in {"lora_train", "cartridge_commercial"}
            assert not any(b in ds_id.lower() for b in banned_markers), f"Banned dataset leaked: {ds_id}"
            assert fetch_science_datasets.verify_dataset_license(entry.get("license"), ds_id) is True

    def test_verify_dataset_license_rejects_forbidden_licenses_and_banned_ids(self) -> None:
        import fetch_science_datasets

        for bad_lic in (
            "cc-by-nc-4.0",
            "cc-by-nc-sa-4.0",
            "gpl-3.0",
            "agpl-3.0",
            "lgpl-2.1",
            "cc-by-nd-4.0",
            "eval_only",
            "personal_homelab_cartridge_only",
            "",
            None,
            ["mit", "cc-by-nc-4.0"],
        ):
            with pytest.raises(ValueError):
                fetch_science_datasets.verify_dataset_license(bad_lic, "org/valid-science-ds")

        for banned_id in (
            "MegaScience/MegaScience",
            "jablonkagroup/chempile-education",
            "jablonkagroup/chempile-paper",
            "camel-ai/physics",
        ):
            with pytest.raises(ValueError, match="banned"):
                fetch_science_datasets.verify_dataset_license("apache-2.0", banned_id)

        with pytest.raises(SwarmPartitionOrBenchmarkError):
            verify_ir_license({"id": "eval_ds", "role": "eval_only", "license": "mit"}, target="lora")
        with pytest.raises(SwarmPartitionOrBenchmarkError):
            verify_ir_license({"id": "nc_ds", "role": "lora_train", "license": "cc-by-nc-4.0"}, target="lora")


class TestScienceFetcherDryRunAndPathSecurityM2:
    def test_fetch_science_datasets_dry_run_sha256_relative_dirs_and_budget(self, tmp_path: Path) -> None:
        import fetch_science_datasets

        rc = fetch_science_datasets.main(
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

        manifest_file = tmp_path / "datasets" / "sci_docs" / "science_fetch_manifest.json"
        assert manifest_file.is_file()
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))

        assert manifest["dry_run"] is True
        assert manifest["total_estimated_gb"] <= 45.0
        assert re.fullmatch(r"[0-9a-f]{64}", manifest["manifest_sha256"])

        ids = {e["id"] for e in manifest["entries"]}
        assert "common-pile/stackexchange_filtered" in ids
        assert "nist-codata" in ids

        for entry in manifest["entries"]:
            lp = str(entry["local_path"])
            assert lp.startswith("datasets/huggingface/") or lp.startswith("datasets/sci_docs/")
            assert ".." not in lp and not lp.startswith("/")
            assert len(entry["files"]) >= 1
            assert re.fullmatch(r"[0-9a-f]{64}", entry["files"][0]["sha256"])

    def test_fetcher_rejects_path_traversal_home_dir_and_budget_overflow(self, tmp_path: Path) -> None:
        import fetch_science_datasets

        bad_paths = [
            "datasets/huggingface/../../escape",
            "../outside",
            str(Path.home() / "datasets" / "huggingface" / "leak"),
            "/tmp/datasets/huggingface/abs",
            "C:" + "/Users/example/datasets/huggingface/win",
            "datasets/unapproved/foo",
        ]
        for bad in bad_paths:
            with pytest.raises(ValueError):
                fetch_science_datasets.resolve_safe_path(tmp_path, bad)

        with pytest.raises(ValueError, match="exceeds --max-gb"):
            fetch_science_datasets.load_science_entries(REAL_REGISTRY_PATH, max_gb=1.0)

        # Negative registry with eval_only role fails closed in CLI
        bad_reg = copy.deepcopy(json.loads(REAL_REGISTRY_PATH.read_text(encoding="utf-8")))
        bad_reg["science_expansion_sources"].append(
            {
                "id": "bad/eval-leak",
                "manifest_key": "bad__eval-leak",
                "bucket": "huggingface",
                "local_path": "datasets/huggingface/bad__eval-leak",
                "license": "mit",
                "role": "eval_only",
                "estimated_gb": 0.1,
            }
        )
        bad_reg_path = tmp_path / "bad_reg.json"
        bad_reg_path.write_text(json.dumps(bad_reg), encoding="utf-8")
        assert (
            fetch_science_datasets.main(
                ["--dry-run", "--output-root", str(tmp_path), "--registry", str(bad_reg_path)]
            )
            == 1
        )


class TestScienceLoRATrainingM3:
    def test_5_science_loras_train_loss_drop_inkling_loop_scale_and_additive_index(
        self, tmp_path: Path
    ) -> None:
        lora_specs = build_science_lora_specs(REAL_REGISTRY_PATH)
        assert len(lora_specs) == 5
        expected_ids = {
            "lora-sci-terminal-agent",
            "lora-sci-algo-vectorize",
            "lora-sci-stem-reasoning",
            "lora-sci-lean4-formal",
            "lora-sci-bio-chem",
        }
        assert {sp["id"] for sp in lora_specs} == expected_ids
        for sp in lora_specs:
            assert sp["rank"] == 16
            assert sp["alpha"] == 32
            assert sp["replay_ratio"] >= 0.15
            assert sp["scope"] == "commercial_clean"

        ds_root = _write_mini_science_datasets_tree(tmp_path / "datasets")
        qwen_gguf = _build_mini_qwen35_gguf(tmp_path / "qwen35_mini.gguf")
        ink_gguf = _build_mini_inkling2_gguf(tmp_path / "inkling2_mini.gguf")
        out_dir = tmp_path / "swarm_out"
        out_dir.mkdir(parents=True, exist_ok=True)

        # Seed an existing 125-LoRA swarm_index.json to verify strictly additive updates
        existing_loras = [
            {
                "id": f"lora-base-{i:03d}",
                "family_id": (i % 9) + 1,
                "family": "base",
                "rank": 16,
                "keywords": ["base"],
                "licenses": ["apache-2.0"],
                "qwen35": {"val_loss_before": 2.0, "val_loss_after": 1.5},
                "inkling2": {"val_loss_before": 2.0, "val_loss_after": 1.5},
            }
            for i in range(125)
        ]
        idx_path = out_dir / "swarm_index.json"
        idx_path.write_text(
            json.dumps(
                {
                    "schema_version": "5.0.0",
                    "commercial_only": True,
                    "loras": existing_loras,
                    "cartridges": [{"id": "cart-base-001", "pillar_id": 1, "scope": "commercial_clean"}],
                    "summary": {},
                }
            ),
            encoding="utf-8",
        )

        res = train_science_expansion(
            datasets_registry=REAL_REGISTRY_PATH,
            datasets_root=ds_root,
            qwen_gguf=qwen_gguf,
            inkling_gguf=ink_gguf,
            output_dir=out_dir,
            swarm_index_path=idx_path,
            workers=1,
            rank=16,
            alpha=32.0,
            steps=16,
            resume_if_valid=False,
        )

        assert res["status"] == "PASS"
        assert res["science_loras_trained"] == 5
        assert res["qwen35_loras_trained"] == 5
        assert res["inkling2_loras_trained"] == 5
        assert res["cc_by_nc_in_loras"] == 0
        assert res["all_loras_loss_dropped"] is True
        assert res["total_indexed_loras"] == 130  # 125 preserved + 5 additive

        for rec in res["loras"]:
            q = rec["qwen35"]
            ink = rec["inkling2"]
            assert q["rank"] == 16 and q["alpha"] == 32.0
            assert q["val_loss_after"] < q["val_loss_before"]
            assert ink["rank"] == 16 and ink["alpha"] == 32.0
            assert ink["val_loss_after"] < ink["val_loss_before"]

            # Inkling alpha/3 loop scaling on blk.6..17 only (blk.0 and blk.20 unscaled)
            scaled = set(ink["scaled_loop_tensors"])
            assert scaled, f"Expected scaled loop tensors for {rec['id']}"
            for tname in scaled:
                m = re.search(r"blk\.(\d+)\.", tname)
                assert m is not None and 6 <= int(m.group(1)) <= 17
            assert not any("blk.0." in t or "blk.20." in t for t in scaled)

            with GGUFReader(ink["output_path"]) as rdr:
                assert float(rdr.metadata.get("adapter.lora.alpha", 0.0)) == pytest.approx(32.0)
                a_t = rdr.read_or_project_tensor_f32(f"{sorted(scaled)[0]}.lora_a")
                assert a_t.shape[0] == 16

        updated_idx = json.loads(idx_path.read_text(encoding="utf-8"))
        idx_lora_ids = {item["id"] for item in updated_idx["loras"]}
        assert len(updated_idx["loras"]) == 130
        assert expected_ids.issubset(idx_lora_ids)
        assert "lora-base-000" in idx_lora_ids
        assert "lora-base-124" in idx_lora_ids

    def test_rejects_low_replay_floor_and_unlooped_inkling2(self, tmp_path: Path) -> None:
        qwen_gguf = _build_mini_qwen35_gguf(tmp_path / "qwen_neg.gguf")
        # 1 replay / 10 train = 10% < 15% floor
        with pytest.raises(GGUFLoRATrainerError, match="0.15"):
            train_lora_from_base_gguf(
                qwen_gguf,
                train_samples=[f"select id from users limit {i}" for i in range(10)],
                replay_samples=["select name from users"],
                rank=16,
                alpha=32.0,
                steps=4,
                output_path=tmp_path / "bad_replay.gguf",
            )

        # Build an Inkling2 GGUF with num_loops=1 (missing loop metadata for alpha/3 scaling)
        d_model, vocab_size = 32, 64
        tokens = _make_mini_vocab(vocab_size)
        rng = np.random.default_rng(19)
        bad_ink = _build_synthetic_gguf(
            tmp_path / "bad_ink.gguf",
            metadata={
                "general.architecture": (_GGUF_TYPE_STRING, "inkling2"),
                "inkling2.embedding_length": (_GGUF_TYPE_UINT32, d_model),
                "inkling2.block_count": (_GGUF_TYPE_UINT32, 24),
                "inkling2.num_loops": (_GGUF_TYPE_UINT32, 1),
                "tokenizer.ggml.tokens": (_GGUF_TYPE_ARRAY, (_GGUF_TYPE_STRING, tokens)),
            },
            tensors=[
                ("token_embd.weight", [d_model, vocab_size], _GGML_TYPE_Q8_0, _encode_q8_0(rng.normal(size=(vocab_size, d_model)).astype(np.float32))),
                ("output.weight", [d_model, vocab_size], _GGML_TYPE_F16, rng.normal(size=(vocab_size, d_model)).astype(np.float16).tobytes()),
                ("blk.0.attn_q.weight", [d_model, d_model], _GGML_TYPE_F32, rng.normal(size=(d_model, d_model)).astype(np.float32).tobytes()),
            ],
        )
        ds_root = _write_mini_science_datasets_tree(tmp_path / "ds_neg")
        with pytest.raises(GGUFLoRATrainerError, match="num_loops"):
            train_science_expansion(
                datasets_registry=REAL_REGISTRY_PATH,
                datasets_root=ds_root,
                inkling_gguf=bad_ink,
                output_dir=tmp_path / "out_neg",
                workers=1,
            )


class TestScienceCartridgesAndGatewayM4:
    def test_12_pillar9_cartridges_kvtc_codata_weights_and_gateway_routing(
        self, tmp_path: Path
    ) -> None:
        cart_specs = build_science_cartridge_specs(REAL_REGISTRY_PATH)
        assert len(cart_specs) == 12
        for csp in cart_specs:
            assert csp["pillar_id"] == 9
            assert csp["scope"] == "commercial_clean"
            assert csp["entity_span_weight"] == pytest.approx(3.0)

        # Verify w_t=3.0 span weighting on CODATA scientific notation & units vs stopwords
        toks = ["the", "CODATA", "constant", "6.62607015e-34", "Hz^-1", "svd(a)"]
        w = _compute_science_aware_span_weights(toks, base_weight=1.0, entity_weight=3.0)
        assert w[0] == pytest.approx(1.0)
        assert w[1] == pytest.approx(3.0)
        assert w[3] == pytest.approx(3.0)
        assert w[4] == pytest.approx(3.0)
        assert w[5] == pytest.approx(3.0)

        ds_root = _write_mini_science_datasets_tree(tmp_path / "datasets")
        out_dir = tmp_path / "swarm_carts"
        (out_dir / "cartridges").mkdir(parents=True, exist_ok=True)
        # Seed 20 Pillar-1 base cartridges so median similarity reflects a multi-pillar index
        base_carts: list[dict[str, Any]] = []
        for i in range(20):
            cid = f"cart-p1-base-{i:03d}"
            meta_p = out_dir / "cartridges" / f"{cid}.meta.json"
            kvtc_p = out_dir / "cartridges" / f"{cid}.kvtc"
            codec_p = out_dir / "cartridges" / f"{cid}.codec.npz"
            meta_p.write_text(
                json.dumps({"cartridge_id": cid, "anchor_summary": "Czech civil law § 42"}),
                encoding="utf-8",
            )
            kvtc_p.write_bytes(b"KVTC")
            codec_p.write_bytes(b"NPZ")
            base_carts.append(
                {
                    "id": cid,
                    "pillar_id": 1,
                    "pillar": "czech_eu_legislation",
                    "scope": "commercial_clean",
                    "license": "apache-2.0",
                    "kvtc_path": kvtc_p.as_posix(),
                    "codec_path": codec_p.as_posix(),
                    "meta_path": meta_p.as_posix(),
                    "anchor_summary": "Czech civil law",
                }
            )
        (out_dir / "swarm_index.json").write_text(
            json.dumps({"schema_version": "5.0.0", "commercial_only": True, "loras": [], "cartridges": base_carts}),
            encoding="utf-8",
        )

        qwen_gguf = _build_mini_qwen35_gguf(tmp_path / "qwen_c.gguf")
        res = train_science_expansion(
            datasets_registry=REAL_REGISTRY_PATH,
            datasets_root=ds_root,
            qwen_gguf=qwen_gguf,
            output_dir=out_dir,
            workers=1,
            steps=12,
            resume_if_valid=False,
        )
        assert res["science_cartridges_distilled"] == 12
        assert res["total_indexed_cartridges"] == 32
        assert res["min_kvtc_compression_ratio"] >= 16.0
        assert res["min_kvtc_cosine_similarity"] >= 0.995
        for c_rec in res["cartridges"]:
            assert c_rec["compression_ratio"] >= 16.0
            assert c_rec["cosine_similarity"] >= 0.995
            assert Path(c_rec["kvtc_path"]).is_file()

        # Hot-pool invariant: 15 <= 16 and includes all 5 science LoRAs
        assert len(HOTPOOL_LORA_IDS) == 15
        assert len(HOTPOOL_LORA_IDS) <= 16
        assert len(SCIENCE_ROUTING_KEYWORDS) == 12
        assert 9 in _CARTRIDGE_PILLAR_KEYWORDS

        mounted = [{"id": 0, "path": "/opt/super/lora-super-mini-qwen35.gguf", "scale": 0.0}] + [
            {"id": i + 1, "path": f"/opt/loras/{lid}.gguf", "scale": 0.0}
            for i, lid in enumerate(HOTPOOL_LORA_IDS)
        ]

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/lora-adapters" and request.method == "GET":
                return httpx.Response(200, json=mounted)
            if request.url.path == "/lora-adapters" and request.method == "POST":
                return httpx.Response(200, json={"ok": True})
            if request.url.path == "/v1/chat/completions":
                return httpx.Response(
                    200,
                    json={
                        "id": "chatcmpl-m4",
                        "choices": [
                            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "OK"}}
                        ],
                    },
                )
            return httpx.Response(404)

        gw = load_swarm_gateway_from_index(
            res["swarm_index_path"],
            transport=httpx.MockTransport(handler),
            default_lora_scale=0.35,
        )

        # Every one of the 12 science keywords triggers a lora-sci-* adapter and its single-domain Pillar-9 cartridge
        for kw in SCIENCE_ROUTING_KEYWORDS:
            prompt_txt = (
                "Prove this theorem in lean 4 with tactics."
                if kw.lower() == "lean"
                else f"Run pipeline with {kw}."
            )
            _, _, routed_req, meta_lora, _ = gw._prepare_routed_request(
                {
                    "model": "qwen3.8-27b",
                    "messages": [{"role": "user", "content": prompt_txt}],
                }
            )
            assert any(lid.startswith("lora-sci-") for lid in meta_lora["selected_loras"]), (
                f"Keyword '{kw}' failed to route science LoRA: {meta_lora['selected_loras']}"
            )
            assert meta_lora["direct_sum_rank"] > 0
            assert routed_req["model"] != "qwen3.8-27b"
            assert any(cid.startswith("cart-p9-sci-") for cid in meta_lora["selected_cartridges"]), (
                f"Single-domain keyword '{kw}' failed to select Pillar-9 cartridge: {meta_lora['selected_cartridges']} (margin={meta_lora.get('cartridge_margin')})"
            )

        # Verify additional single-domain Pillar-9 queries (codata, bioconductor, pymatgen, etc.) clear 0.15 margin
        for domain_kw in ("codata", "bioconductor", "pymatgen", "openstax", "r2med", "arxiv", "lean4"):
            _, _, _, meta_dom, _ = gw._prepare_routed_request(
                {
                    "model": "qwen3.8-27b",
                    "messages": [{"role": "user", "content": f"Reference {domain_kw} specification."}],
                }
            )
            assert meta_dom["cartridge_margin"] >= 0.15, f"{domain_kw} margin={meta_dom['cartridge_margin']}"
            assert any(cid.startswith("cart-p9-sci-") for cid in meta_dom["selected_cartridges"])

        # Negative: plain English 'lean' does not false-trigger lora-sci-lean4-formal or Pillar-9
        _, _, _, lean_en_meta, _ = gw._prepare_routed_request(
            {
                "model": "qwen3.8-27b",
                "messages": [{"role": "user", "content": "Keep a lean memory footprint in lean architecture."}],
            }
        )
        assert "lora-sci-lean4-formal" not in lean_en_meta["selected_loras"]
        assert not any(cid.startswith("cart-p9-sci-") for cid in lean_en_meta["selected_cartridges"])

        # Negative: >max_k LoRA composition rejected; non-science prompt skips science LoRAs
        _, _, _, non_sci_meta, _ = gw._prepare_routed_request(
            {
                "model": "qwen3.8-27b",
                "messages": [{"role": "user", "content": "Clean the boolean flag in settings."}],
            }
        )
        assert not any(lid.startswith("lora-sci-") for lid in non_sci_meta["selected_loras"])

        dummy_loras = [
            (f"l{i}", np.ones((4, 8), dtype=np.float32), np.ones((8, 4), dtype=np.float32))
            for i in range(4)
        ]
        with pytest.raises(Exception, match="max_k"):
            compose_loras_direct_sum(dummy_loras, max_k=3, max_rank=48)


class TestTerminalBenchScienceManifestAndRunnerM5:
    def test_tb_science_manifest_stratified_and_dry_run_works(self, tmp_path: Path) -> None:
        import run_tbench21_ab

        assert TB_SCIENCE_MANIFEST_PATH.is_file(), "Missing configs/tb_science_manifest.json"
        manifest = run_tbench21_ab.load_manifest(TB_SCIENCE_MANIFEST_PATH)

        assert manifest["dataset_id"] == "terminal-bench/terminal-bench-science@0.1"
        assert manifest["timeout_per_task_s"] == 3600
        assert manifest["agent"] == "terminus-2"

        expected_domains = {
            "scientific_computing_scipy",
            "astrophysics_astropy",
            "bioinformatics_scanpy_samtools",
            "chemistry_rdkit",
            "geospatial_gdal_xarray",
            "materials_pymatgen_ase",
            "formal_math_lean4",
            "r_bioconductor",
        }
        categories = manifest["categories"]
        assert expected_domains.issubset(set(categories.keys()))
        for cat, tids in categories.items():
            assert len(tids) >= 2, f"Category '{cat}' should be stratified with >=2 tasks"

        tasks = manifest["tasks"]
        task_ids = [t["task_id"] for t in tasks]
        assert len(task_ids) == len(set(task_ids))
        flat_cat_ids = [tid for tids in categories.values() for tid in tids]
        assert set(task_ids) == set(flat_cat_ids)

        out_json = tmp_path / "tb_science_dry_run.json"
        rc = run_tbench21_ab.main(
            [
                "--manifest",
                str(TB_SCIENCE_MANIFEST_PATH),
                "--dry-run",
                "--arm",
                "arm_c",
                "--model",
                "both",
                "--jobs-root",
                str(tmp_path / "jobs"),
                "--output",
                str(out_json),
            ]
        )
        assert rc == 0
        assert out_json.is_file()
        receipt = json.loads(out_json.read_text(encoding="utf-8"))
        assert receipt["dry_run"] is True
        assert receipt["dataset_id"] == "terminal-bench/terminal-bench-science@0.1"
        assert receipt["timeout_per_task_s"] == 3600

        arm_c = receipt["arm_c_ultraterminals_swarm"]
        for mname in ("qwen3.8-27b", "inkling-2-mini"):
            hcmd = arm_c["models"][mname]["harbor_cmd"]
            assert "--agent" in hcmd and hcmd[hcmd.index("--agent") + 1] == "terminus-2"
            assert "--timeout-multiplier" in hcmd and hcmd[hcmd.index("--timeout-multiplier") + 1] == "4.0"
            included = [hcmd[i + 1] for i, tok in enumerate(hcmd) if tok == "--include-task-name"]
            assert included == task_ids

    def test_missing_harbor_or_docker_raises_blocked_on_hardware_auth(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        import run_tbench21_ab

        manifest = run_tbench21_ab.load_manifest(TB_SCIENCE_MANIFEST_PATH)
        monkeypatch.setattr(
            run_tbench21_ab.shutil,
            "which",
            lambda name: None if name == "harbor" else "/usr/bin/docker",
        )
        with pytest.raises(RuntimeError, match="BLOCKED_ON_HARDWARE_AUTH"):
            run_tbench21_ab.run_harbor_arm(
                arm="arm_c_ultraterminals_swarm",
                model_name="qwen3.8-27b",
                manifest=manifest,
                tasks_dir=None,
                jobs_root=tmp_path / "jobs",
                models_dir=tmp_path / "models",
                dry_run=False,
            )

    def test_privacy_and_public_repo_hygiene(self) -> None:
        forbidden_re = re.compile(
            r"(?:" + "dl" + "580|" + "396" + "0x|" + "48" + "80|" + "rtx" + r"\s*3080|" + "tok" + "/s)",
            re.IGNORECASE,
        )
        rfc1918_re = re.compile(
            r"\b(?:192\.168\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[0-1])\.\d{1,3}\.\d{1,3})\b"
        )
        forbidden_user = "Svob\u00edk"

        for rel in (
            "configs/tb_science_manifest.json",
            "scripts/run_tbench21_ab.py",
            "configs/commercial_datasets_v5.json",
            "scripts/fetch_science_datasets.py",
        ):
            txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
            assert forbidden_user not in txt, f"PII leaked in {rel}"
            assert not forbidden_re.search(txt), f"Forbidden SKU or throughput token in {rel}"
            assert not rfc1918_re.search(txt), f"RFC1918 IP leaked in {rel}"


class TestReviewTriagePatchRegressions:
    def test_fetcher_rmd_lowercase_and_hf_budget_and_non_duplicating_subsets(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        import fetch_science_datasets
        import types

        # 1. Verify .Rmd vignettes are kept in _fetch_doc_suite
        fake_repo = tmp_path / "fake_git_repo"
        (fake_repo / "vignettes").mkdir(parents=True)
        (fake_repo / "vignettes" / "DESeq2.Rmd").write_text("# Vignette", encoding="utf-8")
        (fake_repo / "vignettes" / "ignore.bin").write_bytes(b"\x00\x01")

        def fake_run(cmd: list[str], **kwargs: Any) -> Any:
            if "clone" in cmd:
                staging = Path(cmd[-1])
                (staging / "vignettes").mkdir(parents=True, exist_ok=True)
                (staging / "vignettes" / "DESeq2.Rmd").write_text("# Vignette", encoding="utf-8")
                (staging / "vignettes" / "ignore.bin").write_bytes(b"\x00\x01")
            return types.SimpleNamespace(returncode=0)

        monkeypatch.setattr(fetch_science_datasets.subprocess, "run", fake_run)
        collected = fetch_science_datasets._fetch_doc_suite(
            {
                "id": "r-bioconductor",
                "manifest_key": "r-bioconductor",
                "source_url": "https://example.org/bioc.git",
                "doc_subpath": "vignettes",
            },
            tmp_path / "out_doc",
        )
        assert [p.name for p in collected] == ["DESeq2.Rmd"]

        # 2. Verify HF subsets fallback partitions by site tag without duplicating train
        class FakeInfo:
            card_data = types.SimpleNamespace(license="cc-by-sa-4.0")
            siblings: list[Any] = []

        class FakeHfApi:
            def dataset_info(self, ds_id: str) -> Any:
                return FakeInfo()

        def fake_load_dataset(ds_id: str, name: str | None = None, split: str = "train", streaming: bool = True) -> Any:
            if name is not None:
                raise ValueError(f"BuilderConfig {name!r} not found")
            return iter(
                [
                    {"site": "physics", "text": "Quantum mechanics"},
                    {"site": "chemistry", "text": "Organic synthesis"},
                    {"site": "other", "text": "Unrelated"},
                ]
            )

        fake_hf = types.SimpleNamespace(HfApi=FakeHfApi, snapshot_download=lambda **kw: None)
        fake_ds = types.SimpleNamespace(load_dataset=fake_load_dataset)
        monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)
        monkeypatch.setitem(sys.modules, "datasets", fake_ds)

        saved = fetch_science_datasets._fetch_hf_dataset(
            {
                "id": "common-pile/stackexchange_filtered",
                "subsets": ["physics", "chemistry"],
                "max_rows": 100,
                "estimated_gb": 0.1,
            },
            tmp_path / "se_out",
        )
        assert {p.name for p in saved} == {"physics.jsonl", "chemistry.jsonl"}
        phys_rows = (tmp_path / "se_out" / "physics.jsonl").read_text(encoding="utf-8").splitlines()
        chem_rows = (tmp_path / "se_out" / "chemistry.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(phys_rows) == 1 and "Quantum" in phys_rows[0]
        assert len(chem_rows) == 1 and "Organic" in chem_rows[0]

    def test_swarm_trainer_round_robin_two_pass_no_clobber_and_fail_closed(self, tmp_path: Path) -> None:
        from cartridge_forge.swarm_trainer import _distill_one_cartridge_worker, _init_worker_state, load_dataset_records

        # 1. Multi-file round-robin in load_dataset_records
        ds_root = _write_mini_science_datasets_tree(tmp_path / "ds_rr")
        se_dir = ds_root / "huggingface" / "common-pile__stackexchange_filtered"
        for site in ("physics", "chemistry", "biology", "scicomp"):
            (se_dir / f"{site}.jsonl").write_text(
                "\n".join(json.dumps({"text": f"Site {site} doc {i}"}) for i in range(10)) + "\n",
                encoding="utf-8",
            )
        recs = load_dataset_records(
            ds_root,
            {"manifest_key": "common-pile__stackexchange_filtered", "bucket": "huggingface", "license": "cc-by-sa-4.0", "role": "cartridge_commercial"},
            max_records=12,
            target="cartridge_commercial",
        )
        assert all(any(f"Site {s} " in r for r in recs) for s in ("physics", "chemistry", "biology", "scicomp"))

        # 2. Multi-source round-robin in _distill_one_cartridge_worker
        reg_map = json.loads(REAL_REGISTRY_PATH.read_text(encoding="utf-8"))
        idx_map = {
            str(e.get("manifest_key") or e.get("id")): e
            for e in reg_map["sources"] + reg_map["science_expansion_sources"]
        }
        _init_worker_state(None, None, idx_map, str(ds_root), ["replay 1", "replay 2", "replay 3", "replay 4"], 16, 8, str(tmp_path / "rr_out"))
        c_res = _distill_one_cartridge_worker(
            (
                0,
                {
                    "id": "cart-p9-sci-003-scanpy-anndata",
                    "pillar_id": 9,
                    "pillar": "science_stem_reference",
                    "scope": "commercial_clean",
                    "dataset_keys": ["scanpy", "anndata"],
                    "datasets": ["scanpy", "anndata"],
                    "licenses": ["bsd-3-clause", "bsd-3-clause"],
                    "keywords": ["scanpy", "anndata"],
                },
            )
        )
        assert "scanpy" in c_res["anchor_summary"].lower() or "anndata" in c_res["anchor_summary"].lower()

        # 3. Fail closed when both GGUFs are None with dry_run=False
        with pytest.raises(ValueError, match="requires at least one"):
            train_science_expansion(
                datasets_registry=REAL_REGISTRY_PATH,
                datasets_root=ds_root,
                output_dir=tmp_path / "no_gguf",
                workers=1,
                dry_run=False,
            )

        # 4. Two-pass Qwen then Inkling preserves both model weights without clobbering
        qwen_gguf = _build_mini_qwen35_gguf(tmp_path / "q2.gguf")
        ink_gguf = _build_mini_inkling2_gguf(tmp_path / "i2.gguf")
        out_two = tmp_path / "two_pass"
        train_science_expansion(
            datasets_registry=REAL_REGISTRY_PATH,
            datasets_root=ds_root,
            qwen_gguf=qwen_gguf,
            output_dir=out_two,
            workers=1,
            steps=10,
            resume_if_valid=False,
        )
        train_science_expansion(
            datasets_registry=REAL_REGISTRY_PATH,
            datasets_root=ds_root,
            inkling_gguf=ink_gguf,
            output_dir=out_two,
            workers=1,
            steps=10,
            resume_if_valid=False,
        )
        merged = json.loads((out_two / "swarm_index.json").read_text(encoding="utf-8"))
        assert len(merged["loras"]) == 5
        for rec in merged["loras"]:
            assert "qwen35" in rec and "inkling2" in rec

    def test_publish_release_accepts_257_cartridges_and_run_tbench_science_tasks_dir(self, tmp_path: Path) -> None:
        import publish_release
        import run_tbench21_ab

        # 1. run_tbench21_ab: tb_science_manifest without --tasks-dir uses -d dataset_id (NOT tb21 local path)
        out_sci = tmp_path / "sci_plan.json"
        rc = run_tbench21_ab.main(
            [
                "--manifest",
                str(TB_SCIENCE_MANIFEST_PATH),
                "--dry-run",
                "--arm",
                "arm_c",
                "--model",
                "qwen3.8-27b",
                "--jobs-root",
                str(tmp_path / "jobs"),
                "--output",
                str(out_sci),
            ]
        )
        assert rc == 0
        hcmd = json.loads(out_sci.read_text(encoding="utf-8"))["arm_c_ultraterminals_swarm"]["models"]["qwen3.8-27b"]["harbor_cmd"]
        assert "-d" in hcmd and "terminal-bench/terminal-bench-science@0.1" in hcmd
        assert "-p" not in hcmd

        # 2. _ensure_inkling_cured_jinja raises FileNotFoundError when non-dry-run and GGUF missing
        with pytest.raises(FileNotFoundError):
            run_tbench21_ab._ensure_inkling_cured_jinja(
                tmp_path / "missing_models",
                tmp_path / "missing.jinja",
                dry_run=False,
            )

        # 3. publish_release strict_counts allows 245 + 12 = 257 commercial cartridges & rescues lora-sci-*
        from tests.test_local_bench_and_publish import _write_dummy_kvtc_cartridge

        pub_swarm = tmp_path / "pub_swarm"
        (pub_swarm / "loras_qwen35").mkdir(parents=True)
        (pub_swarm / "loras_inkling2").mkdir(parents=True)
        (pub_swarm / "super_mini_adapters").mkdir(parents=True)
        (pub_swarm / "super_mini_adapters" / "lora-super-mini-qwen35.gguf").write_bytes(b"SMQ")
        (pub_swarm / "super_mini_adapters" / "lora-super-mini-inkling2.gguf").write_bytes(b"SMI")
        (pub_swarm / "inkling_cured.jinja").write_text("{{ messages }}", encoding="utf-8")

        loras_entries: list[dict[str, Any]] = []
        for idx in range(124):
            lid = HOTPOOL_LORA_IDS[idx] if idx < len(HOTPOOL_LORA_IDS) else f"lora-base-{idx:03d}"
            (pub_swarm / "loras_qwen35" / f"{lid}.gguf").write_bytes(b"Q")
            (pub_swarm / "loras_inkling2" / f"{lid}.gguf").write_bytes(b"I")
            loras_entries.append(
                {
                    "id": lid,
                    "licenses": ["apache-2.0"],
                    "qwen35_path": f"loras_qwen35/{lid}.gguf",
                    "inkling2_path": f"loras_inkling2/{lid}.gguf",
                }
            )
        cart_entries: list[dict[str, Any]] = []
        for idx in range(257):
            cart_entries.append(
                _write_dummy_kvtc_cartridge(
                    pub_swarm / "cartridges",
                    f"cart-comm-{idx:03d}",
                    9 if idx >= 245 else idx % 8,
                    "science_stem_reference" if idx >= 245 else "comm",
                    "commercial_clean",
                    "apache-2.0",
                    anchor_summary="comm",
                )
            )
        for idx in range(15):
            cart_entries.append(
                _write_dummy_kvtc_cartridge(
                    pub_swarm / "cartridges",
                    f"cart-homelab-nc-{idx:02d}",
                    8,
                    "nc",
                    "personal_homelab_cartridge_only",
                    "cc-by-nc-sa-4.0",
                    anchor_summary="nc",
                )
            )
        (pub_swarm / "swarm_index.json").write_text(
            json.dumps({"schema_version": "5.0.0", "commercial_only": False, "loras": loras_entries, "cartridges": cart_entries}),
            encoding="utf-8",
        )
        res = publish_release.run_publish_release(
            swarm_dir=pub_swarm,
            stage_dir=tmp_path / "pub_stage",
            receipt_out=tmp_path / "pub_receipt.json",
            dry_run=True,
            strict_counts=True,
        )
        assert res["counts"]["commercial_cartridges"] == 257
