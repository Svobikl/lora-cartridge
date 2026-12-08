"""RED-to-GREEN tests for pure-SVG assets, LICENSE, .gitignore, HF dataset card, and README (AD-10 / AD-11 / M3 / M4)."""

from __future__ import annotations

import json
import re
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_RECEIPT = REPO_ROOT / "artifacts" / "receipts" / "full_training_and_ab_benchmark.json"
DATASETS_CFG = REPO_ROOT / "configs" / "commercial_datasets_v5.json"


def test_svg_assets_generate_and_validate_from_receipt(tmp_path: Path) -> None:
    from cartridge_forge.svg_assets import generate_all_svgs, validate_svg_file

    out = generate_all_svgs(
        receipt_path=MAIN_RECEIPT,
        output_dir=tmp_path,
    )
    how_path = out["how_it_works"]
    bench_path = out["benchmark_results"]
    assert how_path.is_file()
    assert bench_path.is_file()
    assert how_path.name == "how-lora-cartridge-works.svg"
    assert bench_path.name == "benchmark-results.svg"

    validate_svg_file(how_path, require_schematic=True)
    validate_svg_file(bench_path, require_benchmark=True)

    how_xml = ET.fromstring(how_path.read_text(encoding="utf-8"))
    bench_xml = ET.fromstring(bench_path.read_text(encoding="utf-8"))
    assert how_xml.attrib.get("viewBox") == "0 0 1200 760"
    assert how_xml.attrib.get("data-diagram") == "architecture-schematic"
    assert bench_xml.attrib.get("viewBox") == "0 0 1200 640"
    assert bench_xml.attrib.get("data-diagram") == "benchmark-telemetry"

    # Schematic richness assertions (M1)
    def _local(tag: str) -> str:
        return tag.split("}", 1)[-1].lower()

    how_elems = list(how_xml.iter())
    animate_motions = [e for e in how_elems if _local(e.tag) == "animatemotion"]
    animate_transforms = [e for e in how_elems if _local(e.tag) == "animatetransform"]
    dock_tags = {e.attrib.get("data-dock") for e in how_elems if e.attrib.get("data-dock")}
    neural_layers = [e for e in how_elems if e.attrib.get("data-role") == "neural-layer"]
    shape_count = sum(
        1
        for e in how_elems
        if _local(e.tag) in {"rect", "circle", "path", "polygon", "line", "polyline", "ellipse"}
    )
    assert len(animate_motions) >= 3
    assert len(animate_transforms) >= 2
    assert {"cartridge", "lora"}.issubset(dock_tags)
    assert len(neural_layers) >= 4
    assert shape_count >= 25

    how_txt = how_path.read_text(encoding="utf-8")
    bench_txt = bench_path.read_text(encoding="utf-8")

    for required in (
        "33.82x",
        "0.9993",
        "first_user_idx",
        "100% APC",
        "scale=0.0",
        "0.25",
        "Super-Mini-Adapter",
        "r=96",
        "r=24",
    ):
        assert required in how_txt, f"Missing {required!r} in how-lora-cartridge-works.svg"

    for required in (
        "50.0%",
        "100.0%",
        "8/16",
        "16/16",
        "25.0%",
        "87.5%",
        "4/16",
        "14/16",
        "33.82x",
        "0.9993",
    ):
        assert required in bench_txt, f"Missing {required!r} in benchmark-results.svg"
    assert "tok/s" not in bench_txt
    assert "tok/s" not in how_txt
    assert " | " not in bench_txt
    suite_rows = [e for e in bench_xml.iter() if e.attrib.get("data-role") == "suite-row"]
    assert len(suite_rows) == 6


def test_svg_assets_updates_with_runtime_receipt(tmp_path: Path) -> None:
    from cartridge_forge.svg_assets import generate_all_svgs, validate_svg_file

    local_receipt = tmp_path / "runtime_quality_override.json"
    local_receipt.write_text(
        json.dumps(
            {
                "qwen_tok_s": 3.45,
                "inkling_tok_s": 11.2,
                "qwen_super_mini_energy_pct": 94.2,
                "inkling_super_mini_energy_pct": 88.1,
                "standardized_ab_benchmarks": {
                    "inkling_2_mini_gsq_rco_iq3_s_plus_dspark": {
                        "after_pass": "15/16",
                        "after_pass_rate": 0.9375,
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    out_base = tmp_path / "base_svgs"
    base = generate_all_svgs(
        receipt_path=MAIN_RECEIPT,
        output_dir=out_base,
    )
    base_bench_xml = ET.fromstring(base["benchmark_results"].read_text(encoding="utf-8"))
    base_ink_bar = next(
        e for e in base_bench_xml.iter() if e.attrib.get("data-bar") == "inkling-overall-after"
    )

    out_dir = tmp_path / "svgs"
    out = generate_all_svgs(
        receipt_path=MAIN_RECEIPT,
        output_dir=out_dir,
        runtime_receipt_path=local_receipt,
    )
    validate_svg_file(out["how_it_works"], require_schematic=True)
    validate_svg_file(out["benchmark_results"], require_benchmark=True)

    bench_txt = out["benchmark_results"].read_text(encoding="utf-8")
    assert "93.8%" in bench_txt
    assert "15/16" in bench_txt
    assert "94.2%" in bench_txt
    assert "tok/s" not in bench_txt
    assert " | " not in bench_txt

    override_bench_xml = ET.fromstring(bench_txt)
    override_ink_bar = next(
        e for e in override_bench_xml.iter() if e.attrib.get("data-bar") == "inkling-overall-after"
    )
    assert float(override_ink_bar.attrib["width"]) > float(base_ink_bar.attrib["width"])


@pytest.mark.parametrize(
    "bad_svg",
    [
        # Script tag
        (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 200">'
            "<style>@keyframes p{from{opacity:0}to{opacity:1}}</style>"
            "<script>alert(1)</script>"
            '<text x="20" y="40" font-size="16">ok</text></svg>'
        ),
        # Inline on* event handler
        (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 200">'
            "<style>@keyframes p{from{opacity:0}to{opacity:1}}</style>"
            '<rect x="10" y="10" width="50" height="50" onclick="alert(1)"/>'
            '<text x="20" y="90" font-size="16">ok</text></svg>'
        ),
        # javascript: URI
        (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 200">'
            "<style>@keyframes p{from{opacity:0}to{opacity:1}}</style>"
            '<a href="javascript:alert(1)"><text x="20" y="40" font-size="16">bad</text></a></svg>'
        ),
        # Missing animations
        (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 200">'
            '<text x="20" y="40" font-size="16">static</text></svg>'
        ),
        # Overlapping text in same group
        (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 200">'
            "<style>@keyframes p{from{opacity:0}to{opacity:1}}</style>"
            '<g><text x="40" y="50" font-size="18">Overlapping label one</text>'
            '<text x="60" y="54" font-size="18">Overlapping label two</text></g></svg>'
        ),
        # Overlapping text across translated groups
        (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 200">'
            "<style>@keyframes p{from{opacity:0}to{opacity:1}}</style>"
            '<g transform="translate(100, 50)"><text x="0" y="0" font-size="16">Alpha Text</text></g>'
            '<g transform="translate(110, 52)"><text x="0" y="0" font-size="16">Beta Text</text></g></svg>'
        ),
        # Malformed XML
        "<svg><unclosed></svg>",
    ],
)
def test_svg_validator_rejects_xss_static_overlap_and_bad_xml(tmp_path: Path, bad_svg: str) -> None:
    from cartridge_forge.svg_assets import SVGValidationError, validate_svg_file

    bad_path = tmp_path / "bad.svg"
    bad_path.write_text(bad_svg, encoding="utf-8")
    with pytest.raises(SVGValidationError):
        validate_svg_file(bad_path)


def test_committed_svgs_are_valid_and_match_receipt() -> None:
    from cartridge_forge.svg_assets import validate_svg_file

    how_path = REPO_ROOT / "assets" / "how-lora-cartridge-works.svg"
    bench_path = REPO_ROOT / "assets" / "benchmark-results.svg"
    shootout_path = REPO_ROOT / "assets" / "engine-shootout-262k.svg"
    assert how_path.is_file()
    assert bench_path.is_file()
    assert shootout_path.is_file()
    validate_svg_file(how_path, require_schematic=True)
    validate_svg_file(bench_path, require_benchmark=True)
    validate_svg_file(shootout_path, require_shootout=True)


def test_svg_validator_tspan_nested_groups_and_spaced_lines(tmp_path: Path) -> None:
    from cartridge_forge.svg_assets import SVGValidationError, validate_svg_file

    spaced_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 240">'
        "<style>@keyframes p{from{opacity:0}to{opacity:1}}</style>"
        '<g transform="translate(20, 20)">'
        '<text x="10" y="20" font-size="14">Line One'
        '<tspan x="10" dy="22">Line Two</tspan>'
        '<tspan x="10" dy="22">Line Three</tspan>'
        "</text></g></svg>"
    )
    spaced_path = tmp_path / "spaced_tspan.svg"
    spaced_path.write_text(spaced_svg, encoding="utf-8")
    res = validate_svg_file(spaced_path)
    assert res["text_elements"] >= 3

    overlap_inline_tspan = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 200">'
        "<style>@keyframes p{from{opacity:0}to{opacity:1}}</style>"
        '<text x="20" y="50" font-size="16">First Span<tspan dx="-50" dy="0">Overlap Span</tspan></text>'
        "</svg>"
    )
    p1 = tmp_path / "overlap_inline.svg"
    p1.write_text(overlap_inline_tspan, encoding="utf-8")
    with pytest.raises(SVGValidationError):
        validate_svg_file(p1)

    overlap_tight_dy = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 200">'
        "<style>@keyframes p{from{opacity:0}to{opacity:1}}</style>"
        '<g transform="translate(30, 40)">'
        '<text x="10" y="20" font-size="16">Upper Line<tspan x="10" dy="4">Colliding Line</tspan></text>'
        "</g></svg>"
    )
    p2 = tmp_path / "overlap_dy.svg"
    p2.write_text(overlap_tight_dy, encoding="utf-8")
    with pytest.raises(SVGValidationError):
        validate_svg_file(p2)


def test_svg_validator_rejects_stub_schematic_and_pipe_benchmark(tmp_path: Path) -> None:
    from cartridge_forge.svg_assets import SVGValidationError, validate_svg_file

    stub_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 760">'
        "<style>@keyframes p{from{opacity:0}to{opacity:1}}</style>"
        '<rect x="10" y="10" width="100" height="40"/>'
        '<text x="20" y="35" font-size="14">Stub diagram</text></svg>'
    )
    stub_path = tmp_path / "stub_schematic.svg"
    stub_path.write_text(stub_svg, encoding="utf-8")
    with pytest.raises(SVGValidationError):
        validate_svg_file(stub_path, require_schematic=True)

    pipe_bench_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 640" data-diagram="benchmark-telemetry">'
        "<style>@keyframes p{from{opacity:0}to{opacity:1}}</style>"
        '<text x="40" y="60" font-size="12">BFCL_v3 | Qwen: 5/6 -&gt; 6/6 | Ink: 3/6 -&gt; 5/6</text>'
        "</svg>"
    )
    pipe_path = tmp_path / "pipe_bench.svg"
    pipe_path.write_text(pipe_bench_svg, encoding="utf-8")
    with pytest.raises(SVGValidationError):
        validate_svg_file(pipe_path, require_benchmark=True)


def test_license_is_apache_2_0() -> None:
    lic = REPO_ROOT / "LICENSE"
    assert lic.is_file()
    txt = lic.read_text(encoding="utf-8")
    assert "Apache License" in txt
    assert "Version 2.0, January 2004" in txt
    assert "http://www.apache.org/licenses/LICENSE-2.0" in txt


def test_gitignore_excludes_heavy_and_secret_files_but_allows_release_assets() -> None:
    gi = REPO_ROOT / ".gitignore"
    assert gi.is_file()
    txt = gi.read_text(encoding="utf-8")

    for required_rule in (
        "datasets/",
        "models/",
        "*.gguf",
        "*.kvtc",
        "*.safetensors",
        "*.tar.gz",
        ".venv/",
        "__pycache__/",
        ".pytest_cache/",
        "server_backup/",
        ".env",
        "*.pem",
        "*.key",
    ):
        assert required_rule in txt, f"Missing .gitignore rule: {required_rule}"

    # Verify via git check-ignore if git is available
    ignored_samples = [
        "datasets/sample.parquet",
        "models/qwen3.8.gguf",
        "weights/adapter.gguf",
        "carts/pack.kvtc",
        "weights/model.safetensors",
        "release/cartridges_commercial_245.tar.gz",
        ".venv/lib/site.py",
        "src/cartridge_forge/__pycache__/cli.pyc",
        ".pytest_cache/README.md",
        "server_backup/dump.bin",
        ".env",
        "certs/server.pem",
        "certs/server.key",
    ]
    for sample in ignored_samples:
        res = subprocess.run(
            ["git", "check-ignore", "-q", sample],
            cwd=REPO_ROOT,
            check=False,
        )
        assert res.returncode == 0, f"Expected git to ignore {sample}"

    allowed_samples = [
        "assets/how-lora-cartridge-works.svg",
        "assets/benchmark-results.svg",
        "assets/engine-shootout-262k.svg",
        "configs/commercial_datasets_v5.json",
        "systemd/lora-cartridge-gateway.service",
        "artifacts/receipts/full_training_and_ab_benchmark.json",
    ]
    for sample in allowed_samples:
        res = subprocess.run(
            ["git", "check-ignore", "-q", sample],
            cwd=REPO_ROOT,
            check=False,
        )
        assert res.returncode == 1, f"Expected git NOT to ignore {sample}"


def test_hf_dataset_card_frontmatter_split_and_citations() -> None:
    card = REPO_ROOT / "hf_dataset_card" / "README.md"
    assert card.is_file()
    txt = card.read_text(encoding="utf-8")

    m = re.match(r"^---\s*\n(.*?)\n---\s*\n", txt, re.DOTALL)
    assert m is not None, "hf_dataset_card/README.md must start with YAML frontmatter"
    yaml_block = m.group(1)
    for key in ("license: apache-2.0", "task_categories:", "language:", "tags:", "size_categories:"):
        assert key in yaml_block, f"Missing YAML frontmatter key {key!r}"

    # Explicit license split & counts
    for token in (
        "cartridges_commercial_245.tar.gz",
        "cartridges_homelab_nc_15.tar.gz",
        "CC-BY-NC-SA-4.0",
        "248",
        "Super-Mini-Adapter",
        "UkisAI/Swift-1.5-Qwen3.8-27B-GSQ-RCO-GGUF",
        "ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF",
        "harness-hub/Qwen3.8-27B-super-adapter",
        "arXiv:2506.06266",
        "arXiv:2511.01815",
        "arXiv:2611.09891",
        "arXiv:2605.15156",
        "arXiv:2106.09685",
    ):
        assert token in txt, f"Missing {token!r} in hf_dataset_card/README.md"

    cfg = json.loads(DATASETS_CFG.read_text(encoding="utf-8"))
    assert str(cfg["summary"]["huggingface_count"]) in txt
    assert str(cfg["summary"]["non_hf_count"]) in txt
    for source_id in (
        "Muennighoff/natural-instructions",
        "allenai/tulu-3-sft-mixture",
        "SWE-bench/SWE-smith",
        "acon96/Home-Assistant-Requests",
        "esphome-docs",
        "home-assistant.io",
        "sunspec/models",
        "OWASP/ASVS",
        "pytorch",
        "vllm",
    ):
        assert source_id in txt, f"Missing dataset citation {source_id!r}"


def test_readme_content_and_public_privacy_hygiene() -> None:
    readme = REPO_ROOT / "README.md"
    assert readme.is_file()
    txt = readme.read_text(encoding="utf-8")

    for token in (
        "./assets/how-lora-cartridge-works.svg",
        "./assets/benchmark-results.svg",
        "./assets/engine-shootout-262k.svg",
        "--engine",
        "strata",
        "llama-cpp",
        "launch_local_swarm",
        "64.3%",
        "18/28",
        "92.9%",
        "26/28",
        "75.0%",
        "9/12",
        "93.8%",
        "15/16",
        "15.11",
        "PowerShell",
        "AVX1",
        "AVX2",
        "Metal",
        "CUDA",
        "vLLM",
        "Ampere SM86+",
        "33.8",
        "100% APC",
        "124",
        "Super-Mini-Adapter",
        "1.4 GB",
        "60.0 MB",
        "25.5 MB",
        "Inkling-2-Mini",
        "Apache-2.0",
        "arXiv:2506.06266",
        "arXiv:2511.01815",
        "arXiv:2611.09891",
        "arXiv:2605.15156",
        "arXiv:2106.09685",
    ):
        assert token in txt, f"Missing {token!r} in README.md"

    # Verify qwen4_swe_polyglot_ab_receipt.json matches live GPU Strata receipt (M5)
    gpu_receipt_path = REPO_ROOT / "artifacts" / "receipts" / "local_sm86_qwen4_full_eval_receipt.json"
    swe_receipt_path = REPO_ROOT / "artifacts" / "receipts" / "qwen4_swe_polyglot_ab_receipt.json"
    gpu_receipt = json.loads(gpu_receipt_path.read_text(encoding="utf-8"))
    swe_receipt = json.loads(swe_receipt_path.read_text(encoding="utf-8"))
    assert gpu_receipt["schema"] == "local_sm86_qwen4_full_eval_receipt.v2"
    assert swe_receipt.get("engine") == gpu_receipt["engine"]
    assert swe_receipt["arms"]["raw_base"] == gpu_receipt["raw_base_overall"]
    assert swe_receipt["arms"]["full_v2_polyglot"] == gpu_receipt["swe_overall"]
    assert swe_receipt["swe_bench_mini"]["raw_base"] == gpu_receipt["raw_base_swe_bench_mini"]
    assert swe_receipt["swe_bench_mini"]["full_v2_polyglot"] == gpu_receipt["swe_bench_mini"]
    assert swe_receipt["multi_swe_bench_mini"]["raw_base"] == gpu_receipt["raw_base_multi_swe_bench_mini"]
    assert swe_receipt["multi_swe_bench_mini"]["full_v2_polyglot"] == gpu_receipt["multi_swe_bench_mini"]

    # Privacy check across Task 2 deliverables (construct forbidden needle via escape so test file stays PII-free)
    forbidden_user = "Svob\u00edk"
    forbidden_win_home = "C:\\" + "Users\\"
    for rel in (
        "src/cartridge_forge/svg_assets.py",
        "assets/how-lora-cartridge-works.svg",
        "assets/benchmark-results.svg",
        "LICENSE",
        ".gitignore",
        "hf_dataset_card/README.md",
        "README.md",
        "tests/test_release_assets_and_svg.py",
    ):
        content = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert forbidden_user not in content
        assert forbidden_win_home not in content
        assert not re.search(r"\b192\.168\.\d+\.\d+\b", content)

    # Global hardware-SKU, PII, and tok/s hygiene scan across all non-test deliverables
    forbidden_sku_re = re.compile(
        r"(?:"
        + "dl" + "580|"
        + "396" + "0x|"
        + "48" + "80|"
        + "rtx" + r"\s*3080|"
        + "sandy" + "bridge|"
        + "tok" + "/s"
        + r")",
        re.IGNORECASE,
    )
    scan_targets: list[Path] = []
    for folder in ("src", "scripts", "configs", "systemd", "docs"):
        root_dir = REPO_ROOT / folder
        if root_dir.is_dir():
            scan_targets.extend(sorted(p for p in root_dir.rglob("*") if p.is_file()))
    scan_targets.extend(
        [
            REPO_ROOT / "README.md",
            REPO_ROOT / "hf_dataset_card" / "README.md",
            *sorted((REPO_ROOT / "assets").glob("*.svg")),
        ]
    )
    for target_file in scan_targets:
        if "__pycache__" in target_file.parts:
            continue
        text = target_file.read_text(encoding="utf-8", errors="ignore")
        assert forbidden_user not in text, f"Forbidden PII in {target_file.as_posix()}"
        assert not forbidden_sku_re.search(text), f"Forbidden HW/tok/s term in {target_file.as_posix()}"
