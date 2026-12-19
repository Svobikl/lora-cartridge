"""RED-to-GREEN tests for interactive 262K engine shootout SVG (AD-40 / M4)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_RECEIPT = REPO_ROOT / "artifacts" / "receipts" / "full_training_and_ab_benchmark.json"
SHOOTOUT_RECEIPT = REPO_ROOT / "artifacts" / "receipts" / "strata_all_models_262k_lora_kvtc_shootout.json"


def _local(tag: str) -> str:
    return tag.split("}", 1)[-1].lower()


def test_generate_engine_shootout_svg_from_receipt(tmp_path: Path) -> None:
    from cartridge_forge.svg_assets import generate_engine_shootout_svg, validate_svg_file

    out_svg = tmp_path / "engine-shootout-262k.svg"
    generated = generate_engine_shootout_svg(SHOOTOUT_RECEIPT, out_svg)
    assert generated == out_svg
    assert out_svg.is_file()

    meta = validate_svg_file(out_svg, require_shootout=True)
    assert meta["viewBox"] == "0 0 1200 680"
    assert meta["data_diagram"] == "engine-shootout-262k"
    assert meta["has_smil_animation"] is True
    assert meta["has_css_keyframes"] is True
    assert meta["text_elements"] >= 30

    raw = out_svg.read_text(encoding="utf-8")
    root = ET.fromstring(raw)
    assert root.attrib.get("viewBox") == "0 0 1200 680"
    assert root.attrib.get("data-diagram") == "engine-shootout-262k"

    # Interactive CSS :hover + transitions + SMIL pulses
    style_text = "".join(e.text or "" for e in root.iter() if _local(e.tag) == "style")
    assert ".engine-card:hover" in style_text
    assert ".bar-group:hover" in style_text
    assert "transition:" in style_text
    smil_nodes = [
        e for e in root.iter() if _local(e.tag) in {"animate", "animatemotion", "animatetransform"}
    ]
    assert len(smil_nodes) >= 3

    # Security & hygiene checks
    assert "<script" not in raw.lower()
    assert "javascript:" not in raw.lower()
    assert "tok/s" not in raw.lower()
    assert " | " not in raw

    forbidden_user = "Svob\u00edk"
    forbidden_win_home = "C:\\" + "Users\\"
    forbidden_sku_re = re.compile(
        r"(?:dl580|3960x|4880|rtx\s*3080|sandybridge)",
        re.IGNORECASE,
    )
    assert forbidden_user not in raw
    assert forbidden_win_home not in raw
    assert not forbidden_sku_re.search(raw)

    # Real empirical 262K shootout numbers across all 3 models (nokeepai/Qwen4-35B-A3B-Unbound RCO-IQ3_XXS + DFlash2 + MEMLOCK)
    for token in (
        "Qwen4-35B-A3B",
        "3B",
        "Strata",
        "DFlash2",
        "358.1 tps",
        "245.5 tps",
        "3863.9 tps",
        "244.8 ms",
        "17381 MiB",
        "6.34x",
        "56.5 tps",
        "12.43x",
        "28.8 tps",
        "Inkling-2-Mini",
        "strata-inkling",
        "79.6 tps",
        "24.8 ms",
        "1533.6 tps",
        "14256 MiB",
        "1.72x",
        "46.2 tps",
        "18219 MiB",
        "Qwen3.8-27B",
        "qwen35",
        "llama.cpp",
        "43.9 tps",
        "53.6 tps",
        "19089 MiB",
        "AVX1+SM86",
        "AD-36/37",
    ):
        assert token in raw, f"Missing shootout metric {token!r} in generated SVG"


def test_generate_engine_shootout_svg_reflects_receipt_changes(tmp_path: Path) -> None:
    from cartridge_forge.svg_assets import generate_engine_shootout_svg, validate_svg_file

    base_svg = tmp_path / "base.svg"
    generate_engine_shootout_svg(SHOOTOUT_RECEIPT, base_svg)
    base_xml = ET.fromstring(base_svg.read_text(encoding="utf-8"))
    base_bar = next(e for e in base_xml.iter() if e.attrib.get("data-bar") == "qwen4-strata")

    custom = json.loads(SHOOTOUT_RECEIPT.read_text(encoding="utf-8"))
    custom["qwen4_strata"]["fast_decode_lora_kvtc"]["decode_tps"] = 395.0
    custom["per_model_summary"]["qwen4-35b-a3b"]["strata_decode_tps"] = 395.0
    custom["per_model_summary"]["qwen4-35b-a3b"]["speedup_vs_tuned_llama_x"] = 7.00
    custom_receipt = tmp_path / "custom_shootout.json"
    custom_receipt.write_text(json.dumps(custom), encoding="utf-8")

    custom_svg = tmp_path / "custom.svg"
    generate_engine_shootout_svg(custom_receipt, custom_svg)
    validate_svg_file(custom_svg, require_shootout=True)

    custom_txt = custom_svg.read_text(encoding="utf-8")
    assert "395.0 tps" in custom_txt
    assert "7.00x" in custom_txt
    custom_xml = ET.fromstring(custom_txt)
    custom_bar = next(e for e in custom_xml.iter() if e.attrib.get("data-bar") == "qwen4-strata")
    assert float(custom_bar.attrib["width"]) > float(base_bar.attrib["width"])


def test_generate_engine_shootout_svg_rejects_missing_or_corrupt_receipt(tmp_path: Path) -> None:
    from cartridge_forge.svg_assets import SVGValidationError, generate_engine_shootout_svg

    with pytest.raises(SVGValidationError):
        generate_engine_shootout_svg(tmp_path / "does_not_exist.json", tmp_path / "out.svg")

    bad_receipt = tmp_path / "bad_shootout.json"
    bad_receipt.write_text(json.dumps({"ctx_size": 262144}), encoding="utf-8")
    with pytest.raises(SVGValidationError):
        generate_engine_shootout_svg(bad_receipt, tmp_path / "out.svg")


@pytest.mark.parametrize(
    ("bad_svg", "require_shootout"),
    [
        # Wrong viewBox for engine-shootout-262k
        (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 400" data-diagram="engine-shootout-262k">'
            "<style>@keyframes p{from{opacity:0}to{opacity:1}} .engine-card:hover{opacity:0.9} .bar-group:hover{opacity:0.9}</style>"
            '<circle cx="20" cy="20" r="4"><animate attributeName="opacity" values="0;1" dur="1s"/></circle>'
            '<text x="40" y="40" font-size="12">bad viewBox</text></svg>',
            True,
        ),
        # Forbidden tok/s string
        (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 680" data-diagram="engine-shootout-262k">'
            "<style>@keyframes p{from{opacity:0}to{opacity:1}} .engine-card:hover{opacity:0.9} .bar-group:hover{opacity:0.9}</style>"
            '<circle cx="20" cy="20" r="4"><animate attributeName="opacity" values="0;1" dur="1s"/></circle>'
            '<text x="40" y="40" font-size="12">136.1 tok/s</text></svg>',
            True,
        ),
        # Forbidden pipe separator
        (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 680" data-diagram="engine-shootout-262k">'
            "<style>@keyframes p{from{opacity:0}to{opacity:1}} .engine-card:hover{opacity:0.9} .bar-group:hover{opacity:0.9}</style>"
            '<circle cx="20" cy="20" r="4"><animate attributeName="opacity" values="0;1" dur="1s"/></circle>'
            '<text x="40" y="40" font-size="12">Qwen4 | 136.1 tps</text></svg>',
            True,
        ),
        # Missing CSS :hover rules
        (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 680" data-diagram="engine-shootout-262k">'
            "<style>@keyframes p{from{opacity:0}to{opacity:1}}</style>"
            '<circle cx="20" cy="20" r="4"><animate attributeName="opacity" values="0;1" dur="1s"/></circle>'
            '<text x="40" y="40" font-size="12">No hover</text></svg>',
            True,
        ),
        # Missing SMIL animation
        (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 680" data-diagram="engine-shootout-262k">'
            "<style>@keyframes p{from{opacity:0}to{opacity:1}} .engine-card:hover{opacity:0.9} .bar-group:hover{opacity:0.9}</style>"
            '<text x="40" y="40" font-size="12">No SMIL</text></svg>',
            True,
        ),
        # Script tag
        (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 680" data-diagram="engine-shootout-262k">'
            "<style>@keyframes p{from{opacity:0}to{opacity:1}} .engine-card:hover{opacity:0.9} .bar-group:hover{opacity:0.9}</style>"
            "<script>alert(1)</script>"
            '<circle cx="20" cy="20" r="4"><animate attributeName="opacity" values="0;1" dur="1s"/></circle>'
            '<text x="40" y="40" font-size="12">XSS</text></svg>',
            True,
        ),
    ],
)
def test_validate_svg_file_rejects_shootout_violations(
    tmp_path: Path, bad_svg: str, require_shootout: bool
) -> None:
    from cartridge_forge.svg_assets import SVGValidationError, validate_svg_file

    bad_path = tmp_path / "bad_shootout.svg"
    bad_path.write_text(bad_svg, encoding="utf-8")
    with pytest.raises(SVGValidationError):
        validate_svg_file(bad_path, require_shootout=require_shootout)


def test_generate_all_svgs_and_cli_include_engine_shootout(tmp_path: Path) -> None:
    from cartridge_forge.svg_assets import generate_all_svgs, validate_svg_file

    out = generate_all_svgs(
        receipt_path=MAIN_RECEIPT,
        output_dir=tmp_path,
        shootout_receipt_path=SHOOTOUT_RECEIPT,
    )
    assert "engine_shootout" in out
    shootout_path = out["engine_shootout"]
    assert shootout_path.name == "engine-shootout-262k.svg"
    assert shootout_path.is_file()
    validate_svg_file(shootout_path, require_shootout=True)

    env = dict(os.environ)
    src_path = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = f"{src_path}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_path
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "cartridge_forge.svg_assets",
            "--validate",
            "--output-dir",
            str(tmp_path),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["status"] == "SVG_VALIDATED"
    files = {item["file"] for item in payload["assets"]}
    assert "engine-shootout-262k.svg" in files


def test_committed_engine_shootout_svg_is_valid_and_clean() -> None:
    from cartridge_forge.svg_assets import _collect_text_boxes, validate_svg_file

    committed = REPO_ROOT / "assets" / "engine-shootout-262k.svg"
    assert committed.is_file()
    meta = validate_svg_file(committed, require_shootout=True)
    assert meta["viewBox"] == "0 0 1200 680"
    assert meta["data_diagram"] == "engine-shootout-262k"

    root = ET.fromstring(committed.read_text(encoding="utf-8"))
    boxes: list = []
    _collect_text_boxes(root, 0.0, 0.0, boxes)
    for box in boxes:
        assert box.x0 >= 0.0 and box.x1 <= 1200.0, f"Text out of X bounds: {box}"
        assert box.y0 >= 0.0 and box.y1 <= 680.0, f"Text out of Y bounds: {box}"
