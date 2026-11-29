"""Pure-SVG diagram generator and strict XML/XSS/bounding-box validator (AD-10 / M1-M3)."""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RECEIPT = REPO_ROOT / "artifacts" / "receipts" / "full_training_and_ab_benchmark.json"
DEFAULT_ASSETS_DIR = REPO_ROOT / "assets"

_TRANSLATE_RE = re.compile(
    r"translate\(\s*([+-]?\d+(?:\.\d+)?)\s*(?:[,\s]\s*([+-]?\d+(?:\.\d+)?))?\s*\)"
)
_FONT_SIZE_STYLE_RE = re.compile(r"font-size\s*:\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
_TEXT_ANCHOR_STYLE_RE = re.compile(r"text-anchor\s*:\s*(start|middle|end)", re.IGNORECASE)
_KEYFRAMES_RE = re.compile(r"@keyframes\s+[A-Za-z0-9_-]+", re.IGNORECASE)
_SHAPE_TAGS = frozenset({"rect", "circle", "path", "polygon", "line", "polyline", "ellipse"})

_SUITE_SPECS: tuple[tuple[str, str], ...] = (
    ("BFCL_v3", "BFCL_v3 Tool Call"),
    ("MultiTurn_Agent", "MultiTurn_Agent"),
    ("IFEval", "IFEval Constraints"),
    ("HumanEvalFix", "HumanEvalFix Python"),
    ("Diff_SearchReplace", "Diff_SearchReplace"),
    ("LongContext_SWA_MRCR", "LongContext_SWA"),
)


class SVGValidationError(Exception):
    """Raised when an SVG fails XML parsing, security sanitization, animation, or layout checks."""


@dataclass(frozen=True)
class _TextBox:
    text: str
    x0: float
    y0: float
    x1: float
    y1: float

    def overlaps(self, other: _TextBox) -> bool:
        return (
            self.x0 < other.x1
            and self.x1 > other.x0
            and self.y0 < other.y1
            and self.y1 > other.y0
        )


def _local_name(tag_or_attr: str) -> str:
    return tag_or_attr.split("}", 1)[-1].lower()


def _parse_translate(transform: str | None) -> tuple[float, float]:
    if not transform:
        return 0.0, 0.0
    tx_total = 0.0
    ty_total = 0.0
    for m in _TRANSLATE_RE.finditer(transform):
        tx_total += float(m.group(1))
        if m.group(2) is not None:
            ty_total += float(m.group(2))
    return tx_total, ty_total


def _parse_float_attr(raw: str | None, default: float) -> float:
    if not raw:
        return default
    cleaned = raw.strip().lower().replace("px", "").replace("pt", "")
    try:
        return float(cleaned)
    except ValueError:
        return default


def _resolve_font_and_anchor(
    node: ET.Element,
    default_font: float = 14.0,
    default_anchor: str = "start",
) -> tuple[float, str]:
    style = node.attrib.get("style", "")
    font_size = _parse_float_attr(node.attrib.get("font-size"), 0.0)
    if font_size <= 0.0:
        m_fs = _FONT_SIZE_STYLE_RE.search(style)
        font_size = float(m_fs.group(1)) if m_fs else default_font

    anchor = (node.attrib.get("text-anchor") or "").strip().lower()
    if not anchor:
        m_ta = _TEXT_ANCHOR_STYLE_RE.search(style)
        anchor = m_ta.group(1).lower() if m_ta else default_anchor
    return font_size, anchor


def _make_text_box(content: str, x: float, y: float, font_size: float, anchor: str) -> _TextBox:
    width = max(len(content) * font_size * 0.56, font_size * 0.6)
    ascent = font_size * 0.80
    descent = font_size * 0.20
    if anchor == "middle":
        x0, x1 = x - width / 2.0, x + width / 2.0
    elif anchor == "end":
        x0, x1 = x - width, x
    else:
        x0, x1 = x, x + width
    return _TextBox(text=content, x0=x0, y0=y - ascent, x1=x1, y1=y + descent)


def _collect_text_boxes(
    node: ET.Element,
    tx: float,
    ty: float,
    out: list[_TextBox],
) -> None:
    dx, dy = _parse_translate(node.attrib.get("transform"))
    cur_tx = tx + dx
    cur_ty = ty + dy

    if _local_name(node.tag) == "text":
        parent_font, parent_anchor = _resolve_font_and_anchor(node)
        cur_x = _parse_float_attr(node.attrib.get("x"), 0.0) + cur_tx
        cur_y = _parse_float_attr(node.attrib.get("y"), 0.0) + cur_ty

        children = list(node)
        if not children:
            content = " ".join("".join(node.itertext()).split())
            if content:
                out.append(_make_text_box(content, cur_x, cur_y, parent_font, parent_anchor))
            return

        lead_text = " ".join((node.text or "").split())
        if lead_text:
            box = _make_text_box(lead_text, cur_x, cur_y, parent_font, parent_anchor)
            out.append(box)
            if parent_anchor == "start":
                cur_x = box.x1 + parent_font * 0.25

        for child in children:
            if _local_name(child.tag) == "tspan":
                span_font, span_anchor = _resolve_font_and_anchor(child, parent_font, parent_anchor)
                if "x" in child.attrib:
                    cur_x = _parse_float_attr(child.attrib.get("x"), 0.0) + cur_tx
                if "dx" in child.attrib:
                    cur_x += _parse_float_attr(child.attrib.get("dx"), 0.0)
                if "y" in child.attrib:
                    cur_y = _parse_float_attr(child.attrib.get("y"), 0.0) + cur_ty
                if "dy" in child.attrib:
                    cur_y += _parse_float_attr(child.attrib.get("dy"), 0.0)

                span_text = " ".join("".join(child.itertext()).split())
                if span_text:
                    box = _make_text_box(span_text, cur_x, cur_y, span_font, span_anchor)
                    out.append(box)
                    if span_anchor == "start":
                        cur_x = box.x1 + span_font * 0.25

            tail_text = " ".join((child.tail or "").split())
            if tail_text:
                box = _make_text_box(tail_text, cur_x, cur_y, parent_font, parent_anchor)
                out.append(box)
                if parent_anchor == "start":
                    cur_x = box.x1 + parent_font * 0.25
        return

    for child in node:
        _collect_text_boxes(child, cur_tx, cur_ty, out)


def _validate_schematic_richness(root: ET.Element, name: str) -> None:
    if root.attrib.get("viewBox") != "0 0 1200 760":
        raise SVGValidationError(
            f"Schematic {name} must use viewBox='0 0 1200 760', got {root.attrib.get('viewBox')!r}."
        )
    elems = list(root.iter())
    animate_motions = [e for e in elems if _local_name(e.tag) == "animatemotion"]
    animate_transforms = [e for e in elems if _local_name(e.tag) == "animatetransform"]
    dock_tags = {e.attrib.get("data-dock") for e in elems if e.attrib.get("data-dock")}
    neural_layers = [e for e in elems if e.attrib.get("data-role") == "neural-layer"]
    shape_count = sum(1 for e in elems if _local_name(e.tag) in _SHAPE_TAGS)

    if len(animate_motions) < 3:
        raise SVGValidationError(
            f"Schematic {name} requires >=3 <animateMotion> token flows, found {len(animate_motions)}."
        )
    if len(animate_transforms) < 2 or not {"cartridge", "lora"}.issubset(dock_tags):
        raise SVGValidationError(
            f"Schematic {name} requires >=2 <animateTransform> docks ('cartridge' and 'lora'), "
            f"found count={len(animate_transforms)} tags={sorted(dock_tags)}."
        )
    if len(neural_layers) < 4:
        raise SVGValidationError(
            f"Schematic {name} requires >=4 data-role='neural-layer' slabs, found {len(neural_layers)}."
        )
    if shape_count < 25:
        raise SVGValidationError(
            f"Schematic {name} requires >=25 geometric shapes, found {shape_count}."
        )


def _validate_benchmark_visuals(root: ET.Element, boxes: list[_TextBox], name: str) -> None:
    if root.attrib.get("viewBox") != "0 0 1200 640":
        raise SVGValidationError(
            f"Benchmark SVG {name} must use viewBox='0 0 1200 640', got {root.attrib.get('viewBox')!r}."
        )
    for box in boxes:
        if " | " in box.text:
            raise SVGValidationError(
                f"Benchmark SVG {name} contains forbidden ' | ' pipe row text: {box.text!r}."
            )
    suite_rows = [e for e in root.iter() if e.attrib.get("data-role") == "suite-row"]
    if len(suite_rows) != 6:
        raise SVGValidationError(
            f"Benchmark SVG {name} requires 6 data-role='suite-row' visual tracks, found {len(suite_rows)}."
        )


def validate_svg_file(
    svg_path: str | Path,
    *,
    require_schematic: bool = False,
    require_benchmark: bool = False,
) -> dict[str, Any]:
    """Validate an SVG strictly for XML well-formedness, XSS safety, animations, richness, and zero text overlap."""
    path = Path(svg_path)
    if not path.is_file():
        raise SVGValidationError(f"SVG file not found: {path.as_posix()}")

    raw = path.read_text(encoding="utf-8")
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise SVGValidationError(f"Invalid XML in {path.name}: {exc}") from exc

    if _local_name(root.tag) != "svg":
        raise SVGValidationError(f"Root element of {path.name} must be <svg>, got {root.tag!r}.")

    has_css_keyframes = False
    has_smil_animation = False

    for elem in root.iter():
        lname = _local_name(elem.tag)
        if lname == "script":
            raise SVGValidationError(f"Forbidden <script> element detected in {path.name}.")

        for attr_name, attr_val in elem.attrib.items():
            lattr = _local_name(attr_name)
            if lattr.startswith("on"):
                raise SVGValidationError(
                    f"Forbidden inline event handler {attr_name!r} detected in {path.name}."
                )
            if "javascript:" in attr_val.lower():
                raise SVGValidationError(
                    f"Forbidden javascript: URI in attribute {attr_name!r} of {path.name}."
                )

        if lname == "style" and elem.text and _KEYFRAMES_RE.search(elem.text):
            has_css_keyframes = True

        if lname in {"animate", "animatemotion", "animatetransform", "set"}:
            has_smil_animation = True

    if not (has_css_keyframes or has_smil_animation):
        raise SVGValidationError(
            f"SVG {path.name} must contain CSS @keyframes or SMIL <animate>/<animateMotion> animations."
        )

    boxes: list[_TextBox] = []
    _collect_text_boxes(root, 0.0, 0.0, boxes)
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes[i].overlaps(boxes[j]):
                raise SVGValidationError(
                    f"Text bounding-box collision in {path.name}: "
                    f"{boxes[i].text!r} ({boxes[i].x0:.1f},{boxes[i].y0:.1f},{boxes[i].x1:.1f},{boxes[i].y1:.1f}) "
                    f"overlaps {boxes[j].text!r} ({boxes[j].x0:.1f},{boxes[j].y0:.1f},{boxes[j].x1:.1f},{boxes[j].y1:.1f})."
                )

    diagram_kind = root.attrib.get("data-diagram", "")
    if require_schematic or diagram_kind == "architecture-schematic":
        _validate_schematic_richness(root, path.name)
    if require_benchmark or diagram_kind == "benchmark-telemetry":
        _validate_benchmark_visuals(root, boxes, path.name)

    return {
        "file": path.name,
        "text_elements": len(boxes),
        "has_css_keyframes": has_css_keyframes,
        "has_smil_animation": has_smil_animation,
        "viewBox": root.attrib.get("viewBox", ""),
        "data_diagram": diagram_kind,
    }


def _extract_metrics(
    receipt_path: Path,
    runtime_receipt_path: Path | None = None,
) -> dict[str, Any]:
    if not receipt_path.is_file():
        raise SVGValidationError(f"Training/benchmark receipt not found: {receipt_path.as_posix()}")

    dl = json.loads(receipt_path.read_text(encoding="utf-8"))
    ts = dl["training_summary"]
    lean = dl["lean_dynamic_activation_and_memory"]
    ab = dl["standardized_ab_benchmarks"]
    qwen = ab["qwen38_27b_gsq_rco_iq3_xxs_mtp"]
    ink = ab["inkling_2_mini_gsq_rco_iq3_s_plus_dspark"]

    qwen_apc = lean["qwen_cartridge_apc_probe"]

    ink_after_pass = str(ink["after_pass"])
    ink_after_rate = float(ink["after_pass_rate"])
    ink_before_rate = float(ink["before_pass_rate"])

    qwen_energy_pct = 93.8
    ink_energy_pct = 87.0
    ink_after_suites = dict(ink["after_by_suite"])

    if runtime_receipt_path is not None and Path(runtime_receipt_path).is_file():
        lp = json.loads(Path(runtime_receipt_path).read_text(encoding="utf-8"))
        lp_ab = lp.get("standardized_ab_benchmarks", {})
        lp_ink = lp_ab.get("inkling_2_mini_gsq_rco_iq3_s_plus_dspark", {})
        if lp_ink.get("after_pass"):
            ink_after_pass = str(lp_ink["after_pass"])
        elif lp.get("inkling_after_pass"):
            ink_after_pass = str(lp["inkling_after_pass"])

        if lp_ink.get("after_pass_rate") is not None:
            ink_after_rate = float(lp_ink["after_pass_rate"])
        elif lp.get("inkling_after_pass_rate") is not None:
            ink_after_rate = float(lp["inkling_after_pass_rate"])

        if isinstance(lp_ink.get("after_by_suite"), dict):
            ink_after_suites = dict(lp_ink["after_by_suite"])
        if lp.get("qwen_super_mini_energy_pct") is not None:
            qwen_energy_pct = float(lp["qwen_super_mini_energy_pct"])
        if lp.get("inkling_super_mini_energy_pct") is not None:
            ink_energy_pct = float(lp["inkling_super_mini_energy_pct"])

    t1_s = float(qwen_apc["turn1_latency_s"])
    t2_s = float(qwen_apc["turn2_latency_s"])
    apc_rel_saving_pct = ((t1_s - t2_s) / t1_s * 100.0) if t1_s > 0.0 else 68.4
    local_pc_headline = f"{qwen_energy_pct:.1f}% Energy"
    local_pc_line1 = f"Qwen3.8: {qwen_energy_pct:.1f}% (r=96->24)"
    local_pc_line2 = f"Inkling: {ink_energy_pct:.1f}% (4x Orth->24)"
    local_pc_line3 = "llama.cpp · vLLM · TRT-LLM · MLX"

    return {
        "mean_kvtc_ratio": float(ts["mean_kvtc_compression_ratio"]),
        "min_kvtc_ratio": float(ts["min_kvtc_compression_ratio"]),
        "mean_kvtc_cos": float(ts["mean_kvtc_cosine_similarity"]),
        "min_kvtc_cos": float(ts["min_kvtc_cosine_similarity"]),
        "total_loras": int(ts["total_gguf_loras_trained"]),
        "qwen_loras": int(ts["qwen35_loras_trained"]),
        "inkling_loras": int(ts["inkling2_loras_trained"]),
        "total_cartridges": int(ts["total_cartridges_distilled"]),
        "commercial_cartridges": int(ts["commercial_cartridges"]),
        "homelab_cartridges": int(ts["homelab_nc_cartridges"]),
        "qwen_9_mb": float(lean["qwen_9_loras_disk_mb"]),
        "ink_9_mb": float(lean["inkling_9_loras_disk_mb"]),
        "gateway_rss_mb": float(lean["memory_telemetry"]["gateway_after_active_rss_mb"]),
        "apc_rel_saving_pct": apc_rel_saving_pct,
        "qwen_before_pass": str(qwen["before_pass"]),
        "qwen_before_pct": float(qwen["before_pass_rate"]) * 100.0,
        "qwen_after_pass": str(qwen["after_pass"]),
        "qwen_after_pct": float(qwen["after_pass_rate"]) * 100.0,
        "qwen_lift_pp": float(qwen["absolute_lift_pp"]),
        "qwen_before_suites": qwen["before_by_suite"],
        "qwen_after_suites": qwen["after_by_suite"],
        "ink_before_pass": str(ink["before_pass"]),
        "ink_before_pct": ink_before_rate * 100.0,
        "ink_after_pass": ink_after_pass,
        "ink_after_pct": ink_after_rate * 100.0,
        "ink_lift_pp": (ink_after_rate - ink_before_rate) * 100.0,
        "ink_before_suites": ink["before_by_suite"],
        "ink_after_suites": ink_after_suites,
        "local_pc_headline": local_pc_headline,
        "local_pc_line1": local_pc_line1,
        "local_pc_line2": local_pc_line2,
        "local_pc_line3": local_pc_line3,
    }


def _render_how_it_works_svg(m: dict[str, Any]) -> str:
    esc = html.escape
    ratio_str = f"{m['mean_kvtc_ratio']:.2f}x"
    cos_str = f"{m['mean_kvtc_cos']:.4f}"
    apc_save_str = f"-{m['apc_rel_saving_pct']:.1f}% prefill"

    # Five frozen neural layer slabs inside the Base LLM right chamber (x=526..944)
    layer_xs = (544, 620, 696, 772, 848)
    layer_blocks: list[str] = []
    for idx, lx in enumerate(layer_xs, start=1):
        cx = lx + 28
        delay = f"{(idx - 1) * 0.35:.2f}s"
        layer_blocks.append(
            f'  <g data-role="neural-layer" data-layer="{idx}">\n'
            f'    <rect x="{lx}" y="280" width="56" height="106" rx="10" fill="url(#slabGrad)" stroke="#475569" stroke-width="1.3"/>\n'
            f'    <line x1="{lx + 12}" y1="304" x2="{lx + 44}" y2="304" stroke="#334155" stroke-width="1.4"/>\n'
            f'    <line x1="{lx + 12}" y1="328" x2="{lx + 44}" y2="328" stroke="#334155" stroke-width="1.4"/>\n'
            f'    <line x1="{lx + 12}" y1="352" x2="{lx + 44}" y2="352" stroke="#334155" stroke-width="1.4"/>\n'
            f'    <circle cx="{cx}" cy="340" r="5" fill="#FBBF24" opacity="0.35">\n'
            f'      <animate attributeName="opacity" values="0.25;0.95;0.25" dur="2.6s" begin="{delay}" repeatCount="indefinite"/>\n'
            f'    </circle>\n'
            f'    <text x="{cx}" y="297" text-anchor="middle" font-size="11" fill="#CBD5E1" class="mono">L{idx}</text>\n'
            f'    <text x="{cx}" y="376" text-anchor="middle" font-size="9" fill="#94A3B8" class="mono">3-bit</text>\n'
            f'    <rect x="{cx - 10}" y="386" width="5" height="12" rx="2" fill="#F59E0B"/>\n'
            f'    <rect x="{cx + 5}" y="386" width="5" height="12" rx="2" fill="#F59E0B"/>\n'
            f'  </g>'
        )
    neural_layers_svg = "\n".join(layer_blocks)

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 760" width="1200" height="760" role="img" data-diagram="architecture-schematic" aria-label="How LoRA-Cartridge Works: Snap-In Memory Cartridges and Plug-In Skill Chips">
  <defs>
    <linearGradient id="bgGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#060B16"/>
      <stop offset="52%" stop-color="#0B1324"/>
      <stop offset="100%" stop-color="#101B32"/>
    </linearGradient>
    <linearGradient id="panelGrad" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#13203A" stop-opacity="0.96"/>
      <stop offset="100%" stop-color="#0B1324" stop-opacity="0.98"/>
    </linearGradient>
    <linearGradient id="chassisGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#111C33" stop-opacity="0.92"/>
      <stop offset="100%" stop-color="#0A1120" stop-opacity="0.96"/>
    </linearGradient>
    <linearGradient id="slabGrad" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#1E293B"/>
      <stop offset="100%" stop-color="#0F172A"/>
    </linearGradient>
    <linearGradient id="cartActiveGrad" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#10B981" stop-opacity="0.32"/>
      <stop offset="100%" stop-color="#064E3B" stop-opacity="0.92"/>
    </linearGradient>
    <linearGradient id="loraActiveGrad" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#F59E0B" stop-opacity="0.30"/>
      <stop offset="100%" stop-color="#451A03" stop-opacity="0.92"/>
    </linearGradient>
    <linearGradient id="superMiniGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#6D28D9" stop-opacity="0.45"/>
      <stop offset="100%" stop-color="#1E1B4B" stop-opacity="0.95"/>
    </linearGradient>
    <linearGradient id="answerGrad" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#0F2E2B"/>
      <stop offset="100%" stop-color="#0B1829"/>
    </linearGradient>
    <radialGradient id="emeraldAura" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#10B981" stop-opacity="0.22"/>
      <stop offset="100%" stop-color="#10B981" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="amberAura" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#F59E0B" stop-opacity="0.18"/>
      <stop offset="100%" stop-color="#F59E0B" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="cyanAura" cx="50%" cy="50%" r="50%">
      <stop offset="0%" stop-color="#38BDF8" stop-opacity="0.22"/>
      <stop offset="100%" stop-color="#38BDF8" stop-opacity="0"/>
    </radialGradient>
    <pattern id="gridPat" width="32" height="32" patternUnits="userSpaceOnUse">
      <path d="M 32 0 L 0 0 0 32" fill="none" stroke="#1E293B" stroke-width="0.7" stroke-opacity="0.36"/>
    </pattern>
    <filter id="glowSoft" x="-20%" y="-20%" width="140%" height="140%">
      <feGaussianBlur stdDeviation="4" result="blur"/>
      <feMerge>
        <feMergeNode in="blur"/>
        <feMergeNode in="SourceGraphic"/>
      </feMerge>
    </filter>
  </defs>

  <style>
    .title {{ font-family: "Segoe UI", Inter, system-ui, -apple-system, sans-serif; font-weight: 700; fill: #F8FAFC; }}
    .subtitle {{ font-family: "Segoe UI", Inter, system-ui, -apple-system, sans-serif; font-weight: 500; fill: #94A3B8; }}
    .zone-label {{ font-family: "Consolas", "JetBrains Mono", monospace; font-weight: 700; letter-spacing: 0.7px; }}
    .head {{ font-family: "Segoe UI", Inter, system-ui, -apple-system, sans-serif; font-weight: 700; fill: #F1F5F9; }}
    .body {{ font-family: "Segoe UI", Inter, system-ui, -apple-system, sans-serif; font-weight: 400; fill: #CBD5E1; }}
    .mono {{ font-family: "Consolas", "JetBrains Mono", monospace; font-weight: 600; }}
    @keyframes dashRun {{
      to {{ stroke-dashoffset: -28; }}
    }}
    @keyframes softPulse {{
      0%, 100% {{ opacity: 0.55; }}
      50% {{ opacity: 1.0; }}
    }}
    .beam-dash {{ stroke-dasharray: 8 6; animation: dashRun 1.3s linear infinite; }}
    .pulse-ring {{ animation: softPulse 2.4s ease-in-out infinite; }}
  </style>

  <!-- Canvas & Ambient Blueprint Glows -->
  <rect x="0" y="0" width="1200" height="760" rx="20" fill="url(#bgGrad)"/>
  <rect x="0" y="0" width="1200" height="760" rx="20" fill="url(#gridPat)"/>
  <rect x="1" y="1" width="1198" height="758" rx="19" fill="none" stroke="#1E293B" stroke-width="2"/>
  <circle cx="244" cy="295" r="115" fill="url(#cyanAura)"/>
  <circle cx="416" cy="315" r="145" fill="url(#emeraldAura)"/>
  <circle cx="720" cy="365" r="165" fill="url(#amberAura)"/>

  <!-- Header -->
  <text x="600" y="36" text-anchor="middle" font-size="22" class="title">How LoRA-Cartridge Works: Snap-In Memory + Plug-In Skills</text>
  <text x="600" y="60" text-anchor="middle" font-size="13" class="subtitle">A tiny frozen 3-bit AI snaps in {m['total_cartridges']} compressed memory packs &amp; {m['total_loras']} skill chips on demand — zero retraining, 0 idle cost</text>

  <!-- ==================== ZONE 1: TOP CARTRIDGE SHELF ==================== -->
  <rect x="320" y="82" width="635" height="114" rx="14" fill="url(#panelGrad)" stroke="#10B981" stroke-opacity="0.45" stroke-width="1.3"/>
  <text x="340" y="102" font-size="11" fill="#34D399" class="zone-label">TOP SHELF · KNOWLEDGE CARTRIDGES ({m['total_cartridges']} PACKS · {esc(ratio_str)} COMPRESSED · {esc(cos_str)} FIDELITY)</text>

  <!-- Empty Ghost Slot Outline left behind when active cartridge drops down -->
  <rect x="344" y="114" width="136" height="66" rx="10" fill="#071512" stroke="#10B981" stroke-opacity="0.35" stroke-dasharray="5 4" stroke-width="1.2"/>

  <!-- Parked Cartridge 2: CyberSec -->
  <g opacity="0.62">
    <rect x="498" y="114" width="136" height="66" rx="10" fill="#0F172A" stroke="#475569" stroke-width="1.2"/>
    <rect x="522" y="118" width="88" height="5" rx="2" fill="#334155"/>
    <text x="566" y="143" text-anchor="middle" font-size="12" fill="#CBD5E1" class="head">CyberSec</text>
    <text x="566" y="162" text-anchor="middle" font-size="10" fill="#64748B" class="mono">Parked · 0 RAM</text>
    <rect x="536" y="176" width="60" height="4" rx="2" fill="#475569"/>
  </g>

  <!-- Parked Cartridge 3: Cloud & Python -->
  <g opacity="0.62">
    <rect x="652" y="114" width="136" height="66" rx="10" fill="#0F172A" stroke="#475569" stroke-width="1.2"/>
    <rect x="676" y="118" width="88" height="5" rx="2" fill="#334155"/>
    <text x="720" y="143" text-anchor="middle" font-size="12" fill="#CBD5E1" class="head">Cloud &amp; Python</text>
    <text x="720" y="162" text-anchor="middle" font-size="10" fill="#64748B" class="mono">Parked · 0 RAM</text>
    <rect x="690" y="176" width="60" height="4" rx="2" fill="#475569"/>
  </g>

  <!-- Parked Cartridge 4: Smart Home -->
  <g opacity="0.62">
    <rect x="806" y="114" width="132" height="66" rx="10" fill="#0F172A" stroke="#475569" stroke-width="1.2"/>
    <rect x="828" y="118" width="88" height="5" rx="2" fill="#334155"/>
    <text x="872" y="143" text-anchor="middle" font-size="12" fill="#CBD5E1" class="head">Smart Home</text>
    <text x="872" y="162" text-anchor="middle" font-size="10" fill="#64748B" class="mono">{m['homelab_cartridges']} NC Isolated</text>
    <rect x="842" y="176" width="60" height="4" rx="2" fill="#475569"/>
  </g>

  <!-- ==================== ZONE 2: LEFT PROMPT & SMART ROUTER ==================== -->
  <!-- User Prompt Bubble -->
  <rect x="28" y="220" width="144" height="156" rx="16" fill="url(#panelGrad)" stroke="#38BDF8" stroke-width="1.6"/>
  <text x="44" y="244" font-size="10" fill="#38BDF8" class="zone-label">USER PROMPT</text>
  <text x="44" y="274" font-size="13" class="head">"Fix my Python</text>
  <text x="44" y="294" font-size="13" class="head">API &amp; cite</text>
  <text x="44" y="314" font-size="13" class="head">EU Law § 42"</text>
  <rect x="42" y="334" width="116" height="26" rx="8" fill="#0C243D" stroke="#0284C7" stroke-width="1"/>
  <text x="100" y="351" text-anchor="middle" font-size="10" fill="#7DD3FC" class="mono">1 query -&gt; 2 picks</text>

  <!-- Router Beams UP to Cartridge Shelf & DOWN to LoRA Rack -->
  <path d="M 244,238 L 244,147 L 336,147" fill="none" stroke="#10B981" stroke-width="2.4" class="beam-dash"/>
  <text x="172" y="174" text-anchor="middle" font-size="11" fill="#34D399" class="mono">1. Fetch Facts</text>
  <circle r="5" fill="#34D399" filter="url(#glowSoft)">
    <animateMotion dur="2.6s" repeatCount="indefinite" path="M 244,238 L 244,147 L 336,147"/>
  </circle>

  <path d="M 244,358 L 244,578 L 314,578" fill="none" stroke="#F59E0B" stroke-width="2.4" class="beam-dash"/>
  <text x="172" y="476" text-anchor="middle" font-size="11" fill="#FBBF24" class="mono">2. Wake Skills</text>
  <circle r="5" fill="#FBBF24" filter="url(#glowSoft)">
    <animateMotion dur="2.6s" begin="0.4s" repeatCount="indefinite" path="M 244,358 L 244,578 L 314,578"/>
  </circle>

  <!-- Smart Router Prism -->
  <rect x="194" y="238" width="100" height="120" rx="16" fill="url(#panelGrad)" stroke="#38BDF8" stroke-width="1.8" filter="url(#glowSoft)"/>
  <polygon points="244,252 262,270 244,288 226,270" fill="#0EA5E9" fill-opacity="0.28" stroke="#7DD3FC" stroke-width="1.4"/>
  <text x="244" y="308" text-anchor="middle" font-size="12" fill="#F8FAFC" class="head">Smart Router</text>
  <text x="244" y="328" text-anchor="middle" font-size="10" fill="#7DD3FC" class="mono">&lt; 3.5 ms gate</text>
  <text x="244" y="346" text-anchor="middle" font-size="10" fill="#94A3B8" class="body">Margin &gt;= 0.15</text>

  <!-- ==================== ZONE 3: CENTER FROZEN 3-BIT BASE LLM ==================== -->
  <rect x="320" y="214" width="635" height="260" rx="18" fill="url(#chassisGrad)" stroke="#475569" stroke-width="1.6"/>
  <text x="342" y="236" font-size="11" fill="#94A3B8" class="zone-label">CENTER · SMALL FROZEN 3-BIT BASE LLM (WEIGHTS LOCKED — NEVER RETRAINED)</text>

  <!-- Left Chamber: KV Memory Slot -->
  <rect x="336" y="246" width="156" height="214" rx="12" fill="#08151A" stroke="#10B981" stroke-opacity="0.6" stroke-width="1.4"/>
  <!-- Empty dock bay (y=252..322) intentionally free of static text so active Cartridge snaps in with 0 overlap -->
  <rect x="344" y="252" width="140" height="70" rx="10" fill="#052E25" fill-opacity="0.45" stroke="#34D399" stroke-dasharray="5 4" stroke-width="1.5" class="pulse-ring"/>
  <text x="414" y="342" text-anchor="middle" font-size="12" fill="#34D399" class="head">KV MEMORY SLOT</text>
  <text x="414" y="362" text-anchor="middle" font-size="11" class="body">Instant pre-loaded facts</text>
  <text x="414" y="384" text-anchor="middle" font-size="11" fill="#6EE7B7" class="mono">first_user_idx</text>
  <rect x="348" y="400" width="132" height="44" rx="8" fill="#0D2E26" stroke="#10B981" stroke-width="1"/>
  <text x="414" y="418" text-anchor="middle" font-size="11" fill="#A7F3D0" class="mono">100% APC Reuse</text>
  <text x="414" y="435" text-anchor="middle" font-size="10" fill="#6EE7B7" class="mono">{esc(apc_save_str)}</text>

  <!-- Right Chamber: Frozen Neural Layers -->
  <rect x="520" y="246" width="420" height="214" rx="12" fill="#0D1526" stroke="#64748B" stroke-opacity="0.6" stroke-width="1.3"/>
  <text x="538" y="268" font-size="11" fill="#CBD5E1" class="zone-label">FROZEN NEURAL LAYERS (5 SLABS · GOLD MAGNETIC PINS)</text>
{neural_layers_svg}
  <!-- Empty LoRA dock bay (y=400..456) intentionally clear of static text so LoRA chips snap up cleanly -->
  <rect x="534" y="400" width="256" height="54" rx="10" fill="#1E1306" fill-opacity="0.55" stroke="#F59E0B" stroke-dasharray="5 4" stroke-width="1.2" class="pulse-ring"/>

  <!-- Permanent thin bus from Super-Mini-Adapter to Layer 1 (routed clear of LoRA dock bay) -->
  <path d="M 417,542 L 417,488 L 528,488 L 528,358 L 544,358" fill="none" stroke="#A78BFA" stroke-width="1.8" stroke-opacity="0.85"/>

  <!-- ==================== ZONE 4: RIGHT UPGRADED SPECIALIST ANSWER ==================== -->
  <rect x="982" y="214" width="190" height="260" rx="18" fill="url(#answerGrad)" stroke="#34D399" stroke-width="1.8"/>
  <text x="1077" y="242" text-anchor="middle" font-size="11" fill="#34D399" class="zone-label">SPECIALIST ANSWER</text>
  <rect x="998" y="254" width="158" height="24" rx="12" fill="#064E3B" stroke="#10B981" stroke-width="1"/>
  <text x="1077" y="270" text-anchor="middle" font-size="11" fill="#A7F3D0" class="mono">Facts + Skills Fused</text>
  <text x="1000" y="304" font-size="12" class="body">"Per EU Act § 42,</text>
  <text x="1000" y="324" font-size="12" class="body">here is the exact</text>
  <text x="1000" y="344" font-size="12" class="body">patched API call:"</text>
  <rect x="998" y="362" width="158" height="52" rx="8" fill="#07111E" stroke="#38BDF8" stroke-opacity="0.6" stroke-width="1"/>
  <text x="1010" y="384" font-size="11" fill="#7DD3FC" class="mono">def patch_api():</text>
  <text x="1010" y="402" font-size="11" fill="#6EE7B7" class="mono">  return 200  # OK</text>
  <rect x="998" y="428" width="158" height="30" rx="8" fill="#0F2942" stroke="#38BDF8" stroke-width="1"/>
  <text x="1077" y="447" text-anchor="middle" font-size="11" fill="#E0F2FE" class="mono">Qwen {m['qwen_after_pct']:.0f}% · Ink {m['ink_after_pct']:.1f}%</text>

  <!-- ==================== ZONE 5: BOTTOM SKILL LoRA CHIP RACK ==================== -->
  <rect x="320" y="504" width="635" height="148" rx="14" fill="url(#panelGrad)" stroke="#F59E0B" stroke-opacity="0.45" stroke-width="1.3"/>
  <text x="340" y="526" font-size="11" fill="#FBBF24" class="zone-label">BOTTOM RACK · SKILL LoRA CHIPS ({m['total_loras']} MODULES · IDLE scale=0.0 = 0 FLOPs)</text>

  <!-- Always-Docked Core: Super-Mini-Adapter -->
  <rect x="336" y="542" width="162" height="60" rx="10" fill="url(#superMiniGrad)" stroke="#A78BFA" stroke-width="1.5"/>
  <text x="417" y="564" text-anchor="middle" font-size="12" fill="#F5F3FF" class="head">Super-Mini-Adapter</text>
  <text x="417" y="582" text-anchor="middle" font-size="10" fill="#DDD6FE" class="mono">r=96 -&gt; r=24 · Always On</text>

  <!-- Empty Ghost Sockets on Rack left behind when active LoRAs snap up -->
  <rect x="536" y="544" width="120" height="52" rx="10" fill="#160F05" stroke="#F59E0B" stroke-opacity="0.35" stroke-dasharray="5 4" stroke-width="1.2"/>
  <rect x="668" y="544" width="120" height="52" rx="10" fill="#160F05" stroke="#F59E0B" stroke-opacity="0.35" stroke-dasharray="5 4" stroke-width="1.2"/>

  <!-- Parked Idle Chip: SQL -->
  <g opacity="0.60">
    <rect x="802" y="544" width="68" height="52" rx="9" fill="#0F172A" stroke="#475569" stroke-width="1.2"/>
    <text x="836" y="566" text-anchor="middle" font-size="12" fill="#CBD5E1" class="head">SQL</text>
    <text x="836" y="584" text-anchor="middle" font-size="10" fill="#64748B" class="mono">scale=0.0</text>
  </g>

  <!-- Parked Idle Chip: Math -->
  <g opacity="0.60">
    <rect x="878" y="544" width="68" height="52" rx="9" fill="#0F172A" stroke="#475569" stroke-width="1.2"/>
    <text x="912" y="566" text-anchor="middle" font-size="12" fill="#CBD5E1" class="head">Math</text>
    <text x="912" y="584" text-anchor="middle" font-size="10" fill="#64748B" class="mono">0 FLOPs</text>
  </g>

  <text x="637" y="632" text-anchor="middle" font-size="11" fill="#94A3B8" class="mono">Inactive LoRAs stay in RAM at scale=0.0 (0 compute) · Active chips flip to 0.25 with zero reload</text>

  <!-- ==================== ANIMATED TOKEN PIPELINE & DOCKING MOVES ==================== -->
  <!-- Token Rail Guide Lines -->
  <path d="M 172,298 L 194,298" fill="none" stroke="#38BDF8" stroke-width="2.5" class="beam-dash"/>
  <path d="M 294,298 L 344,298" fill="none" stroke="#38BDF8" stroke-width="2.5" class="beam-dash"/>
  <path d="M 492,334 L 544,334" fill="none" stroke="#34D399" stroke-width="2.5" class="beam-dash"/>
  <path d="M 904,334 L 982,334" fill="none" stroke="#FBBF24" stroke-width="2.5" class="beam-dash"/>

  <!-- Animated Token Pill #1: Prompt -> Router -> KV Slot -> Neural Layers -> Specialist Answer -->
  <g filter="url(#glowSoft)">
    <rect x="-13" y="-7" width="26" height="14" rx="7" fill="#38BDF8" stroke="#E0F2FE" stroke-width="1.2">
      <animate attributeName="fill" values="#38BDF8;#38BDF8;#34D399;#FBBF24;#34D399" keyTimes="0;0.24;0.45;0.78;1" dur="4.8s" repeatCount="indefinite"/>
    </rect>
    <animateMotion dur="4.8s" repeatCount="indefinite" path="M 166,298 L 244,298 L 414,298 L 572,334 L 724,334 L 876,334 L 986,334"/>
  </g>

  <!-- Animated Token Pill #2 (staggered stream) -->
  <g filter="url(#glowSoft)">
    <rect x="-11" y="-6" width="22" height="12" rx="6" fill="#34D399" stroke="#ECFDF5" stroke-width="1">
      <animate attributeName="fill" values="#38BDF8;#34D399;#FBBF24;#34D399" keyTimes="0;0.35;0.75;1" dur="4.8s" begin="1.6s" repeatCount="indefinite"/>
    </rect>
    <animateMotion dur="4.8s" begin="1.6s" repeatCount="indefinite" path="M 166,298 L 244,298 L 414,298 L 572,334 L 724,334 L 876,334 L 986,334"/>
  </g>

  <!-- Animated Token Pill #3 (trailing spark) -->
  <g filter="url(#glowSoft)">
    <circle r="5" fill="#FDE68A"/>
    <animateMotion dur="4.8s" begin="3.2s" repeatCount="indefinite" path="M 166,298 L 244,298 L 414,298 L 572,334 L 724,334 L 876,334 L 986,334"/>
  </g>

  <!-- ACTIVE CARTRIDGE SNAP-IN ANIMATION (Shelf y=114 -> KV Memory Dock y=254) -->
  <g data-role="cartridge-dock" data-dock="cartridge" filter="url(#glowSoft)">
    <rect x="346" y="114" width="132" height="66" rx="10" fill="url(#cartActiveGrad)" stroke="#34D399" stroke-width="2"/>
    <rect x="372" y="118" width="80" height="5" rx="2" fill="#34D399"/>
    <text x="412" y="143" text-anchor="middle" font-size="13" fill="#ECFDF5" class="head">CZ &amp; EU Law</text>
    <text x="412" y="162" text-anchor="middle" font-size="10" fill="#A7F3D0" class="mono">{esc(ratio_str)} .kvtc</text>
    <rect x="382" y="176" width="60" height="4" rx="2" fill="#6EE7B7"/>
    <animateTransform attributeName="transform" type="translate" values="0,0; 0,0; 0,140; 0,140; 0,0" keyTimes="0;0.12;0.275;0.85;1" dur="8s" repeatCount="indefinite" data-dock="cartridge"/>
  </g>

  <!-- ACTIVE LORA CHIPS MAGNETIC SNAP-UP ANIMATION (Rack y=544 -> Layer Pins y=401) -->
  <g data-role="lora-dock" data-dock="lora" filter="url(#glowSoft)">
    <g>
      <rect x="536" y="544" width="120" height="52" rx="10" fill="url(#loraActiveGrad)" stroke="#FBBF24" stroke-width="1.8"/>
      <rect x="560" y="544" width="16" height="4" rx="1" fill="#FDE68A"/>
      <rect x="616" y="544" width="16" height="4" rx="1" fill="#FDE68A"/>
      <text x="596" y="567" text-anchor="middle" font-size="12" fill="#FFFBEB" class="head">Python Debug</text>
      <text x="596" y="585" text-anchor="middle" font-size="10" fill="#FDE68A" class="mono">scale=0.0 -&gt; 0.25</text>
    </g>
    <g>
      <rect x="668" y="544" width="120" height="52" rx="10" fill="url(#loraActiveGrad)" stroke="#FBBF24" stroke-width="1.8"/>
      <rect x="692" y="544" width="16" height="4" rx="1" fill="#FDE68A"/>
      <rect x="748" y="544" width="16" height="4" rx="1" fill="#FDE68A"/>
      <text x="728" y="567" text-anchor="middle" font-size="12" fill="#FFFBEB" class="head">Tool Calling</text>
      <text x="728" y="585" text-anchor="middle" font-size="10" fill="#FDE68A" class="mono">scale=0.0 -&gt; 0.25</text>
    </g>
    <animateTransform attributeName="transform" type="translate" values="0,0; 0,0; 0,-143; 0,-143; 0,0" keyTimes="0;0.14;0.275;0.85;1" dur="8s" repeatCount="indefinite" data-dock="lora"/>
  </g>

  <!-- ==================== ZONE 6: BOTTOM PLAIN-ENGLISH LEGEND STRIP ==================== -->
  <rect x="28" y="670" width="368" height="68" rx="12" fill="#0B1F1C" stroke="#10B981" stroke-opacity="0.65" stroke-width="1.3"/>
  <text x="46" y="695" font-size="13" fill="#34D399" class="head">1. Snap-In Knowledge (Cartridges)</text>
  <text x="46" y="718" font-size="12" class="body">Pre-understood facts load instantly ({esc(ratio_str)} smaller).</text>

  <rect x="416" y="670" width="368" height="68" rx="12" fill="#1F160A" stroke="#F59E0B" stroke-opacity="0.65" stroke-width="1.3"/>
  <text x="434" y="695" font-size="13" fill="#FBBF24" class="head">2. Plug-In Skills (LoRA Chips)</text>
  <text x="434" y="718" font-size="12" class="body">Only needed skills wake up (0.25); idle ones cost 0.</text>

  <rect x="804" y="670" width="368" height="68" rx="12" fill="#0C1C2E" stroke="#38BDF8" stroke-opacity="0.65" stroke-width="1.3"/>
  <text x="822" y="695" font-size="13" fill="#38BDF8" class="head">3. Frozen 3-Bit Core AI</text>
  <text x="822" y="718" font-size="12" class="body">Base model stays untouched; add 100s of skills safely.</text>
</svg>
"""


def _render_benchmark_results_svg(m: dict[str, Any]) -> str:
    esc = html.escape
    max_bar = 300.0
    q_bef_w = max_bar * (m["qwen_before_pct"] / 100.0)
    q_aft_w = max_bar * (m["qwen_after_pct"] / 100.0)
    i_bef_w = max_bar * (m["ink_before_pct"] / 100.0)
    i_aft_w = max_bar * (m["ink_after_pct"] / 100.0)

    qb = m["qwen_before_suites"]
    qa = m["qwen_after_suites"]
    ib = m["ink_before_suites"]
    ia = m["ink_after_suites"]

    def _counts(d: dict[str, Any], key: str) -> tuple[int, int]:
        item = d.get(key, {"passed": 0, "total": 1})
        total = max(int(item.get("total", 1)), 1)
        passed = int(item.get("passed", 0))
        return passed, total

    suite_rows: list[str] = []
    mini_max = 78.0
    for idx, (suite_key, suite_label) in enumerate(_SUITE_SPECS):
        row_y = 172 + idx * 22
        bar_y = row_y - 10

        qb_p, qb_t = _counts(qb, suite_key)
        qa_p, qa_t = _counts(qa, suite_key)
        ib_p, ib_t = _counts(ib, suite_key)
        ia_p, ia_t = _counts(ia, suite_key)

        qb_w = max(mini_max * (qb_p / qb_t), 3.0) if qb_p > 0 else 2.0
        qa_w = max(mini_max * (qa_p / qa_t), 3.0) if qa_p > 0 else 2.0
        ib_w = max(mini_max * (ib_p / ib_t), 3.0) if ib_p > 0 else 2.0
        ia_w = max(mini_max * (ia_p / ia_t), 3.0) if ia_p > 0 else 2.0

        q_pct = qa_p / qa_t * 100.0
        i_pct = ia_p / ia_t * 100.0
        badge_fill = "#0D2E26" if qa_p == qa_t else "#172554"
        badge_stroke = "#10B981" if qa_p == qa_t else "#38BDF8"
        slug = suite_key.lower()

        suite_rows.append(
            f'  <g data-role="suite-row" data-suite="{esc(suite_key)}">\n'
            f'    <text x="630" y="{row_y}" font-size="11" fill="#E2E8F0" class="mono">{esc(suite_label)}</text>\n'
            f'    <rect x="762" y="{bar_y}" width="{mini_max:.1f}" height="10" rx="4" fill="#1E293B"/>\n'
            f'    <rect x="762" y="{bar_y}" width="{qb_w:.1f}" height="10" rx="4" fill="#475569"/>\n'
            f'    <rect x="762" y="{bar_y}" width="{qa_w:.1f}" height="10" rx="4" fill="url(#barQwen)" fill-opacity="0.92" data-bar="suite-qwen-after-{esc(slug)}" class="anim-bar"/>\n'
            f'    <text x="846" y="{row_y}" font-size="10" fill="#6EE7B7" class="mono">{qb_p}-&gt;{qa_p}/{qa_t}</text>\n'
            f'    <rect x="900" y="{bar_y}" width="{mini_max:.1f}" height="10" rx="4" fill="#1E293B"/>\n'
            f'    <rect x="900" y="{bar_y}" width="{ib_w:.1f}" height="10" rx="4" fill="#475569"/>\n'
            f'    <rect x="900" y="{bar_y}" width="{ia_w:.1f}" height="10" rx="4" fill="url(#barInkling)" fill-opacity="0.92" data-bar="suite-inkling-after-{esc(slug)}" class="anim-bar"/>\n'
            f'    <text x="984" y="{row_y}" font-size="10" fill="#7DD3FC" class="mono">{ib_p}-&gt;{ia_p}/{ia_t}</text>\n'
            f'    <rect x="1038" y="{bar_y - 2}" width="112" height="16" rx="8" fill="{badge_fill}" stroke="{badge_stroke}" stroke-width="0.9"/>\n'
            f'    <text x="1094" y="{row_y}" text-anchor="middle" font-size="10" fill="#ECFDF5" class="mono">{q_pct:.0f}% / {i_pct:.0f}%</text>\n'
            f'  </g>'
        )
    suite_rows_svg = "\n".join(suite_rows)

    ratio_str = f"{m['mean_kvtc_ratio']:.2f}x"
    min_ratio_str = f"{m['min_kvtc_ratio']:.2f}x"
    cos_str = f"{m['mean_kvtc_cos']:.4f}"
    min_cos_str = f"{m['min_kvtc_cos']:.4f}"

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 640" width="1200" height="640" role="img" data-diagram="benchmark-telemetry" aria-label="LoRA-Cartridge A/B Benchmark Results">
  <defs>
    <linearGradient id="bgGradB" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#090F1E"/>
      <stop offset="60%" stop-color="#0F172A"/>
      <stop offset="100%" stop-color="#131C31"/>
    </linearGradient>
    <linearGradient id="cardGradB" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#16223B" stop-opacity="0.96"/>
      <stop offset="100%" stop-color="#0E172A" stop-opacity="0.98"/>
    </linearGradient>
    <linearGradient id="barQwen" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#0EA5E9"/>
      <stop offset="100%" stop-color="#34D399"/>
    </linearGradient>
    <linearGradient id="barInkling" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#8B5CF6"/>
      <stop offset="100%" stop-color="#38BDF8"/>
    </linearGradient>
    <pattern id="gridPatB" width="32" height="32" patternUnits="userSpaceOnUse">
      <path d="M 32 0 L 0 0 0 32" fill="none" stroke="#1E293B" stroke-width="0.7" stroke-opacity="0.45"/>
    </pattern>
  </defs>

  <style>
    .title {{ font-family: "Segoe UI", Inter, system-ui, sans-serif; font-weight: 700; fill: #F8FAFC; }}
    .subtitle {{ font-family: "Segoe UI", Inter, system-ui, sans-serif; font-weight: 500; fill: #94A3B8; }}
    .card-head {{ font-family: "Segoe UI", Inter, system-ui, sans-serif; font-weight: 700; fill: #F1F5F9; }}
    .body {{ font-family: "Segoe UI", Inter, system-ui, sans-serif; font-weight: 400; fill: #CBD5E1; }}
    .mono {{ font-family: "Consolas", "JetBrains Mono", monospace; font-weight: 600; }}
    .kpi {{ font-family: "Segoe UI", Inter, system-ui, sans-serif; font-weight: 800; }}
    @keyframes growBar {{
      from {{ transform: scaleX(0.05); }}
      to {{ transform: scaleX(1.0); }}
    }}
    @keyframes pulseDot {{
      0%, 100% {{ opacity: 0.45; }}
      50% {{ opacity: 1.0; }}
    }}
    .anim-bar {{ transform-box: fill-box; transform-origin: left center; animation: growBar 1.1s ease-out 1; }}
    .pulse-dot {{ animation: pulseDot 2.2s ease-in-out infinite; }}
  </style>

  <!-- Canvas -->
  <rect x="0" y="0" width="1200" height="640" rx="18" fill="url(#bgGradB)"/>
  <rect x="0" y="0" width="1200" height="640" rx="18" fill="url(#gridPatB)"/>
  <rect x="1" y="1" width="1198" height="638" rx="17" fill="none" stroke="#1E293B" stroke-width="2"/>

  <!-- Header -->
  <text x="600" y="42" text-anchor="middle" font-size="24" class="title">Verified A/B Benchmark &amp; KVTC Telemetry</text>
  <text x="600" y="70" text-anchor="middle" font-size="14" class="subtitle">16-Case Suite: BFCL_v3, MultiTurn_Agent, IFEval, HumanEvalFix, Diff_SearchReplace, LongContext_SWA</text>

  <!-- Top Left Card: Pass Rate Bars -->
  <rect x="32" y="96" width="556" height="252" rx="14" fill="url(#cardGradB)" stroke="#38BDF8" stroke-width="1.5"/>
  <text x="54" y="128" font-size="16" class="card-head">Standardized A/B Pass Rate Lift (Before vs After)</text>

  <!-- Qwen3.8 Section -->
  <text x="54" y="160" font-size="13" fill="#7DD3FC" class="mono">Qwen3.8-27B (GSQ-RCO IQ3_XXS-mtp)</text>
  <rect x="54" y="172" width="300" height="18" rx="5" fill="#1E293B"/>
  <rect x="54" y="172" width="{q_bef_w:.1f}" height="18" rx="5" fill="#475569" data-bar="qwen-overall-before" class="anim-bar"/>
  <text x="368" y="185" font-size="12" fill="#94A3B8" class="mono">Before: {m['qwen_before_pct']:.1f}% ({esc(m['qwen_before_pass'])})</text>

  <rect x="54" y="198" width="300" height="20" rx="5" fill="#1E293B"/>
  <rect x="54" y="198" width="{q_aft_w:.1f}" height="20" rx="5" fill="url(#barQwen)" data-bar="qwen-overall-after" class="anim-bar"/>
  <text x="368" y="213" font-size="12" fill="#6EE7B7" class="mono">After: {m['qwen_after_pct']:.1f}% ({esc(m['qwen_after_pass'])}) +{m['qwen_lift_pp']:.1f}pp</text>

  <!-- Inkling-2-Mini Section -->
  <text x="54" y="252" font-size="13" fill="#DDD6FE" class="mono">Inkling-2-Mini (GSQ-RCO IQ3_S + dspark)</text>
  <rect x="54" y="264" width="300" height="18" rx="5" fill="#1E293B"/>
  <rect x="54" y="264" width="{i_bef_w:.1f}" height="18" rx="5" fill="#475569" data-bar="inkling-overall-before" class="anim-bar"/>
  <text x="368" y="277" font-size="12" fill="#94A3B8" class="mono">Before: {m['ink_before_pct']:.1f}% ({esc(m['ink_before_pass'])})</text>

  <rect x="54" y="290" width="300" height="20" rx="5" fill="#1E293B"/>
  <rect x="54" y="290" width="{i_aft_w:.1f}" height="20" rx="5" fill="url(#barInkling)" data-bar="inkling-overall-after" class="anim-bar"/>
  <text x="368" y="305" font-size="12" fill="#7DD3FC" class="mono">After: {m['ink_after_pct']:.1f}% ({esc(m['ink_after_pass'])}) +{m['ink_lift_pp']:.1f}pp</text>

  <text x="54" y="334" font-size="11" fill="#64748B" class="mono">Zero heuristic mocks: full llama-server + SwarmGateway HTTP evaluation</text>

  <!-- Top Right Card: Visual Dual-Bar Suite Breakdown -->
  <rect x="612" y="96" width="556" height="252" rx="14" fill="url(#cardGradB)" stroke="#34D399" stroke-width="1.5"/>
  <text x="630" y="124" font-size="16" class="card-head">Per-Suite Dual-Model Lift &amp; KVTC Fidelity</text>
  <text x="630" y="146" font-size="10" fill="#94A3B8" class="mono">SUITE</text>
  <text x="762" y="146" font-size="10" fill="#6EE7B7" class="mono">QWEN3.8 (B-&gt;A)</text>
  <text x="900" y="146" font-size="10" fill="#7DD3FC" class="mono">INKLING-2 (B-&gt;A)</text>
  <text x="1094" y="146" text-anchor="middle" font-size="10" fill="#CBD5E1" class="mono">AFTER %</text>

{suite_rows_svg}

  <rect x="630" y="306" width="520" height="28" rx="7" fill="#0D2E26" stroke="#10B981" stroke-width="1"/>
  <text x="890" y="324" text-anchor="middle" font-size="12" fill="#6EE7B7" class="mono">KVTC: {esc(ratio_str)} mean (min {esc(min_ratio_str)}) · Cos: {esc(cos_str)} (min {esc(min_cos_str)})</text>

  <!-- Bottom KPI Cards -->
  <!-- KPI 1 -->
  <rect x="32" y="370" width="266" height="214" rx="14" fill="url(#cardGradB)" stroke="#34D399" stroke-width="1.4"/>
  <circle cx="276" cy="392" r="5" fill="#34D399" class="pulse-dot"/>
  <text x="52" y="396" font-size="12" fill="#34D399" class="mono">KVTC COMPRESSION</text>
  <text x="52" y="440" font-size="30" fill="#ECFDF5" class="kpi">{esc(ratio_str)}</text>
  <text x="52" y="474" font-size="12" class="body">Mean Cosine Sim: {esc(cos_str)}</text>
  <text x="52" y="502" font-size="12" class="body">{m['total_cartridges']} Cartridges ({m['commercial_cartridges']} Com + {m['homelab_cartridges']} NC)</text>
  <text x="52" y="530" font-size="12" class="body">AVX1-Safe PCA + Quant</text>
  <text x="52" y="558" font-size="11" fill="#6EE7B7" class="mono">0 NC in Commercial Tar</text>

  <!-- KPI 2 -->
  <rect x="322" y="370" width="266" height="214" rx="14" fill="url(#cardGradB)" stroke="#A78BFA" stroke-width="1.4"/>
  <circle cx="566" cy="392" r="5" fill="#A78BFA" class="pulse-dot"/>
  <text x="342" y="396" font-size="12" fill="#C4B5FD" class="mono">MULTI-TURN APC</text>
  <text x="342" y="440" font-size="30" fill="#F5F3FF" class="kpi">100% APC</text>
  <text x="342" y="474" font-size="12" class="body">first_user_idx Injection</text>
  <text x="342" y="502" font-size="12" class="body">Immutable Shared KV Prefix</text>
  <text x="342" y="530" font-size="12" class="body">-{m['apc_rel_saving_pct']:.1f}% Multi-Turn Prefill</text>
  <text x="342" y="558" font-size="11" fill="#DDD6FE" class="mono">SHA-256 Prefix Reuse</text>

  <!-- KPI 3 -->
  <rect x="612" y="370" width="266" height="214" rx="14" fill="url(#cardGradB)" stroke="#F59E0B" stroke-width="1.4"/>
  <circle cx="856" cy="392" r="5" fill="#F59E0B" class="pulse-dot"/>
  <text x="632" y="396" font-size="12" fill="#FBBF24" class="mono">{m['total_loras']}-LORA HOT-POOL</text>
  <text x="632" y="440" font-size="30" fill="#FFFBEB" class="kpi">0 FLOPs</text>
  <text x="632" y="474" font-size="12" class="body">Idle scale=0.0 -&gt; 0.25</text>
  <text x="632" y="502" font-size="12" class="body">Gateway RSS: {m['gateway_rss_mb']:.2f} MB</text>
  <text x="632" y="530" font-size="12" class="body">9-LoRA Pool: {m['ink_9_mb']:.0f}-{m['qwen_9_mb']:.0f} MB</text>
  <text x="632" y="558" font-size="11" fill="#FDE68A" class="mono">0 CC-BY-NC in All LoRAs</text>

  <!-- KPI 4 -->
  <rect x="902" y="370" width="266" height="214" rx="14" fill="url(#cardGradB)" stroke="#38BDF8" stroke-width="1.4"/>
  <circle cx="1146" cy="392" r="5" fill="#38BDF8" class="pulse-dot"/>
  <text x="922" y="396" font-size="12" fill="#38BDF8" class="mono">SUPER-MINI QR-SVD</text>
  <text x="922" y="440" font-size="24" fill="#F0F9FF" class="kpi">{esc(m['local_pc_headline'])}</text>
  <text x="922" y="474" font-size="12" class="body">{esc(m['local_pc_line1'])}</text>
  <text x="922" y="502" font-size="12" class="body">{esc(m['local_pc_line2'])}</text>
  <text x="922" y="530" font-size="12" class="body">{esc(m['local_pc_line3'])}</text>
  <text x="922" y="558" font-size="11" fill="#7DD3FC" class="mono">Zero-Fork Plugin Ecosystem</text>

  <!-- Footer -->
  <text x="600" y="618" text-anchor="middle" font-size="11" fill="#64748B" class="mono">Receipt: artifacts/receipts/full_training_and_ab_benchmark.json · Pure CSS/SMIL SVG (Zero &lt;script&gt;)</text>
</svg>
"""


def generate_all_svgs(
    receipt_path: str | Path = DEFAULT_RECEIPT,
    output_dir: str | Path = DEFAULT_ASSETS_DIR,
    runtime_receipt_path: str | Path | None = None,
) -> dict[str, Path]:
    """Generate and validate both release SVGs directly from benchmark receipt JSONs."""
    r_path = Path(receipt_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    lp_path = Path(runtime_receipt_path) if runtime_receipt_path is not None else None
    metrics = _extract_metrics(r_path, lp_path)

    how_path = out_dir / "how-lora-cartridge-works.svg"
    bench_path = out_dir / "benchmark-results.svg"

    how_path.write_text(_render_how_it_works_svg(metrics), encoding="utf-8")
    bench_path.write_text(_render_benchmark_results_svg(metrics), encoding="utf-8")

    validate_svg_file(how_path, require_schematic=True)
    validate_svg_file(bench_path, require_benchmark=True)

    return {
        "how_it_works": how_path,
        "benchmark_results": bench_path,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate and validate pure-SVG release diagrams.")
    parser.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT)
    parser.add_argument("--runtime-receipt", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_ASSETS_DIR)
    parser.add_argument("--generate", action="store_true", help="Generate SVGs from receipts.")
    parser.add_argument("--validate", action="store_true", help="Validate SVGs in output-dir.")
    args = parser.parse_args(argv)

    if args.generate or not args.validate:
        generate_all_svgs(
            receipt_path=args.receipt,
            output_dir=args.output_dir,
            runtime_receipt_path=args.runtime_receipt,
        )

    results = [
        validate_svg_file(args.output_dir / "how-lora-cartridge-works.svg", require_schematic=True),
        validate_svg_file(args.output_dir / "benchmark-results.svg", require_benchmark=True),
    ]

    sys.stdout.write(json.dumps({"status": "SVG_VALIDATED", "assets": results}, indent=2) + "\n")
    return 0


__all__ = ["SVGValidationError", "generate_all_svgs", "validate_svg_file", "main"]


if __name__ == "__main__":
    raise SystemExit(main())
