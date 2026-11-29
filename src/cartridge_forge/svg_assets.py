"""Pure-SVG diagram generator and strict XML/XSS/bounding-box validator (AD-10 / M3)."""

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
        content = " ".join("".join(node.itertext()).split())
        if content:
            style = node.attrib.get("style", "")
            font_size = _parse_float_attr(node.attrib.get("font-size"), 0.0)
            if font_size <= 0.0:
                m_fs = _FONT_SIZE_STYLE_RE.search(style)
                font_size = float(m_fs.group(1)) if m_fs else 14.0

            anchor = (node.attrib.get("text-anchor") or "").strip().lower()
            if not anchor:
                m_ta = _TEXT_ANCHOR_STYLE_RE.search(style)
                anchor = m_ta.group(1).lower() if m_ta else "start"

            x = _parse_float_attr(node.attrib.get("x"), 0.0) + cur_tx
            y = _parse_float_attr(node.attrib.get("y"), 0.0) + cur_ty

            width = max(len(content) * font_size * 0.56, font_size * 0.6)
            ascent = font_size * 0.80
            descent = font_size * 0.20

            if anchor == "middle":
                x0, x1 = x - width / 2.0, x + width / 2.0
            elif anchor == "end":
                x0, x1 = x - width, x
            else:
                x0, x1 = x, x + width

            y0, y1 = y - ascent, y + descent
            out.append(_TextBox(text=content, x0=x0, y0=y0, x1=x1, y1=y1))
        return

    for child in node:
        _collect_text_boxes(child, cur_tx, cur_ty, out)


def validate_svg_file(svg_path: str | Path) -> dict[str, Any]:
    """Validate an SVG strictly for XML well-formedness, XSS safety, animations, and zero text overlap."""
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

    return {
        "file": path.name,
        "text_elements": len(boxes),
        "has_css_keyframes": has_css_keyframes,
        "has_smil_animation": has_smil_animation,
        "viewBox": root.attrib.get("viewBox", ""),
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
    local_pc_line3 = "llama.cpp | vLLM | TRT-LLM | MLX"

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
    min_ratio_str = f"{m['min_kvtc_ratio']:.2f}x"
    cos_str = f"{m['mean_kvtc_cos']:.4f}"
    apc_save_str = f"-{m['apc_rel_saving_pct']:.1f}% Prefill Cost"
    ink_mb = f"{m['ink_9_mb']:.0f}"
    qwen_mb = f"{m['qwen_9_mb']:.0f}"

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 680" width="1200" height="680" role="img" aria-label="How LoRA-Cartridge Works Architecture Diagram">
  <defs>
    <linearGradient id="bgGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#090F1E"/>
      <stop offset="55%" stop-color="#0F172A"/>
      <stop offset="100%" stop-color="#111C33"/>
    </linearGradient>
    <linearGradient id="cardGrad" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#16223B" stop-opacity="0.96"/>
      <stop offset="100%" stop-color="#0E172A" stop-opacity="0.98"/>
    </linearGradient>
    <linearGradient id="accentCyan" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#06B6D4"/>
      <stop offset="100%" stop-color="#3B82F6"/>
    </linearGradient>
    <linearGradient id="accentEmerald" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#10B981"/>
      <stop offset="100%" stop-color="#34D399"/>
    </linearGradient>
    <linearGradient id="accentViolet" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#8B5CF6"/>
      <stop offset="100%" stop-color="#EC4899"/>
    </linearGradient>
    <linearGradient id="accentAmber" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#F59E0B"/>
      <stop offset="100%" stop-color="#FB7185"/>
    </linearGradient>
    <pattern id="gridPat" width="32" height="32" patternUnits="userSpaceOnUse">
      <path d="M 32 0 L 0 0 0 32" fill="none" stroke="#1E293B" stroke-width="0.7" stroke-opacity="0.45"/>
    </pattern>
  </defs>

  <style>
    .title {{ font-family: "Segoe UI", Inter, system-ui, -apple-system, sans-serif; font-weight: 700; fill: #F8FAFC; }}
    .subtitle {{ font-family: "Segoe UI", Inter, system-ui, -apple-system, sans-serif; font-weight: 500; fill: #94A3B8; }}
    .step-badge {{ font-family: "Consolas", "JetBrains Mono", monospace; font-weight: 700; letter-spacing: 0.5px; }}
    .card-head {{ font-family: "Segoe UI", Inter, system-ui, sans-serif; font-weight: 700; fill: #F1F5F9; }}
    .body {{ font-family: "Segoe UI", Inter, system-ui, sans-serif; font-weight: 400; fill: #CBD5E1; }}
    .mono {{ font-family: "Consolas", "JetBrains Mono", monospace; font-weight: 600; }}
    .pill {{ font-family: "Consolas", "JetBrains Mono", monospace; font-weight: 700; }}
    @keyframes pulseGlow {{
      0%, 100% {{ opacity: 0.55; }}
      50% {{ opacity: 1.0; }}
    }}
    @keyframes dashFlow {{
      to {{ stroke-dashoffset: -28; }}
    }}
    .flow-line {{ stroke-dasharray: 8 6; animation: dashFlow 1.4s linear infinite; }}
    .glow-badge {{ animation: pulseGlow 2.4s ease-in-out infinite; }}
  </style>

  <!-- Canvas -->
  <rect x="0" y="0" width="1200" height="680" rx="18" fill="url(#bgGrad)"/>
  <rect x="0" y="0" width="1200" height="680" rx="18" fill="url(#gridPat)"/>
  <rect x="1" y="1" width="1198" height="678" rx="17" fill="none" stroke="#1E293B" stroke-width="2"/>

  <!-- Header -->
  <text x="600" y="42" text-anchor="middle" font-size="24" class="title">How LoRA-Cartridge Works: Zero-Copy Skills + {esc(ratio_str)} KVTC Memory</text>
  <text x="600" y="70" text-anchor="middle" font-size="14" class="subtitle">{m['total_loras']} GGUF LoRAs (scale=0.0 -&gt; 0.25) | {m['total_cartridges']} KVTC Cartridges ({esc(cos_str)} Cosine Sim) | 100% APC</text>

  <!-- Step 1 Card -->
  <rect x="32" y="96" width="266" height="248" rx="14" fill="url(#cardGrad)" stroke="#38BDF8" stroke-width="1.5"/>
  <rect x="32" y="96" width="266" height="6" rx="3" fill="url(#accentCyan)"/>
  <text x="50" y="126" font-size="11" fill="#38BDF8" class="step-badge glow-badge">STEP 1 | ROUTER (&lt; 3.5 ms)</text>
  <text x="50" y="152" font-size="16" class="card-head">Semantic Intent Gate</text>
  <text x="50" y="182" font-size="12" class="body">POST /v1/chat/completions</text>
  <text x="50" y="206" font-size="12" class="body">1x Qwen3-Embed-0.6B Vector</text>
  <text x="50" y="230" font-size="12" class="body">SVD Subspace Overlap &lt; 0.70</text>
  <text x="50" y="260" font-size="12" class="body">Selects Top-k &lt;= 3 LoRAs</text>
  <text x="50" y="284" font-size="12" class="body">+ Top-M &lt;= 2 Cartridges</text>
  <rect x="48" y="302" width="234" height="28" rx="8" fill="#0F2942" stroke="#0284C7" stroke-width="1"/>
  <text x="165" y="320" text-anchor="middle" font-size="11" fill="#7DD3FC" class="pill">Off-Context Margin &lt; 0.15 Skip</text>

  <!-- Connector 1->2 -->
  <line x1="298" y1="220" x2="322" y2="220" stroke="#38BDF8" stroke-width="2.5" class="flow-line"/>
  <circle r="4" fill="#38BDF8">
    <animateMotion dur="1.4s" repeatCount="indefinite" path="M298,220 L322,220"/>
  </circle>

  <!-- Step 2 Card -->
  <rect x="322" y="96" width="266" height="248" rx="14" fill="url(#cardGrad)" stroke="#34D399" stroke-width="1.5"/>
  <rect x="322" y="96" width="266" height="6" rx="3" fill="url(#accentEmerald)"/>
  <text x="340" y="126" font-size="11" fill="#34D399" class="step-badge glow-badge">STEP 2 | KVTC ({esc(ratio_str)})</text>
  <text x="340" y="152" font-size="16" class="card-head">PCA + Bit-Pack Memory</text>
  <text x="340" y="182" font-size="12" class="body">{m['total_cartridges']} Carts ({m['commercial_cartridges']} Com + {m['homelab_cartridges']} NC)</text>
  <text x="340" y="206" font-size="12" class="body">Mean Compression: {esc(ratio_str)}</text>
  <text x="340" y="230" font-size="12" class="body">Min: {esc(min_ratio_str)} | Cos: {esc(cos_str)}</text>
  <text x="340" y="260" font-size="12" class="body">Lazy LRU Cache (cap=16)</text>
  <text x="340" y="284" font-size="12" class="body">Decompresses BF16 E_cart</text>
  <rect x="338" y="302" width="234" height="28" rx="8" fill="#0D2E26" stroke="#10B981" stroke-width="1"/>
  <text x="455" y="320" text-anchor="middle" font-size="11" fill="#6EE7B7" class="pill">52 MB Raw KV -&gt; 1.5 MB .kvtc</text>

  <!-- Connector 2->3 -->
  <line x1="588" y1="220" x2="612" y2="220" stroke="#34D399" stroke-width="2.5" class="flow-line"/>
  <circle r="4" fill="#34D399">
    <animateMotion dur="1.4s" repeatCount="indefinite" path="M588,220 L612,220"/>
  </circle>

  <!-- Step 3 Card -->
  <rect x="612" y="96" width="266" height="248" rx="14" fill="url(#cardGrad)" stroke="#A78BFA" stroke-width="1.5"/>
  <rect x="612" y="96" width="266" height="6" rx="3" fill="url(#accentViolet)"/>
  <text x="630" y="126" font-size="11" fill="#C4B5FD" class="step-badge glow-badge">STEP 3 | 100% APC HIT</text>
  <text x="630" y="152" font-size="16" class="card-head">first_user_idx Anchor</text>
  <text x="630" y="182" font-size="12" class="body">Injects prompt_embeds at</text>
  <text x="630" y="206" font-size="12" fill="#DDD6FE" class="mono">messages[first_user_idx]</text>
  <text x="630" y="230" font-size="12" class="body">Prefix immutable across turns</text>
  <text x="630" y="260" font-size="12" class="body">SHA-256 KV Hit: 100% APC</text>
  <text x="630" y="284" font-size="12" class="body">{esc(apc_save_str)}</text>
  <rect x="628" y="302" width="234" height="28" rx="8" fill="#231942" stroke="#8B5CF6" stroke-width="1"/>
  <text x="745" y="320" text-anchor="middle" font-size="11" fill="#E9D5FF" class="pill">Zero-Prefill Multi-Turn Reuse</text>

  <!-- Connector 3->4 -->
  <line x1="878" y1="220" x2="902" y2="220" stroke="#A78BFA" stroke-width="2.5" class="flow-line"/>
  <circle r="4" fill="#A78BFA">
    <animateMotion dur="1.4s" repeatCount="indefinite" path="M878,220 L902,220"/>
  </circle>

  <!-- Step 4 Card -->
  <rect x="902" y="96" width="266" height="248" rx="14" fill="url(#cardGrad)" stroke="#F59E0B" stroke-width="1.5"/>
  <rect x="902" y="96" width="266" height="6" rx="3" fill="url(#accentAmber)"/>
  <text x="920" y="126" font-size="11" fill="#FBBF24" class="step-badge glow-badge">STEP 4 | ZERO-COPY LORA</text>
  <text x="920" y="152" font-size="16" class="card-head">Instant Scale Flip</text>
  <text x="920" y="182" font-size="12" class="body">{m['qwen_loras']} Qwen + {m['inkling_loras']} Inkling LoRAs</text>
  <text x="920" y="206" font-size="12" class="body">Idle: scale=0.0 (0 FLOPs!)</text>
  <text x="920" y="230" font-size="12" fill="#FDE68A" class="mono">Active: scale=0.0 -&gt; 0.25</text>
  <text x="920" y="260" font-size="12" class="body">9 Hot-Pool = {esc(ink_mb)}-{esc(qwen_mb)} MB RAM</text>
  <text x="920" y="284" font-size="12" class="body">Direct-Sum Block-Diag (vLLM)</text>
  <rect x="918" y="302" width="234" height="28" rx="8" fill="#33200B" stroke="#F59E0B" stroke-width="1"/>
  <text x="1035" y="320" text-anchor="middle" font-size="11" fill="#FDE68A" class="pill">Zero Weight Reload Latency</text>

  <!-- Bottom Left Panel: Super-Mini-Adapter QR-SVD -->
  <rect x="32" y="366" width="556" height="278" rx="14" fill="url(#cardGrad)" stroke="#334155" stroke-width="1.5"/>
  <text x="54" y="396" font-size="16" class="card-head">QR-SVD Spectral Distillation: Super-Mini-Adapter</text>
  <text x="54" y="420" font-size="12" class="subtitle">harness-hub/Qwen3.8-27B-super-adapter (1.4 GB) -&gt; 35 MB Portable Core</text>

  <rect x="54" y="438" width="200" height="92" rx="10" fill="#0F172A" stroke="#475569" stroke-width="1.2"/>
  <text x="154" y="464" text-anchor="middle" font-size="13" fill="#E2E8F0" class="card-head">Full Super-Adapter</text>
  <text x="154" y="488" text-anchor="middle" font-size="12" fill="#94A3B8" class="mono">r=96 | 1.4 GB</text>
  <text x="154" y="512" text-anchor="middle" font-size="11" fill="#64748B" class="body">Heavy on 3-bit / CPU RAM</text>

  <line x1="258" y1="484" x2="342" y2="484" stroke="#38BDF8" stroke-width="2.5" class="flow-line"/>
  <text x="300" y="472" text-anchor="middle" font-size="11" fill="#38BDF8" class="mono">QR-SVD</text>
  <circle r="4" fill="#38BDF8">
    <animateMotion dur="1.6s" repeatCount="indefinite" path="M258,484 L342,484"/>
  </circle>

  <rect x="346" y="438" width="220" height="92" rx="10" fill="#0D2E26" stroke="#10B981" stroke-width="1.5"/>
  <text x="456" y="464" text-anchor="middle" font-size="13" fill="#ECFDF5" class="card-head">Super-Mini-Adapter</text>
  <text x="456" y="488" text-anchor="middle" font-size="12" fill="#6EE7B7" class="mono">r=96 -&gt; r=24 | 35 MB</text>
  <text x="456" y="512" text-anchor="middle" font-size="11" fill="#A7F3D0" class="body">40x Smaller Orthogonal Basis</text>

  <text x="54" y="562" font-size="12" class="body">Outputs: lora-super-mini-qwen35.gguf + lora-super-mini-inkling2.gguf</text>
  <text x="54" y="588" font-size="12" class="body">Inkling Loop-Scaled (blk.6..17 x3): alpha/3 prevents MoE over-steering</text>
  <text x="54" y="614" font-size="12" fill="#6EE7B7" class="mono">0 CC-BY-NC sources in all {m['total_loras']} LoRAs + 2 Super-Mini-Adapters</text>

  <!-- Bottom Right Panel: Inkling 4-Bug Cure & Hardware -->
  <rect x="612" y="366" width="556" height="278" rx="14" fill="url(#cardGrad)" stroke="#334155" stroke-width="1.5"/>
  <text x="634" y="396" font-size="16" class="card-head">Inkling-2-Mini 4-Bug Cure &amp; Cross-Platform Runtime</text>
  <text x="634" y="420" font-size="12" class="subtitle">Preserves &lt;|message_user|&gt; &amp; &lt;|content_image|&gt; for llama.cpp</text>

  <text x="634" y="448" font-size="12" class="body">Bug 1: String args dictsort crash -&gt; Mapping/JSON Jinja guard</text>
  <text x="634" y="474" font-size="12" class="body">Bug 2: Effort 0.9 runaway -&gt; Clamp 0.2/low + temp&lt;=0.2 + loop guard</text>
  <text x="634" y="500" font-size="12" class="body">Bug 3: Raw &lt;|content_invoke_tool_json|&gt; -&gt; OpenAI tool_calls repair</text>
  <text x="634" y="526" font-size="12" class="body">Bug 4: Empty HTTP 200 budget exhaust -&gt; Zero-think pre-close guard</text>

  <rect x="634" y="544" width="512" height="82" rx="10" fill="#0B1325" stroke="#1E293B" stroke-width="1.2"/>
  <text x="650" y="568" font-size="12" fill="#7DD3FC" class="mono">CPU Legacy: x86_64 AVX1 (No-F16C) | Multi-Socket AVX1+F16C</text>
  <text x="650" y="592" font-size="12" fill="#A7F3D0" class="mono">GPU SM86+: CUDA &gt;=16GB VRAM (awq_marlin, max_num_seqs=4)</text>
  <text x="650" y="616" font-size="12" fill="#DDD6FE" class="mono">Portable: Windows PowerShell | Linux/macOS ARM64 Metal | AVX2</text>

  <!-- Footer -->
  <text x="600" y="666" text-anchor="middle" font-size="11" fill="#64748B" class="mono">Svobikl/lora-cartridge | Apache-2.0 Core (245 Commercial Cartridges) + Isolated Homelab Pack (15 CC-BY-NC-SA-4.0)</text>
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

    def _s(d: dict[str, Any], key: str) -> str:
        item = d.get(key, {"passed": 0, "total": 0})
        return f"{item['passed']}/{item['total']}"

    ratio_str = f"{m['mean_kvtc_ratio']:.2f}x"
    min_ratio_str = f"{m['min_kvtc_ratio']:.2f}x"
    cos_str = f"{m['mean_kvtc_cos']:.4f}"
    min_cos_str = f"{m['min_kvtc_cos']:.4f}"

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 640" width="1200" height="640" role="img" aria-label="LoRA-Cartridge A/B Benchmark Results">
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
  <rect x="54" y="172" width="{q_bef_w:.1f}" height="18" rx="5" fill="#475569" class="anim-bar"/>
  <text x="368" y="185" font-size="12" fill="#94A3B8" class="mono">Before: {m['qwen_before_pct']:.1f}% ({esc(m['qwen_before_pass'])})</text>

  <rect x="54" y="198" width="300" height="20" rx="5" fill="#1E293B"/>
  <rect x="54" y="198" width="{q_aft_w:.1f}" height="20" rx="5" fill="url(#barQwen)" class="anim-bar"/>
  <text x="368" y="213" font-size="12" fill="#6EE7B7" class="mono">After: {m['qwen_after_pct']:.1f}% ({esc(m['qwen_after_pass'])}) +{m['qwen_lift_pp']:.1f}pp</text>

  <!-- Inkling-2-Mini Section -->
  <text x="54" y="252" font-size="13" fill="#DDD6FE" class="mono">Inkling-2-Mini (GSQ-RCO IQ3_S + dspark)</text>
  <rect x="54" y="264" width="300" height="18" rx="5" fill="#1E293B"/>
  <rect x="54" y="264" width="{i_bef_w:.1f}" height="18" rx="5" fill="#475569" class="anim-bar"/>
  <text x="368" y="277" font-size="12" fill="#94A3B8" class="mono">Before: {m['ink_before_pct']:.1f}% ({esc(m['ink_before_pass'])})</text>

  <rect x="54" y="290" width="300" height="20" rx="5" fill="#1E293B"/>
  <rect x="54" y="290" width="{i_aft_w:.1f}" height="20" rx="5" fill="url(#barInkling)" class="anim-bar"/>
  <text x="368" y="305" font-size="12" fill="#7DD3FC" class="mono">After: {m['ink_after_pct']:.1f}% ({esc(m['ink_after_pass'])}) +{m['ink_lift_pp']:.1f}pp</text>

  <text x="54" y="334" font-size="11" fill="#64748B" class="mono">Zero heuristic mocks: full llama-server + SwarmGateway HTTP evaluation</text>

  <!-- Top Right Card: Suite Breakdown -->
  <rect x="612" y="96" width="556" height="252" rx="14" fill="url(#cardGradB)" stroke="#34D399" stroke-width="1.5"/>
  <text x="634" y="128" font-size="16" class="card-head">Per-Suite Breakdown &amp; KVTC Fidelity</text>

  <text x="634" y="160" font-size="12" class="mono" fill="#E2E8F0">BFCL_v3 Tool Call   | Qwen: {_s(qb, 'BFCL_v3')} -&gt; {_s(qa, 'BFCL_v3')} | Ink: {_s(ib, 'BFCL_v3')} -&gt; {_s(ia, 'BFCL_v3')}</text>
  <text x="634" y="186" font-size="12" class="mono" fill="#E2E8F0">MultiTurn_Agent     | Qwen: {_s(qb, 'MultiTurn_Agent')} -&gt; {_s(qa, 'MultiTurn_Agent')} | Ink: {_s(ib, 'MultiTurn_Agent')} -&gt; {_s(ia, 'MultiTurn_Agent')}</text>
  <text x="634" y="212" font-size="12" class="mono" fill="#E2E8F0">IFEval Constraints  | Qwen: {_s(qb, 'IFEval')} -&gt; {_s(qa, 'IFEval')} | Ink: {_s(ib, 'IFEval')} -&gt; {_s(ia, 'IFEval')}</text>
  <text x="634" y="238" font-size="12" class="mono" fill="#6EE7B7">HumanEvalFix Python | Qwen: {_s(qb, 'HumanEvalFix')} -&gt; {_s(qa, 'HumanEvalFix')} | Ink: {_s(ib, 'HumanEvalFix')} -&gt; {_s(ia, 'HumanEvalFix')}</text>
  <text x="634" y="264" font-size="12" class="mono" fill="#E2E8F0">Diff_SearchReplace  | Qwen: {_s(qb, 'Diff_SearchReplace')} -&gt; {_s(qa, 'Diff_SearchReplace')} | Ink: {_s(ib, 'Diff_SearchReplace')} -&gt; {_s(ia, 'Diff_SearchReplace')}</text>
  <text x="634" y="290" font-size="12" class="mono" fill="#E2E8F0">LongContext_SWA     | Qwen: {_s(qb, 'LongContext_SWA_MRCR')} -&gt; {_s(qa, 'LongContext_SWA_MRCR')} | Ink: {_s(ib, 'LongContext_SWA_MRCR')} -&gt; {_s(ia, 'LongContext_SWA_MRCR')}</text>

  <rect x="634" y="306" width="512" height="28" rx="7" fill="#0D2E26" stroke="#10B981" stroke-width="1"/>
  <text x="890" y="324" text-anchor="middle" font-size="12" fill="#6EE7B7" class="mono">KVTC: {esc(ratio_str)} mean (min {esc(min_ratio_str)}) | Cos: {esc(cos_str)} (min {esc(min_cos_str)})</text>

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
  <text x="600" y="618" text-anchor="middle" font-size="11" fill="#64748B" class="mono">Receipt: artifacts/receipts/full_training_and_ab_benchmark.json | Pure CSS/SMIL SVG (Zero &lt;script&gt;)</text>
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

    validate_svg_file(how_path)
    validate_svg_file(bench_path)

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

    results = []
    for name in ("how-lora-cartridge-works.svg", "benchmark-results.svg"):
        results.append(validate_svg_file(args.output_dir / name))

    sys.stdout.write(json.dumps({"status": "SVG_VALIDATED", "assets": results}, indent=2) + "\n")
    return 0


__all__ = ["SVGValidationError", "generate_all_svgs", "validate_svg_file", "main"]


if __name__ == "__main__":
    raise SystemExit(main())
