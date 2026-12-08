"""Idempotent GGUF Multi-LoRA source overlay and CMake flag resolver for Strata."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_PACKAGE_DIR = Path(__file__).resolve().parent
_PATCH_PATH = _PACKAGE_DIR / "strata_lora_overlay.patch"

STRATA_OVERLAY_FILES: tuple[str, ...] = (
    "engine/include/strata/kernels/gguf_lora.hpp",
    "engine/src/kernels/cuda/gguf_lora.cu",
)

STRATA_PATCHED_FILES: tuple[str, ...] = (
    "engine/cmake/strata_gpu_engine.cmake",
    "engine/include/strata/kernels/shared_expert.hpp",
    "engine/src/core/verify.cpp",
    "engine/src/inkling2/CMakeLists.txt",
    "engine/src/inkling2/cuda/CMakeLists.txt",
    "engine/src/inkling2/cuda/ink_runner.cuh",
    "engine/src/inkling2/hybrid_doorbell.cu",
    "engine/src/inkling2/ink_main.cpp",
    "engine/src/inkling2/ink_serve.h",
    "engine/src/kernels/cuda/shared_expert.cu",
    "engine/src/prefill/prefill.cpp",
    "engine/src/program/generate.cpp",
    "terminal/serve/server.py",
)

_OVERLAY_SRC_MAP: dict[str, Path] = {
    "engine/include/strata/kernels/gguf_lora.hpp": _PACKAGE_DIR / "gguf_lora.hpp",
    "engine/src/kernels/cuda/gguf_lora.cu": _PACKAGE_DIR / "gguf_lora.cu",
}

_DIFF_FILE_RE = re.compile(r"^diff --git a/(.+?) b/(.+?)$")
_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_CUDA_CC_RE = re.compile(r"^(?:SM_?|sm_?)?(\d+)\.?(\d*)$")


class StrataOverlayError(RuntimeError):
    """Raised when Strata overlay application or CMake resolution fails closed."""


@dataclass(frozen=True)
class _DiffHunk:
    old_start: int
    old_count: int
    new_start: int
    new_count: int
    old_lines: tuple[str, ...]
    new_lines: tuple[str, ...]


@dataclass(frozen=True)
class _FilePatch:
    rel_path: str
    hunks: tuple[_DiffHunk, ...]


def _parse_unified_patch(patch_text: str) -> list[_FilePatch]:
    """Parse git unified diff text into structured per-file hunk sequences."""
    lines = patch_text.splitlines()
    file_patches: list[_FilePatch] = []
    idx = 0
    n = len(lines)

    while idx < n:
        m_file = _DIFF_FILE_RE.match(lines[idx])
        if not m_file:
            idx += 1
            continue
        rel_path = m_file.group(2)
        idx += 1
        while idx < n and not lines[idx].startswith("@@ ") and not lines[idx].startswith("diff --git "):
            idx += 1

        hunks: list[_DiffHunk] = []
        while idx < n and not lines[idx].startswith("diff --git "):
            m_hunk = _HUNK_HEADER_RE.match(lines[idx])
            if not m_hunk:
                raise StrataOverlayError(f"Malformed hunk header in patch for {rel_path}: {lines[idx]!r}")
            old_start = int(m_hunk.group(1))
            old_count = int(m_hunk.group(2)) if m_hunk.group(2) is not None else 1
            new_start = int(m_hunk.group(3))
            new_count = int(m_hunk.group(4)) if m_hunk.group(4) is not None else 1
            idx += 1

            old_lines: list[str] = []
            new_lines: list[str] = []
            while idx < n and not lines[idx].startswith("@@ ") and not lines[idx].startswith("diff --git "):
                raw_line = lines[idx]
                if raw_line.startswith(" "):
                    content = raw_line[1:]
                    old_lines.append(content)
                    new_lines.append(content)
                elif raw_line.startswith("-"):
                    old_lines.append(raw_line[1:])
                elif raw_line.startswith("+"):
                    new_lines.append(raw_line[1:])
                elif raw_line.startswith("\\ No newline at end of file"):
                    pass
                else:
                    raise StrataOverlayError(f"Unexpected diff line in {rel_path}: {raw_line!r}")
                idx += 1

            if len(old_lines) != old_count or len(new_lines) != new_count:
                raise StrataOverlayError(
                    f"Hunk line count mismatch in {rel_path}: "
                    f"expected (-{old_count}, +{new_count}), got (-{len(old_lines)}, +{len(new_lines)})"
                )
            hunks.append(
                _DiffHunk(
                    old_start=old_start,
                    old_count=old_count,
                    new_start=new_start,
                    new_count=new_count,
                    old_lines=tuple(old_lines),
                    new_lines=tuple(new_lines),
                )
            )

        if not hunks:
            raise StrataOverlayError(f"No hunks found in patch for {rel_path}")
        file_patches.append(_FilePatch(rel_path=rel_path, hunks=tuple(hunks)))

    if not file_patches:
        raise StrataOverlayError("Strata overlay patch contained zero file entries")
    return file_patches


def _split_lines_preserving_eol(raw: bytes) -> tuple[list[str], str, bool]:
    text = raw.decode("utf-8")
    eol = "\r\n" if "\r\n" in text else "\n"
    trailing_newline = text.endswith("\n")
    norm = text.replace("\r\n", "\n")
    if trailing_newline:
        norm = norm[:-1]
    lines = norm.split("\n") if norm or not trailing_newline else []
    if text == "":
        lines = []
    return lines, eol, trailing_newline


def _join_lines_preserving_eol(lines: list[str], eol: str, trailing_newline: bool) -> bytes:
    if not lines:
        return b""
    joined = eol.join(lines) + (eol if trailing_newline else "")
    return joined.encode("utf-8")


def _locate_needle(
    lines: list[str],
    needle: tuple[str, ...],
    min_idx: int,
    hint_idx: int,
) -> int:
    width = len(needle)
    needle_list = list(needle)
    if width == 0:
        return max(min_idx, min(hint_idx, len(lines)))
    if min_idx <= hint_idx <= len(lines) - width:
        if lines[hint_idx : hint_idx + width] == needle_list:
            return hint_idx
    matches = [
        pos
        for pos in range(max(0, min_idx), len(lines) - width + 1)
        if lines[pos : pos + width] == needle_list
    ]
    if not matches:
        return -1
    if len(matches) == 1:
        return matches[0]
    matches_by_dist = sorted(matches, key=lambda pos: (abs(pos - hint_idx), pos))
    if abs(matches_by_dist[0] - hint_idx) == abs(matches_by_dist[1] - hint_idx):
        return -1
    return matches_by_dist[0]


def _match_all_hunks(
    lines: list[str],
    hunks: tuple[_DiffHunk, ...],
    *,
    use_new: bool,
) -> list[int] | None:
    positions: list[int] = []
    min_idx = 0
    for hunk in hunks:
        needle = hunk.new_lines if use_new else hunk.old_lines
        hint = (hunk.new_start - 1) if use_new else (hunk.old_start - 1)
        pos = _locate_needle(lines, needle, min_idx=min_idx, hint_idx=hint)
        if pos < 0:
            return None
        positions.append(pos)
        min_idx = pos + len(needle)
    return positions


def _plan_file_patch(target_path: Path, fp: _FilePatch) -> tuple[str, bytes | None]:
    if not target_path.is_file():
        raise StrataOverlayError(f"Missing Strata target file: {fp.rel_path}")
    raw = target_path.read_bytes()
    lines, eol, trailing_newline = _split_lines_preserving_eol(raw)

    pre_positions = _match_all_hunks(lines, fp.hunks, use_new=False)
    if pre_positions is not None:
        out_lines: list[str] = []
        cursor = 0
        for pos, hunk in zip(pre_positions, fp.hunks):
            out_lines.extend(lines[cursor:pos])
            out_lines.extend(hunk.new_lines)
            cursor = pos + len(hunk.old_lines)
        out_lines.extend(lines[cursor:])
        return "patch", _join_lines_preserving_eol(out_lines, eol, trailing_newline)

    post_positions = _match_all_hunks(lines, fp.hunks, use_new=True)
    if post_positions is not None:
        return "unchanged", None

    raise StrataOverlayError(
        f"Strata target file drifted or is corrupted (cannot apply or verify overlay): {fp.rel_path}"
    )


def apply_strata_lora_overlay(strata_root: str | Path) -> dict[str, Any]:
    """Apply GGUF Multi-LoRA CUDA kernels and 13-file Strata overlay idempotently (fail-closed)."""
    root = Path(strata_root)
    if not root.is_dir():
        raise StrataOverlayError(f"Strata root directory does not exist: {root}")
    if not _PATCH_PATH.is_file():
        raise StrataOverlayError(f"Missing packaged Strata overlay patch: {_PATCH_PATH}")

    for rel, src_file in _OVERLAY_SRC_MAP.items():
        if not src_file.is_file():
            raise StrataOverlayError(f"Missing packaged Strata overlay source: {src_file}")
        dst_parent = (root / rel).parent
        if not dst_parent.is_dir():
            raise StrataOverlayError(f"Missing Strata destination directory for {rel}: {dst_parent}")

    file_patches = _parse_unified_patch(_PATCH_PATH.read_text(encoding="utf-8"))
    parsed_rel_paths = tuple(fp.rel_path for fp in file_patches)
    if set(parsed_rel_paths) != set(STRATA_PATCHED_FILES):
        raise StrataOverlayError("Packaged strata_lora_overlay.patch does not match expected 13-file manifest")

    # Atomic preflight: validate and plan every patch before modifying any file on disk.
    planned_patches: list[tuple[str, Path, bytes | None]] = []
    for fp in file_patches:
        target_path = root / fp.rel_path
        action, payload = _plan_file_patch(target_path, fp)
        planned_patches.append((action, target_path, payload))

    planned_copies: list[tuple[str, Path, bytes]] = []
    unchanged_files: list[str] = []
    for rel in STRATA_OVERLAY_FILES:
        src_bytes = _OVERLAY_SRC_MAP[rel].read_bytes()
        dst_path = root / rel
        if dst_path.is_file() and dst_path.read_bytes() == src_bytes:
            unchanged_files.append(rel)
        else:
            planned_copies.append((rel, dst_path, src_bytes))

    copied_files: list[str] = []
    for rel, dst_path, src_bytes in planned_copies:
        dst_path.write_bytes(src_bytes)
        copied_files.append(rel)

    patched_files: list[str] = []
    for (action, target_path, payload), fp in zip(planned_patches, file_patches):
        if action == "patch":
            assert payload is not None
            target_path.write_bytes(payload)
            patched_files.append(fp.rel_path)
        else:
            unchanged_files.append(fp.rel_path)

    return {
        "strata_root": str(root),
        "already_applied": not copied_files and not patched_files,
        "copied_files": copied_files,
        "patched_files": patched_files,
        "unchanged_files": unchanged_files,
        "total_overlay_files": len(STRATA_OVERLAY_FILES) + len(STRATA_PATCHED_FILES),
    }


def _parse_cuda_arch_digits(raw_cc: Any) -> str:
    text = str(raw_cc).strip()
    m = _CUDA_CC_RE.match(text)
    if not m:
        raise StrataOverlayError(f"Unsupported or invalid CUDA compute_capability: {raw_cc!r}")
    major, minor = m.group(1), m.group(2)
    digits = f"{major}{minor}" if minor else major
    if int(digits) <= 0:
        raise StrataOverlayError(f"Invalid CUDA compute_capability value: {raw_cc!r}")
    return digits


def resolve_strata_cmake_flags(
    hw_profile: dict[str, Any],
    geometry: str = "q4_lite",
) -> list[str]:
    """Resolve deterministic Strata CMake flags for CPU ISA floor and CUDA compute capability."""
    if not isinstance(hw_profile, dict):
        raise StrataOverlayError("hw_profile must be a dictionary.")
    geom = str(geometry or "").strip()
    if not geom:
        raise StrataOverlayError("geometry must be a non-empty string.")

    isa = str(hw_profile.get("isa_profile") or "").strip().lower()
    flags: list[str] = ["-DCMAKE_BUILD_TYPE=Release"]

    if isa.startswith("x86_avx1"):
        flags.append("-DSTRATA_ISA_FLOOR=avx")
    elif isa == "x86_baseline":
        flags.append("-DSTRATA_ISA_FLOOR=none")
    elif isa in {"", "x86_avx2_fma", "arm64_metal", "arm64_cpu"}:
        pass
    else:
        raise StrataOverlayError(f"Unsupported ISA profile for Strata: {isa!r}")

    gpu = hw_profile.get("gpu") if isinstance(hw_profile.get("gpu"), dict) else {}
    raw_cc = gpu.get("compute_capability")
    has_cc = raw_cc is not None and bool(str(raw_cc).strip())
    cuda_enabled = bool(gpu.get("present") or gpu.get("cuda_16gb_ready") or has_cc)

    if cuda_enabled:
        flags.append("-DSTRATA_ENABLE_CUDA=ON")
        flags.append("-DSTRATA_NATIVE_EXPERTS=ON")
        if has_cc:
            arch_digits = _parse_cuda_arch_digits(raw_cc)
            flags.append(f"-DCMAKE_CUDA_ARCHITECTURES={arch_digits}")
    else:
        flags.append("-DSTRATA_ENABLE_CUDA=OFF")

    flags.append(f"-DSTRATA_GEOMETRY={geom}")
    flags.append("-DSTRATA_BUILD_TESTS=OFF")
    return flags
