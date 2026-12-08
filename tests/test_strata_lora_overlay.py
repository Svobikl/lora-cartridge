"""Tests for AD-39 / M1: Modular Strata GGUF Multi-LoRA overlay, CMake flags, .gitignore, and pin."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from cartridge_forge.strata_lora import (
    STRATA_OVERLAY_FILES,
    STRATA_PATCHED_FILES,
    StrataOverlayError,
    apply_strata_lora_overlay,
    resolve_strata_cmake_flags,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
STRATA_SRC_DIR = REPO_ROOT / "runtime_engines" / "strata-src"
STRATA_COMMIT = "7f7dda380ce302f21439c5ad7f94d854f6048afd"

_FORBIDDEN_PUBLIC_TOKENS = (
    "rtx" + " 3080",
    "dl" + "580",
    "396" + "0x",
    "48" + "80",
    "sandy" + "bridge",
    "tok" + "/s",
    "c:\\" + "users\\",
)


def _extract_clean_strata_tree(dest: Path) -> Path:
    """Extract a clean upstream Strata tree from runtime_engines/strata-src HEAD (no .git)."""
    dest.mkdir(parents=True, exist_ok=True)
    archive_bytes = subprocess.check_output(
        ["git", "-C", str(STRATA_SRC_DIR), "archive", "--format=tar", "HEAD"],
        timeout=60,
    )
    subprocess.run(
        ["tar", "-xf", "-", "-C", str(dest)],
        input=archive_bytes,
        check=True,
        timeout=60,
    )
    return dest


def _build_synthetic_pre_overlay_tree(dest: Path) -> Path:
    """Create a self-contained pre-overlay Strata tree by reversing strata_lora_overlay.patch hunks."""
    from cartridge_forge.strata_lora.overlay import _parse_unified_patch

    patch_path = REPO_ROOT / "src" / "cartridge_forge" / "strata_lora" / "strata_lora_overlay.patch"
    file_patches = _parse_unified_patch(patch_path.read_text(encoding="utf-8"))
    (dest / "engine" / "include" / "strata" / "kernels").mkdir(parents=True, exist_ok=True)
    (dest / "engine" / "src" / "kernels" / "cuda").mkdir(parents=True, exist_ok=True)
    for fp in file_patches:
        target = dest / fp.rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        lines: list[str] = []
        for idx, hunk in enumerate(fp.hunks):
            lines.append(f"// synthetic header before hunk {idx}")
            lines.extend(hunk.old_lines)
            lines.append(f"// synthetic footer after hunk {idx}")
        target.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return dest


class TestStrataLoraOverlay:
    def test_apply_overlay_synthetic_clean_and_idempotent(self, tmp_path: Path) -> None:
        tree = _build_synthetic_pre_overlay_tree(tmp_path / "strata-synth")
        res1 = apply_strata_lora_overlay(tree)
        assert res1["already_applied"] is False
        assert len(res1["copied_files"]) == 2
        assert len(res1["patched_files"]) == 13
        assert (tree / "engine/include/strata/kernels/gguf_lora.hpp").is_file()
        assert (tree / "engine/src/kernels/cuda/gguf_lora.cu").is_file()

        snapshot_before_second = {
            rel: (tree / rel).read_bytes()
            for rel in (*STRATA_OVERLAY_FILES, *STRATA_PATCHED_FILES)
        }

        res2 = apply_strata_lora_overlay(tree)
        assert res2["already_applied"] is True
        assert res2["copied_files"] == []
        assert res2["patched_files"] == []
        for rel, expected_bytes in snapshot_before_second.items():
            assert (tree / rel).read_bytes() == expected_bytes

    def test_apply_overlay_on_clean_strata_archive_matches_live_tree(self, tmp_path: Path) -> None:
        has_live_git = (STRATA_SRC_DIR / ".git").exists()
        clean_tree = (
            _extract_clean_strata_tree(tmp_path / "strata-clean")
            if has_live_git
            else _build_synthetic_pre_overlay_tree(tmp_path / "strata-clean")
        )
        assert not (clean_tree / "engine/include/strata/kernels/gguf_lora.hpp").exists()
        assert not (clean_tree / "engine/src/kernels/cuda/gguf_lora.cu").exists()

        res1 = apply_strata_lora_overlay(clean_tree)
        assert res1["already_applied"] is False
        assert sorted(res1["copied_files"]) == sorted(STRATA_OVERLAY_FILES)
        assert sorted(res1["patched_files"]) == sorted(STRATA_PATCHED_FILES)

        if has_live_git:
            for rel in (*STRATA_OVERLAY_FILES, *STRATA_PATCHED_FILES):
                patched = (clean_tree / rel).read_bytes().replace(b"\r\n", b"\n")
                live = (STRATA_SRC_DIR / rel).read_bytes().replace(b"\r\n", b"\n")
                assert patched == live, f"Overlay output mismatch for {rel}"

        # Second pass must be a strict no-op with already_applied=True
        res2 = apply_strata_lora_overlay(clean_tree)
        assert res2["already_applied"] is True
        assert res2["copied_files"] == []
        assert res2["patched_files"] == []

        if has_live_git:
            for rel in (*STRATA_OVERLAY_FILES, *STRATA_PATCHED_FILES):
                patched2 = (clean_tree / rel).read_bytes().replace(b"\r\n", b"\n")
                live = (STRATA_SRC_DIR / rel).read_bytes().replace(b"\r\n", b"\n")
                assert patched2 == live, f"Idempotency drift on second pass for {rel}"

    def test_missing_or_corrupted_target_raises_fail_closed(self, tmp_path: Path) -> None:
        with pytest.raises(StrataOverlayError):
            apply_strata_lora_overlay(tmp_path / "does-not-exist")

        missing_tree = _build_synthetic_pre_overlay_tree(tmp_path / "strata-missing")
        verify_path = missing_tree / "engine/src/core/verify.cpp"
        verify_path.unlink()
        cmake_before = (missing_tree / "engine/cmake/strata_gpu_engine.cmake").read_bytes()
        with pytest.raises(StrataOverlayError):
            apply_strata_lora_overlay(missing_tree)
        # Atomic preflight: earlier file must remain untouched and gguf_lora.cu must not be copied
        assert (missing_tree / "engine/cmake/strata_gpu_engine.cmake").read_bytes() == cmake_before
        assert not (missing_tree / "engine/src/kernels/cuda/gguf_lora.cu").exists()

        corrupt_tree = _build_synthetic_pre_overlay_tree(tmp_path / "strata-corrupt")
        prefill_path = corrupt_tree / "engine/src/prefill/prefill.cpp"
        prefill_path.write_text("// completely corrupted upstream file\n", encoding="utf-8")
        with pytest.raises(StrataOverlayError):
            apply_strata_lora_overlay(corrupt_tree)
        assert not (corrupt_tree / "engine/include/strata/kernels/gguf_lora.hpp").exists()

    def test_resolve_strata_cmake_flags_avx_and_cuda_arch(self) -> None:
        avx1_flags = resolve_strata_cmake_flags(
            {
                "isa_profile": "x86_avx1_no_f16c",
                "gpu": {"present": True, "compute_capability": "SM86", "vram_gb": 16.0},
            },
            geometry="q4_lite",
        )
        assert "-DSTRATA_ISA_FLOOR=avx" in avx1_flags
        assert "-DCMAKE_CUDA_ARCHITECTURES=86" in avx1_flags
        assert "-DSTRATA_ENABLE_CUDA=ON" in avx1_flags
        assert "-DSTRATA_GEOMETRY=q4_lite" in avx1_flags
        assert "-DSTRATA_BUILD_TESTS=OFF" in avx1_flags

        avx1_f16c_flags = resolve_strata_cmake_flags(
            {
                "isa_profile": "x86_avx1_f16c",
                "gpu": {"present": True, "compute_capability": "8.9"},
            }
        )
        assert "-DSTRATA_ISA_FLOOR=avx" in avx1_f16c_flags
        assert "-DCMAKE_CUDA_ARCHITECTURES=89" in avx1_f16c_flags

        avx2_flags = resolve_strata_cmake_flags(
            {
                "isa_profile": "x86_avx2_fma",
                "gpu": {"present": True, "compute_capability": "SM86"},
            },
            geometry="q4_lite",
        )
        assert not any(f.startswith("-DSTRATA_ISA_FLOOR") for f in avx2_flags)
        assert "-DCMAKE_CUDA_ARCHITECTURES=86" in avx2_flags
        assert "-DSTRATA_ENABLE_CUDA=ON" in avx2_flags
        assert "-DSTRATA_GEOMETRY=q4_lite" in avx2_flags
        assert "-DSTRATA_BUILD_TESTS=OFF" in avx2_flags

        with pytest.raises(StrataOverlayError):
            resolve_strata_cmake_flags({"isa_profile": "x86_avx2_fma", "gpu": {"compute_capability": "bad_cc"}})

    def test_gitignore_and_hardware_profiles_pin_and_packaging(self) -> None:
        gitignore_text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
        for ignored in ("runtime_engines/", "runtime_swarm/", ".agents/", ".memlog.md"):
            assert ignored in gitignore_text

        for ignored_probe in (
            "runtime_engines/strata-src/README.md",
            "runtime_swarm/state.json",
            ".agents/temp.txt",
            ".memlog.md",
        ):
            chk = subprocess.run(
                ["git", "-C", str(REPO_ROOT), "check-ignore", "-q", ignored_probe],
                check=False,
            )
            assert chk.returncode == 0, f"Expected {ignored_probe} to be ignored by git"

        for tracked_probe in (
            "src/cartridge_forge/strata_lora/gguf_lora.cu",
            "src/cartridge_forge/strata_lora/gguf_lora.hpp",
            "src/cartridge_forge/strata_lora/strata_lora_overlay.patch",
        ):
            chk = subprocess.run(
                ["git", "-C", str(REPO_ROOT), "check-ignore", "-q", tracked_probe],
                check=False,
            )
            assert chk.returncode != 0, f"Expected {tracked_probe} NOT to be ignored by git"

        hw_cfg: dict[str, Any] = json.loads(
            (REPO_ROOT / "configs" / "hardware_profiles.json").read_text(encoding="utf-8")
        )
        strata_pin = hw_cfg["ecosystem_plugins"]["strata"]
        assert strata_pin["repo_url"] == "https://github.com/Niko1221/Strata.git"
        assert strata_pin["commit"] == STRATA_COMMIT
        assert strata_pin["target_subdir"] == "integrations/strata"

        pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        assert "strata_lora/*.hpp" in pyproject_text
        assert "strata_lora/*.cu" in pyproject_text
        assert "strata_lora/*.patch" in pyproject_text

    def test_overlay_artifacts_contain_no_forbidden_public_tokens(self) -> None:
        overlay_dir = REPO_ROOT / "src" / "cartridge_forge" / "strata_lora"
        for p in overlay_dir.iterdir():
            if p.is_file():
                low = p.read_text(encoding="utf-8").lower()
                for tok in _FORBIDDEN_PUBLIC_TOKENS:
                    assert tok not in low, f"Forbidden token {tok!r} in {p.name}"
