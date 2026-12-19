"""Tests for AD-9 / M1..M2: Hardware probing, CMake/vLLM specs, safe tar, and universal installer."""

from __future__ import annotations

import io
import json
import os
import struct
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any

import pytest

from cartridge_forge.installer import (
    LLAMA_CPP_COMMIT,
    LLAMA_CPP_REPO_URL,
    InstallerError,
    detect_hardware_profile,
    extract_tar_safely,
    resolve_llama_cmake_flags,
    resolve_vllm_launch_spec,
    run_install,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

_GGUF_MAGIC = b"GGUF"
_GGUF_TYPE_STRING = 8


def _pack_gguf_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _write_minimal_gguf_with_template(path: Path, chat_template: str) -> Path:
    metadata = {
        "general.architecture": "inkling2",
        "tokenizer.chat_template": chat_template,
    }
    buf = bytearray()
    buf.extend(_GGUF_MAGIC)
    buf.extend(struct.pack("<IQQ", 3, 0, len(metadata)))
    for key, val in metadata.items():
        buf.extend(_pack_gguf_str(key))
        buf.extend(struct.pack("<I", _GGUF_TYPE_STRING))
        buf.extend(_pack_gguf_str(val))
    pad = (-len(buf)) % 32
    if pad:
        buf.extend(b"\x00" * pad)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))
    return path


def _make_tar_gz(path: Path, entries: dict[str, bytes]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as tf:
        for rel_name, content in entries.items():
            info = tarfile.TarInfo(name=rel_name)
            info.size = len(content)
            tf.addfile(info, io.BytesIO(content))
    return path


class TestHardwareDetectionAndLaunchSpecs:
    def test_detect_hardware_profiles_across_cpu_and_gpu_targets(self) -> None:
        avx1_no_f16c = detect_hardware_profile(
            os_name="linux",
            machine="x86_64",
            cpu_flags=["fpu", "sse4_1", "sse4_2", "avx", "popcnt"],
            cpu_model="6-Core Legacy AVX1 CPU",
            physical_cores=6,
            logical_threads=12,
            ram_gb=48.0,
            is_wsl2=True,
            probe_nvidia=False,
        )
        assert avx1_no_f16c["isa_profile"] == "x86_avx1_no_f16c"
        assert avx1_no_f16c["recommended_threads"] == 6
        assert avx1_no_f16c["llama_ngl"] == 0
        assert avx1_no_f16c["vllm_ready"] is False
        assert avx1_no_f16c["is_wsl2"] is True

        avx1_f16c = detect_hardware_profile(
            os_name="linux",
            machine="x86_64",
            cpu_flags=["fpu", "sse4_2", "avx", "f16c"],
            cpu_model="Multi-Socket x86_64 AVX1+F16C Server CPU",
            physical_cores=60,
            logical_threads=120,
            ram_gb=1536.0,
            probe_nvidia=False,
        )
        assert avx1_f16c["isa_profile"] == "x86_avx1_f16c"

        modern = detect_hardware_profile(
            os_name="linux",
            machine="x86_64",
            cpu_flags=["sse4_2", "avx", "f16c", "avx2", "fma"],
            cpu_model="Modern x86_64 AVX2 CPU",
            physical_cores=16,
            logical_threads=32,
            ram_gb=64.0,
            probe_nvidia=False,
        )
        assert modern["isa_profile"] == "x86_avx2_fma"

        mac = detect_hardware_profile(
            os_name="darwin",
            machine="arm64",
            cpu_flags=["asimd"],
            cpu_model="Apple Silicon ARM64",
            physical_cores=16,
            logical_threads=16,
            ram_gb=64.0,
            probe_nvidia=False,
        )
        assert mac["isa_profile"] == "arm64_metal"

        cuda_gpu = detect_hardware_profile(
            os_name="linux",
            machine="x86_64",
            cpu_flags=["avx", "f16c", "avx2", "fma"],
            cpu_model="Modern Host",
            physical_cores=8,
            logical_threads=16,
            ram_gb=64.0,
            gpu_name="NVIDIA Ampere SM86+ (>=16GB VRAM)",
            gpu_compute_cap="8.6",
            vram_gb=20.0,
            probe_nvidia=False,
        )
        assert cuda_gpu["gpu"]["present"] is True
        assert cuda_gpu["gpu"]["compute_capability"] == "SM86"
        assert cuda_gpu["gpu"]["cuda_16gb_ready"] is True
        assert cuda_gpu["llama_ngl"] == 99
        assert cuda_gpu["vllm_ready"] is True
        assert cuda_gpu["vllm_quantization"] == "awq_marlin"

    def test_resolve_llama_cmake_flags_and_unknown_isa_error(self) -> None:
        avx1_flags = resolve_llama_cmake_flags({"isa_profile": "x86_avx1_no_f16c", "gpu": {"cuda_16gb_ready": False}})
        assert avx1_flags == [
            "-DGGML_NATIVE=OFF",
            "-DGGML_AVX=ON",
            "-DGGML_F16C=OFF",
            "-DGGML_AVX2=OFF",
            "-DGGML_FMA=OFF",
            "-DGGML_BMI2=OFF",
        ]

        f16c_flags = resolve_llama_cmake_flags({"isa_profile": "x86_avx1_f16c", "gpu": {"cuda_16gb_ready": False}})
        assert "-DGGML_F16C=ON" in f16c_flags
        assert "-DGGML_AVX2=OFF" in f16c_flags

        cuda_flags = resolve_llama_cmake_flags({"isa_profile": "x86_avx2_fma", "gpu": {"cuda_16gb_ready": True, "vram_gb": 20.0}})
        assert "-DGGML_CUDA=ON" in cuda_flags

        metal_flags = resolve_llama_cmake_flags({"isa_profile": "arm64_metal", "gpu": {"cuda_16gb_ready": False}})
        assert "-DGGML_METAL=ON" in metal_flags

        with pytest.raises(InstallerError):
            resolve_llama_cmake_flags({"isa_profile": "unknown_isa_v99"})

    def test_resolve_vllm_launch_spec_guards(self) -> None:
        cuda_gpu = detect_hardware_profile(
            os_name="linux",
            machine="x86_64",
            cpu_flags=["avx", "f16c", "avx2", "fma"],
            gpu_name="NVIDIA Ampere SM86+ (>=16GB VRAM)",
            gpu_compute_cap="8.6",
            vram_gb=20.0,
            probe_nvidia=False,
        )
        spec = resolve_vllm_launch_spec(cuda_gpu, "qwen3.8-27b")
        assert spec["quantization"] == "awq_marlin"
        assert spec["max_num_seqs"] == 4
        assert spec["max_cpu_loras"] == 128
        assert spec["enable_prompt_embeds"] is True
        joined = " ".join(spec["args"])
        assert "--quantization awq_marlin" in joined
        assert "--max-num-seqs 4" in joined
        assert "--max-cpu-loras 128" in joined
        assert "--enable-prompt-embeds" in joined

        with pytest.raises(InstallerError):
            resolve_vllm_launch_spec(cuda_gpu, "qwen3.8-27b", quantization="fp8")

        with pytest.raises(InstallerError):
            resolve_vllm_launch_spec(cuda_gpu, "qwen3.8-27b", quantization="nvfp4")

        with pytest.raises(InstallerError):
            resolve_vllm_launch_spec(cuda_gpu, "inkling-2-mini", gguf_quant="UD-Q3_K_XL")

        cpu_only = detect_hardware_profile(
            os_name="linux",
            machine="x86_64",
            cpu_flags=["avx"],
            probe_nvidia=False,
        )
        with pytest.raises(InstallerError):
            resolve_vllm_launch_spec(cpu_only, "qwen3.8-27b")


class TestSafeTarExtraction:
    def test_extract_tar_safely_blocks_traversal_absolute_and_symlink(self, tmp_path: Path) -> None:
        valid_tar = _make_tar_gz(
            tmp_path / "good.tar.gz",
            {"loras_qwen35/a.txt": b"ok"},
        )
        dest_ok = tmp_path / "dest_ok"
        extracted = extract_tar_safely(valid_tar, dest_ok)
        assert len(extracted) == 1
        assert (dest_ok / "loras_qwen35" / "a.txt").read_bytes() == b"ok"

        bad_rel_tar = tmp_path / "bad_rel.tar.gz"
        with tarfile.open(bad_rel_tar, "w:gz") as tf:
            info = tarfile.TarInfo(name="../escape.txt")
            info.size = 4
            tf.addfile(info, io.BytesIO(b"evil"))
        with pytest.raises(InstallerError):
            extract_tar_safely(bad_rel_tar, tmp_path / "dest_rel")
        assert not (tmp_path / "escape.txt").exists()

        bad_abs_tar = tmp_path / "bad_abs.tar.gz"
        with tarfile.open(bad_abs_tar, "w:gz") as tf:
            info = tarfile.TarInfo(name="/etc/passwd")
            info.size = 4
            tf.addfile(info, io.BytesIO(b"evil"))
        with pytest.raises(InstallerError):
            extract_tar_safely(bad_abs_tar, tmp_path / "dest_abs")

        bad_sym_tar = tmp_path / "bad_sym.tar.gz"
        with tarfile.open(bad_sym_tar, "w:gz") as tf:
            info = tarfile.TarInfo(name="loras/link")
            info.type = tarfile.SYMTYPE
            info.linkname = "../../etc/passwd"
            tf.addfile(info)
        with pytest.raises(InstallerError):
            extract_tar_safely(bad_sym_tar, tmp_path / "dest_sym")


class TestInstallerDryRunAndMockedInstall:
    def test_run_install_dry_run_manifest_and_homelab_toggle(self, tmp_path: Path) -> None:
        hw_avx1 = detect_hardware_profile(
            os_name="linux",
            machine="x86_64",
            cpu_flags=["sse4_2", "avx"],
            cpu_model="6-Core Legacy AVX1 CPU",
            physical_cores=6,
            logical_threads=12,
            ram_gb=48.0,
            probe_nvidia=False,
        )
        plan_comm = run_install(tmp_path / "inst_comm", include_homelab=False, dry_run=True, hw_profile=hw_avx1)
        assert plan_comm["status"] == "DRY_RUN"
        assert plan_comm["llama_cpp"]["repo_url"] == LLAMA_CPP_REPO_URL
        assert plan_comm["llama_cpp"]["commit"] == LLAMA_CPP_COMMIT
        assert "-DGGML_F16C=OFF" in plan_comm["llama_cpp"]["cmake_flags"]

        pairs = {(d["repo_id"], d["filename"]) for d in plan_comm["planned_downloads"]}
        assert ("UkisAI/Swift-1.5-Qwen3.8-27B-GSQ-RCO-GGUF", "Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf") in pairs
        assert ("ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF", "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf") in pairs
        assert ("ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF", "dspark-Inkling-2-Mini-Q8_0.gguf") in pairs
        for hf_file in (
            "swarm_index.json",
            "inkling_cured.jinja",
            "super_mini_adapters.tar.gz",
            "hotpool_loras.tar.gz",
            "cartridges_commercial_245.tar.gz",
            "loras_qwen35_124.tar.gz",
            "loras_inkling2_124.tar.gz",
        ):
            assert ("Svobikl/lora-cartridge", hf_file) in pairs
        assert ("Svobikl/lora-cartridge", "cartridges_homelab_nc_15.tar.gz") not in pairs

        plan_home = run_install(tmp_path / "inst_home", include_homelab=True, dry_run=True, hw_profile=hw_avx1)
        home_pairs = {(d["repo_id"], d["filename"]) for d in plan_home["planned_downloads"]}
        assert ("Svobikl/lora-cartridge", "cartridges_homelab_nc_15.tar.gz") in home_pairs

    def test_run_install_mocked_download_rewrites_index_and_patches_gguf_jinja(self, tmp_path: Path) -> None:
        install_dir = tmp_path / "local_install"
        raw_inkling_template = (
            "{%- set reasoning_effort = reasoning_effort | default(0.9) -%}"
            "<|message_user|>{{ message.content }}<|content_image|>"
            "{%- if tool_call.arguments is string -%}"
            "{{ raise_exception('tool call arguments must be a parsed object') }}"
            "{%- endif -%}"
            "{{ tool_call.arguments | tojson }}"
        )

        win_prefix = "C:" + "/Users/" + "TestUser"
        raw_index = {
            "schema_version": "5.0.0",
            "commercial_only": True,
            "qwen_gguf": "/srv/swarm/models/Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf",
            "inkling_gguf": f"{win_prefix}/models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf",
            "dspark_gguf": "/srv/swarm/models/dspark-Inkling-2-Mini-Q8_0.gguf",
            "super_mini_adapters": ["/srv/swarm/super_mini_adapters/lora-super-mini-qwen35.gguf"],
            "loras": [
                {
                    "id": "lora-sql",
                    "qwen35_path": "/srv/swarm/loras_qwen35/lora-sql.gguf",
                    "inkling2_path": "/srv/swarm/loras_inkling2/lora-sql.gguf",
                }
            ],
            "cartridges": [
                {
                    "id": "cart-ha",
                    "kvtc_path": "/srv/swarm/cartridges/cart-ha/cart-ha.kvtc",
                    "codec_path": "/srv/swarm/cartridges/cart-ha/cart-ha.codec.npz",
                    "meta_path": "/srv/swarm/cartridges/cart-ha/cart-ha.meta.json",
                }
            ],
        }

        def fake_download(repo_id: str, repo_type: str, filename: str, dest_path: Path) -> Path:
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            if filename == "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf":
                return _write_minimal_gguf_with_template(dest_path, raw_inkling_template)
            if filename.endswith(".gguf"):
                dest_path.write_bytes(b"GGUF_STUB")
                return dest_path
            if filename == "swarm_index.json":
                dest_path.write_text(json.dumps(raw_index, indent=2), encoding="utf-8")
                return dest_path
            if filename == "inkling_cured.jinja":
                dest_path.write_text(raw_inkling_template, encoding="utf-8")
                return dest_path
            if filename == "loras_qwen35_124.tar.gz":
                return _make_tar_gz(dest_path, {"loras_qwen35/lora-sql.gguf": b"lora_q"})
            if filename == "loras_inkling2_124.tar.gz":
                return _make_tar_gz(dest_path, {"loras_inkling2/lora-sql.gguf": b"lora_i"})
            if filename == "cartridges_commercial_245.tar.gz":
                return _make_tar_gz(
                    dest_path,
                    {
                        "cartridges/cart-ha/cart-ha.kvtc": b"kvtc",
                        "cartridges/cart-ha/cart-ha.codec.npz": b"npz",
                        "cartridges/cart-ha/cart-ha.meta.json": b"{}",
                    },
                )
            if filename.endswith(".tar.gz"):
                return _make_tar_gz(dest_path, {f"{filename[:-7]}/marker.txt": b"ok"})
            raise AssertionError(f"Unexpected download: {repo_id}/{filename}")

        hw_cuda = detect_hardware_profile(
            os_name="linux",
            machine="x86_64",
            cpu_flags=["avx", "f16c", "avx2", "fma"],
            gpu_name="NVIDIA Ampere SM86+ (>=16GB VRAM)",
            gpu_compute_cap="8.6",
            vram_gb=20.0,
            probe_nvidia=False,
        )
        receipt = run_install(
            install_dir,
            include_homelab=False,
            dry_run=False,
            download_fn=fake_download,
            hw_profile=hw_cuda,
        )
        assert receipt["status"] == "INSTALLED"

        rewritten = json.loads((install_dir / "swarm_index.json").read_text(encoding="utf-8"))
        serialized = json.dumps(rewritten)
        assert "/opt/" not in serialized
        assert win_prefix not in serialized
        assert rewritten["qwen_gguf"] == "models/qwen3.8-27b/Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf"
        assert rewritten["inkling_gguf"] == "models/inkling-2-mini/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
        assert rewritten["dspark_gguf"] == "models/inkling-2-mini/dspark-Inkling-2-Mini-Q8_0.gguf"
        assert rewritten["super_mini_adapters"] == ["super_mini_adapters/lora-super-mini-qwen35.gguf"]
        assert rewritten["loras"][0]["qwen35_path"] == "loras_qwen35/lora-sql.gguf"
        assert rewritten["loras"][0]["inkling2_path"] == "loras_inkling2/lora-sql.gguf"
        assert rewritten["cartridges"][0]["kvtc_path"] == "cartridges/cart-ha/cart-ha.kvtc"

        patched_jinja = (install_dir / "models" / "inkling-2-mini" / "inkling_cured.jinja").read_text(
            encoding="utf-8"
        )
        assert "<|message_user|>" in patched_jinja
        assert "<|content_image|>" in patched_jinja
        assert "default(0.2)" in patched_jinja
        assert "raise_exception" not in patched_jinja
        assert "_gen_eff" in patched_jinja

    def test_run_install_fails_closed_on_download_error(self, tmp_path: Path) -> None:
        def failing_download(repo_id: str, repo_type: str, filename: str, dest_path: Path) -> Path:
            raise OSError("Simulated HTTP 503")

        hw_cpu = detect_hardware_profile(
            os_name="linux",
            machine="x86_64",
            cpu_flags=["avx"],
            probe_nvidia=False,
        )
        with pytest.raises(InstallerError):
            run_install(tmp_path / "fail_inst", dry_run=False, download_fn=failing_download, hw_profile=hw_cpu)


class TestInstallerCLISubprocess:
    def _env(self) -> dict[str, str]:
        env = os.environ.copy()
        src_path = str(REPO_ROOT / "src")
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{src_path}{os.pathsep}{existing}" if existing else src_path
        return env

    def test_cli_detect_hardware_and_install_dry_run(self, tmp_path: Path) -> None:
        env = self._env()

        res_hw = subprocess.run(
            [sys.executable, "-m", "cartridge_forge.cli", "detect-hardware"],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert res_hw.returncode == 0, res_hw.stderr
        hw_data = json.loads(res_hw.stdout)
        assert "isa_profile" in hw_data["hardware_profile"]
        assert isinstance(hw_data["llama_cmake_flags"], list)

        res_inst = subprocess.run(
            [
                sys.executable,
                "-m",
                "cartridge_forge.cli",
                "install",
                "--install-dir",
                str(tmp_path / "cli_inst"),
                "--dry-run",
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert res_inst.returncode == 0, res_inst.stderr
        inst_data = json.loads(res_inst.stdout)
        assert inst_data["status"] == "DRY_RUN"

        res_root = subprocess.run(
            [sys.executable, str(REPO_ROOT / "install.py"), "--install-dir", str(tmp_path / "root_inst"), "--dry-run"],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert res_root.returncode == 0, res_root.stderr
        root_data = json.loads(res_root.stdout)
        assert root_data["status"] == "DRY_RUN"


class TestQwen4InstallerPinAndShards:
    def test_llama_cpp_pin_and_qwen4_two_shard_download(self, tmp_path: Path) -> None:
        expected_commit = "72a780e6a6b5e64aee96379f67765760003d7948"
        assert LLAMA_CPP_COMMIT == expected_commit

        hw_cfg = json.loads((REPO_ROOT / "configs" / "hardware_profiles.json").read_text(encoding="utf-8"))
        assert hw_cfg["llama_cpp_pin"]["commit"] == expected_commit
        assert hw_cfg["ecosystem_plugins"]["llama.cpp"]["commit"] == expected_commit
        assert "qwen4-35b-a3b" in hw_cfg["upstream_models"]
        assert len(hw_cfg["upstream_models"]["qwen4-35b-a3b"]["shard_filenames"]) == 2

        hw_avx1 = detect_hardware_profile(
            os_name="linux",
            machine="x86_64",
            cpu_flags=["sse4_2", "avx", "f16c"],
            physical_cores=16,
            logical_threads=32,
            ram_gb=128.0,
            probe_nvidia=False,
        )
        dry = run_install(
            tmp_path / "q4_dry",
            model="qwen4-35b-a3b",
            dry_run=True,
            hw_profile=hw_avx1,
        )
        assert dry["status"] == "DRY_RUN"
        assert dry["llama_cpp"]["commit"] == expected_commit
        dl_pairs = {(d["repo_id"], d["filename"]) for d in dry["planned_downloads"]}
        assert (
            "nokeepai/Qwen4-35B-A3B-Unbound-GGUF",
            "RCO-IQ3_XXS/Qwen4-35B-A3B-Unbound-RCO-IQ3_XXS-00001-of-00002.gguf",
        ) in dl_pairs
        assert (
            "nokeepai/Qwen4-35B-A3B-Unbound-GGUF",
            "RCO-IQ3_XXS/Qwen4-35B-A3B-Unbound-RCO-IQ3_XXS-00002-of-00002.gguf",
        ) in dl_pairs
        assert (
            "SuperLogic/Qwen4-35B-A3B-Dflash2-GGUF",
            "dflash2/dflash2-q4_0-sel4.pack",
        ) in dl_pairs
        assert not any("Qwen3.8" in fn or "Inkling" in fn for _, fn in dl_pairs)

        def fake_download(repo_id: str, repo_type: str, filename: str, dest_path: Path) -> Path:
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            if filename.endswith(".gguf"):
                dest_path.write_bytes(b"GGUF_SHARD")
                return dest_path
            if filename.endswith(".pack"):
                dest_path.write_bytes(b"DF2P\x01\x00\x00\x00")
                return dest_path
            if filename in {"swarm_index.json", "swarm_index_qwen4.json"}:
                dest_path.write_text(
                    json.dumps(
                        {
                            "schema_version": "5.0.0",
                            "qwen4_gguf": "/srv/models/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf",
                            "loras": [
                                {
                                    "id": "lora-sql",
                                    "qwen4_35b_a3b_path": "/srv/loras_qwen4_35b_a3b/lora-sql.gguf",
                                }
                            ],
                            "cartridges": [],
                        }
                    ),
                    encoding="utf-8",
                )
                return dest_path
            if filename.endswith(".tar.gz"):
                return _make_tar_gz(dest_path, {f"{filename[:-7]}/ok.txt": b"ok"})
            raise AssertionError(f"Unexpected download: {repo_id}/{filename}")

        inst_dir = tmp_path / "q4_inst"
        res = run_install(
            inst_dir,
            model="qwen4-35b-a3b",
            dry_run=False,
            download_fn=fake_download,
            hw_profile=hw_avx1,
        )
        assert res["status"] == "INSTALLED"
        assert (
            inst_dir / "models" / "qwen4-35b-a3b" / "Qwen4-35B-A3B-Unbound-RCO-IQ3_XXS-00001-of-00002.gguf"
        ).is_file()
        assert (
            inst_dir / "models" / "qwen4-35b-a3b" / "Qwen4-35B-A3B-Unbound-RCO-IQ3_XXS-00002-of-00002.gguf"
        ).is_file()
        idx_rewritten = json.loads((inst_dir / "swarm_index.json").read_text(encoding="utf-8"))
        assert (
            idx_rewritten["qwen4_gguf"]
            == "models/qwen4-35b-a3b/Qwen4-35B-A3B-Unbound-RCO-IQ3_XXS-00001-of-00002.gguf"
        )
        assert (
            idx_rewritten["loras"][0]["qwen4_35b_a3b_path"]
            == "loras_qwen4_35b_a3b/lora-sql.gguf"
        )

        with pytest.raises(ValueError):
            run_install(tmp_path / "bad_model", model="nonexistent-model", dry_run=True, hw_profile=hw_avx1)

    def test_qwen4_standalone_basic_and_scientific_full_archives_and_cli(self, tmp_path: Path) -> None:
        hw_avx1 = detect_hardware_profile(
            os_name="linux",
            machine="x86_64",
            cpu_flags=["sse4_2", "avx", "f16c"],
            physical_cores=16,
            logical_threads=32,
            ram_gb=128.0,
            probe_nvidia=False,
        )

        dry_basic = run_install(
            tmp_path / "q4_basic",
            profile="basic",
            model="qwen4",
            include_homelab=False,
            dry_run=True,
            hw_profile=hw_avx1,
        )
        basic_pairs = {(d["repo_id"], d["filename"]) for d in dry_basic["planned_downloads"]}
        basic_dests = {d["filename"]: d["dest_rel"] for d in dry_basic["planned_downloads"]}
        assert ("nokeepai/Qwen4-35B-A3B-Unbound-GGUF", "RCO-IQ3_XXS/Qwen4-35B-A3B-Unbound-RCO-IQ3_XXS-00001-of-00002.gguf") in basic_pairs
        assert ("nokeepai/Qwen4-35B-A3B-Unbound-GGUF", "RCO-IQ3_XXS/Qwen4-35B-A3B-Unbound-RCO-IQ3_XXS-00002-of-00002.gguf") in basic_pairs
        assert ("Svobikl/lora-cartridge", "swarm_index_qwen4.json") in basic_pairs
        assert basic_dests["swarm_index_qwen4.json"] == "swarm_index.json"
        assert ("Svobikl/lora-cartridge", "super_mini_qwen4.tar.gz") in basic_pairs
        assert ("Svobikl/lora-cartridge", "loras_qwen4_124.tar.gz") in basic_pairs
        assert ("Svobikl/lora-cartridge", "cartridges_commercial_245.tar.gz") in basic_pairs

        for forbidden_fn in (
            "Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf",
            "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf",
            "dspark-Inkling-2-Mini-Q8_0.gguf",
            "inkling_cured.jinja",
            "swarm_index.json",
            "super_mini_adapters.tar.gz",
            "hotpool_loras.tar.gz",
            "loras_qwen35_124.tar.gz",
            "loras_inkling2_124.tar.gz",
            "loras_qwen4_science_expansion.tar.gz",
            "science_ultraterminals_expansion.tar.gz",
            "cartridges_homelab_nc_15.tar.gz",
        ):
            assert ("Svobikl/lora-cartridge", forbidden_fn) not in basic_pairs
            assert not any(fn == forbidden_fn for _, fn in basic_pairs)

        dry_sci = run_install(
            tmp_path / "q4_sci",
            profile="scientific_full",
            model="qwen4",
            include_homelab=True,
            dry_run=True,
            hw_profile=hw_avx1,
        )
        sci_pairs = {(d["repo_id"], d["filename"]) for d in dry_sci["planned_downloads"]}
        assert ("Svobikl/lora-cartridge", "loras_qwen4_124.tar.gz") in sci_pairs
        assert ("Svobikl/lora-cartridge", "loras_qwen4_science_expansion.tar.gz") in sci_pairs
        assert ("Svobikl/lora-cartridge", "science_ultraterminals_expansion.tar.gz") in sci_pairs
        assert ("Svobikl/lora-cartridge", "super_mini_qwen4.tar.gz") in sci_pairs
        assert ("Svobikl/lora-cartridge", "cartridges_commercial_245.tar.gz") in sci_pairs
        assert ("Svobikl/lora-cartridge", "cartridges_homelab_nc_15.tar.gz") in sci_pairs
        assert ("Svobikl/lora-cartridge", "swarm_index_qwen4.json") in sci_pairs
        assert ("Svobikl/lora-cartridge", "loras_qwen35_124.tar.gz") not in sci_pairs
        assert ("Svobikl/lora-cartridge", "loras_inkling2_124.tar.gz") not in sci_pairs

        # CLI subprocess test for install.py --model qwen4 --profile scientific_full --dry-run
        env = os.environ.copy()
        src_path = str(REPO_ROOT / "src")
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{src_path}{os.pathsep}{existing}" if existing else src_path
        res_cli = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "install.py"),
                "--install-dir",
                str(tmp_path / "cli_q4"),
                "--model",
                "qwen4",
                "--profile",
                "scientific_full",
                "--dry-run",
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert res_cli.returncode == 0, res_cli.stderr
        cli_payload = json.loads(res_cli.stdout)
        assert cli_payload["status"] == "DRY_RUN"
        assert cli_payload["model"] == "qwen4"
        assert cli_payload["profile"] == "scientific_full"
        assert "loras_qwen4_science_expansion.tar.gz" in cli_payload["planned_archives"]

        # Verify thin wrapper scripts exist and default to --model qwen4 --profile scientific_full
        sh_wrapper = REPO_ROOT / "install_qwen4.sh"
        ps1_wrapper = REPO_ROOT / "install_qwen4.ps1"
        assert sh_wrapper.is_file()
        assert ps1_wrapper.is_file()
        assert "--model qwen4 --profile scientific_full" in sh_wrapper.read_text(encoding="utf-8")
        ps1_text = ps1_wrapper.read_text(encoding="utf-8")
        assert '"--model"' in ps1_text and '"qwen4"' in ps1_text and '"--profile"' in ps1_text and '"scientific_full"' in ps1_text
        assert "@args" in ps1_text

    def test_quant_selection_all_models_and_cli(self, tmp_path: Path) -> None:
        from cartridge_forge.installer import resolve_model_quant

        hw = detect_hardware_profile(
            os_name="linux",
            machine="x86_64",
            cpu_flags=["avx", "f16c", "avx2", "fma"],
            cpu_model="Test CPU",
            physical_cores=16,
            logical_threads=32,
            ram_gb=128.0,
            probe_nvidia=False,
        )

        # Default recommended 3-bit quants across all 3 models
        assert resolve_model_quant("qwen")[0] == "IQ3_XXS-mtp"
        assert resolve_model_quant("inkling")[0] == "IQ3_S"
        assert resolve_model_quant("qwen4")[0] == "UNBOUND-RCO-IQ3_XXS"

        # Higher-precision quantizations resolve cleanly
        q4_q, q4_repo, q4_shards = resolve_model_quant("qwen4", "Q8_0")
        assert q4_q == "Q8_0"
        assert q4_repo == "unsloth/Qwen4-35B-A3B-GGUF"
        assert q4_shards == (
            "Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf",
            "Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf",
        )

        bf16_q, _, bf16_shards = resolve_model_quant("qwen4", "BF16")
        assert bf16_q == "BF16" and len(bf16_shards) == 3

        # Forbidden Inkling UD-Q3_K_XL is rejected
        with pytest.raises(ValueError, match="forbidden"):
            resolve_model_quant("inkling", "UD-Q3_K_XL")

        # --quant Q4_K_M across --model all switches all 3 models to Q4_K_M
        dry_all_q4 = run_install(
            tmp_path / "all_q4km",
            profile="scientific_full",
            model="all",
            quant="Q4_K_M",
            dry_run=True,
            hw_profile=hw,
        )
        assert dry_all_q4["selected_quants"] == {
            "qwen": "UD-Q4_K_M",
            "inkling": "UD-Q4_K_M",
            "qwen4": "UD-Q4_K_M",
        }
        dl_pairs = {(d["repo_id"], d["filename"]) for d in dry_all_q4["planned_downloads"]}
        assert ("unsloth/Qwen3.8-27B-GGUF", "Qwen3.8-27B-UD-Q4_K_M.gguf") in dl_pairs
        assert ("unsloth/Inkling-2-Mini-GGUF", "Inkling-2-Mini-UD-Q4_K_M.gguf") in dl_pairs
        assert ("unsloth/Qwen4-35B-A3B-GGUF", "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf") in dl_pairs

        # CLI subprocess test with --quant Q8_0
        env = os.environ.copy()
        src_path = str(REPO_ROOT / "src")
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{src_path}{os.pathsep}{existing}" if existing else src_path
        res = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "install.py"),
                "--install-dir",
                str(tmp_path / "cli_q8"),
                "--model",
                "qwen4",
                "--profile",
                "scientific_full",
                "--quant",
                "Q8_0",
                "--dry-run",
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert res.returncode == 0, res.stderr
        payload = json.loads(res.stdout)
        assert payload["qwen4_quant"] == "Q8_0"
        assert any("Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf" == d["filename"] for d in payload["planned_downloads"])

    def test_gsq_rco_quant_catalog_and_invalid_quant_edge_case(self) -> None:
        from cartridge_forge.installer import resolve_model_quant

        ista_q, ista_repo, ista_shards = resolve_model_quant("qwen4", "GSQ-RCO-IQ3_XXS")
        assert ista_q == "GSQ-RCO-IQ3_XXS"
        assert ista_repo == "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
        assert ista_shards == (
            "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
            "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
        )
        ista_s_q, ista_s_repo, ista_s_shards = resolve_model_quant("qwen4", "GSQ-RCO-IQ3_S")
        assert ista_s_q == "GSQ-RCO-IQ3_S"
        assert ista_s_repo == "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
        assert len(ista_s_shards) == 2

        # Negative / invalid edge-case quantizations must fail closed
        for bad_quant in ("GSQ-RCO-NONEXISTENT", "INVALID_QUANT_999", ""):
            if bad_quant == "":
                # Empty string resolves to default recommended quant
                assert resolve_model_quant("qwen4", bad_quant)[0] == "UNBOUND-RCO-IQ3_XXS"
            else:
                with pytest.raises(ValueError):
                    resolve_model_quant("qwen4", bad_quant)


class TestEngineSelectorAndStrataLaunchers:
    def test_resolve_install_engine_matrix_and_fail_closed_qwen_strata(self) -> None:
        from cartridge_forge.installer import (
            INSTALL_ENGINES,
            resolve_install_engine,
        )

        assert INSTALL_ENGINES == ("auto", "strata", "llama-cpp")

        hw_cuda = detect_hardware_profile(
            os_name="linux",
            machine="x86_64",
            cpu_flags=["avx", "f16c", "avx2", "fma"],
            gpu_name="NVIDIA Ampere SM86+ (>=16GB VRAM)",
            gpu_compute_cap="8.6",
            vram_gb=20.0,
            probe_nvidia=False,
        )
        hw_cpu = detect_hardware_profile(
            os_name="linux",
            machine="x86_64",
            cpu_flags=["avx"],
            probe_nvidia=False,
        )
        hw_metal = detect_hardware_profile(
            os_name="darwin",
            machine="arm64",
            cpu_flags=["asimd"],
            probe_nvidia=False,
        )

        # M2 Fail-Closed: dense Qwen3.8-27B ('qwen') + strata raises InstallerError
        with pytest.raises(InstallerError, match="qwen"):
            resolve_install_engine("strata", "qwen", hw_cuda)

        # Unknown engine fails closed
        with pytest.raises(ValueError):
            resolve_install_engine("unknown-engine", "qwen4", hw_cuda)

        # auto routing
        sel_qwen, map_qwen = resolve_install_engine("auto", "qwen", hw_cuda)
        assert sel_qwen == "llama-cpp"
        assert map_qwen == {"qwen": "llama-cpp"}

        sel_q4_gpu, map_q4_gpu = resolve_install_engine("auto", "qwen4", hw_cuda)
        assert sel_q4_gpu == "strata"
        assert map_q4_gpu == {"qwen4": "strata"}

        sel_ink_gpu, map_ink_gpu = resolve_install_engine("auto", "inkling", hw_cuda)
        assert sel_ink_gpu == "strata"
        assert map_ink_gpu == {"inkling": "strata"}

        sel_q4_cpu, map_q4_cpu = resolve_install_engine("auto", "qwen4", hw_cpu)
        assert sel_q4_cpu == "llama-cpp"
        assert map_q4_cpu == {"qwen4": "llama-cpp"}

        sel_ink_metal, map_ink_metal = resolve_install_engine("auto", "inkling", hw_metal)
        assert sel_ink_metal == "llama-cpp"
        assert map_ink_metal == {"inkling": "llama-cpp"}

        sel_both_gpu, map_both_gpu = resolve_install_engine("auto", "both", hw_cuda)
        assert sel_both_gpu == "strata"
        assert map_both_gpu == {"qwen": "llama-cpp", "inkling": "strata"}

        sel_all_gpu, map_all_gpu = resolve_install_engine("auto", "all", hw_cuda)
        assert sel_all_gpu == "strata"
        assert map_all_gpu == {"qwen": "llama-cpp", "inkling": "strata", "qwen4": "strata"}

        # Explicit overrides
        sel_exp_llama, map_exp_llama = resolve_install_engine("llama-cpp", "qwen4", hw_cuda)
        assert sel_exp_llama == "llama-cpp"
        assert map_exp_llama == {"qwen4": "llama-cpp"}

        sel_exp_strata, map_exp_strata = resolve_install_engine("strata", "qwen4", hw_cpu)
        assert sel_exp_strata == "strata"
        assert map_exp_strata == {"qwen4": "strata"}

    def test_interactive_engine_prompt_and_non_interactive_defaults(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        import install as root_install

        hw_cuda = detect_hardware_profile(
            os_name="linux",
            machine="x86_64",
            cpu_flags=["avx", "f16c", "avx2", "fma"],
            gpu_name="NVIDIA Ampere SM86+ (>=16GB VRAM)",
            gpu_compute_cap="8.6",
            vram_gb=20.0,
            probe_nvidia=False,
        )
        hw_cpu = detect_hardware_profile(
            os_name="linux",
            machine="x86_64",
            cpu_flags=["avx"],
            probe_nvidia=False,
        )

        # Enter defaults to Recommended: strata for qwen4/inkling on SM80+, llama-cpp otherwise
        monkeypatch.setattr("builtins.input", lambda _prompt="": "")
        assert root_install._prompt_engine_for_model("qwen4", hw_cuda) == "strata"
        assert root_install._prompt_engine_for_model("inkling", hw_cuda) == "strata"
        assert root_install._prompt_engine_for_model("qwen", hw_cuda) == "llama-cpp"
        assert root_install._prompt_engine_for_model("qwen4", hw_cpu) == "llama-cpp"

        # Explicit numeric/name selection
        monkeypatch.setattr("builtins.input", lambda _prompt="": "llama-cpp")
        assert root_install._prompt_engine_for_model("qwen4", hw_cuda) == "llama-cpp"

        # Interactive TTY triggers _prompt_engine_for_model when --engine is omitted and not --dry-run/--non-interactive
        captured: dict[str, Any] = {}

        def fake_run_install(*args: Any, **kwargs: Any) -> dict[str, Any]:
            captured["kwargs"] = kwargs
            return {"status": "INSTALLED", "selected_engine": kwargs.get("engine")}

        monkeypatch.setattr(root_install, "detect_hardware_profile", lambda: hw_cuda)
        monkeypatch.setattr(root_install, "run_install", fake_run_install)
        monkeypatch.setattr(root_install.sys.stdin, "isatty", lambda: True)
        monkeypatch.setattr("builtins.input", lambda _prompt="": "")

        rc = root_install.main(
            [
                "--install-dir",
                str(tmp_path / "tty_inst"),
                "--model",
                "qwen4",
                "--quant",
                "UD-IQ3_S",
            ]
        )
        assert rc == 0
        assert captured["kwargs"]["engine"] == "strata"

        # Non-interactive defaults to "auto" when --engine is omitted
        rc_ni = root_install.main(
            [
                "--install-dir",
                str(tmp_path / "ni_inst"),
                "--model",
                "qwen4",
                "--quant",
                "UD-IQ3_S",
                "--non-interactive",
            ]
        )
        assert rc_ni == 0
        assert captured["kwargs"]["engine"] == "auto"

    def test_run_install_strata_dry_run_build_overlay_and_launchers(self, tmp_path: Path) -> None:
        from cartridge_forge.strata_lora import STRATA_OVERLAY_FILES, STRATA_PATCHED_FILES
        from cartridge_forge.strata_lora.overlay import _parse_unified_patch

        hw_cuda_avx1 = detect_hardware_profile(
            os_name="linux",
            machine="x86_64",
            cpu_flags=["sse4_2", "avx"],
            physical_cores=6,
            logical_threads=12,
            ram_gb=48.0,
            gpu_name="NVIDIA Ampere SM86+ (>=16GB VRAM)",
            gpu_compute_cap="8.6",
            vram_gb=20.0,
            probe_nvidia=False,
        )

        # Pre-download M2 guard via run_install even with download_fn
        download_called = False

        def fail_if_called(*_args: Any, **_kwargs: Any) -> Path:
            nonlocal download_called
            download_called = True
            raise AssertionError("Download must not be called when qwen+strata fails closed")

        with pytest.raises(InstallerError):
            run_install(
                tmp_path / "qwen_strata_fail",
                model="qwen",
                engine="strata",
                dry_run=False,
                download_fn=fail_if_called,
                hw_profile=hw_cuda_avx1,
            )
        assert download_called is False

        # dry_run=True returns selected_engine, resolved_model_engines, and strata plan
        dry = run_install(
            tmp_path / "dry_strata",
            model="qwen4",
            engine="strata",
            build_strata=True,
            dry_run=True,
            hw_profile=hw_cuda_avx1,
        )
        assert dry["status"] == "DRY_RUN"
        assert dry["selected_engine"] == "strata"
        assert dry["resolved_model_engines"] == {"qwen4": "strata"}
        strata_plan = dry["strata"]
        assert strata_plan["repo_url"] == "https://github.com/Niko1221/Strata.git"
        assert strata_plan["commit"] == "7f7dda380ce302f21439c5ad7f94d854f6048afd"
        assert strata_plan["build_requested"] is True
        assert "-DSTRATA_ISA_FLOOR=avx" in strata_plan["cmake_flags"]
        assert "-DCMAKE_CUDA_ARCHITECTURES=86" in strata_plan["cmake_flags"]
        assert set(strata_plan["overlay_files"]) == set(STRATA_OVERLAY_FILES) | set(STRATA_PATCHED_FILES)

        # Mocked online install with build_engine=True + engine="strata": clones, overlays, builds, emits launchers
        patch_path = REPO_ROOT / "src" / "cartridge_forge" / "strata_lora" / "strata_lora_overlay.patch"
        file_patches = _parse_unified_patch(patch_path.read_text(encoding="utf-8"))

        clone_calls: list[tuple[str, str, Path]] = []
        build_calls: list[tuple[Path, list[str], list[str]]] = []

        def fake_strata_clone(repo_url: str, commit: str, target_dir: Path) -> Path:
            clone_calls.append((repo_url, commit, target_dir))
            (target_dir / "engine" / "include" / "strata" / "kernels").mkdir(parents=True, exist_ok=True)
            (target_dir / "engine" / "src" / "kernels" / "cuda").mkdir(parents=True, exist_ok=True)
            for fp in file_patches:
                target = target_dir / fp.rel_path
                target.parent.mkdir(parents=True, exist_ok=True)
                lines: list[str] = []
                for idx, hunk in enumerate(fp.hunks):
                    lines.append(f"// header {idx}")
                    lines.extend(hunk.old_lines)
                    lines.append(f"// footer {idx}")
                target.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
            return target_dir

        def fake_strata_build(strata_dir: Path, cmake_flags: list[str], targets: list[str]) -> Path:
            build_calls.append((strata_dir, cmake_flags, targets))
            build_dir = strata_dir / "engine" / "build"
            build_dir.mkdir(parents=True, exist_ok=True)
            for tgt in targets:
                (build_dir / tgt).write_bytes(b"ELF_STUB")
            return build_dir

        def fake_download(repo_id: str, repo_type: str, filename: str, dest_path: Path) -> Path:
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            if filename.endswith(".gguf"):
                dest_path.write_bytes(b"GGUF_STUB")
                return dest_path
            if filename.endswith(".pack"):
                dest_path.write_bytes(b"DF2P\x01\x00\x00\x00")
                return dest_path
            if filename in {"swarm_index.json", "swarm_index_qwen4.json"}:
                dest_path.write_text(
                    json.dumps(
                        {
                            "schema_version": "5.0.0",
                            "qwen4_gguf": "/srv/models/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf",
                            "loras": [
                                {
                                    "id": "lora-swe-python-backend",
                                    "qwen4_35b_a3b_path": "/srv/loras_qwen4_35b_a3b/lora-swe-python-backend.gguf",
                                }
                            ],
                            "cartridges": [],
                        }
                    ),
                    encoding="utf-8",
                )
                return dest_path
            if filename == "super_mini_qwen4.tar.gz":
                return _make_tar_gz(dest_path, {"super_mini_adapters/lora-super-mini-qwen4-35b-a3b.gguf": b"sm"})
            if filename == "loras_qwen4_124.tar.gz":
                return _make_tar_gz(dest_path, {"loras_qwen4_35b_a3b/lora-swe-python-backend.gguf": b"lora"})
            if filename.endswith(".tar.gz"):
                return _make_tar_gz(dest_path, {f"{filename[:-7]}/ok.txt": b"ok"})
            raise AssertionError(f"Unexpected download: {repo_id}/{filename}")

        inst_dir = tmp_path / "inst_strata"
        res = run_install(
            inst_dir,
            model="qwen4",
            engine="strata",
            build_engine=True,
            dry_run=False,
            download_fn=fake_download,
            strata_clone_fn=fake_strata_clone,
            strata_build_fn=fake_strata_build,
            hw_profile=hw_cuda_avx1,
        )
        assert res["status"] == "INSTALLED"
        assert res["selected_engine"] == "strata"
        assert len(clone_calls) == 1
        assert clone_calls[0][1] == "7f7dda380ce302f21439c5ad7f94d854f6048afd"
        assert len(build_calls) == 1
        assert build_calls[0][2] == ["strata"]
        assert (inst_dir / "integrations" / "strata" / "engine" / "include" / "strata" / "kernels" / "gguf_lora.hpp").is_file()

        # Verify M3 launchers and local_swarm_config.json
        cfg_file = inst_dir / "local_swarm_config.json"
        ps1_file = inst_dir / "launch_local_swarm.ps1"
        sh_file = inst_dir / "launch_local_swarm.sh"
        assert cfg_file.is_file()
        assert ps1_file.is_file()
        assert sh_file.is_file()

        cfg_data = json.loads(cfg_file.read_text(encoding="utf-8"))
        assert cfg_data["selected_engine"] == "strata"
        assert cfg_data["resolved_model_engines"] == {"qwen4": "strata"}
        assert cfg_data["server_port"] == 8181
        assert cfg_data["gateway_port"] == 8090
        assert cfg_data["swarm_index_path"] == "swarm_index.json"
        assert any(item.endswith(":0.0") for item in cfg_data["lora_hotpool"]["qwen4"])
        q4_llama_args = cfg_data["llama_cpp_args"]["qwen4"]
        assert "--no-mmap" in q4_llama_args
        ot_idx = q4_llama_args.index("-ot")
        assert q4_llama_args[ot_idx + 1] == r"per_layer_token_embd.*=CPU,token_embd\.weight=CPU"
        q4_strata_args = " ".join(cfg_data["strata_args"]["qwen4"])
        assert "--max-context 262144" in q4_strata_args
        assert "--kv q4_0" in q4_strata_args
        assert "--ple-io ram" in q4_strata_args
        assert "--lora-scaled" in q4_strata_args

        sh_bytes = sh_file.read_bytes()
        assert b"\r\n" not in sh_bytes
        if os.name != "nt":
            assert (sh_file.stat().st_mode & 0o111) != 0

        ps1_text = ps1_file.read_text(encoding="utf-8")
        sh_text = sh_bytes.decode("utf-8")
        for script_txt in (ps1_text, sh_text):
            assert "serve-gateway" in script_txt
            assert "--backend-engine" in script_txt
            assert "local_swarm_config.json" in script_txt
            assert "--export-tokenizer" in script_txt
            assert "--tokenizer" in script_txt
            assert "connect_ex" in script_txt
            for forbidden in ("rtx" + " 3080", "dl" + "580", "396" + "0x", "sandy" + "bridge", "tok" + "/s", "c:\\" + "users\\"):
                assert forbidden not in script_txt.lower()

        # Offline mocked install with engine="auto" (resolving to "strata") and build_strata=False must NOT invoke clone
        def fake_all_download(_r: str, _t: str, f: str, d: Path) -> Path:
            raw_ink_tpl = "<|message_user|>{{ message.content }}<|content_image|>"
            d.parent.mkdir(parents=True, exist_ok=True)
            if f == "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf":
                return _write_minimal_gguf_with_template(d, raw_ink_tpl)
            if f == "swarm_index.json":
                d.write_text(
                    json.dumps(
                        {
                            "schema_version": "5.0.0",
                            "qwen_gguf": "/srv/models/Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf",
                            "inkling_gguf": "/srv/models/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf",
                            "dspark_gguf": "/srv/models/dspark-Inkling-2-Mini-Q8_0.gguf",
                            "qwen4_gguf": "/srv/models/Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf",
                            "loras": [],
                            "cartridges": [],
                        }
                    ),
                    encoding="utf-8",
                )
                return d
            if f == "inkling_cured.jinja":
                d.write_text(raw_ink_tpl, encoding="utf-8")
                return d
            if f.endswith(".tar.gz"):
                return _make_tar_gz(d, {f"{f[:-7]}/ok.txt": b"ok"})
            d.write_bytes(b"GGUF")
            return d

        inst_offline = tmp_path / "inst_strata_offline"
        res_off = run_install(
            inst_offline,
            model="all",
            engine="auto",
            dry_run=False,
            download_fn=fake_all_download,
            hw_profile=hw_cuda_avx1,
        )
        assert res_off["selected_engine"] == "strata"
        assert res_off["resolved_model_engines"] == {"qwen": "llama-cpp", "inkling": "strata", "qwen4": "strata"}
        off_cfg = json.loads((inst_offline / "local_swarm_config.json").read_text(encoding="utf-8"))
        ink_strata = " ".join(off_cfg["strata_args"]["inkling"])
        assert "strata-inkling" in ink_strata
        assert "--max-context 262144" in ink_strata
        assert "--dspark" in ink_strata
        assert "--lora-scaled" in ink_strata

        # build_engine=True with engine="llama-cpp" triggers llama.cpp build_requested
        dry_llama_build = run_install(
            tmp_path / "dry_llama_build",
            model="qwen4",
            engine="llama-cpp",
            build_engine=True,
            dry_run=True,
            hw_profile=hw_cuda_avx1,
        )
        assert dry_llama_build["selected_engine"] == "llama-cpp"
        assert dry_llama_build["llama_cpp"]["build_requested"] is True
        assert dry_llama_build["strata"]["build_requested"] is False

    def test_cli_wrappers_and_ps1_engine_flags(self, tmp_path: Path) -> None:
        env = os.environ.copy()
        src_path = str(REPO_ROOT / "src")
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{src_path}{os.pathsep}{existing}" if existing else src_path

        # install.py --model qwen4 --engine strata --dry-run succeeds
        res_ok = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "install.py"),
                "--install-dir",
                str(tmp_path / "ok_q4_strata"),
                "--model",
                "qwen4",
                "--engine",
                "strata",
                "--dry-run",
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert res_ok.returncode == 0, res_ok.stderr
        ok_data = json.loads(res_ok.stdout)
        assert ok_data["selected_engine"] == "strata"
        assert ok_data["strata"]["commit"] == "7f7dda380ce302f21439c5ad7f94d854f6048afd"

        # install.py --model qwen --engine strata --dry-run fails closed (exit 1)
        res_bad = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "install.py"),
                "--install-dir",
                str(tmp_path / "bad_qwen_strata"),
                "--model",
                "qwen",
                "--engine",
                "strata",
                "--dry-run",
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert res_bad.returncode == 1
        err_data = json.loads(res_bad.stderr)
        assert err_data["status"] == "ERROR"

        # python -m cartridge_forge.cli install --model qwen4 --engine strata --build-strata --dry-run
        res_cli = subprocess.run(
            [
                sys.executable,
                "-m",
                "cartridge_forge.cli",
                "install",
                "--install-dir",
                str(tmp_path / "cli_q4_strata"),
                "--model",
                "qwen4",
                "--engine",
                "strata",
                "--build-strata",
                "--dry-run",
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert res_cli.returncode == 0, res_cli.stderr
        cli_data = json.loads(res_cli.stdout)
        assert cli_data["selected_engine"] == "strata"
        assert cli_data["strata"]["build_requested"] is True

        # install.ps1 exposes -Engine, -BuildStrata, -BuildEngine
        ps1_text = (REPO_ROOT / "install.ps1").read_text(encoding="utf-8")
        assert "$Engine" in ps1_text
        assert "$BuildStrata" in ps1_text
        assert "$BuildEngine" in ps1_text
        assert "--engine" in ps1_text
        assert "--build-strata" in ps1_text
        assert "--build-engine" in ps1_text


class TestOptInLangPackInstaller:
    def test_resolve_lang_packs_and_opt_in_isolation(self, tmp_path: Path) -> None:
        from cartridge_forge.installer import INSTALL_LANG_PACKS, resolve_lang_packs

        assert "none" in INSTALL_LANG_PACKS
        assert "cz" in INSTALL_LANG_PACKS
        assert "full" in INSTALL_LANG_PACKS

        # Default / none -> zero language packs
        assert resolve_lang_packs(None) == ()
        assert resolve_lang_packs("") == ()
        assert resolve_lang_packs("none") == ()

        # Explicit Czech aliases + full
        assert resolve_lang_packs("cz") == ("cz",)
        assert resolve_lang_packs("cs") == ("cz",)
        assert resolve_lang_packs("czech") == ("cz",)
        assert resolve_lang_packs("full") == ("cz",)
        assert resolve_lang_packs("all") == ("cz",)

        # Negative / invalid language pack fails closed
        with pytest.raises(ValueError, match="Unsupported lang_pack"):
            resolve_lang_packs("klingon_xx")

        hw = detect_hardware_profile(
            os_name="linux",
            machine="x86_64",
            cpu_flags=["avx", "f16c", "avx2"],
            probe_nvidia=False,
        )

        # Negative isolation: basic and scientific_full WITHOUT --lang_pack must download ZERO language packs
        for prof in ("basic", "scientific_full"):
            dry_none = run_install(
                tmp_path / f"no_lang_{prof}",
                profile=prof,
                model="qwen4",
                dry_run=True,
                hw_profile=hw,
            )
            assert dry_none["selected_lang_packs"] == []
            assert "loras_qwen4_lang_cz.tar.gz" not in dry_none["planned_archives"]

        # Positive opt-in: --lang_pack cz and --lang_pack full include loras_qwen4_lang_cz.tar.gz
        for lp in ("cz", "full"):
            dry_lp = run_install(
                tmp_path / f"with_lang_{lp}",
                profile="scientific_full",
                model="qwen4",
                lang_pack=lp,
                dry_run=True,
                hw_profile=hw,
            )
            assert dry_lp["selected_lang_packs"] == ["cz"]
            assert "loras_qwen4_lang_cz.tar.gz" in dry_lp["planned_archives"]

        # CLI subprocess verification: python install.py --profile scientific_full --model qwen4 --lang_pack cz --dry-run
        env = os.environ.copy()
        src_path = str(REPO_ROOT / "src")
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{src_path}{os.pathsep}{existing}" if existing else src_path

        for lp in ("cz", "full"):
            res = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "install.py"),
                    "--install-dir",
                    str(tmp_path / f"cli_lp_{lp}"),
                    "--profile",
                    "scientific_full",
                    "--model",
                    "qwen4",
                    "--lang_pack",
                    lp,
                    "--dry-run",
                ],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert res.returncode == 0, res.stderr
            payload = json.loads(res.stdout)
            assert payload["selected_lang_packs"] == ["cz"]
            assert "loras_qwen4_lang_cz.tar.gz" in payload["planned_archives"]

        # Negative CLI test: invalid --lang_pack returns non-zero exit code
        res_bad = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "install.py"),
                "--install-dir",
                str(tmp_path / "cli_lp_bad"),
                "--model",
                "qwen4",
                "--lang_pack",
                "invalid_xx",
                "--dry-run",
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert res_bad.returncode != 0

    def test_lang_pack_invalid_and_empty_edge_cases(self) -> None:
        from cartridge_forge.installer import resolve_lang_packs

        assert resolve_lang_packs("none") == ()
        assert resolve_lang_packs("cz,cs") == ("cz",)
        for bad in ("unknown_lang", "cz,bad_lang", "xx"):
            with pytest.raises(ValueError, match="Unsupported lang_pack"):
                resolve_lang_packs(bad)

    def test_unbound_default_and_invalid_quant_edge_cases(self) -> None:
        from cartridge_forge.installer import resolve_model_quant

        q_name, repo, shards = resolve_model_quant("qwen4", None)
        assert q_name == "UNBOUND-RCO-IQ3_XXS"
        assert repo == "nokeepai/Qwen4-35B-A3B-Unbound-GGUF"
        assert len(shards) == 2
        with pytest.raises(ValueError):
            resolve_model_quant("qwen4", "UNBOUND-NONEXISTENT-999")





