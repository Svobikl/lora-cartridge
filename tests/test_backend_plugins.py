"""RED-to-GREEN tests for modular Multi-Engine External Plugin Layer and opt-in --with-mlx installer."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import io
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import safetensors.numpy as stn

from cartridge_forge.gguf_lora_trainer import write_gguf_lora_adapter
from cartridge_forge.installer import detect_hardware_profile, run_install

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_tar_gz(path: Path, entries: dict[str, bytes]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz") as tf:
        for rel_name, content in entries.items():
            info = tarfile.TarInfo(name=rel_name)
            info.size = len(content)
            tf.addfile(info, io.BytesIO(content))
    return path


def _build_test_gguf_lora(
    path: Path,
    *,
    layer_idx: int = 3,
    d_in: int = 32,
    d_out: int = 24,
    rank: int = 4,
    alpha: float = 16.0,
    seed: int = 7,
) -> tuple[Path, dict[str, tuple[np.ndarray, np.ndarray]]]:
    rng = np.random.default_rng(seed)
    tensor_names = (
        f"blk.{layer_idx}.attn_q.weight",
        f"blk.{layer_idx}.attn_k.weight",
        f"blk.{layer_idx}.attn_v.weight",
        f"blk.{layer_idx}.attn_output.weight",
        f"blk.{layer_idx}.ffn_gate.weight",
        f"blk.{layer_idx}.ffn_up.weight",
        f"blk.{layer_idx}.ffn_down.weight",
    )
    pairs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for idx, t_name in enumerate(tensor_names):
        a_mat = (0.05 * rng.standard_normal((rank, d_in))).astype(np.float32)
        b_mat = (0.05 * rng.standard_normal((d_out, rank))).astype(np.float32)
        pairs[t_name] = (a_mat, b_mat)

    write_gguf_lora_adapter(
        output_path=path,
        architecture="qwen35",
        alpha=alpha,
        lora_pairs=pairs,
    )
    return path, pairs


def test_plugin_registry_exposes_all_four_ecosystems() -> None:
    from cartridge_forge.backends import (
        BackendPluginError,
        InferenceBackendPlugin,
        LlamaCppBackendPlugin,
        MLXBackendPlugin,
        TensorRTLLMBackendPlugin,
        VLLMBackendPlugin,
        get_backend_plugin,
        list_backend_plugins,
    )

    assert list_backend_plugins() == ("llama.cpp", "vllm", "tensorrt-llm", "mlx")

    expected_classes = {
        "llama.cpp": LlamaCppBackendPlugin,
        "vllm": VLLMBackendPlugin,
        "tensorrt-llm": TensorRTLLMBackendPlugin,
        "mlx": MLXBackendPlugin,
    }
    for key, cls in expected_classes.items():
        plugin = get_backend_plugin(key)
        assert isinstance(plugin, InferenceBackendPlugin)
        assert isinstance(plugin, cls)
        assert plugin.is_external_only is True

    with pytest.raises(BackendPluginError):
        get_backend_plugin("nonexistent-runtime-v9")

    # Never copy, vendor, or clone external engines into repo tree
    assert not (REPO_ROOT / "llama.cpp").exists()
    assert not (REPO_ROOT / "AppleM5_air_localmodel_optimized_mlx").exists()
    assert not (REPO_ROOT / "src" / "cartridge_forge" / "llama.cpp").exists()
    assert not (REPO_ROOT / "src" / "cartridge_forge" / "AppleM5_air_localmodel_optimized_mlx").exists()


def test_llama_cpp_external_plugin_zero_copy_scales_and_apc_prefix(tmp_path: Path) -> None:
    from cartridge_forge.backends import BackendPluginError, LlamaCppBackendPlugin

    plugin = LlamaCppBackendPlugin()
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

    super_mini = tmp_path / "lora-super-mini-inkling2.gguf"
    sql_lora = tmp_path / "lora-sql.gguf"
    py_lora = tmp_path / "lora-python.gguf"
    jinja_path = tmp_path / "inkling_cured.jinja"

    spec = plugin.build_launch_spec(
        hw_avx1,
        "inkling-2-mini",
        model_path=tmp_path / "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf",
        lora_paths=[super_mini, sql_lora, py_lora],
        chat_template_file=jinja_path,
        port=8081,
    )
    assert spec["backend"] == "llama.cpp"
    assert spec["external_repo_url"] == "https://github.com/ggml-org/llama.cpp.git"
    assert "-DGGML_F16C=OFF" in spec["cmake_flags"]

    assert spec["args"].count("--lora-scaled") == 1
    expected_lora_scaled = (
        f"{super_mini.as_posix()}:0.0,{sql_lora.as_posix()}:0.0,{py_lora.as_posix()}:0.0"
    )
    lora_idx = spec["args"].index("--lora-scaled")
    assert spec["args"][lora_idx + 1] == expected_lora_scaled
    args_str = " ".join(spec["args"])
    assert f"--lora-scaled {expected_lora_scaled}" in args_str
    assert f"--chat-template-file {jinja_path.as_posix()}" in args_str

    mounted = [
        {"id": 0, "path": super_mini.as_posix()},
        {"id": 1, "path": sql_lora.as_posix()},
        {"id": 2, "path": py_lora.as_posix()},
    ]
    scale_payload = plugin.build_lora_scale_payload(
        mounted_adapters=mounted,
        selected_loras=["lora-sql"],
        default_scale=0.25,
    )
    assert scale_payload["endpoint"] == "/lora-adapters"
    assert scale_payload["method"] == "POST"
    by_id = {row["id"]: row["scale"] for row in scale_payload["updates"]}
    assert by_id[0] > 0.0  # super-mini backbone stays active
    assert by_id[1] == pytest.approx(0.25, abs=1e-6)
    assert by_id[2] == 0.0  # unselected specialist stays 0 FLOPs

    # Multi-turn APC prefix invariance at first_user_idx
    sys_msg = {"role": "system", "content": "You are a precise assistant."}
    u1 = {"role": "user", "content": "Explain § 40071 Modbus registers."}
    t1 = plugin.prepare_request(
        {"model": "inkling-2-mini", "messages": [sys_msg, u1]},
        cartridge_context="SunSpec model 40071",
    )
    t2 = plugin.prepare_request(
        {
            "model": "inkling-2-mini",
            "messages": [
                sys_msg,
                u1,
                {"role": "assistant", "content": "Model 40071 is SunSpec."},
                {"role": "user", "content": "Give register offset 40072."},
            ],
        },
        cartridge_context="SunSpec model 40071",
    )
    idx = t1["plugin_meta"]["first_user_idx"]
    assert idx == 1
    assert "[Cartridge Context]" in t1["messages"][idx]["content"]
    assert t1["plugin_meta"]["apc_hit"] is False
    assert t2["plugin_meta"]["apc_hit"] is True
    assert t1["plugin_meta"]["apc_prefix_hash"] == t2["plugin_meta"]["apc_prefix_hash"]
    assert t1["messages"][: idx + 1] == t2["messages"][: idx + 1]

    with pytest.raises(BackendPluginError):
        plugin.prepare_request({"model": "inkling-2-mini", "messages": [sys_msg]})


def test_vllm_and_tensorrt_llm_plugins_direct_sum_and_peft_safetensors_parity(tmp_path: Path) -> None:
    from cartridge_forge.backends import (
        BackendPluginError,
        TensorRTLLMBackendPlugin,
        VLLMBackendPlugin,
    )

    cuda_gpu = detect_hardware_profile(
        os_name="linux",
        machine="x86_64",
        cpu_flags=["avx", "f16c", "avx2", "fma"],
        gpu_name="NVIDIA Ampere SM86+ (>=16GB VRAM)",
        gpu_compute_cap="8.6",
        vram_gb=20.0,
        probe_nvidia=False,
    )

    # 1. vLLM plugin: SM86 awq_marlin + LoRARequest + prompt_embeds (E_cart)
    vllm_plugin = VLLMBackendPlugin()
    vllm_spec = vllm_plugin.build_launch_spec(cuda_gpu, "qwen3.8-27b")
    assert vllm_spec["quantization"] == "awq_marlin"
    assert "--enable-prompt-embeds" in vllm_spec["args"]
    with pytest.raises(BackendPluginError):
        vllm_plugin.build_launch_spec(cuda_gpu, "qwen3.8-27b", quantization="fp8")

    e_cart = np.linspace(-0.5, 0.5, 64, dtype=np.float32).reshape(4, 16)
    lora_req = vllm_plugin.build_lora_request(
        lora_name="composite-sql-py",
        lora_int_id=42,
        lora_path=tmp_path / "peft_out",
    )
    assert lora_req["lora_name"] == "composite-sql-py"
    assert lora_req["lora_int_id"] == 42

    vllm_payload = vllm_plugin.prepare_request(
        {"model": "qwen3.8-27b", "messages": [{"role": "user", "content": "Query SQL"}]},
        lora_request=lora_req,
        prompt_embeds=e_cart,
        cartridge_ids=["cart-sql"],
    )
    assert vllm_payload["extra_body"]["lora_request"]["lora_int_id"] == 42
    assert vllm_payload["prompt_embeds"]["shape"] == [4, 16]
    assert vllm_payload["messages"][0]["prompt_embeds"]["cartridge_ids"] == ["cart-sql"]

    # 2. TensorRT-LLM plugin: GGUF -> Direct-Sum PEFT safetensors numerical parity + PeftCacheManager
    gguf_1, pairs_1 = _build_test_gguf_lora(tmp_path / "lora_a.gguf", layer_idx=5, d_in=32, d_out=24, rank=4, alpha=16.0, seed=11)
    gguf_2, pairs_2 = _build_test_gguf_lora(tmp_path / "lora_b.gguf", layer_idx=5, d_in=32, d_out=24, rank=6, alpha=12.0, seed=29)

    trt_plugin = TensorRTLLMBackendPlugin()
    trt_spec = trt_plugin.build_launch_spec(cuda_gpu, "qwen3.8-27b", kv_cache_reuse=True)
    assert trt_spec["kv_cache_reuse"] is True
    assert trt_spec["peft_cache_manager"]["enabled"] is True

    peft_dir = tmp_path / "trt_peft_composite"
    export_meta = trt_plugin.convert_gguf_lora_to_peft_safetensors(
        [gguf_1, gguf_2],
        peft_dir,
        merge_weights=[0.7, 0.5],
    )
    assert (peft_dir / "adapter_model.safetensors").is_file()
    assert (peft_dir / "adapter_config.json").is_file()

    cfg = json.loads((peft_dir / "adapter_config.json").read_text(encoding="utf-8"))
    peft_scale = float(cfg["lora_alpha"]) / float(cfg["r"])
    assert cfg["r"] == 10  # 4 + 6 Direct-Sum rank
    assert export_meta["rank"] == 10

    loaded = stn.load_file(str(peft_dir / "adapter_model.safetensors"))
    x = np.random.default_rng(101).standard_normal((5, 32)).astype(np.float32)

    a1, b1 = pairs_1["blk.5.attn_q.weight"]
    a2, b2 = pairs_2["blk.5.attn_q.weight"]
    expected_delta = (
        0.7 * (16.0 / 4.0) * (x @ a1.T @ b1.T)
        + 0.5 * (12.0 / 6.0) * (x @ a2.T @ b2.T)
    )
    a_peft = loaded["base_model.model.model.layers.5.self_attn.q_proj.lora_A.weight"]
    b_peft = loaded["base_model.model.model.layers.5.self_attn.q_proj.lora_B.weight"]
    actual_delta = peft_scale * (x @ a_peft.T @ b_peft.T)
    max_diff = float(np.max(np.abs(actual_delta - expected_delta)))
    assert max_diff < 1e-6

    trt_req = trt_plugin.prepare_request(
        {
            "model": "qwen3.8-27b",
            "messages": [
                {"role": "system", "content": "Sys"},
                {"role": "user", "content": "Hello TRT"},
            ],
        },
        task_uid=77,
        lora_dir=peft_dir,
        cartridge_context="TRT-LLM KV reuse anchor",
    )
    assert trt_req["kv_cache_reuse"] is True
    assert trt_req["lora_config"]["lora_task_id"] == 77
    assert trt_req["lora_config"]["lora_dir"] == peft_dir.as_posix()
    assert "[Cartridge Context]" in trt_req["messages"][1]["content"]


def test_mlx_plugin_gguf_to_mlx_safetensors_parity_and_prefix_cache_alignment(tmp_path: Path) -> None:
    from cartridge_forge.backends import (
        BackendPluginError,
        MLXBackendPlugin,
        convert_gguf_lora_to_mlx_safetensors,
        prepare_mlx_request,
    )

    plugin = MLXBackendPlugin()
    assert plugin.repo_url == "https://github.com/Svobikl/AppleM5_air_localmodel_optimized_mlx"
    assert plugin.omlx_fast_model == "mlx-community/Inkling-2-Mini-oQ3e-mtp"

    # 1. Single-GGUF lossless MLX safetensors conversion + exact parity across all 7 tensor mappings
    gguf_single, pairs_single = _build_test_gguf_lora(
        tmp_path / "single.gguf", layer_idx=7, d_in=32, d_out=24, rank=4, alpha=16.0, seed=41
    )
    single_dir = tmp_path / "mlx_single"
    single_meta = convert_gguf_lora_to_mlx_safetensors(gguf_single, single_dir)
    assert (single_dir / "adapters.safetensors").is_file()
    assert (single_dir / "adapter_config.json").is_file()

    single_cfg = json.loads((single_dir / "adapter_config.json").read_text(encoding="utf-8"))
    mlx_scale_single = float(single_cfg["lora_parameters"]["scale"])
    assert mlx_scale_single == pytest.approx(16.0 / 4.0, abs=1e-6)
    assert single_meta["mlx_scale"] == pytest.approx(mlx_scale_single, abs=1e-6)

    loaded_single = stn.load_file(str(single_dir / "adapters.safetensors"))
    expected_map = {
        "blk.7.attn_q.weight": "model.layers.7.self_attn.q_proj",
        "blk.7.attn_k.weight": "model.layers.7.self_attn.k_proj",
        "blk.7.attn_v.weight": "model.layers.7.self_attn.v_proj",
        "blk.7.attn_output.weight": "model.layers.7.self_attn.o_proj",
        "blk.7.ffn_gate.weight": "model.layers.7.mlp.gate_proj",
        "blk.7.ffn_up.weight": "model.layers.7.mlp.up_proj",
        "blk.7.ffn_down.weight": "model.layers.7.mlp.down_proj",
    }
    x = np.random.default_rng(55).standard_normal((6, 32)).astype(np.float32)
    for gguf_name, mlx_mod in expected_map.items():
        a_gguf, b_gguf = pairs_single[gguf_name]
        lora_a_mlx = loaded_single[f"{mlx_mod}.lora_a"]
        lora_b_mlx = loaded_single[f"{mlx_mod}.lora_b"]
        assert lora_a_mlx.shape == (32, 4)  # (d_in, rank)
        assert lora_b_mlx.shape == (4, 24)  # (rank, d_out)
        expected = (16.0 / 4.0) * (x @ a_gguf.T @ b_gguf.T)
        actual = ((x @ lora_a_mlx) @ lora_b_mlx) * mlx_scale_single
        assert float(np.max(np.abs(actual - expected))) < 1e-6

    # 2. Multi-GGUF weighted merge conversion + exact parity
    gguf_other, pairs_other = _build_test_gguf_lora(
        tmp_path / "other.gguf", layer_idx=7, d_in=32, d_out=24, rank=6, alpha=12.0, seed=99
    )
    merged_dir = tmp_path / "mlx_merged"
    merged_meta = convert_gguf_lora_to_mlx_safetensors(
        [gguf_single, gguf_other],
        merged_dir,
        merge_weights=[0.6, 0.4],
    )
    merged_cfg = json.loads((merged_dir / "adapter_config.json").read_text(encoding="utf-8"))
    mlx_scale_merged = float(merged_cfg["lora_parameters"]["scale"])
    loaded_merged = stn.load_file(str(merged_dir / "adapters.safetensors"))
    assert merged_meta["rank"] == 10
    for gguf_name, mlx_mod in expected_map.items():
        a1, b1 = pairs_single[gguf_name]
        a2, b2 = pairs_other[gguf_name]
        expected_m = (
            0.6 * (16.0 / 4.0) * (x @ a1.T @ b1.T)
            + 0.4 * (12.0 / 6.0) * (x @ a2.T @ b2.T)
        )
        la_m = loaded_merged[f"{mlx_mod}.lora_a"]
        lb_m = loaded_merged[f"{mlx_mod}.lora_b"]
        assert la_m.shape == (32, 10)
        assert lb_m.shape == (10, 24)
        actual_m = ((x @ la_m) @ lb_m) * mlx_scale_merged
        assert float(np.max(np.abs(actual_m - expected_m))) < 1e-6

    # Negative guards
    with pytest.raises(BackendPluginError):
        convert_gguf_lora_to_mlx_safetensors([gguf_single, gguf_other], tmp_path / "bad_w", merge_weights=[1.0])
    with pytest.raises(BackendPluginError):
        convert_gguf_lora_to_mlx_safetensors([], tmp_path / "bad_empty")

    # 3. PrefixCacheManager two-tier sys_entries + turn_entries alignment & <16.5K vs 16.5K-131K routing
    class _SimPrefixCacheManager:
        def __init__(self) -> None:
            self.sys_entries: list[tuple[int, ...]] = []
            self.turn_entries: list[tuple[int, ...]] = []

        def insert(self, sys_ids: list[int], full_ids: list[int]) -> None:
            self.sys_entries.append(tuple(sys_ids))
            self.turn_entries.append(tuple(full_ids))

        def find_longest_prefix(self, token_ids: list[int]) -> tuple[str, int]:
            best_tier = "miss"
            best_len = 0
            for tier_name, entries in (("turn_entries", self.turn_entries), ("sys_entries", self.sys_entries)):
                for cached in entries:
                    limit = min(len(cached), len(token_ids))
                    matched = 0
                    while matched < limit and cached[matched] == token_ids[matched]:
                        matched += 1
                    if matched > best_len:
                        best_len = matched
                        best_tier = tier_name
            return best_tier, best_len

    pcm = _SimPrefixCacheManager()
    sys_msg = {"role": "system", "content": "Apple Silicon local assistant."}
    u1 = {"role": "user", "content": "Configure Home Assistant zigbee light.turn_on."}
    req1 = prepare_mlx_request(
        {"model": "mlx-community/Inkling-2-Mini-oQ3e-mtp", "messages": [sys_msg, u1]},
        cartridge_context="Zigbee cluster 0x0006 OnOff",
        adapter_dir=merged_dir,
        mlx_home=tmp_path / "integrations" / "mlx",
        prompt_tokens_est=4096,
    )
    assert req1["mlx_route"]["route_tier"] == "omlx_fast_path"
    assert req1["mlx_route"]["engine"] == "NativeMLXEngine"
    assert req1["mlx_route"]["server_command"] == "mlx-server"
    assert req1["mlx_route"]["ctl_command"] == "mlx-ctl"
    assert req1["mlx_route"]["env"]["MLX_HOME"] == (tmp_path / "integrations" / "mlx").as_posix()
    assert req1["mlx_route"]["prefix_cache_tiers"] == ["sys_entries", "turn_entries"]
    assert "[Cartridge Context]" in req1["messages"][1]["content"]

    sys_ids_1 = req1["mlx_route"]["sys_token_ids"]
    t1_ids = req1["mlx_route"]["prefix_token_ids"]
    pcm.insert(sys_ids_1, t1_ids)

    req2 = prepare_mlx_request(
        {
            "model": "mlx-community/Inkling-2-Mini-oQ3e-mtp",
            "messages": [
                sys_msg,
                u1,
                {"role": "assistant", "content": "Done."},
                {"role": "user", "content": "Now add a 50 lux condition."},
            ],
        },
        cartridge_context="Zigbee cluster 0x0006 OnOff",
        adapter_dir=merged_dir,
        mlx_home=tmp_path / "integrations" / "mlx",
        prompt_tokens_est=24000,
    )
    assert req2["mlx_route"]["route_tier"] == "llama_server_gguf_overflow"
    assert req2["mlx_route"]["sticky_backend"] == "llama-server"
    t2_ids = req2["mlx_route"]["prefix_token_ids"]
    tier, matched_len = pcm.find_longest_prefix(t2_ids)
    assert tier == "turn_entries"
    assert matched_len == len(t1_ids)  # 100% prefix token-ID invariance!
    assert t2_ids[: len(t1_ids)] == t1_ids


def test_installer_mlx_is_strictly_opt_in_disabled_by_default(tmp_path: Path) -> None:
    hw_mac = detect_hardware_profile(
        os_name="darwin",
        machine="arm64",
        cpu_flags=["asimd"],
        cpu_model="Apple Silicon ARM64",
        physical_cores=10,
        logical_threads=10,
        ram_gb=32.0,
        probe_nvidia=False,
    )

    # Default: strictly disabled
    default_plan = run_install(tmp_path / "default_inst", dry_run=True, hw_profile=hw_mac)
    assert default_plan["mlx_enabled"] is False
    assert "Svobikl/AppleM5_air_localmodel_optimized_mlx" not in json.dumps(default_plan)

    # Opt-in dry-run: enabled
    optin_plan = run_install(
        tmp_path / "optin_inst",
        with_mlx=True,
        dry_run=True,
        hw_profile=hw_mac,
    )
    assert optin_plan["mlx_enabled"] is True
    mlx_info = optin_plan["mlx_plugin"]
    assert mlx_info["experimental"] is True
    assert mlx_info["repo_url"] == "https://github.com/Svobikl/AppleM5_air_localmodel_optimized_mlx.git"
    assert mlx_info["target_dir"].endswith("integrations/mlx")
    assert mlx_info["env"]["MLX_HOME"].endswith("integrations/mlx")

    # Opt-in mocked live install converts real Super-Mini & Hot-Pool GGUF LoRAs to MLX safetensors
    sm_gguf_src, _ = _build_test_gguf_lora(tmp_path / "src_sm.gguf", layer_idx=2, d_in=32, d_out=24, rank=4, alpha=8.0, seed=3)
    hp_gguf_src, _ = _build_test_gguf_lora(tmp_path / "src_hp.gguf", layer_idx=2, d_in=32, d_out=24, rank=4, alpha=8.0, seed=5)
    raw_idx = {
        "schema_version": "5.0.0",
        "qwen_gguf": "models/qwen3.8-27b/Swift-1.5-Qwen3.8-27B-GSQ-RCO-IQ3_XXS-mtp.gguf",
        "inkling_gguf": "models/inkling-2-mini/Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf",
        "loras": [],
        "cartridges": [],
    }
    raw_tpl = "{%- set reasoning_effort = reasoning_effort | default(0.9) -%}<|message_user|><|content_image|>"

    def fake_download(repo_id: str, repo_type: str, filename: str, dest_path: Path) -> Path:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        if filename.endswith(".gguf"):
            dest_path.write_bytes(b"GGUF_BASE_STUB")
            return dest_path
        if filename == "swarm_index.json":
            dest_path.write_text(json.dumps(raw_idx), encoding="utf-8")
            return dest_path
        if filename == "inkling_cured.jinja":
            dest_path.write_text(raw_tpl, encoding="utf-8")
            return dest_path
        if filename == "super_mini_adapters.tar.gz":
            return _make_tar_gz(dest_path, {"super_mini_adapters/lora-super-mini-qwen35.gguf": sm_gguf_src.read_bytes()})
        if filename == "hotpool_loras.tar.gz":
            return _make_tar_gz(dest_path, {"hotpool_loras/lora-hotpool-python.gguf": hp_gguf_src.read_bytes()})
        if filename.endswith(".tar.gz"):
            return _make_tar_gz(dest_path, {f"{filename[:-7]}/marker.txt": b"ok"})
        raise AssertionError(f"Unexpected download {filename}")

    cloned_targets: list[tuple[str, Path]] = []

    def fake_clone(repo_url: str, target_dir: Path) -> Path:
        cloned_targets.append((repo_url, target_dir))
        target_dir.mkdir(parents=True, exist_ok=True)
        (target_dir / "README.md").write_text("# Apple Silicon MLX", encoding="utf-8")
        return target_dir

    live_dir = tmp_path / "live_mlx_install"
    receipt = run_install(
        live_dir,
        with_mlx=True,
        dry_run=False,
        download_fn=fake_download,
        mlx_clone_fn=fake_clone,
        hw_profile=hw_mac,
    )
    assert receipt["mlx_enabled"] is True
    assert cloned_targets == [
        (
            "https://github.com/Svobikl/AppleM5_air_localmodel_optimized_mlx.git",
            (live_dir / "integrations" / "mlx").resolve(),
        )
    ]
    converted = receipt["mlx_plugin"]["converted_adapters"]
    assert len(converted) == 2
    for item in converted:
        assert Path(item["adapters_path"]).is_file()
        assert Path(item["config_path"]).is_file()

    # CLI & root install.py / install.ps1 checks
    env = os.environ.copy()
    src_path = str(REPO_ROOT / "src")
    env["PYTHONPATH"] = f"{src_path}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep)

    res_cli_off = subprocess.run(
        [sys.executable, "-m", "cartridge_forge.cli", "install", "--install-dir", str(tmp_path / "c1"), "--dry-run"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res_cli_off.returncode == 0, res_cli_off.stderr
    assert json.loads(res_cli_off.stdout)["mlx_enabled"] is False

    res_cli_on = subprocess.run(
        [
            sys.executable,
            "-m",
            "cartridge_forge.cli",
            "install",
            "--install-dir",
            str(tmp_path / "c2"),
            "--dry-run",
            "--with-mlx",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res_cli_on.returncode == 0, res_cli_on.stderr
    assert json.loads(res_cli_on.stdout)["mlx_enabled"] is True

    res_py_on = subprocess.run(
        [sys.executable, str(REPO_ROOT / "install.py"), "--install-dir", str(tmp_path / "c3"), "--dry-run", "--with-mlx"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res_py_on.returncode == 0, res_py_on.stderr
    assert json.loads(res_py_on.stdout)["mlx_enabled"] is True

    ps_bin = shutil.which("powershell") or shutil.which("pwsh")
    if ps_bin:
        res_ps = subprocess.run(
            [
                ps_bin,
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(REPO_ROOT / "install.ps1"),
                "-InstallDir",
                str(tmp_path / "c4"),
                "-DryRun",
                "-WithMlx",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert res_ps.returncode == 0, res_ps.stderr
        assert json.loads(res_ps.stdout)["mlx_enabled"] is True

    # Privacy check on new test file
    content = Path(__file__).read_text(encoding="utf-8")
    assert "Svob\u00edk" not in content
    assert ("C:\\" + "Users\\") not in content
    assert not re.search(r"\b192\.168\.\d+\.\d+\b", content)


def test_qwen4exp_gguf_tensor_base_to_hf_module_and_shexp_conversion(tmp_path: Path) -> None:
    from cartridge_forge.backends import (
        BackendPluginError,
        convert_gguf_lora_to_mlx_safetensors,
        gguf_tensor_base_to_hf_module,
        read_gguf_lora_pairs,
    )
    from cartridge_forge.backends.base import extract_hf_target_modules

    assert gguf_tensor_base_to_hf_module("blk.3.attn_q.weight") == "model.layers.3.self_attn.q_proj"
    assert gguf_tensor_base_to_hf_module("blk.39.attn_output.weight") == "model.layers.39.self_attn.o_proj"
    assert gguf_tensor_base_to_hf_module("blk.0.ffn_gate_shexp.weight") == "model.layers.0.mlp.shared_expert.gate_proj"
    assert gguf_tensor_base_to_hf_module("blk.0.ffn_up_shexp.weight") == "model.layers.0.mlp.shared_expert.up_proj"
    assert gguf_tensor_base_to_hf_module("blk.39.ffn_down_shexp.weight") == "model.layers.39.mlp.shared_expert.down_proj"
    assert (
        gguf_tensor_base_to_hf_module("model.layers.3.mlp.shared_expert.gate_proj")
        == "model.layers.3.mlp.shared_expert.gate_proj"
    )

    for bad_name in (
        "blk.3.attn_k_indexer.weight",
        "blk.0.hc_alpha.weight",
        "blk.0.ffn_down_exps.weight",
        "blk.0.ffn_gate_inp.weight",
        "blk.40.nextn.attn_q.weight",
    ):
        with pytest.raises(BackendPluginError):
            gguf_tensor_base_to_hf_module(bad_name)

    rng = np.random.default_rng(404)
    d_in, d_out, rank = 32, 24, 4
    qwen4_pairs = {
        "blk.3.attn_q.weight": (
            rng.normal(0.0, 0.05, size=(rank, d_in)).astype(np.float32),
            rng.normal(0.0, 0.05, size=(d_out, rank)).astype(np.float32),
        ),
        "blk.0.ffn_gate_shexp.weight": (
            rng.normal(0.0, 0.05, size=(rank, d_in)).astype(np.float32),
            rng.normal(0.0, 0.05, size=(d_out, rank)).astype(np.float32),
        ),
        "blk.39.ffn_down_shexp.weight": (
            rng.normal(0.0, 0.05, size=(rank, d_in)).astype(np.float32),
            rng.normal(0.0, 0.05, size=(d_out, rank)).astype(np.float32),
        ),
    }
    q4_lora = tmp_path / "qwen4_shexp.gguf"
    write_gguf_lora_adapter(q4_lora, architecture="qwen4exp", alpha=16.0, lora_pairs=qwen4_pairs)

    alpha, mapped, meta = read_gguf_lora_pairs(q4_lora)
    assert alpha == 16.0
    assert meta["architecture"] == "qwen4exp"
    assert set(mapped.keys()) == {
        "model.layers.3.self_attn.q_proj",
        "model.layers.0.mlp.shared_expert.gate_proj",
        "model.layers.39.mlp.shared_expert.down_proj",
    }
    assert extract_hf_target_modules(list(mapped.keys())) == ["down_proj", "gate_proj", "q_proj"]

    mlx_out = tmp_path / "q4_mlx"
    convert_gguf_lora_to_mlx_safetensors(q4_lora, mlx_out)
    loaded = stn.load_file(str(mlx_out / "adapters.safetensors"))
    assert "model.layers.0.mlp.shared_expert.gate_proj.lora_a" in loaded
    assert "model.layers.39.mlp.shared_expert.down_proj.lora_b" in loaded


def test_backends_init_reexports_qwen4_constants() -> None:
    from cartridge_forge.backends import (
        MLX_QWEN4_LOCAL_MODEL_ID,
        MLX_QWEN4_MAX_TOKENS,
        MLX_QWEN4_MODEL,
    )

    assert MLX_QWEN4_MODEL == "mlx-community/Qwen4-35B-A3B-oQ2.5e-mtp"
    assert MLX_QWEN4_LOCAL_MODEL_ID == "qwen4-35b-a3b-oq25e-mtp"
    assert MLX_QWEN4_MAX_TOKENS == 262144


def test_mlx_plugin_qwen4_256k_routing_launch_spec_and_16500_boundary(tmp_path: Path) -> None:
    from cartridge_forge.backends import (
        MLX_FAST_PATH_MAX_TOKENS,
        MLX_OMLX_FAST_MODEL,
        MLX_OVERFLOW_MAX_TOKENS,
        MLX_QWEN4_LOCAL_MODEL_ID,
        MLX_QWEN4_MAX_TOKENS,
        MLX_QWEN4_MODEL,
        MLXBackendPlugin,
        prepare_mlx_request,
    )

    # 1. prepare_mlx_request Qwen4 branch (256K + PLE SSD offload + TurboQuant 4-bit)
    q4_req = prepare_mlx_request(
        {
            "model": "qwen4-35b-a3b-oq25e-mtp",
            "messages": [{"role": "user", "content": "Test Qwen4 256K"}],
        },
        mlx_home=tmp_path / "mlx",
        prompt_tokens_est=128000,
    )
    q4_route = q4_req["mlx_route"]
    assert q4_route["route_tier"] == "omlx_qwen4_256k"
    assert q4_route["sticky_backend"] == "oMLX"
    assert q4_route["engine"] == "oMLX"
    assert q4_route["omlx_model"] == MLX_QWEN4_MODEL
    assert q4_route["fast_path_max_tokens"] == MLX_QWEN4_MAX_TOKENS == 262144
    assert q4_route["overflow_max_tokens"] == MLX_QWEN4_MAX_TOKENS == 262144
    assert q4_route["qwen4_ple_ssd_offload"] is True
    assert q4_route["turboquant_kv_bits"] == 4

    # 2. prepare_mlx_request non-qwen4 exact 16500 boundary (< 16500 fast path, >= 16500 overflow)
    fast_edge = prepare_mlx_request(
        {
            "model": "mlx-community/Inkling-2-Mini-oQ3e-mtp",
            "messages": [{"role": "user", "content": "Below boundary"}],
        },
        prompt_tokens_est=MLX_FAST_PATH_MAX_TOKENS - 1,
    )
    assert fast_edge["mlx_route"]["route_tier"] == "omlx_fast_path"
    assert fast_edge["mlx_route"]["sticky_backend"] == "oMLX"
    assert fast_edge["mlx_route"]["engine"] == "NativeMLXEngine"
    assert fast_edge["mlx_route"]["omlx_model"] == MLX_OMLX_FAST_MODEL
    assert fast_edge["mlx_route"]["fast_path_max_tokens"] == MLX_FAST_PATH_MAX_TOKENS
    assert fast_edge["mlx_route"]["overflow_max_tokens"] == MLX_OVERFLOW_MAX_TOKENS
    assert "qwen4_ple_ssd_offload" not in fast_edge["mlx_route"]
    assert "turboquant_kv_bits" not in fast_edge["mlx_route"]

    overflow_edge = prepare_mlx_request(
        {
            "model": None,
            "messages": [{"role": "user", "content": "Exact boundary"}],
        },
        prompt_tokens_est=MLX_FAST_PATH_MAX_TOKENS,
    )
    assert overflow_edge["mlx_route"]["route_tier"] == "llama_server_gguf_overflow"
    assert overflow_edge["mlx_route"]["sticky_backend"] == "llama-server"
    assert overflow_edge["mlx_route"]["engine"] == "llama-server"
    assert "qwen4_ple_ssd_offload" not in overflow_edge["mlx_route"]

    # 3. MLXBackendPlugin.build_launch_spec Qwen4 vs non-Qwen4 branches
    hw_mac = detect_hardware_profile(
        os_name="darwin",
        machine="arm64",
        cpu_flags=["asimd"],
        cpu_model="Apple Silicon ARM64",
        physical_cores=10,
        logical_threads=10,
        ram_gb=24.0,
        probe_nvidia=False,
    )
    plugin = MLXBackendPlugin()

    for key in ("qwen4", "qwen4-35b-a3b"):
        spec_q4 = plugin.build_launch_spec(hw_mac, model_key=key, mlx_home=tmp_path / "mlx")
        assert isinstance(spec_q4, dict)
        assert spec_q4["engine"] == "oMLX"
        assert spec_q4["omlx_model"] == MLX_QWEN4_MODEL
        assert spec_q4["local_model_id"] == MLX_QWEN4_LOCAL_MODEL_ID
        assert spec_q4["context_length"] == 262144
        assert spec_q4["fast_path_max_tokens"] == 262144
        assert spec_q4["overflow_max_tokens"] == 262144
        assert spec_q4["overflow_backend"] is None
        assert spec_q4["qwen4_ple_ssd_offload"] is True
        assert spec_q4["turboquant_kv_bits"] == 4

    spec_ink = plugin.build_launch_spec(hw_mac, model_key="inkling-2-mini", mlx_home=tmp_path / "mlx")
    assert isinstance(spec_ink, dict)
    assert spec_ink["engine"] == "NativeMLXEngine"
    assert spec_ink["omlx_model"] == MLX_OMLX_FAST_MODEL
    assert spec_ink["overflow_backend"] == "llama-server"
    assert spec_ink["fast_path_max_tokens"] == MLX_FAST_PATH_MAX_TOKENS
    assert spec_ink["overflow_max_tokens"] == MLX_OVERFLOW_MAX_TOKENS
    assert "qwen4_ple_ssd_offload" not in spec_ink
    assert "turboquant_kv_bits" not in spec_ink
    assert "local_model_id" not in spec_ink

    spec_none = plugin.build_launch_spec(hw_mac, **{"model_key": None})
    assert spec_none["engine"] == "NativeMLXEngine"
