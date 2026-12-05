"""Tests for UniversalModelInspector & Qwen3.8 cure guards (M1 / AD-3)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from cartridge_forge.model_inspector import (
    ModelInspectionError,
    audit_lora_safetensors,
    audit_qwen38_template_and_quant,
    inspect_model_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SUPPORTED_MODELS_PATH = REPO_ROOT / "configs" / "supported_models_v5.json"


@pytest.fixture(scope="module")
def supported_models() -> dict:
    with SUPPORTED_MODELS_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def test_inspect_qwen38_27b_sm86_exact_vram_and_max_seqs(supported_models: dict) -> None:
    profile = supported_models["model_profiles"]["qwen3.8-27b"]
    res = inspect_model_config(
        profile,
        gpu_arch="SM86",
        vram_gb=20.0,
        quant_scheme="awq_marlin",
        seq_len=4096,
    )

    assert res["deltanet_state_bytes_per_seq"] == 150_994_944
    assert res["kv_cache_bytes_per_seq"] == 268_435_456
    assert res["total_state_bytes_per_seq"] == 419_430_400
    assert res["max_num_seqs"] == 4
    assert res["num_passes"] == 1
    assert res["effective_lora_alpha"] == pytest.approx(res["lora_alpha"])
    for forbidden in ("mtp", "visual", "ngram", "ple", "router"):
        assert forbidden in res["excluded_lora_modules"]


def test_inspect_qwen38_nested_hf_text_config() -> None:
    hf_config = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "text_config": {
            "model_type": "qwen3_5_text",
            "hidden_size": 5120,
            "intermediate_size": 17408,
            "num_hidden_layers": 64,
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_key_head_dim": 128,
            "linear_num_value_heads": 48,
            "linear_value_head_dim": 128,
            "mamba_ssm_dtype": "float32",
        },
    }
    res = inspect_model_config(hf_config, gpu_arch="sm_86", vram_gb=20.0, quant_scheme="awq_marlin")
    assert res["deltanet_state_bytes_per_seq"] == 150_994_944
    assert res["kv_cache_bytes_per_seq"] == 268_435_456
    assert res["max_num_seqs"] == 4


def test_inspect_inkling2_mini_loop_scaling_and_swa(supported_models: dict) -> None:
    profile = supported_models["model_profiles"]["inkling-2-mini"]
    res_4k = inspect_model_config(
        profile,
        gpu_arch="SM86",
        vram_gb=20.0,
        quant_scheme="w4a16_marlin",
        seq_len=4096,
        lora_alpha=30.0,
    )
    # 4 global * 4096 + 20 local SWA * 1024 = 36864 token-layers * 4096 bytes = 150,994,944
    assert res_4k["kv_cache_bytes_per_seq"] == 150_994_944
    assert res_4k["deltanet_state_bytes_per_seq"] == 0
    assert res_4k["max_num_seqs"] >= 8
    assert res_4k["num_passes"] == 3
    assert res_4k["effective_lora_alpha"] == pytest.approx(10.0)
    assert res_4k["sliding_window_size"] == 1024

    # Verify SWA caps the 20 local layers at W=1024 when seq_len doubles to 8192
    res_8k = inspect_model_config(
        profile,
        gpu_arch="SM86",
        vram_gb=20.0,
        quant_scheme="w4a16_marlin",
        seq_len=8192,
        lora_alpha=30.0,
    )
    expected_delta = 4 * (8192 - 4096) * (2 * 8 * 128 * 2)
    assert res_8k["kv_cache_bytes_per_seq"] - res_4k["kv_cache_bytes_per_seq"] == expected_delta


def test_inspect_qwen4_qsa_guards(supported_models: dict) -> None:
    profile = supported_models["model_profiles"]["qwen4-hybrid-moe"]
    res = inspect_model_config(
        profile,
        gpu_arch="SM86",
        vram_gb=20.0,
        quant_scheme="awq_marlin",
        seq_len=4096,
    )
    assert res["qsa_enabled"] is True
    assert res["indexer_compress_ratio"] == 4
    assert res["max_num_seqs"] >= 6
    assert res["kv_cache_bytes_per_seq"] == 67_108_864

    bad_qsa = dict(profile)
    bad_qsa["naive_kv_projection"] = True
    with pytest.raises(ModelInspectionError):
        inspect_model_config(bad_qsa, gpu_arch="SM86", vram_gb=20.0, quant_scheme="awq_marlin")


@pytest.mark.parametrize("bad_quant", ["fp8", "FP8", "nvfp4", "nvfp4_native", "mxfp8_native"])
def test_inspect_rejects_forbidden_sm86_quants(supported_models: dict, bad_quant: str) -> None:
    profile = supported_models["model_profiles"]["qwen3.8-27b"]
    with pytest.raises(ModelInspectionError):
        inspect_model_config(profile, gpu_arch="SM86", vram_gb=20.0, quant_scheme=bad_quant)


def test_inspect_rejects_embedded_fp8_quantization_config(supported_models: dict) -> None:
    cfg = dict(supported_models["model_profiles"]["inkling-2-mini"])
    cfg["quantization_config"] = {"quant_method": "fp8"}
    with pytest.raises(ModelInspectionError):
        inspect_model_config(cfg, gpu_arch="SM86", vram_gb=20.0)


@pytest.mark.parametrize("bad_module", ["mtp", "visual", "ngram", "ple", "router", "model.mtp.layers.0"])
def test_inspect_rejects_excluded_target_modules(supported_models: dict, bad_module: str) -> None:
    profile = supported_models["model_profiles"]["qwen3.8-27b"]
    with pytest.raises(ModelInspectionError):
        inspect_model_config(
            profile,
            gpu_arch="SM86",
            quant_scheme="awq_marlin",
            target_modules=["q_proj", bad_module],
        )


def test_audit_qwen38_template_patches_xhigh_and_rejects_when_no_auto_patch() -> None:
    xhigh_tpl = (
        "{%- set reasoning_effort = reasoning_effort | default('xhigh') %}\n"
        "{%- if reasoning_effort != 'none' %}<think>{%- endif %}"
    )
    res = audit_qwen38_template_and_quant(xhigh_tpl, auto_patch=True)
    assert res["patched"] is True
    assert res["xhigh_detected"] is True
    assert "xhigh" not in res["patched_template"]
    assert "default('low')" in res["patched_template"]

    xhigh_if_tpl = (
        '{%- if reasoning_effort is not defined %}{%- set reasoning_effort = "xhigh" %}{%- endif %}'
    )
    res_if = audit_qwen38_template_and_quant(xhigh_if_tpl, auto_patch=True)
    assert res_if["patched"] is True
    assert '"low"' in res_if["patched_template"]

    with pytest.raises(ModelInspectionError):
        audit_qwen38_template_and_quant(xhigh_tpl, auto_patch=False)

    clean_tpl = "{%- set reasoning_effort = reasoning_effort | default('low') %}"
    res_clean = audit_qwen38_template_and_quant(clean_tpl, auto_patch=True)
    assert res_clean["patched"] is False
    assert res_clean["xhigh_detected"] is False
    assert res_clean["patched_template"] == clean_tpl


def test_audit_qwen38_quant_rejects_uniform_q4_and_accepts_protected() -> None:
    protected_tpl = "{%- set reasoning_effort = reasoning_effort | default('low') %}"

    # Uniform 4-bit without protection must raise
    with pytest.raises(ModelInspectionError):
        audit_qwen38_template_and_quant(
            protected_tpl,
            quant_config={"bits": 4, "quant_method": "awq", "modules_to_not_convert": []},
        )

    with pytest.raises(ModelInspectionError):
        audit_qwen38_template_and_quant(
            protected_tpl,
            quant_config={
                "bits": 4,
                "quant_method": "gptq",
                "modules_to_not_convert": ["lm_head"],
            },
        )

    with pytest.raises(ModelInspectionError):
        audit_qwen38_template_and_quant(
            protected_tpl,
            quant_config={
                "bits": 4,
                "module_bits": {
                    "linear_attn.in_proj_ba": 4,
                    "linear_attn.out_proj": 4,
                    "mlp.down_proj": 4,
                },
            },
        )

    # Protected mixed-precision 4-bit must pass
    ok_res = audit_qwen38_template_and_quant(
        protected_tpl,
        quant_config={
            "bits": 4,
            "quant_method": "awq",
            "modules_to_not_convert": [
                "linear_attn.in_proj_ba",
                "linear_attn.dt_bias",
                "linear_attn.A_log",
                "linear_attn.out_proj",
                "mlp.down_proj",
            ],
        },
    )
    assert ok_res["quant_status"] == "protected_mixed_precision"

    # Unsloth dynamic 4-bit with 8-bit protection on critical modules must pass
    ok_dyn = audit_qwen38_template_and_quant(
        protected_tpl,
        quant_config={
            "bits": 4,
            "quant_method": "unsloth_dynamic_4bit",
            "dynamic": {
                "linear_attn.in_proj_ba": 8,
                "linear_attn.dt_bias": 16,
                "linear_attn.A_log": 16,
                "linear_attn.out_proj": 8,
                "mlp.down_proj": 8,
            },
        },
    )
    assert ok_dyn["quant_status"] == "protected_mixed_precision"


def test_audit_qwen38_quant_strict_dynamic_and_4bit_schemes() -> None:
    protected_tpl = "{%- set reasoning_effort = reasoning_effort | default('low') %}"

    # dynamic_quant=True with 0 protected modules must raise
    with pytest.raises(ModelInspectionError):
        audit_qwen38_template_and_quant(
            protected_tpl,
            quant_config={"bits": 4, "dynamic_quant": True, "protected_modules": []},
        )

    # Missing dt_bias / A_log protection must raise
    with pytest.raises(ModelInspectionError):
        audit_qwen38_template_and_quant(
            protected_tpl,
            quant_config={
                "bits": 4,
                "dynamic_quant": True,
                "protected_modules": [
                    "linear_attn.in_proj_ba",
                    "linear_attn.out_proj",
                    "mlp.down_proj",
                ],
            },
        )

    # Loose non-boundary substrings must NOT falsely satisfy protection
    with pytest.raises(ModelInspectionError):
        audit_qwen38_template_and_quant(
            protected_tpl,
            quant_config={
                "bits": 4,
                "quant_method": "awq",
                "modules_to_not_convert": ["in", "proj", "a", "dt", "down"],
            },
        )

    # bnb_nf4 & w4a16_compressed_tensors must be recognized as 4-bit and rejected if unprotected
    for method in ("bnb_nf4", "w4a16_compressed_tensors"):
        with pytest.raises(ModelInspectionError):
            audit_qwen38_template_and_quant(
                protected_tpl,
                quant_config={"quant_method": method, "modules_to_not_convert": []},
            )

        res = audit_qwen38_template_and_quant(
            protected_tpl,
            quant_config={
                "quant_method": method,
                "dynamic_quant": True,
                "protected_modules": ["linear_attn", "mlp.down_proj"],
            },
        )
        assert res["quant_status"] == "protected_mixed_precision"


@pytest.mark.parametrize(
    "leaked_key",
    [
        "base_model.model.mtp.layers.0.lora_A.weight",
        "model.router.gate.lora_A.weight",
        "model.visual.blocks.0.attn.qkv.lora_B.weight",
        "model.ngram.emb.lora_A.weight",
        "model.ple.proj.lora_A.weight",
        "router.gate.lora_A.weight",
    ],
)
def test_audit_lora_safetensors_rejects_leaked_modules_and_releases_handle(
    tmp_path: Path, leaked_key: str
) -> None:
    st_path = tmp_path / "leaked_adapter.safetensors"
    save_file(
        {
            "model.language_model.layers.0.self_attn.q_proj.lora_A.weight": np.zeros(
                (8, 16), dtype=np.float32
            ),
            leaked_key: np.ones((8, 16), dtype=np.float32),
        },
        str(st_path),
    )

    with pytest.raises(ModelInspectionError):
        audit_lora_safetensors(st_path)

    # Confirm Windows file handle is completely released inside try/finally
    st_path.unlink()
    assert not st_path.exists()


def test_audit_lora_safetensors_clean_file_passes_and_releases_handle(tmp_path: Path) -> None:
    st_path = tmp_path / "clean_adapter.safetensors"
    save_file(
        {
            "model.language_model.layers.0.self_attn.q_proj.lora_A.weight": np.zeros(
                (8, 16), dtype=np.float32
            ),
            "model.language_model.layers.0.mlp.sample_proj.lora_B.weight": np.ones(
                (16, 8), dtype=np.float32
            ),
        },
        str(st_path),
    )

    res = audit_lora_safetensors(st_path)
    assert res["passed"] is True
    assert res["tensor_count"] == 2
    st_path.unlink()
    assert not st_path.exists()


def test_audit_lora_safetensors_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(ModelInspectionError):
        audit_lora_safetensors(tmp_path / "does_not_exist.safetensors")


def test_inspect_qwen4_35b_a3b_profile_qsa_and_forbidden_targets(supported_models: dict) -> None:
    assert "qwen4-35b-a3b" in supported_models["model_profiles"]
    profile = supported_models["model_profiles"]["qwen4-35b-a3b"]
    res = inspect_model_config(
        profile,
        gpu_arch="SM86",
        vram_gb=20.0,
        quant_scheme="awq_marlin",
        seq_len=4096,
    )
    assert res["profile_name"] == "qwen4-35b-a3b"
    assert res["qsa_enabled"] is True
    assert res["indexer_compress_ratio"] == 4
    assert res["max_num_seqs"] >= 4
    assert res["kv_cache_bytes_per_seq"] == 41_943_040
    assert res["deltanet_state_bytes_per_seq"] == 94_371_840

    # Allowed shared-expert + attention targets must pass
    ok_targets = inspect_model_config(
        {"model_type": "qwen4exp"},
        gpu_arch="SM86",
        vram_gb=20.0,
        quant_scheme="awq_marlin",
        target_modules=[
            "attn_q",
            "attn_k",
            "attn_v",
            "attn_output",
            "ffn_gate_shexp",
            "ffn_up_shexp",
            "ffn_down_shexp",
        ],
    )
    assert ok_targets["profile_name"] == "qwen4-35b-a3b"

    # Forbidden qwen4exp targets must fail closed
    for bad_mod in (
        "indexer",
        "blk.3.attn_k_indexer.weight",
        "hc_0.weight",
        "ple_proj",
        "per_layer_token_embd",
        "nextn",
        "blk.40.attn_q",
        "blk.0.ffn_gate_exps",
        "router",
        "ffn_gate_inp",
    ):
        with pytest.raises(ModelInspectionError):
            inspect_model_config(
                profile,
                gpu_arch="SM86",
                vram_gb=20.0,
                quant_scheme="awq_marlin",
                target_modules=["attn_q", bad_mod],
            )

    with pytest.raises(ModelInspectionError):
        inspect_model_config({"model_type": "qwen4_35b_a3b"}, gpu_arch="SM86", quant_scheme="fp8")

