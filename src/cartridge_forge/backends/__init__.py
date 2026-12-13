"""Modular zero-vendoring external inference backend plugin registry."""

from __future__ import annotations

import copy
from typing import Any

from cartridge_forge.backends.base import (
    BackendPluginError,
    InferenceBackendPlugin,
    gguf_tensor_base_to_hf_module,
    merge_gguf_loras_direct_sum,
    read_gguf_lora_pairs,
)
from cartridge_forge.backends.llama_cpp_plugin import LlamaCppBackendPlugin
from cartridge_forge.backends.mlx_plugin import (
    MLX_FAST_PATH_MAX_TOKENS,
    MLX_HOMEPAGE,
    MLX_OMLX_FAST_MODEL,
    MLX_OVERFLOW_MAX_TOKENS,
    MLX_QWEN4_LOCAL_MODEL_ID,
    MLX_QWEN4_MAX_TOKENS,
    MLX_QWEN4_MODEL,
    MLX_REPO_URL,
    MLXBackendPlugin,
    convert_gguf_lora_to_mlx_safetensors,
    prepare_mlx_request,
)
from cartridge_forge.backends.strata_plugin import STRATA_REPO_URL, StrataBackendPlugin
from cartridge_forge.backends.tensorrt_llm_plugin import TensorRTLLMBackendPlugin
from cartridge_forge.backends.vllm_plugin import VLLMBackendPlugin

_CANONICAL_PLUGINS: tuple[str, ...] = (
    "llama.cpp",
    "vllm",
    "tensorrt-llm",
    "mlx",
)

_PLUGIN_CLASSES: dict[str, type[InferenceBackendPlugin]] = {
    "llama.cpp": LlamaCppBackendPlugin,
    "llama-cpp": LlamaCppBackendPlugin,
    "llama_cpp": LlamaCppBackendPlugin,
    "llamacpp": LlamaCppBackendPlugin,
    "vllm": VLLMBackendPlugin,
    "strata": StrataBackendPlugin,
    "strata-engine": StrataBackendPlugin,
    "tensorrt-llm": TensorRTLLMBackendPlugin,
    "tensorrt_llm": TensorRTLLMBackendPlugin,
    "trt-llm": TensorRTLLMBackendPlugin,
    "mlx": MLXBackendPlugin,
    "apple-mlx": MLXBackendPlugin,
}

ENGINE_COMPATIBILITY_STATUSES: tuple[str, ...] = (
    "COMPATIBLE",
    "COMPATIBLE_NO_LORA_YET",
    "COMPATIBLE_WSL2",
    "INCOMPATIBLE_SM86",
    "N/A",
)

_ENGINE_MATRIX_DEFAULTS: dict[str, dict[str, Any]] = {
    "llama.cpp": {
        "engine": "llama.cpp",
        "status": "COMPATIBLE",
        "runnable": True,
        "supports_runtime_lora": True,
        "platform": "windows-cuda",
        "target_arch": "sm_86",
        "notes": "Native CUDA llama-server with --lora-scaled and POST /lora-adapters.",
    },
    "strata": {
        "engine": "strata",
        "status": "COMPATIBLE",
        "runnable": True,
        "supports_runtime_lora": True,
        "platform": "windows-or-wsl2",
        "target_arch": "sm_86",
        "notes": "WSL2/CUDA Strata q4_lite (STRATA_ISA_FLOOR=avx + sm_86) with --lora-scaled and GET/POST /lora-adapters.",
    },
    "vllm": {
        "engine": "vllm",
        "status": "COMPATIBLE_WSL2",
        "runnable": True,
        "supports_runtime_lora": True,
        "platform": "wsl2-cuda",
        "target_arch": "sm_86",
        "notes": "WSL2 CUDA SM86 (awq_marlin; FP8/NVFP4 forbidden).",
    },
    "wez-engine": {
        "engine": "wez-engine",
        "status": "INCOMPATIBLE_SM86",
        "runnable": False,
        "supports_runtime_lora": False,
        "platform": "blackwell-only",
        "target_arch": "sm_120a",
        "blocked_reason": "Requires Blackwell sm_120a / NVFP4; incompatible with Ampere SM86.",
    },
    "pickle-engine": {
        "engine": "pickle-engine",
        "status": "INCOMPATIBLE_SM86",
        "runnable": False,
        "supports_runtime_lora": False,
        "platform": "blackwell-only",
        "target_arch": "sm_120a",
        "blocked_reason": "Requires Blackwell sm_120a / NVFP4; incompatible with Ampere SM86.",
    },
    "basalt": {
        "engine": "basalt",
        "status": "INCOMPATIBLE_SM86",
        "runnable": False,
        "supports_runtime_lora": False,
        "platform": "blackwell-only",
        "target_arch": "sm_120a",
        "blocked_reason": "Requires Blackwell sm_120a / NVFP4; incompatible with Ampere SM86.",
    },
}

_ENGINE_COMPAT_ALIASES: dict[str, str] = {
    "llama.cpp": "llama.cpp",
    "llama-cpp": "llama.cpp",
    "llama_cpp": "llama.cpp",
    "llamacpp": "llama.cpp",
    "strata": "strata",
    "vllm": "vllm",
    "wez": "wez-engine",
    "wez-engine": "wez-engine",
    "pickle": "pickle-engine",
    "pickle-engine": "pickle-engine",
    "basalt": "basalt",
}


def validate_engine_compatibility_entry(engine_name: str, entry: dict[str, Any]) -> dict[str, Any]:
    """Validate a single engine compatibility record against the AD-32 schema."""
    if not isinstance(entry, dict):
        raise BackendPluginError(f"Compatibility entry for {engine_name!r} must be a dictionary.")
    status = entry.get("status")
    if status not in ENGINE_COMPATIBILITY_STATUSES:
        raise BackendPluginError(
            f"Invalid compatibility status {status!r} for {engine_name!r}. "
            f"Allowed: {', '.join(ENGINE_COMPATIBILITY_STATUSES)}."
        )
    runnable = entry.get("runnable")
    supports_lora = entry.get("supports_runtime_lora")
    if not isinstance(runnable, bool) or not isinstance(supports_lora, bool):
        raise BackendPluginError(
            f"Entry for {engine_name!r} must define boolean 'runnable' and 'supports_runtime_lora'."
        )
    if status in {"INCOMPATIBLE_SM86", "N/A"}:
        if runnable:
            raise BackendPluginError(
                f"Engine {engine_name!r} with status {status} cannot have runnable=True."
            )
        reason = str(entry.get("blocked_reason") or "").strip()
        if not reason:
            raise BackendPluginError(
                f"Blocked engine {engine_name!r} ({status}) must specify a non-empty 'blocked_reason'."
            )
    if status == "COMPATIBLE_NO_LORA_YET" and supports_lora:
        raise BackendPluginError(
            f"Engine {engine_name!r} with status COMPATIBLE_NO_LORA_YET must have supports_runtime_lora=False."
        )
    return copy.deepcopy(entry)


def validate_engine_compatibility_matrix(matrix: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Validate an engine compatibility matrix (flat dict or `{'engines': ...}` payload)."""
    if not isinstance(matrix, dict) or not matrix:
        raise BackendPluginError("Engine compatibility matrix must be a non-empty dictionary.")
    engines_raw = matrix.get("engines") if "engines" in matrix else matrix
    if not isinstance(engines_raw, dict) or not engines_raw:
        raise BackendPluginError("Engine compatibility matrix must contain non-empty engine records.")
    return {
        str(name): validate_engine_compatibility_entry(str(name), entry)
        for name, entry in engines_raw.items()
    }


def get_engine_compatibility_matrix() -> dict[str, dict[str, Any]]:
    """Return the validated 5+ engine compatibility matrix for Ampere SM86."""
    return validate_engine_compatibility_matrix(_ENGINE_MATRIX_DEFAULTS)


def resolve_engine_compatibility(engine_name: str) -> dict[str, Any]:
    """Look up a single engine's validated SM86 compatibility record by canonical name or alias."""
    key = _ENGINE_COMPAT_ALIASES.get(str(engine_name or "").strip().lower())
    if key is None:
        raise BackendPluginError(
            f"Unknown engine {engine_name!r} for compatibility lookup."
        )
    return validate_engine_compatibility_entry(key, _ENGINE_MATRIX_DEFAULTS[key])


def list_backend_plugins() -> tuple[str, ...]:
    """Return the canonical registered external inference backend ecosystem names."""
    return _CANONICAL_PLUGINS


def get_backend_plugin(name: str, **kwargs: Any) -> InferenceBackendPlugin:
    """Instantiate a registered InferenceBackendPlugin by ecosystem name."""
    key = str(name or "").strip().lower()
    cls = _PLUGIN_CLASSES.get(key)
    if cls is None:
        raise BackendPluginError(
            f"Unknown backend plugin {name!r}. Available: {', '.join(_CANONICAL_PLUGINS)}."
        )
    return cls(**kwargs)


__all__ = [
    "BackendPluginError",
    "ENGINE_COMPATIBILITY_STATUSES",
    "InferenceBackendPlugin",
    "LlamaCppBackendPlugin",
    "MLXBackendPlugin",
    "MLX_FAST_PATH_MAX_TOKENS",
    "MLX_HOMEPAGE",
    "MLX_OMLX_FAST_MODEL",
    "MLX_OVERFLOW_MAX_TOKENS",
    "MLX_QWEN4_LOCAL_MODEL_ID",
    "MLX_QWEN4_MAX_TOKENS",
    "MLX_QWEN4_MODEL",
    "MLX_REPO_URL",
    "STRATA_REPO_URL",
    "StrataBackendPlugin",
    "TensorRTLLMBackendPlugin",
    "VLLMBackendPlugin",
    "convert_gguf_lora_to_mlx_safetensors",
    "get_backend_plugin",
    "get_engine_compatibility_matrix",
    "gguf_tensor_base_to_hf_module",
    "list_backend_plugins",
    "merge_gguf_loras_direct_sum",
    "prepare_mlx_request",
    "read_gguf_lora_pairs",
    "resolve_engine_compatibility",
    "validate_engine_compatibility_entry",
    "validate_engine_compatibility_matrix",
]
