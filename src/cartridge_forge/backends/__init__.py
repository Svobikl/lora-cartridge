"""Modular zero-vendoring external inference backend plugin registry."""

from __future__ import annotations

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
    MLX_REPO_URL,
    MLXBackendPlugin,
    convert_gguf_lora_to_mlx_safetensors,
    prepare_mlx_request,
)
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
    "llama_cpp": LlamaCppBackendPlugin,
    "llamacpp": LlamaCppBackendPlugin,
    "vllm": VLLMBackendPlugin,
    "tensorrt-llm": TensorRTLLMBackendPlugin,
    "tensorrt_llm": TensorRTLLMBackendPlugin,
    "trt-llm": TensorRTLLMBackendPlugin,
    "mlx": MLXBackendPlugin,
    "apple-mlx": MLXBackendPlugin,
}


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
    "InferenceBackendPlugin",
    "LlamaCppBackendPlugin",
    "MLXBackendPlugin",
    "MLX_FAST_PATH_MAX_TOKENS",
    "MLX_HOMEPAGE",
    "MLX_OMLX_FAST_MODEL",
    "MLX_OVERFLOW_MAX_TOKENS",
    "MLX_REPO_URL",
    "TensorRTLLMBackendPlugin",
    "VLLMBackendPlugin",
    "convert_gguf_lora_to_mlx_safetensors",
    "get_backend_plugin",
    "gguf_tensor_base_to_hf_module",
    "list_backend_plugins",
    "merge_gguf_loras_direct_sum",
    "prepare_mlx_request",
    "read_gguf_lora_pairs",
]
