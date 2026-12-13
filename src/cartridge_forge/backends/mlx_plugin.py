"""External MLX backend plugin targeting Svobikl/AppleM5_air_localmodel_optimized_mlx."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import safetensors.numpy as stn

from cartridge_forge.backends.base import (
    BackendPluginError,
    InferenceBackendPlugin,
    extract_hf_target_modules,
    inject_cartridge_context_first_user,
    merge_gguf_loras_direct_sum,
)

MLX_HOMEPAGE = "https://github.com/Svobikl/AppleM5_air_localmodel_optimized_mlx"
MLX_REPO_URL = f"{MLX_HOMEPAGE}.git"
MLX_OMLX_FAST_MODEL = "mlx-community/Inkling-2-Mini-oQ3e-mtp"
MLX_QWEN4_MODEL = "mlx-community/Qwen4-35B-A3B-oQ2.5e-mtp"
MLX_QWEN4_LOCAL_MODEL_ID = "qwen4-35b-a3b-oq25e-mtp"
MLX_FAST_PATH_MAX_TOKENS = 16500
MLX_OVERFLOW_MAX_TOKENS = 131072
MLX_QWEN4_MAX_TOKENS = 262144


def convert_gguf_lora_to_mlx_safetensors(
    gguf_lora_paths: str | Path | Sequence[str | Path],
    out_dir: str | Path,
    *,
    merge_weights: Sequence[float] | None = None,
    max_rank: int | None = None,
) -> dict[str, Any]:
    """Convert 1 or more GGUF LoRA files into mlx_lm `adapters.safetensors` + `adapter_config.json`.

    Maps GGUF keys (`blk.<i>.attn_{q,k,v,output}.weight`, `blk.<i>.ffn_{gate,up,down}.weight`) to
    `model.layers.<i>.self_attn.{q,k,v,o}_proj` / `model.layers.<i>.mlp.{gate,up,down}_proj` and
    transposes `lora_a` `(rank, d_in) -> (d_in, rank)` and `lora_b` `(d_out, rank) -> (rank, d_out)`
    so `y = x @ W.T + mlx_scale * ((x @ lora_a) @ lora_b)` matches `(alpha/r) * (x @ A_gguf.T @ B_gguf.T)`
    within `max_abs_diff < 1e-6`.
    """
    merged = merge_gguf_loras_direct_sum(
        gguf_lora_paths, merge_weights=merge_weights, max_rank=max_rank
    )
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    mlx_tensors: dict[str, np.ndarray] = {}
    mapped_modules: list[str] = []
    for mod_key, (a_mat, b_mat) in merged["modules"].items():
        # Transpose GGUF (rank, d_in) -> MLX (d_in, rank) and GGUF (d_out, rank) -> MLX (rank, d_out)
        lora_a_mlx = np.ascontiguousarray(a_mat.T, dtype=np.float32)
        lora_b_mlx = np.ascontiguousarray(b_mat.T, dtype=np.float32)
        mlx_tensors[f"{mod_key}.lora_a"] = lora_a_mlx
        mlx_tensors[f"{mod_key}.lora_b"] = lora_b_mlx
        mapped_modules.append(mod_key)

    adapters_path = out_root / "adapters.safetensors"
    stn.save_file(mlx_tensors, str(adapters_path))

    rank = int(merged["rank"])
    alpha = float(merged["alpha"])
    mlx_scale = float(merged["scale"])
    cfg = {
        "fine_tune_type": "lora",
        "num_layers": -1,
        "rank": rank,
        "alpha": alpha,
        "scale": mlx_scale,
        "lora_parameters": {
            "rank": rank,
            "alpha": alpha,
            "scale": mlx_scale,
            "dropout": 0.0,
        },
        "target_modules": extract_hf_target_modules(mapped_modules),
    }
    cfg_path = out_root / "adapter_config.json"
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    return {
        "adapter_dir": out_root.as_posix(),
        "adapters_path": adapters_path.as_posix(),
        "config_path": cfg_path.as_posix(),
        "rank": rank,
        "alpha": alpha,
        "mlx_scale": mlx_scale,
        "tensor_count": len(mlx_tensors),
        "mapped_modules": sorted(mapped_modules),
        "source_ggufs": merged["source_ggufs"],
        "merge_weights": merged["merge_weights"],
    }


def _encode_messages_for_prefix_cache(
    messages: Sequence[dict[str, Any]],
    tokenizer_fn: Callable[[str], Sequence[int]] | None = None,
) -> tuple[list[int], list[int]]:
    """Produce deterministic per-message concatenated token IDs preserving exact multi-turn prefix invariance."""
    sys_ids: list[int] = []
    all_ids: list[int] = []
    in_leading_sys = True

    for msg in messages:
        role = str(msg.get("role") or "")
        content = str(msg.get("content") or "")
        serialized = json.dumps({"role": role, "content": content}, sort_keys=True, ensure_ascii=False)
        if tokenizer_fn is not None:
            toks = [int(t) for t in tokenizer_fn(serialized)]
        else:
            toks = [0x1F00 + len(role), *(int(b) + 256 for b in serialized.encode("utf-8")), 0x1FFF]
        all_ids.extend(toks)
        if in_leading_sys and role == "system":
            sys_ids.extend(toks)
        else:
            in_leading_sys = False

    return sys_ids, all_ids


def prepare_mlx_request(
    payload: dict[str, Any],
    *,
    cartridge_context: str | None = None,
    prompt_embeds: Any = None,
    cartridge_ids: Sequence[str] | None = None,
    adapter_dir: str | Path | None = None,
    mlx_home: str | Path | None = None,
    prompt_tokens_est: int | None = None,
    tokenizer_fn: Callable[[str], Sequence[int]] | None = None,
    apc_cache: set[str] | None = None,
) -> dict[str, Any]:
    """Prepare a request for the external MLX engine (`NativeMLXEngine` + two-tier `PrefixCacheManager`)."""
    prepared, meta = inject_cartridge_context_first_user(
        payload,
        cartridge_context=cartridge_context,
        prompt_embeds=prompt_embeds,
        cartridge_ids=cartridge_ids,
        apc_cache=apc_cache,
    )

    sys_ids, full_ids = _encode_messages_for_prefix_cache(
        prepared["messages"], tokenizer_fn=tokenizer_fn
    )
    if prompt_tokens_est is None:
        total_chars = sum(len(str(m.get("content") or "")) for m in prepared["messages"])
        est_tokens = max(1, total_chars // 3 + 32)
    else:
        est_tokens = int(prompt_tokens_est)

    model_str = str(prepared.get("model") or "").lower()
    is_qwen4 = "qwen4" in model_str
    if is_qwen4:
        route_tier = "omlx_qwen4_256k"
        sticky_backend = "oMLX"
        engine_name = "oMLX"
        omlx_model_name = MLX_QWEN4_MODEL
        fast_max = MLX_QWEN4_MAX_TOKENS
        overflow_max = MLX_QWEN4_MAX_TOKENS
    else:
        is_fast_path = est_tokens < MLX_FAST_PATH_MAX_TOKENS
        route_tier = "omlx_fast_path" if is_fast_path else "llama_server_gguf_overflow"
        sticky_backend = "oMLX" if is_fast_path else "llama-server"
        engine_name = "NativeMLXEngine" if is_fast_path else "llama-server"
        omlx_model_name = MLX_OMLX_FAST_MODEL
        fast_max = MLX_FAST_PATH_MAX_TOKENS
        overflow_max = MLX_OVERFLOW_MAX_TOKENS

    home_posix = (
        Path(mlx_home).as_posix()
        if mlx_home is not None
        else "integrations/mlx"
    )
    adapter_posix = Path(adapter_dir).as_posix() if adapter_dir is not None else None

    mlx_route: dict[str, Any] = {
        "repo_url": MLX_HOMEPAGE,
        "route_tier": route_tier,
        "sticky_backend": sticky_backend,
        "engine": engine_name,
        "omlx_model": omlx_model_name,
        "fast_path_max_tokens": fast_max,
        "overflow_max_tokens": overflow_max,
        "prompt_tokens_est": est_tokens,
        "server_command": "mlx-server",
        "ctl_command": "mlx-ctl",
        "env": {
            "MLX_HOME": home_posix,
            "MLX_ADAPTER_DIR": adapter_posix,
        },
        "prefix_cache_manager": "PrefixCacheManager",
        "prefix_cache_tiers": ["sys_entries", "turn_entries"],
        "sys_token_ids": sys_ids,
        "prefix_token_ids": full_ids,
        "first_user_idx": meta["first_user_idx"],
        "apc_prefix_hash": meta["apc_prefix_hash"],
        "apc_hit": meta["apc_hit"],
    }
    if is_qwen4:
        mlx_route["qwen4_ple_ssd_offload"] = True
        mlx_route["turboquant_kv_bits"] = 4
    prepared["mlx_route"] = mlx_route
    prepared["plugin_meta"] = {
        "backend": "mlx",
        "first_user_idx": meta["first_user_idx"],
        "apc_prefix_hash": meta["apc_prefix_hash"],
        "apc_hit": meta["apc_hit"],
    }
    return prepared


class MLXBackendPlugin(InferenceBackendPlugin):
    """External opt-in MLX plugin targeting `Svobikl/AppleM5_air_localmodel_optimized_mlx`."""

    name = "mlx"
    is_external_only = True
    repo_url = MLX_HOMEPAGE
    git_url = MLX_REPO_URL
    omlx_fast_model = MLX_OMLX_FAST_MODEL

    def __init__(self) -> None:
        self._apc_prefix_cache: set[str] = set()

    def build_launch_spec(
        self,
        hw_profile: dict[str, Any],
        model_key: str = "inkling-2-mini",
        *,
        mlx_home: str | Path = "integrations/mlx",
        adapter_dir: str | Path | None = None,
        host: str = "127.0.0.1",
        port: int = 8088,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if not isinstance(hw_profile, dict):
            raise BackendPluginError("hw_profile must be a dictionary.")
        os_name = str(hw_profile.get("os") or "").lower()
        isa = str(hw_profile.get("isa_profile") or "").lower()
        if os_name != "darwin" and isa != "arm64_metal":
            raise BackendPluginError(
                f"MLX plugin requires darwin/arm64_metal hardware; got os={os_name!r}, isa={isa!r}."
            )

        home_posix = Path(mlx_home).as_posix()
        adapter_posix = Path(adapter_dir).as_posix() if adapter_dir is not None else None
        is_qwen4 = "qwen4" in str(model_key or "").lower()
        selected_model = MLX_QWEN4_MODEL if is_qwen4 else self.omlx_fast_model
        args = [
            "mlx-server",
            "--model",
            selected_model,
            "--host",
            str(host),
            "--port",
            str(int(port)),
        ]
        if adapter_posix is not None:
            args.extend(["--adapter-path", adapter_posix])

        spec: dict[str, Any] = {
            "backend": self.name,
            "is_external_only": self.is_external_only,
            "experimental": True,
            "opt_in": True,
            "model_key": str(model_key),
            "repo_url": self.git_url,
            "engine": "oMLX" if is_qwen4 else "NativeMLXEngine",
            "omlx_model": selected_model,
            "prefix_cache_tiers": ["sys_entries", "turn_entries"],
            "fast_path_max_tokens": MLX_QWEN4_MAX_TOKENS if is_qwen4 else MLX_FAST_PATH_MAX_TOKENS,
            "overflow_max_tokens": MLX_QWEN4_MAX_TOKENS if is_qwen4 else MLX_OVERFLOW_MAX_TOKENS,
            "overflow_backend": None if is_qwen4 else "llama-server",
            "server_command": "mlx-server",
            "ctl_command": "mlx-ctl",
            "env": {
                "MLX_HOME": home_posix,
                "MLX_ADAPTER_DIR": adapter_posix,
            },
            "args": args,
        }
        if is_qwen4:
            spec["local_model_id"] = MLX_QWEN4_LOCAL_MODEL_ID
            spec["context_length"] = MLX_QWEN4_MAX_TOKENS
            spec["qwen4_ple_ssd_offload"] = True
            spec["turboquant_kv_bits"] = 4
        return spec

    def convert_gguf_lora_to_mlx_safetensors(
        self,
        gguf_lora_paths: str | Path | Sequence[str | Path],
        out_dir: str | Path,
        *,
        merge_weights: Sequence[float] | None = None,
        max_rank: int | None = None,
    ) -> dict[str, Any]:
        return convert_gguf_lora_to_mlx_safetensors(
            gguf_lora_paths,
            out_dir,
            merge_weights=merge_weights,
            max_rank=max_rank,
        )

    def prepare_request(
        self,
        payload: dict[str, Any],
        **kwargs: Any,
    ) -> dict[str, Any]:
        return prepare_mlx_request(
            payload,
            apc_cache=self._apc_prefix_cache,
            **kwargs,
        )


__all__ = [
    "MLXBackendPlugin",
    "MLX_FAST_PATH_MAX_TOKENS",
    "MLX_HOMEPAGE",
    "MLX_OMLX_FAST_MODEL",
    "MLX_OVERFLOW_MAX_TOKENS",
    "MLX_QWEN4_LOCAL_MODEL_ID",
    "MLX_QWEN4_MAX_TOKENS",
    "MLX_QWEN4_MODEL",
    "MLX_REPO_URL",
    "convert_gguf_lora_to_mlx_safetensors",
    "prepare_mlx_request",
]
