"""External TensorRT-LLM backend plugin (PEFT safetensors export, PeftCacheManager task-UID, kv_cache_reuse=True)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import safetensors.numpy as stn

from cartridge_forge.backends.base import (
    BackendPluginError,
    InferenceBackendPlugin,
    extract_hf_target_modules,
    inject_cartridge_context_first_user,
    merge_gguf_loras_direct_sum,
)
from cartridge_forge.installer import load_hardware_profiles_config


class TensorRTLLMBackendPlugin(InferenceBackendPlugin):
    """External plugin adapter for NVIDIA TensorRT-LLM (`PeftCacheManager`, `kv_cache_reuse=True`)."""

    name = "tensorrt-llm"
    is_external_only = True

    def __init__(self) -> None:
        self._apc_prefix_cache: set[str] = set()

    def build_launch_spec(
        self,
        hw_profile: dict[str, Any],
        model_key: str = "qwen3.8-27b",
        *,
        quantization: str | None = None,
        max_lora_rank: int = 48,
        peft_cache_host_mb: int = 4096,
        peft_cache_device_mb: int = 512,
        kv_cache_reuse: bool = True,
        host: str = "127.0.0.1",
        port: int = 8000,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if not isinstance(hw_profile, dict):
            raise BackendPluginError("hw_profile must be a dictionary.")
        gpu = hw_profile.get("gpu") if isinstance(hw_profile.get("gpu"), dict) else {}
        vram_gb = float(gpu.get("vram_gb", 0.0) or 0.0)
        if not hw_profile.get("vllm_ready") or vram_gb < 16.0:
            raise BackendPluginError(
                f"TensorRT-LLM plugin requires >= 16GB CUDA GPU readiness; got vram_gb={vram_gb:.1f}."
            )

        cfg = load_hardware_profiles_config()
        upstream = cfg.get("upstream_models", {})
        canon = str(model_key or "").strip().lower()
        if canon not in upstream:
            raise BackendPluginError(f"Unsupported model_key for TensorRT-LLM: {model_key!r}")
        model_cfg = upstream[canon]
        eff_quant = str(quantization or model_cfg.get("vllm_quantization") or "awq_marlin").strip().lower()
        cc = str(gpu.get("compute_capability") or "").upper()
        if (cc == "SM86" or "86" in cc) and ("fp8" in eff_quant or "nvfp4" in eff_quant):
            raise BackendPluginError(
                f"Quantization {eff_quant!r} is forbidden on Ampere SM86 in TensorRT-LLM."
            )

        repo_id = str(model_cfg.get("vllm_repo_id") or model_cfg["repo_id"])
        return {
            "backend": self.name,
            "is_external_only": self.is_external_only,
            "model_key": canon,
            "repo_id": repo_id,
            "quantization": eff_quant,
            "kv_cache_reuse": bool(kv_cache_reuse),
            "kv_cache_config": {
                "enable_block_reuse": bool(kv_cache_reuse),
            },
            "peft_cache_manager": {
                "enabled": True,
                "max_lora_size": int(max_lora_rank),
                "host_cache_size": int(peft_cache_host_mb) * 1024 * 1024,
                "device_cache_size": int(peft_cache_device_mb) * 1024 * 1024,
                "lora_ckpt_source": "hf",
            },
            "endpoint": f"http://{host}:{int(port)}",
        }

    @staticmethod
    def convert_gguf_lora_to_peft_safetensors(
        gguf_lora_paths: str | Path | Sequence[str | Path],
        out_dir: str | Path,
        *,
        merge_weights: Sequence[float] | None = None,
        max_rank: int = 48,
        base_model_prefix: str = "base_model.model.",
    ) -> dict[str, Any]:
        """Convert 1+ GGUF LoRAs (Direct-Sum when multiple) into HF/TRT-LLM PEFT safetensors with exact parity."""
        merged = merge_gguf_loras_direct_sum(
            gguf_lora_paths, merge_weights=merge_weights, max_rank=max_rank
        )
        out_root = Path(out_dir)
        out_root.mkdir(parents=True, exist_ok=True)

        tensors: dict[str, Any] = {}
        for mod_key, (a_mat, b_mat) in merged["modules"].items():
            tensors[f"{base_model_prefix}{mod_key}.lora_A.weight"] = a_mat
            tensors[f"{base_model_prefix}{mod_key}.lora_B.weight"] = b_mat

        st_path = out_root / "adapter_model.safetensors"
        stn.save_file(tensors, str(st_path))

        cfg = {
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "r": int(merged["rank"]),
            "lora_alpha": float(merged["alpha"]),
            "lora_dropout": 0.0,
            "bias": "none",
            "target_modules": extract_hf_target_modules(list(merged["modules"].keys())),
        }
        cfg_path = out_root / "adapter_config.json"
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

        return {
            "adapter_dir": out_root.as_posix(),
            "safetensors_path": st_path.as_posix(),
            "config_path": cfg_path.as_posix(),
            "rank": int(merged["rank"]),
            "lora_alpha": float(merged["alpha"]),
            "scale": float(merged["scale"]),
            "tensor_count": len(tensors),
            "target_modules": cfg["target_modules"],
            "source_ggufs": merged["source_ggufs"],
            "merge_weights": merged["merge_weights"],
        }

    def prepare_request(
        self,
        payload: dict[str, Any],
        *,
        task_uid: int | None = None,
        lora_dir: str | Path | None = None,
        cartridge_context: str | None = None,
        prompt_embeds: Any = None,
        cartridge_ids: Sequence[str] | None = None,
        kv_cache_reuse: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        prepared, meta = inject_cartridge_context_first_user(
            payload,
            cartridge_context=cartridge_context,
            prompt_embeds=prompt_embeds,
            cartridge_ids=cartridge_ids,
            apc_cache=self._apc_prefix_cache,
        )
        prepared["kv_cache_reuse"] = bool(kv_cache_reuse)
        if task_uid is not None or lora_dir is not None:
            if task_uid is None or int(task_uid) < 0:
                raise BackendPluginError(f"task_uid must be a non-negative integer, got {task_uid!r}.")
            if lora_dir is None:
                raise BackendPluginError("lora_dir is required when task_uid is supplied.")
            prepared["lora_config"] = {
                "lora_task_id": int(task_uid),
                "lora_dir": Path(lora_dir).as_posix(),
                "lora_ckpt_source": "hf",
            }
        prepared["plugin_meta"] = {
            "backend": self.name,
            "first_user_idx": meta["first_user_idx"],
            "apc_prefix_hash": meta["apc_prefix_hash"],
            "apc_hit": meta["apc_hit"],
        }
        return prepared


__all__ = ["TensorRTLLMBackendPlugin"]
