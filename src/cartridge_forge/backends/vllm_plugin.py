"""External vLLM V1 backend plugin (SM86 awq_marlin, LoRARequest, Direct-Sum PEFT export, prompt_embeds E_cart)."""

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
from cartridge_forge.installer import InstallerError, resolve_vllm_launch_spec


class VLLMBackendPlugin(InferenceBackendPlugin):
    """External plugin adapter for vLLM V1 (`LoRARequest`, `prompt_embeds`, `awq_marlin`)."""

    name = "vllm"
    is_external_only = True

    def __init__(self) -> None:
        self._apc_prefix_cache: set[str] = set()

    def build_launch_spec(
        self,
        hw_profile: dict[str, Any],
        model_key: str = "qwen3.8-27b",
        *,
        quantization: str | None = None,
        gguf_quant: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        try:
            spec = resolve_vllm_launch_spec(
                hw_profile,
                model_key,
                quantization=quantization,
                gguf_quant=gguf_quant,
            )
        except InstallerError as exc:
            raise BackendPluginError(str(exc)) from exc
        return {
            "backend": self.name,
            "is_external_only": self.is_external_only,
            **spec,
        }

    @staticmethod
    def build_lora_request(
        lora_name: str,
        lora_int_id: int,
        lora_path: str | Path,
    ) -> dict[str, Any]:
        """Construct a vLLM `LoRARequest`-compatible descriptor."""
        clean_name = str(lora_name or "").strip()
        if not clean_name:
            raise BackendPluginError("lora_name must be a non-empty string.")
        int_id = int(lora_int_id)
        if int_id < 1:
            raise BackendPluginError(f"lora_int_id must be >= 1, got {int_id}.")
        posix_path = Path(lora_path).as_posix()
        return {
            "lora_name": clean_name,
            "lora_int_id": int_id,
            "lora_path": posix_path,
            "lora_local_path": posix_path,
        }

    @staticmethod
    def compose_direct_sum_peft_safetensors(
        gguf_lora_paths: str | Path | Sequence[str | Path],
        out_dir: str | Path,
        *,
        merge_weights: Sequence[float] | None = None,
        max_rank: int = 48,
        base_model_prefix: str = "base_model.model.",
    ) -> dict[str, Any]:
        """Compose GGUF LoRAs via Direct-Sum and export HF PEFT `adapter_model.safetensors` for vLLM."""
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
            "source_ggufs": merged["source_ggufs"],
        }

    def prepare_request(
        self,
        payload: dict[str, Any],
        *,
        lora_request: dict[str, Any] | None = None,
        prompt_embeds: Any = None,
        cartridge_ids: Sequence[str] | None = None,
        cartridge_context: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        prepared, meta = inject_cartridge_context_first_user(
            payload,
            cartridge_context=cartridge_context,
            prompt_embeds=prompt_embeds,
            cartridge_ids=cartridge_ids,
            apc_cache=self._apc_prefix_cache,
        )
        if meta["encoded_prompt_embeds"] is not None:
            prepared["prompt_embeds"] = meta["encoded_prompt_embeds"]
        if lora_request is not None:
            extra_body = dict(prepared.get("extra_body") or {})
            extra_body["lora_request"] = dict(lora_request)
            prepared["extra_body"] = extra_body
        prepared["plugin_meta"] = {
            "backend": self.name,
            "first_user_idx": meta["first_user_idx"],
            "apc_prefix_hash": meta["apc_prefix_hash"],
            "apc_hit": meta["apc_hit"],
        }
        return prepared


__all__ = ["VLLMBackendPlugin"]
