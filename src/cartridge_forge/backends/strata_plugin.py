"""External Strata backend plugin (OpenAI-compatible /v1/chat/completions & /health, optional runtime LoRA)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from cartridge_forge.backends.base import (
    BackendPluginError,
    InferenceBackendPlugin,
    inject_cartridge_context_first_user,
)

STRATA_REPO_URL = "https://github.com/Niko1221/Strata.git"


class StrataBackendPlugin(InferenceBackendPlugin):
    """External plugin adapter for Niko1221/Strata OpenAI-compatible inference server."""

    name = "strata"
    is_external_only = True
    external_repo_url = STRATA_REPO_URL

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:8080",
        supports_runtime_lora: bool = True,
        lora_endpoint: str = "/lora-adapters",
    ) -> None:
        clean_url = str(base_url or "").strip().rstrip("/")
        if not clean_url or not (
            clean_url.startswith("http://") or clean_url.startswith("https://")
        ):
            raise BackendPluginError(
                f"Strata base_url must be an http(s) URL, got {base_url!r}."
            )
        self.base_url = clean_url
        self.supports_runtime_lora = bool(supports_runtime_lora)
        ep = str(lora_endpoint or "/lora-adapters").strip()
        self.lora_endpoint = ep if ep.startswith("/") else f"/{ep}"
        self._apc_prefix_cache: set[str] = set()

    @property
    def chat_url(self) -> str:
        return f"{self.base_url}/v1/chat/completions"

    @property
    def health_url(self) -> str:
        return f"{self.base_url}/health"

    @property
    def models_url(self) -> str:
        return f"{self.base_url}/v1/models"

    def capabilities(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "is_external_only": self.is_external_only,
            "base_url": self.base_url,
            "chat_url": self.chat_url,
            "health_url": self.health_url,
            "models_url": self.models_url,
            "openai_compatible": True,
            "supports_runtime_lora": self.supports_runtime_lora,
            "lora_endpoint": self.lora_endpoint if self.supports_runtime_lora else None,
        }

    def set_lora_adapters(
        self,
        adapters: Sequence[dict[str, Any]] | None = None,
        *,
        raise_on_unsupported: bool = False,
        strict: bool = False,
    ) -> dict[str, Any]:
        """Apply or safely no-op runtime LoRA adapter updates depending on `supports_runtime_lora`."""
        if not self.supports_runtime_lora:
            if raise_on_unsupported or strict:
                raise BackendPluginError(
                    "Strata backend does not support runtime /lora-adapters scaling "
                    "(supports_runtime_lora=False)."
                )
            return {
                "applied": False,
                "skipped": True,
                "reason": "supports_runtime_lora_false",
                "supports_runtime_lora": False,
                "endpoint": None,
                "updates": [],
            }

        updates: list[dict[str, Any]] = []
        for idx, item in enumerate(adapters or ()):
            if not isinstance(item, dict):
                raise BackendPluginError(f"Adapter entry at index {idx} must be a dict.")
            if "id" not in item:
                raise BackendPluginError(
                    f"Adapter entry at index {idx} missing required 'id' field."
                )
            updates.append(
                {
                    "id": int(item["id"]),
                    "scale": float(item.get("scale", 0.0)),
                }
            )
        return {
            "applied": True,
            "skipped": False,
            "reason": "ok",
            "supports_runtime_lora": True,
            "endpoint": f"{self.base_url}{self.lora_endpoint}",
            "method": "POST",
            "updates": updates,
        }

    def build_launch_spec(
        self,
        hw_profile: dict[str, Any],
        model_key: str = "qwen4-35b-a3b",
        *,
        model_path: str | Path = "model.gguf",
        lora_paths: Sequence[str | Path] = (),
        host: str = "127.0.0.1",
        port: int = 8080,
        ctx_size: int = 8192,
        binary_path: str | Path = "strata",
        **kwargs: Any,
    ) -> dict[str, Any]:
        if not isinstance(hw_profile, dict):
            raise BackendPluginError("hw_profile must be a dictionary.")
        gpu = hw_profile.get("gpu") if isinstance(hw_profile.get("gpu"), dict) else {}
        cc = str(gpu.get("compute_capability") or "").upper()
        quant = str(kwargs.get("quantization") or "").strip().lower()
        if (cc == "SM86" or "86" in cc) and ("fp8" in quant or "nvfp4" in quant):
            raise BackendPluginError(
                f"Quantization {quant!r} is forbidden on Ampere SM86 in Strata."
            )

        model_posix = Path(model_path).as_posix()
        base_url = f"http://{host}:{int(port)}"
        args: list[str] = [
            str(binary_path),
            "-m",
            model_posix,
            "--host",
            str(host),
            "--port",
            str(int(port)),
            "-c",
            str(int(ctx_size)),
        ]
        lora_args: list[str] = []
        if self.supports_runtime_lora and lora_paths:
            scaled_items: list[str] = []
            for lp in lora_paths:
                lp_posix = Path(lp).as_posix()
                lora_args.append(lp_posix)
                scaled_items.append(f"{lp_posix}:0.0")
            args.extend(["--lora-scaled", ",".join(scaled_items)])

        return {
            "backend": self.name,
            "is_external_only": self.is_external_only,
            "model_key": str(model_key),
            "external_repo_url": self.external_repo_url,
            "base_url": base_url,
            "chat_url": f"{base_url}/v1/chat/completions",
            "health_url": f"{base_url}/health",
            "supports_runtime_lora": self.supports_runtime_lora,
            "lora_args": lora_args,
            "args": args,
        }

    def prepare_request(
        self,
        payload: dict[str, Any],
        *,
        cartridge_context: str | None = None,
        prompt_embeds: Any = None,
        cartridge_ids: Sequence[str] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        prepared, meta = inject_cartridge_context_first_user(
            payload,
            cartridge_context=cartridge_context,
            prompt_embeds=prompt_embeds,
            cartridge_ids=cartridge_ids,
            apc_cache=self._apc_prefix_cache,
        )
        prepared["plugin_meta"] = {
            "backend": self.name,
            "supports_runtime_lora": self.supports_runtime_lora,
            **meta,
        }
        return prepared


def evaluate_ad38_winner_gate(
    *,
    llama_decode_tps: float,
    strata_decode_tps: float,
    strata_vram_peak_mib: int,
    lora_parity_verified: bool,
    min_gain_pct: float = 10.0,
    max_vram_mib: int = 19550,
) -> dict[str, Any]:
    """Evaluate AD-38 winner selection gate between tuned llama.cpp and compiled Strata (fail-closed)."""
    if llama_decode_tps <= 0.0:
        raise BackendPluginError("llama_decode_tps must be positive.")
    gain_pct = round(((float(strata_decode_tps) - float(llama_decode_tps)) / float(llama_decode_tps)) * 100.0, 2)
    if int(strata_vram_peak_mib) > int(max_vram_mib):
        return {
            "winner_engine": "llama-cpp",
            "gain_pct": gain_pct,
            "fallback_triggered": True,
            "reason": "strata_vram_exceeded_ceiling",
        }
    if gain_pct < float(min_gain_pct):
        return {
            "winner_engine": "llama-cpp",
            "gain_pct": gain_pct,
            "fallback_triggered": False,
            "reason": "gain_below_threshold",
        }
    if not bool(lora_parity_verified):
        return {
            "winner_engine": "llama-cpp",
            "gain_pct": gain_pct,
            "fallback_triggered": True,
            "reason": "missing_lora_parity",
        }
    return {
        "winner_engine": "strata",
        "gain_pct": gain_pct,
        "fallback_triggered": False,
        "reason": "strata_won_ad38_with_lora_parity",
    }


__all__ = ["STRATA_REPO_URL", "StrataBackendPlugin", "evaluate_ad38_winner_gate"]
