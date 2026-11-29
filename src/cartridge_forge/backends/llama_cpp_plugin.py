"""External llama.cpp backend plugin (zero vendoring, --lora-scaled :0.0, /lora-adapters, APC prefix)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Sequence

from cartridge_forge.backends.base import (
    BackendPluginError,
    InferenceBackendPlugin,
    inject_cartridge_context_first_user,
)
from cartridge_forge.inkling_tool_cure import InklingCureError, normalize_inkling_request
from cartridge_forge.installer import (
    LLAMA_CPP_COMMIT,
    LLAMA_CPP_REPO_URL,
    InstallerError,
    resolve_llama_cmake_flags,
)


def _norm_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.strip().lower()).strip("-")


class LlamaCppBackendPlugin(InferenceBackendPlugin):
    """External plugin adapter for upstream ggml-org/llama.cpp (`llama-server`)."""

    name = "llama.cpp"
    is_external_only = True
    external_repo_url = LLAMA_CPP_REPO_URL
    pinned_commit = LLAMA_CPP_COMMIT

    def __init__(self) -> None:
        self._apc_prefix_cache: set[str] = set()

    def build_launch_spec(
        self,
        hw_profile: dict[str, Any],
        model_key: str = "qwen3.8-27b",
        *,
        model_path: str | Path = "model.gguf",
        lora_paths: Sequence[str | Path] = (),
        chat_template_file: str | Path | None = None,
        host: str = "127.0.0.1",
        port: int = 8080,
        ctx_size: int = 8192,
        n_gpu_layers: int | None = None,
        threads: int | None = None,
        binary_path: str | Path = "llama-server",
        **kwargs: Any,
    ) -> dict[str, Any]:
        try:
            cmake_flags = resolve_llama_cmake_flags(hw_profile)
        except InstallerError as exc:
            raise BackendPluginError(str(exc)) from exc

        eff_ngl = (
            int(n_gpu_layers)
            if n_gpu_layers is not None
            else int(hw_profile.get("llama_ngl", 0))
        )
        eff_threads = (
            int(threads)
            if threads is not None
            else int(hw_profile.get("recommended_threads", 6))
        )
        model_posix = Path(model_path).as_posix()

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
            "-ngl",
            str(eff_ngl),
            "-t",
            str(eff_threads),
        ]

        lora_scaled_args: list[str] = []
        for lp in lora_paths:
            scaled = f"{Path(lp).as_posix()}:0.0"
            lora_scaled_args.append(scaled)
        if lora_scaled_args:
            args.extend(["--lora-scaled", ",".join(lora_scaled_args)])

        tpl_posix: str | None = None
        if chat_template_file is not None:
            tpl_posix = Path(chat_template_file).as_posix()
            args.extend(["--jinja", "--chat-template-file", tpl_posix])

        return {
            "backend": self.name,
            "is_external_only": self.is_external_only,
            "model_key": str(model_key),
            "external_repo_url": self.external_repo_url,
            "pinned_commit": self.pinned_commit,
            "cmake_flags": cmake_flags,
            "ngl": eff_ngl,
            "threads": eff_threads,
            "lora_scaled_args": lora_scaled_args,
            "chat_template_file": tpl_posix,
            "args": args,
        }

    def build_lora_scale_payload(
        self,
        mounted_adapters: Sequence[dict[str, Any]],
        selected_loras: Sequence[str],
        *,
        default_scale: float = 0.25,
        super_mini_scale: float | None = None,
        max_k: int = 3,
    ) -> dict[str, Any]:
        """Build `POST /lora-adapters` scale payload activating top-k specialists + super-mini backbone."""
        if not mounted_adapters:
            return {"endpoint": "/lora-adapters", "method": "POST", "updates": [], "active": []}

        selected_norm = {_norm_key(lid): str(lid) for lid in selected_loras if str(lid).strip()}
        matched_by_id: dict[int, str] = {}
        parsed: list[tuple[int, str]] = []
        for item in mounted_adapters:
            if not isinstance(item, dict) or "id" not in item:
                continue
            idx = int(item["id"])
            raw_label = str(item.get("name") or Path(str(item.get("path", ""))).stem or idx)
            norm = _norm_key(raw_label)
            parsed.append((idx, norm))
            if len(matched_by_id) < max_k:
                for s_norm, s_orig in selected_norm.items():
                    if s_norm and (s_norm == norm or s_norm in norm or norm in s_norm):
                        matched_by_id[idx] = s_orig
                        break

        n_active = len(matched_by_id)
        per_adapter_scale = (
            float(default_scale) / float(n_active**0.5) if n_active > 1 else float(default_scale)
        )

        updates: list[dict[str, Any]] = []
        active: list[dict[str, Any]] = []
        for idx, norm in parsed:
            if idx in matched_by_id:
                scale = round(per_adapter_scale, 4)
                label = matched_by_id[idx]
            elif "super-mini" in norm:
                sm_val = (
                    float(super_mini_scale)
                    if super_mini_scale is not None
                    else float(default_scale) * (0.4 if n_active > 0 else 0.8)
                )
                scale = round(sm_val, 4)
                label = norm
            else:
                scale = 0.0
                label = ""
            updates.append({"id": idx, "scale": scale})
            if scale > 0.0:
                active.append({"id": idx, "lora_id": label, "scale": scale})

        return {
            "endpoint": "/lora-adapters",
            "method": "POST",
            "updates": updates,
            "active": active,
        }

    def prepare_request(
        self,
        payload: dict[str, Any],
        *,
        cartridge_context: str | None = None,
        prompt_embeds: Any = None,
        cartridge_ids: Sequence[str] | None = None,
        apply_inkling_cure: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        work_payload = payload
        if apply_inkling_cure:
            try:
                work_payload = normalize_inkling_request(payload)
            except InklingCureError as exc:
                raise BackendPluginError(str(exc)) from exc

        prepared, meta = inject_cartridge_context_first_user(
            work_payload,
            cartridge_context=cartridge_context,
            prompt_embeds=prompt_embeds,
            cartridge_ids=cartridge_ids,
            apc_cache=self._apc_prefix_cache,
        )
        prepared["plugin_meta"] = {
            "backend": self.name,
            **meta,
        }
        return prepared


__all__ = ["LlamaCppBackendPlugin"]
