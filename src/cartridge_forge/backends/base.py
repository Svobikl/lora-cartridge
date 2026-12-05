"""Shared base contract, GGUF LoRA Direct-Sum reader/merger, and APC prefix helpers for external backend plugins."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from cartridge_forge.cartridge_spec import _float32_to_bf16_uint16
from cartridge_forge.gguf_lora_trainer import GGUFLoRATrainerError, GGUFReader

_BLK_PROJ_RE = re.compile(
    r"^blk\.(\d+)\.(attn_q|attn_k|attn_v|attn_output|ffn_gate|ffn_up|ffn_down|ffn_gate_shexp|ffn_up_shexp|ffn_down_shexp)(?:\.weight)?$"
)
_HF_LAYER_RE = re.compile(
    r"^(?:base_model\.model\.)?(model\.layers\.(\d+)\.(?:self_attn\.(?:q|k|v|o)_proj|mlp\.(?:shared_expert\.)?(?:gate|up|down)_proj))(?:\.weight)?$"
)

_GGUF_TO_HF_SUBMODULE: dict[str, str] = {
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
    "ffn_gate_shexp": "mlp.shared_expert.gate_proj",
    "ffn_up_shexp": "mlp.shared_expert.up_proj",
    "ffn_down_shexp": "mlp.shared_expert.down_proj",
}

_HF_SUBMODULE_SHORT: dict[str, str] = {
    "self_attn.q_proj": "q_proj",
    "self_attn.k_proj": "k_proj",
    "self_attn.v_proj": "v_proj",
    "self_attn.o_proj": "o_proj",
    "mlp.gate_proj": "gate_proj",
    "mlp.up_proj": "up_proj",
    "mlp.down_proj": "down_proj",
    "mlp.shared_expert.gate_proj": "gate_proj",
    "mlp.shared_expert.up_proj": "up_proj",
    "mlp.shared_expert.down_proj": "down_proj",
}


class BackendPluginError(Exception):
    """Raised when an external inference backend plugin configuration, conversion, or request fails."""


def gguf_tensor_base_to_hf_module(base_name: str) -> str:
    """Map GGUF tensor names (`blk.<i>.attn_{q,k,v,output}.weight`, `ffn_{gate,up,down}.weight`) to HF/MLX module keys."""
    cleaned = str(base_name or "").strip()
    if not cleaned:
        raise BackendPluginError("GGUF tensor base name must be a non-empty string.")

    m_blk = _BLK_PROJ_RE.match(cleaned)
    if m_blk is not None:
        layer_idx = int(m_blk.group(1))
        proj = m_blk.group(2)
        return f"model.layers.{layer_idx}.{_GGUF_TO_HF_SUBMODULE[proj]}"

    m_hf = _HF_LAYER_RE.match(cleaned)
    if m_hf is not None:
        return m_hf.group(1)

    raise BackendPluginError(
        f"Unsupported GGUF LoRA tensor name for HF/MLX projection mapping: {base_name!r}"
    )


def extract_hf_target_modules(module_keys: Sequence[str]) -> list[str]:
    """Extract sorted unique short projection names (e.g. `q_proj`, `down_proj`) from mapped HF module keys."""
    found: set[str] = set()
    for mod in module_keys:
        for suffix, short in _HF_SUBMODULE_SHORT.items():
            if mod.endswith(suffix):
                found.add(short)
                break
        else:
            found.add(mod.rsplit(".", 1)[-1])
    return sorted(found)


def read_gguf_lora_pairs(
    gguf_path: str | Path,
) -> tuple[float, dict[str, tuple[np.ndarray, np.ndarray]], dict[str, Any]]:
    """Read a GGUF v3 LoRA file via GGUFReader and return (alpha, {hf_module: (A, B)}, metadata)."""
    path = Path(gguf_path)
    try:
        with GGUFReader(path) as reader:
            raw_pairs: dict[str, dict[str, np.ndarray]] = {}
            for t_name in reader.tensors:
                if t_name.endswith(".lora_a"):
                    base_name = t_name[:-7]
                    kind = "a"
                elif t_name.endswith(".lora_b"):
                    base_name = t_name[:-7]
                    kind = "b"
                else:
                    continue
                arr = reader.read_or_project_tensor_f32(t_name)
                raw_pairs.setdefault(base_name, {})[kind] = arr

            if not raw_pairs:
                raise BackendPluginError(
                    f"No '.lora_a'/'.lora_b' tensors found in GGUF adapter '{path.as_posix()}'."
                )

            mapped: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            first_rank: int | None = None
            for base_name, parts in raw_pairs.items():
                if "a" not in parts or "b" not in parts:
                    raise BackendPluginError(
                        f"Incomplete LoRA pair for '{base_name}' in '{path.as_posix()}'."
                    )
                a_arr = np.ascontiguousarray(parts["a"], dtype=np.float32)
                b_arr = np.ascontiguousarray(parts["b"], dtype=np.float32)
                if a_arr.ndim != 2 or b_arr.ndim != 2:
                    raise BackendPluginError(
                        f"LoRA tensors for '{base_name}' must be 2D; got A={a_arr.shape}, B={b_arr.shape}."
                    )
                r_a, d_in = a_arr.shape
                d_out, r_b = b_arr.shape
                if r_a < 1 or r_a != r_b or d_in < 1 or d_out < 1:
                    raise BackendPluginError(
                        f"Invalid LoRA shapes for '{base_name}' in '{path.as_posix()}': A={a_arr.shape}, B={b_arr.shape}."
                    )
                if not (np.all(np.isfinite(a_arr)) and np.all(np.isfinite(b_arr))):
                    raise BackendPluginError(
                        f"Non-finite weights detected in '{base_name}' of '{path.as_posix()}'."
                    )
                if first_rank is None:
                    first_rank = int(r_a)
                hf_mod = gguf_tensor_base_to_hf_module(base_name)
                mapped[hf_mod] = (a_arr, b_arr)

            raw_alpha = reader.metadata.get("adapter.lora.alpha")
            if raw_alpha is None:
                alpha = float(first_rank or 1)
            else:
                alpha = float(raw_alpha)
            if not math.isfinite(alpha) or alpha <= 0.0:
                raise BackendPluginError(
                    f"Invalid adapter.lora.alpha={alpha!r} in '{path.as_posix()}'."
                )

            meta = {
                "path": path.as_posix(),
                "architecture": reader.architecture,
                "alpha": alpha,
                "tensor_count": len(mapped) * 2,
            }
            return alpha, mapped, meta
    except GGUFLoRATrainerError as exc:
        raise BackendPluginError(f"Failed reading GGUF LoRA '{path.as_posix()}': {exc}") from exc


def normalize_gguf_paths(gguf_lora_paths: str | Path | Sequence[str | Path]) -> list[Path]:
    """Normalize a single path or sequence of paths into validated Path objects."""
    if isinstance(gguf_lora_paths, (str, Path)):
        paths = [Path(gguf_lora_paths)]
    elif isinstance(gguf_lora_paths, Sequence):
        paths = [Path(p) for p in gguf_lora_paths]
    else:
        raise BackendPluginError("gguf_lora_paths must be a path or sequence of paths.")
    if not paths:
        raise BackendPluginError("gguf_lora_paths must not be empty.")
    return paths


def merge_gguf_loras_direct_sum(
    gguf_lora_paths: str | Path | Sequence[str | Path],
    merge_weights: Sequence[float] | None = None,
    *,
    max_rank: int | None = None,
) -> dict[str, Any]:
    """Compose 1 or more GGUF LoRAs via exact block-diagonal Direct-Sum with zero numerical drift."""
    paths = normalize_gguf_paths(gguf_lora_paths)
    if merge_weights is None:
        weights = [1.0] * len(paths)
    else:
        weights = [float(w) for w in merge_weights]
        if len(weights) != len(paths):
            raise BackendPluginError(
                f"merge_weights length {len(weights)} does not match adapter count {len(paths)}."
            )
    for idx, w in enumerate(weights):
        if not math.isfinite(w):
            raise BackendPluginError(f"Non-finite merge_weights[{idx}]={w!r}.")

    parsed = [read_gguf_lora_pairs(p) for p in paths]

    # Single unweighted adapter preserves exact original alpha and rank without rescaling
    if len(parsed) == 1 and abs(weights[0] - 1.0) < 1e-12:
        alpha_0, pairs_0, _ = parsed[0]
        first_pair = next(iter(pairs_0.values()))
        r_0 = int(first_pair[0].shape[0])
        return {
            "rank": r_0,
            "alpha": float(alpha_0),
            "scale": float(alpha_0) / float(r_0),
            "modules": {mod: (a.copy(), b.copy()) for mod, (a, b) in pairs_0.items()},
            "source_ggufs": [p.as_posix() for p in paths],
            "merge_weights": weights,
        }

    # Multi-adapter or weighted Direct-Sum across union of all mapped modules
    all_modules = sorted({mod for _, pairs, _ in parsed for mod in pairs})
    adapter_ranks: list[int] = []
    for alpha_i, pairs_i, meta_i in parsed:
        ranks_i = {int(a.shape[0]) for a, _ in pairs_i.values()}
        if len(ranks_i) != 1:
            raise BackendPluginError(
                f"Heterogeneous per-layer ranks {sorted(ranks_i)} in '{meta_i['path']}' cannot be merged uniformly."
            )
        adapter_ranks.append(next(iter(ranks_i)))

    total_rank = sum(adapter_ranks)
    if max_rank is not None and total_rank > int(max_rank):
        raise BackendPluginError(
            f"Direct-Sum total rank {total_rank} exceeds max_rank={max_rank}."
        )

    alpha_out = float(total_rank)
    scale_out = alpha_out / float(total_rank)  # == 1.0

    merged_modules: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for mod in all_modules:
        expected_shape: tuple[int, int] | None = None
        for _, pairs_i, _ in parsed:
            if mod in pairs_i:
                a_i, b_i = pairs_i[mod]
                d_in = int(a_i.shape[1])
                d_out = int(b_i.shape[0])
                if expected_shape is None:
                    expected_shape = (d_in, d_out)
                elif expected_shape != (d_in, d_out):
                    raise BackendPluginError(
                        f"Dimension mismatch for module '{mod}': expected (d_in={expected_shape[0]}, d_out={expected_shape[1]}), got ({d_in}, {d_out})."
                    )
        assert expected_shape is not None
        d_in, d_out = expected_shape

        a_blocks: list[np.ndarray] = []
        b_blocks: list[np.ndarray] = []
        for (alpha_i, pairs_i, _), r_i, w_i in zip(parsed, adapter_ranks, weights):
            if mod in pairs_i:
                a_i, b_i = pairs_i[mod]
                s_i = float(w_i) * (float(alpha_i) / float(r_i)) / float(scale_out)
                a_blocks.append(a_i)
                b_blocks.append((b_i.astype(np.float64) * s_i).astype(np.float32))
            else:
                a_blocks.append(np.zeros((r_i, d_in), dtype=np.float32))
                b_blocks.append(np.zeros((d_out, r_i), dtype=np.float32))

        merged_modules[mod] = (
            np.ascontiguousarray(np.vstack(a_blocks), dtype=np.float32),
            np.ascontiguousarray(np.hstack(b_blocks), dtype=np.float32),
        )

    return {
        "rank": int(total_rank),
        "alpha": alpha_out,
        "scale": scale_out,
        "modules": merged_modules,
        "source_ggufs": [p.as_posix() for p in paths],
        "merge_weights": weights,
    }


def encode_prompt_embeds(
    prompt_embeds: np.ndarray | dict[str, Any],
    *,
    cartridge_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Normalize E_cart tensor or serialized embed dict into bfloat16 payload format."""
    if isinstance(prompt_embeds, dict):
        out = copy.deepcopy(prompt_embeds)
        if cartridge_ids is not None:
            out["cartridge_ids"] = list(cartridge_ids)
        return out

    arr = np.asarray(prompt_embeds)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise BackendPluginError(
            f"prompt_embeds must be a non-empty 2D array, got shape {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise BackendPluginError("prompt_embeds contains NaN or Inf values.")
    bf16 = arr if arr.dtype == np.uint16 else _float32_to_bf16_uint16(arr.astype(np.float32))
    raw_bytes = bf16.tobytes()
    import base64

    return {
        "cartridge_ids": list(cartridge_ids or []),
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "shape": [int(arr.shape[0]), int(arr.shape[1])],
        "dtype": "bfloat16",
        "data_b64": base64.b64encode(raw_bytes).decode("ascii"),
    }


def inject_cartridge_context_first_user(
    payload: dict[str, Any],
    *,
    cartridge_context: str | None = None,
    prompt_embeds: np.ndarray | dict[str, Any] | None = None,
    cartridge_ids: Sequence[str] | None = None,
    apc_cache: set[str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Deterministically inject `[Cartridge Context]` and/or `prompt_embeds` at `messages[first_user_idx]`."""
    if not isinstance(payload, dict):
        raise BackendPluginError("Request payload must be a dictionary.")
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        raise BackendPluginError("Request payload must contain a non-empty 'messages' list.")

    prepared = copy.deepcopy(payload)
    first_user_idx: int | None = None
    for idx, msg in enumerate(prepared["messages"]):
        if isinstance(msg, dict) and msg.get("role") == "user":
            first_user_idx = idx
            break
    if first_user_idx is None:
        raise BackendPluginError("No 'user' role message found for prefix-anchor injection.")

    user_msg = prepared["messages"][first_user_idx]
    if isinstance(cartridge_context, str) and cartridge_context.strip():
        anchor = cartridge_context.strip()
        existing = str(user_msg.get("content") or "")
        if "[Cartridge Context]" not in existing:
            user_msg["content"] = f"[Cartridge Context]\n{anchor}\n[/Cartridge Context]\n\n{existing}"

    encoded_embeds: dict[str, Any] | None = None
    if prompt_embeds is not None:
        encoded_embeds = encode_prompt_embeds(prompt_embeds, cartridge_ids=cartridge_ids)
        user_msg["prompt_embeds"] = encoded_embeds

    prefix_slice = json.dumps(
        prepared["messages"][: first_user_idx + 1], sort_keys=True, ensure_ascii=False
    )
    apc_prefix_hash = hashlib.sha256(prefix_slice.encode("utf-8")).hexdigest()
    apc_hit = False
    if apc_cache is not None:
        apc_hit = apc_prefix_hash in apc_cache
        apc_cache.add(apc_prefix_hash)

    meta = {
        "first_user_idx": first_user_idx,
        "apc_prefix_hash": apc_prefix_hash,
        "apc_hit": apc_hit,
        "encoded_prompt_embeds": encoded_embeds,
    }
    return prepared, meta


class InferenceBackendPlugin(ABC):
    """Abstract base class for zero-vendoring external inference engine plugins."""

    name: str = "base"
    is_external_only: bool = True

    @abstractmethod
    def build_launch_spec(
        self,
        hw_profile: dict[str, Any],
        model_key: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Build an external engine launch specification from a hardware profile."""

    @abstractmethod
    def prepare_request(
        self,
        payload: dict[str, Any],
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Prepare an OpenAI-compatible request with backend-specific routing/prefix metadata."""

    def capabilities(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "is_external_only": self.is_external_only,
        }


__all__ = [
    "BackendPluginError",
    "InferenceBackendPlugin",
    "encode_prompt_embeds",
    "extract_hf_target_modules",
    "gguf_tensor_base_to_hf_module",
    "inject_cartridge_context_first_user",
    "merge_gguf_loras_direct_sum",
    "normalize_gguf_paths",
    "read_gguf_lora_pairs",
]
