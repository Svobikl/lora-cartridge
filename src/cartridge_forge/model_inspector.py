"""Universal model config, Qwen3.8 cure guard, and LoRA safetensors inspector (M1 / AD-3)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from safetensors import safe_open

GLOBAL_EXCLUDED_LORA_MODULES: tuple[str, ...] = ("mtp", "visual", "ngram", "ple", "router")
FORBIDDEN_SM86_QUANTS: frozenset[str] = frozenset(
    {"fp8", "nvfp4", "nvfp4_native", "mxfp8", "mxfp8_native"}
)
CRITICAL_LINEAR_ATTN_TOKENS: tuple[str, ...] = (
    "linear_attn",
    "in_proj_ba",
    "dt_bias",
    "A_log",
    "out_proj",
    "down_proj",
)
DEFAULT_ALLOWED_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
_DEFAULT_PROFILES_PATH = (
    Path(__file__).resolve().parents[2] / "configs" / "supported_models_v5.json"
)
_GIB = 1024 ** 3


class ModelInspectionError(Exception):
    """Raised when a model config, template, quant scheme, or LoRA file violates safety guards."""


def _load_supported_models(profiles_path: str | Path | None = None) -> dict[str, Any]:
    path = Path(profiles_path) if profiles_path is not None else _DEFAULT_PROFILES_PATH
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _flatten_hf_config(config: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    text_cfg = config.get("text_config")
    if isinstance(text_cfg, dict):
        merged.update(text_cfg)
    for k, v in config.items():
        if k != "text_config":
            merged[k] = v
    return merged


def _resolve_profile(flat_cfg: dict[str, Any], supported: dict[str, Any]) -> tuple[str | None, dict[str, Any]]:
    profiles = supported.get("model_profiles")
    if not isinstance(profiles, dict):
        return None, {}

    repo_id = str(flat_cfg.get("repo_id", "")).strip().lower()
    model_type = str(flat_cfg.get("model_type", "")).strip().lower()
    topology = str(flat_cfg.get("topology", "")).strip().lower()
    explicit_name = str(flat_cfg.get("profile_name") or flat_cfg.get("model_name") or "").strip().lower()
    text_cfg = flat_cfg.get("text_config") if isinstance(flat_cfg.get("text_config"), dict) else {}
    text_model_type = str(text_cfg.get("model_type", "")).strip().lower()

    for name, profile in profiles.items():
        if not isinstance(profile, dict):
            continue
        prof_repo = str(profile.get("repo_id", "")).strip().lower()
        prof_mtype = str(profile.get("model_type", "")).strip().lower()
        aliases = {str(a).strip().lower() for a in profile.get("model_type_aliases", [])}
        prof_topo = str(profile.get("topology", "")).strip().lower()

        if explicit_name and explicit_name == name.lower():
            return name, profile
        if repo_id and repo_id == prof_repo:
            return name, profile
        if model_type and (model_type == prof_mtype or model_type in aliases):
            return name, profile
        if text_model_type and (text_model_type == prof_mtype or text_model_type in aliases):
            return name, profile
        if topology and topology == prof_topo:
            return name, profile

    return None, {}


def _normalize_gpu_arch(gpu_arch: str) -> str:
    norm = re.sub(r"[^a-zA-Z0-9]", "", gpu_arch).upper()
    if not norm:
        raise ModelInspectionError("gpu_arch must be a non-empty string.")
    return norm


def _validate_quant_scheme(
    gpu_arch_norm: str,
    quant_scheme: str | None,
    cfg: dict[str, Any],
) -> str | None:
    q_cfg = cfg.get("quantization_config")
    embedded_method = q_cfg.get("quant_method") if isinstance(q_cfg, dict) else None
    effective_quant = quant_scheme or cfg.get("quant_scheme") or embedded_method
    if effective_quant is None:
        return None

    q_norm = str(effective_quant).strip().lower()
    profile_forbidden = {str(x).strip().lower() for x in cfg.get("forbidden_sm86_quants", [])}
    forbidden_set = FORBIDDEN_SM86_QUANTS | profile_forbidden

    if gpu_arch_norm == "SM86":
        if q_norm in forbidden_set or any(tok in q_norm for tok in ("fp8", "nvfp4", "mxfp8")):
            raise ModelInspectionError(
                f"Quantization scheme '{effective_quant}' is forbidden on {gpu_arch_norm} "
                "(Ampere SM86 lacks native FP8/NVFP4/MXFP8 tensor cores)."
            )
    return str(effective_quant)


def _count_full_attention_layers(cfg: dict[str, Any], num_layers: int, default_interval: int = 4) -> int:
    full_layers = cfg.get("full_attention_layers")
    if isinstance(full_layers, (list, tuple)):
        return len(full_layers)
    if "global_layer_count" in cfg and cfg["global_layer_count"] is not None:
        return int(cfg["global_layer_count"])
    interval = cfg.get("full_attention_interval")
    if interval is not None and int(interval) > 0:
        return num_layers // int(interval)
    return max(1, num_layers // default_interval)


def _compute_deltanet_state_bytes(cfg: dict[str, Any], linear_layers: int) -> int:
    if linear_layers <= 0:
        return 0
    v_heads = int(cfg.get("linear_num_value_heads", 48))
    k_dim = int(cfg.get("linear_key_head_dim", 128))
    v_dim = int(cfg.get("linear_value_head_dim", 128))
    ssm_dtype = str(cfg.get("mamba_ssm_dtype", "float32")).strip().lower()
    ssm_bytes = 4 if ssm_dtype in {"float32", "fp32", "f32"} else 2
    return linear_layers * v_heads * k_dim * v_dim * ssm_bytes


def _estimate_footprint_gb(
    profile_name: str | None,
    cfg: dict[str, Any],
    quant_scheme: str | None,
) -> float:
    q_norm = (quant_scheme or "").strip().lower()
    is_uncompressed = q_norm in {"bfloat16", "bf16", "float16", "fp16"}

    # Physical 4-bit weights + CUDA/LoRA/activation runtime workspace on 20GB VRAM
    if profile_name == "qwen3.8-27b" or cfg.get("model_type") in {"qwen3_5", "qwen3_5_text"}:
        weights_gb = 54.0 if is_uncompressed else 15.1
        workspace_gb = 3.15
        return weights_gb + workspace_gb
    if profile_name == "inkling-2-mini" or cfg.get("model_type") == "inkling2_loop_text":
        weights_gb = 52.8 if is_uncompressed else 14.2
        workspace_gb = 4.0
        return weights_gb + workspace_gb
    if profile_name in {"qwen4-hybrid-moe", "qwen4-35b-a3b"} or cfg.get("model_type") in {
        "qwen4_exp_text",
        "qwen4exp",
        "qwen4_35b_a3b",
        "qwen4moe",
        "qwen35moe",
    }:
        weights_gb = 54.0 if is_uncompressed else 14.8
        workspace_gb = 3.6
        return weights_gb + workspace_gb

    total_params_b = cfg.get("total_params_b")
    if total_params_b is None:
        h = int(cfg.get("hidden_size", 4096))
        inter = int(cfg.get("intermediate_size", 11008))
        layers = int(cfg.get("num_hidden_layers", 32))
        total_params_b = max(1.0, (layers * (4 * h * h + 3 * h * inter)) / 1e9)
    bytes_per_param = 2.0 if is_uncompressed else 0.55
    return float(total_params_b) * bytes_per_param + 2.5


def _validate_target_modules(
    target_modules: list[str] | tuple[str, ...] | None,
    excluded_modules: list[str],
) -> None:
    if target_modules is None:
        return
    excluded_lower = {m.strip().lower() for m in excluded_modules if m}
    for mod in target_modules:
        mod_str = str(mod).strip()
        mod_lower = mod_str.lower()
        segments = [seg for seg in mod_lower.split(".") if seg]
        if mod_lower in excluded_lower or any(seg in excluded_lower for seg in segments):
            raise ModelInspectionError(
                f"Target module '{mod_str}' is excluded from LoRA adaptation "
                f"(excluded: {sorted(excluded_lower)})."
            )
        for ex in excluded_lower:
            if ex.endswith("_") and any(seg.startswith(ex) for seg in segments):
                raise ModelInspectionError(
                    f"Target module '{mod_str}' matches excluded prefix '{ex}'."
                )
            if ex.startswith("_") and any(seg.endswith(ex) for seg in segments):
                raise ModelInspectionError(
                    f"Target module '{mod_str}' matches excluded suffix '{ex}'."
                )
            if "." in ex and f".{ex}." in f".{mod_lower}.":
                raise ModelInspectionError(
                    f"Target module '{mod_str}' matches excluded scope '{ex}'."
                )
            if ex in {"indexer", "per_layer"} and ex in mod_lower:
                raise ModelInspectionError(
                    f"Target module '{mod_str}' matches excluded token '{ex}'."
                )
            if any(seg.startswith(f"{ex}_") or seg.endswith(f"_{ex}") for seg in segments):
                raise ModelInspectionError(
                    f"Target module '{mod_str}' matches excluded module '{ex}'."
                )


def inspect_model_config(
    config: dict[str, Any],
    gpu_arch: str = "SM86",
    vram_gb: float = 20.0,
    quant_scheme: str | None = None,
    seq_len: int = 4096,
    lora_alpha: float | None = None,
    target_modules: list[str] | tuple[str, ...] | None = None,
    profiles_path: str | Path | None = None,
) -> dict[str, Any]:
    """Inspect model config/profile for KV-cache VRAM, SM86 quant, loop scaling, and LoRA scope."""
    if not isinstance(config, dict) or not config:
        raise ModelInspectionError("Model config must be a non-empty dictionary.")
    if seq_len <= 0:
        raise ModelInspectionError(f"seq_len must be positive, got {seq_len}.")
    if vram_gb <= 0:
        raise ModelInspectionError(f"vram_gb must be positive, got {vram_gb}.")

    gpu_arch_norm = _normalize_gpu_arch(gpu_arch)
    supported = _load_supported_models(profiles_path)
    flat_input = _flatten_hf_config(config)
    profile_name, profile = _resolve_profile(flat_input, supported)

    cfg: dict[str, Any] = {}
    if profile:
        cfg.update(profile)
    cfg.update(flat_input)

    effective_quant = _validate_quant_scheme(gpu_arch_norm, quant_scheme, cfg)

    topology = str(cfg.get("topology", "")).strip().lower()
    model_type = str(cfg.get("model_type", "")).strip().lower()
    sparse_attn_type = str(cfg.get("sparse_attention_type", "")).strip().lower()
    qsa_enabled = (
        sparse_attn_type == "qwen_sparse_attention"
        or "qsa" in topology
        or "qsa_guards" in cfg
        or model_type in {"qwen4_exp_text", "qwen4exp", "qwen4_35b_a3b", "qwen4moe", "qwen35moe"}
    )

    if qsa_enabled:
        if cfg.get("naive_kv_projection") is True or cfg.get("qsa_indexer_preserved") is False:
            raise ModelInspectionError(
                "Qwen4 QSA guard violation: QSA indexer must be preserved and naive KV projection is forbidden."
            )

    sliding_window = cfg.get("sliding_window_size")
    indexer_compress_ratio = int(cfg.get("indexer_compress_ratio", 1))
    if indexer_compress_ratio < 1:
        raise ModelInspectionError(
            f"indexer_compress_ratio must be >= 1, got {indexer_compress_ratio}."
        )

    is_deltanet = (
        "deltanet" in topology
        or "full_attention_layers" in cfg
        or "full_attention_interval" in cfg
        or "linear_attention_layers_count" in cfg
        or model_type in {"qwen3_5", "qwen3_5_text", "qwen4_exp_text", "qwen4exp", "qwen4_35b_a3b", "qwen4moe", "qwen35moe"}
    )

    if qsa_enabled:
        num_layers = int(cfg.get("num_hidden_layers", 64))
        full_attn_layers = _count_full_attention_layers(cfg, num_layers, default_interval=4)
        linear_layers = int(cfg.get("linear_attention_layers_count", max(0, num_layers - full_attn_layers)))
        num_kv_heads = int(cfg.get("num_key_value_heads", 4))
        head_dim = int(cfg.get("head_dim", 256))
        ratio = max(1, int(cfg.get("indexer_compress_ratio", 4)))
        indexer_compress_ratio = ratio
        raw_kv_bytes = full_attn_layers * (2 * num_kv_heads * head_dim * 2) * seq_len
        kv_cache_bytes_per_seq = raw_kv_bytes // ratio
        deltanet_state_bytes_per_seq = _compute_deltanet_state_bytes(cfg, linear_layers)
    elif sliding_window is not None or "swa" in topology or "local_layer_count" in cfg:
        num_layers = int(cfg.get("num_hidden_layers", 24))
        local_layers = int(cfg.get("local_layer_count", 0))
        global_layers = int(cfg.get("global_layer_count", max(0, num_layers - local_layers)))
        num_kv_heads = int(cfg.get("num_key_value_heads", 8))
        head_dim = int(cfg.get("head_dim", 128))
        eff_local_len = min(seq_len, int(sliding_window)) if sliding_window else seq_len
        bytes_per_tok_layer = 2 * num_kv_heads * head_dim * 2
        kv_cache_bytes_per_seq = (
            global_layers * seq_len + local_layers * eff_local_len
        ) * bytes_per_tok_layer
        deltanet_state_bytes_per_seq = 0
    elif is_deltanet:
        num_layers = int(cfg.get("num_hidden_layers", 64))
        full_attn_layers = _count_full_attention_layers(cfg, num_layers, default_interval=4)
        linear_layers = int(cfg.get("linear_attention_layers_count", max(0, num_layers - full_attn_layers)))
        num_kv_heads = int(cfg.get("num_key_value_heads", 4))
        head_dim = int(cfg.get("head_dim", 256))
        kv_cache_bytes_per_seq = full_attn_layers * (2 * num_kv_heads * head_dim * 2) * seq_len
        deltanet_state_bytes_per_seq = _compute_deltanet_state_bytes(cfg, linear_layers)
    else:
        num_layers = int(cfg.get("num_hidden_layers", 32))
        num_heads = int(cfg.get("num_attention_heads", 32))
        num_kv_heads = int(cfg.get("num_key_value_heads", num_heads))
        head_dim = int(cfg.get("head_dim", int(cfg.get("hidden_size", 4096)) // max(1, num_heads)))
        kv_cache_bytes_per_seq = num_layers * (2 * num_kv_heads * head_dim * 2) * seq_len
        deltanet_state_bytes_per_seq = 0

    total_state_bytes_per_seq = kv_cache_bytes_per_seq + deltanet_state_bytes_per_seq
    footprint_gb = _estimate_footprint_gb(profile_name, cfg, effective_quant)
    available_kv_bytes = max(0, int((float(vram_gb) - footprint_gb) * _GIB))
    max_num_seqs = (
        available_kv_bytes // total_state_bytes_per_seq if total_state_bytes_per_seq > 0 else 0
    )

    loop_cfg = cfg.get("loop_config")
    num_passes = 1
    if isinstance(loop_cfg, dict):
        num_passes = int(loop_cfg.get("num_passes", 1))
        if num_passes < 1:
            raise ModelInspectionError(f"loop_config.num_passes must be >= 1, got {num_passes}.")

    raw_alpha = float(lora_alpha if lora_alpha is not None else cfg.get("lora_alpha", 32.0))
    effective_lora_alpha = raw_alpha / num_passes

    excluded_seen: list[str] = []
    for mod in (*GLOBAL_EXCLUDED_LORA_MODULES, *cfg.get("excluded_lora_modules", [])):
        mod_s = str(mod).strip()
        if mod_s and mod_s not in excluded_seen:
            excluded_seen.append(mod_s)

    requested_targets = target_modules if target_modules is not None else cfg.get("target_modules")
    _validate_target_modules(requested_targets, excluded_seen)

    allowed_targets = [
        str(m)
        for m in cfg.get("allowed_lora_target_modules", DEFAULT_ALLOWED_TARGET_MODULES)
        if str(m).strip().lower() not in {x.lower() for x in excluded_seen}
    ]

    return {
        "profile_name": profile_name,
        "repo_id": cfg.get("repo_id"),
        "model_type": cfg.get("model_type"),
        "topology": cfg.get("topology"),
        "gpu_arch": gpu_arch_norm,
        "vram_gb": float(vram_gb),
        "quant_scheme": effective_quant,
        "seq_len": int(seq_len),
        "kv_cache_bytes_per_seq": kv_cache_bytes_per_seq,
        "deltanet_state_bytes_per_seq": deltanet_state_bytes_per_seq,
        "total_state_bytes_per_seq": total_state_bytes_per_seq,
        "vram_bytes_per_seq": total_state_bytes_per_seq,
        "max_num_seqs": int(max_num_seqs),
        "num_passes": num_passes,
        "lora_alpha": raw_alpha,
        "effective_lora_alpha": effective_lora_alpha,
        "excluded_lora_modules": excluded_seen,
        "allowed_lora_target_modules": allowed_targets,
        "qsa_enabled": qsa_enabled,
        "indexer_compress_ratio": indexer_compress_ratio,
        "sliding_window_size": int(sliding_window) if sliding_window is not None else None,
    }


_XHIGH_DEFAULT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(reasoning_effort[^;\n]*?\bdefault\s*\(\s*)(['\"])xhigh\2"),
    re.compile(r"(reasoning_effort\s*(?:=|or)\s*)(['\"])xhigh\2"),
    re.compile(r"(set\s+reasoning_effort\s*=[^\n%]*?)(['\"])xhigh\2"),
)


def _parse_bits(val: Any) -> int | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return int(val)
    if isinstance(val, str):
        s = val.strip().lower()
        if s in {"q4", "int4", "nf4", "fp4", "4bit", "w4a16"}:
            return 4
        if s in {"q8", "int8", "8bit", "fp8"}:
            return 8
        if s in {"bf16", "fp16", "float16", "bfloat16", "16bit", "fp32", "float32"}:
            return 16
        m = re.match(r"^(\d+)", s)
        if m:
            return int(m.group(1))
    return None


def _has_dot_segment_match(pattern: str, module_name: str) -> bool:
    pat = pattern.strip().lower().replace("*", "").strip(".")
    mod = module_name.strip().lower().replace("*", "").strip(".")
    if not pat or not mod:
        return False
    return f".{pat}." in f".{mod}." or f".{mod}." in f".{pat}."


def _is_module_protected(module_name: str, skip_entries: set[str], dyn_map: dict[str, Any]) -> bool:
    for entry in skip_entries:
        if _has_dot_segment_match(entry, module_name):
            return True
    for key, bits_val in dyn_map.items():
        if _has_dot_segment_match(str(key), module_name):
            parsed = _parse_bits(bits_val)
            if parsed is not None and parsed > 4:
                return True
    return False


def _audit_quant_config(quant_config: dict[str, Any]) -> str:
    if quant_config.get("uniform_q4") is True or quant_config.get("uniform_4bit") is True:
        raise ModelInspectionError(
            "Uniform 4-bit quantization detected without mixed-precision protection for linear_attn."
        )

    dyn_map: dict[str, Any] = {}
    for map_key in ("dynamic", "module_bits", "quantized_modules", "layer_bits"):
        candidate = quant_config.get(map_key)
        if isinstance(candidate, dict):
            dyn_map.update(candidate)

    for key, val in dyn_map.items():
        if any(_has_dot_segment_match(tok, str(key)) for tok in CRITICAL_LINEAR_ATTN_TOKENS):
            parsed = _parse_bits(val)
            if parsed is not None and parsed <= 4:
                raise ModelInspectionError(
                    f"Critical linear_attn/projection module '{key}' is quantized to {parsed}-bit; "
                    "mixed-precision (>= 8-bit / BF16) protection is required."
                )

    for flat_key in ("linear_attn_bits", "out_proj_bits", "down_proj_bits"):
        if flat_key in quant_config:
            parsed = _parse_bits(quant_config[flat_key])
            if parsed is not None and parsed <= 4:
                raise ModelInspectionError(
                    f"Uniform 4-bit '{flat_key}={parsed}' violates Qwen3.8 linear_attn protection."
                )

    global_bits = _parse_bits(quant_config.get("bits"))
    method = str(
        quant_config.get("quant_method")
        or quant_config.get("quant_scheme")
        or quant_config.get("quant_type")
        or ""
    ).strip().lower()
    is_4bit_global = (
        (global_bits is not None and global_bits <= 4)
        or quant_config.get("load_in_4bit") is True
        or method
        in {
            "awq",
            "awq_marlin",
            "gptq",
            "bnb_4bit",
            "bnb_nf4",
            "bitsandbytes",
            "w4a16",
            "w4a16_marlin",
            "w4a16_compressed_tensors",
            "compressed_tensors",
            "compressed-tensors",
            "unsloth_dynamic_4bit",
        }
    )

    if not is_4bit_global:
        return "non_4bit_or_full_precision"

    if quant_config.get("dynamic_quant") is False or quant_config.get("mixed_precision") is False:
        raise ModelInspectionError(
            "4-bit quantization with dynamic_quant/mixed_precision disabled causes linear_attn drift."
        )

    skip_entries: set[str] = set()
    for list_key in ("modules_to_not_convert", "ignore", "protected_modules", "skip_modules"):
        entries = quant_config.get(list_key)
        if isinstance(entries, (list, tuple, set)):
            skip_entries.update(str(e).strip() for e in entries if str(e).strip())

    required_critical = (
        "linear_attn.in_proj_ba",
        "linear_attn.dt_bias",
        "linear_attn.A_log",
        "linear_attn.out_proj",
        "mlp.down_proj",
    )
    all_protected = bool(skip_entries or dyn_map) and all(
        _is_module_protected(req, skip_entries, dyn_map) for req in required_critical
    )

    if not all_protected:
        raise ModelInspectionError(
            "Uniform 4-bit quantization detected: linear_attn gates (in_proj_ba, dt_bias, A_log), "
            "linear_attn.out_proj, and mlp.down_proj require explicit mixed-precision protection "
            "(modules_to_not_convert / protected_modules / dynamic bits >= 8)."
        )
    return "protected_mixed_precision"


def audit_qwen38_template_and_quant(
    chat_template: str,
    quant_config: dict[str, Any] | None = None,
    auto_patch: bool = True,
) -> dict[str, Any]:
    """Audit Qwen3.8 chat_template.jinja for 'xhigh' reasoning default and linear_attn Q4 drift."""
    if not isinstance(chat_template, str) or not chat_template.strip():
        raise ModelInspectionError("chat_template must be a non-empty Jinja template string.")

    patched_template = chat_template
    xhigh_detected = False
    for pattern in _XHIGH_DEFAULT_PATTERNS:
        if pattern.search(patched_template):
            xhigh_detected = True
            if auto_patch:
                patched_template = pattern.sub(r"\1\2low\2", patched_template)

    if xhigh_detected and not auto_patch:
        raise ModelInspectionError(
            "Unpatched chat_template defaults reasoning_effort to 'xhigh'; set auto_patch=True "
            "or patch default to 'low'/'medium'."
        )

    quant_status = "not_provided"
    if quant_config is not None:
        if not isinstance(quant_config, dict):
            raise ModelInspectionError("quant_config must be a dictionary when provided.")
        quant_status = _audit_quant_config(quant_config)

    return {
        "xhigh_detected": xhigh_detected,
        "patched": xhigh_detected and auto_patch,
        "patched_template": patched_template,
        "quant_audited": quant_config is not None,
        "quant_status": quant_status,
    }


def audit_lora_safetensors(
    path: str | Path,
    excluded_substrings: tuple[str, ...] = (".mtp.", ".visual.", ".ngram.", ".ple.", ".router."),
) -> dict[str, Any]:
    """Audit LoRA .safetensors tensor keys for leaked forbidden modules with Windows-safe handle cleanup."""
    file_path = Path(path)
    if not file_path.is_file():
        raise ModelInspectionError(f"LoRA safetensors file not found: {file_path.as_posix()}")

    keys: list[str] = []
    metadata: dict[str, str] = {}
    ctx: Any = None
    handle: Any = None
    try:
        handle = safe_open(str(file_path), framework="numpy", device="cpu")
        ctx = handle.__enter__()
        keys = list(ctx.keys())
        metadata = dict(ctx.metadata() or {})
    except ModelInspectionError:
        raise
    except Exception as exc:
        raise ModelInspectionError(
            f"Failed to read safetensors file '{file_path.as_posix()}': {exc}"
        ) from exc
    finally:
        ctx = None
        if handle is not None:
            try:
                handle.__exit__(None, None, None)
            finally:
                handle = None

    violations: list[str] = []
    for key in keys:
        key_l = key.lower()
        for sub in excluded_substrings:
            sub_l = sub.lower()
            prefix_l = sub_l.lstrip(".")
            if sub_l in key_l or (prefix_l and key_l.startswith(prefix_l)):
                violations.append(f"{key} (matched '{sub}')")
                break

    if violations:
        raise ModelInspectionError(
            "Leaked forbidden module(s) in LoRA safetensors: " + "; ".join(violations)
        )

    return {
        "path": file_path.as_posix(),
        "tensor_count": len(keys),
        "keys": keys,
        "metadata": metadata,
        "excluded_substrings": list(excluded_substrings),
        "passed": True,
    }
