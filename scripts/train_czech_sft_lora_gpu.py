#!/usr/bin/env python3
"""20 GB VRAM Ampere (SM86) NF4+BF16 QLoRA SFT trainer for Qwen4-35B-A3B Czech LoRA (AD-28 / M2 / M3)."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import shutil
import subprocess
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from cartridge_forge.gguf_lora_trainer import GGUFReader

TARGET_PROJECTIONS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
EXCLUDED_MODULE_SUBSTRINGS: tuple[str, ...] = (
    "mtp",
    "nextn",
    "router",
    "ffn_gate_inp",
    "ple",
    "per_layer",
    "lm_head",
    "embed_tokens",
    "token_embd",
    "_exps",
    ".experts.",
)
_LAYER_IDX_RE = re.compile(r"(?:^|\.)(?:layers|blk)\.(\d+)\.")
_SAFE_PROJ_SUFFIX_RE = re.compile(
    r"(?:^|\.)(?:self_attn\.(?:q|k|v|o)_proj|mlp\.(?:shared_expert\.)?(?:gate|up|down)_proj)$"
)


@dataclass(slots=True)
class CzechSFTConfig:
    """Configuration for 20 GB VRAM Ampere SM86 QLoRA SFT training."""

    base_model: str = "Qwen/Qwen4-35B-A3B"
    train_jsonl: Path = Path("datasets/czech_sft/train_cs_sft.jsonl")
    val_jsonl: Path = Path("datasets/czech_sft/val_cs_sft.jsonl")
    output_dir: Path = Path("artifacts/lora_lang_cs")
    max_steps: int | None = None
    max_seq_length: int = 1536
    learning_rate: float = 1e-4
    num_train_epochs: float = 1.0
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05
    max_vram_gib: int = 18
    cpu_mem_gib: int = 64
    use_fp8: bool = False
    use_nvfp4: bool = False
    convert_lora_script: Path | None = None
    gguf_out: Path | None = None
    dry_run: bool = False


def filter_qwen4_target_module_names(module_names: Sequence[str]) -> list[str]:
    """Keep attention + shared projections (<layer 40); exclude blk.40/MTP, MoE routers/experts, PLE."""
    kept: list[str] = []
    for raw_name in module_names:
        name = str(raw_name).strip()
        if not name:
            continue
        low = name.lower()
        if any(sub in low for sub in EXCLUDED_MODULE_SUBSTRINGS):
            continue
        # Reject MoE router gate (`mlp.gate`) while keeping `mlp.shared_expert.gate_proj`
        if low.endswith(".mlp.gate") or low.endswith(".gate"):
            continue
        m_layer = _LAYER_IDX_RE.search(low)
        if m_layer is not None and int(m_layer.group(1)) >= 40:
            continue
        if _SAFE_PROJ_SUFFIX_RE.search(low) is None:
            continue
        kept.append(name)
    return kept


def check_loss_finite(loss: float, step: int = 0) -> float:
    """Abort immediately if training or eval loss becomes NaN or Inf."""
    val = float(loss)
    if not math.isfinite(val):
        raise FloatingPointError(f"Non-finite loss ({val}) detected at step {step}; aborting SFT training.")
    return val


def validate_training_config(cfg: CzechSFTConfig) -> dict[str, Any]:
    """Validate strict Ampere SM86 20 GB VRAM NF4+BF16 QLoRA constraints (fail-closed)."""
    if cfg.use_fp8 or cfg.use_nvfp4:
        raise ValueError("FP8/NVFP4 kernels are unsupported on Ampere SM86 and strictly forbidden.")
    if cfg.max_vram_gib <= 0 or cfg.max_vram_gib > 18:
        raise ValueError(
            f"max_vram_gib={cfg.max_vram_gib} exceeds the 18 GiB ceiling required for 20 GB VRAM SM86 safety."
        )
    if cfg.cpu_mem_gib < 16:
        raise ValueError(f"cpu_mem_gib={cfg.cpu_mem_gib} is too small for Qwen4-35B-A3B MoE CPU offload.")
    if cfg.max_seq_length <= 0 or cfg.max_seq_length > 8192:
        raise ValueError(f"Invalid max_seq_length={cfg.max_seq_length}.")
    if cfg.lora_r <= 0 or cfg.lora_alpha <= 0:
        raise ValueError(f"Invalid LoRA rank/alpha: r={cfg.lora_r}, lora_alpha={cfg.lora_alpha}.")
    if cfg.max_steps is not None and cfg.max_steps <= 0:
        raise ValueError(f"max_steps must be positive when set, got {cfg.max_steps}.")

    return {
        "base_model": str(cfg.base_model),
        "quantization": {
            "load_in_4bit": True,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_use_double_quant": True,
            "bnb_4bit_compute_dtype": "bfloat16",
            "use_fp8": False,
            "use_nvfp4": False,
        },
        "memory": {
            "device_map": "auto",
            "max_memory": {"0": f"{cfg.max_vram_gib}GiB", "cpu": f"{cfg.cpu_mem_gib}GiB"},
        },
        "lora": {
            "r": int(cfg.lora_r),
            "lora_alpha": int(cfg.lora_alpha),
            "lora_dropout": float(cfg.lora_dropout),
            "target_projections": list(TARGET_PROJECTIONS),
            "excluded_substrings": list(EXCLUDED_MODULE_SUBSTRINGS),
            "max_layer_idx_exclusive": 40,
        },
        "training": {
            "optim": "paged_adamw_8bit",
            "bf16": True,
            "gradient_checkpointing": True,
            "gradient_checkpointing_use_reentrant": False,
            "per_device_train_batch_size": int(cfg.per_device_train_batch_size),
            "gradient_accumulation_steps": int(cfg.gradient_accumulation_steps),
            "max_seq_length": int(cfg.max_seq_length),
            "packing": False,
            "assistant_only_loss": True,
            "learning_rate": float(cfg.learning_rate),
            "num_train_epochs": float(cfg.num_train_epochs),
            "max_steps": cfg.max_steps,
        },
    }


def load_and_validate_chatml_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load and verify ChatML JSONL records (`messages: [{role, content}, ...]`)."""
    if not path.is_file():
        raise FileNotFoundError(f"Dataset JSONL not found: {path.as_posix()}")
    records: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            s = raw.strip()
            if not s:
                continue
            obj = json.loads(s)
            msgs = obj.get("messages") if isinstance(obj, dict) else None
            if not isinstance(msgs, list) or len(msgs) < 2:
                raise ValueError(f"Invalid ChatML record at {path.as_posix()}:{line_no} (missing >=2 messages).")
            norm_msgs: list[dict[str, str]] = []
            for m in msgs:
                if not isinstance(m, dict) or "role" not in m or "content" not in m:
                    raise ValueError(f"Malformed message object at {path.as_posix()}:{line_no}.")
                norm_msgs.append(
                    {
                        "role": str(m["role"]),
                        "content": unicodedata.normalize("NFC", str(m["content"])),
                    }
                )
            records.append({"messages": norm_msgs})
    if not records:
        raise ValueError(f"Dataset JSONL is empty: {path.as_posix()}")
    return records


def discover_convert_lora_script(explicit: Path | None = None) -> Path | None:
    if explicit is not None:
        return explicit if explicit.is_file() else None
    candidates = [
        REPO_ROOT / "llama.cpp" / "convert_lora_to_gguf.py",
        REPO_ROOT / "runtime_engines" / "llama.cpp" / "convert_lora_to_gguf.py",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    found = shutil.which("convert_lora_to_gguf.py")
    return Path(found) if found else None


def build_convert_lora_to_gguf_command(
    convert_script: Path,
    adapter_dir: Path,
    base_model: str,
    gguf_out: Path,
    outtype: str = "f16",
) -> list[str]:
    return [
        sys.executable,
        str(convert_script),
        "--outfile",
        str(gguf_out),
        "--outtype",
        outtype,
        "--base",
        str(base_model),
        str(adapter_dir),
    ]


def verify_gguf_lora_no_nan(gguf_path: Path) -> int:
    """Inspect converted GGUF LoRA tensors and fail if any tensor has NaN/Inf."""
    import numpy as np

    checked = 0
    with GGUFReader(gguf_path) as reader:
        for t_name in reader.tensors:
            if t_name.endswith((".lora_a", ".lora_b")):
                arr = reader.read_or_project_tensor_f32(t_name)
                if not bool(np.all(np.isfinite(arr))):
                    raise FloatingPointError(f"Non-finite values in GGUF tensor '{t_name}' of '{gguf_path}'.")
                checked += 1
    if checked == 0:
        raise ValueError(f"No .lora_a/.lora_b tensors found in '{gguf_path}'.")
    return checked


def _import_hf_datasets() -> Any:
    """Import HuggingFace `datasets` without shadowing by local `./datasets/` directory."""
    import importlib

    repo_resolved = str(REPO_ROOT.resolve()).lower()
    cwd_resolved = str(Path.cwd().resolve()).lower()
    saved_sys_path = list(sys.path)
    try:
        sys.path = [
            p
            for p in sys.path
            if p not in ("", ".") and str(Path(p).resolve()).lower() not in (repo_resolved, cwd_resolved)
        ]
        if "datasets" in sys.modules and not hasattr(sys.modules["datasets"], "Dataset"):
            del sys.modules["datasets"]
        return importlib.import_module("datasets")
    finally:
        sys.path = saved_sys_path


def _probe_runtime_packages() -> dict[str, bool]:
    out = {
        pkg: importlib.util.find_spec(pkg) is not None
        for pkg in ("torch", "transformers", "peft", "bitsandbytes", "trl", "accelerate")
    }
    try:
        ds_mod = _import_hf_datasets()
        out["datasets"] = hasattr(ds_mod, "Dataset")
    except ImportError:
        out["datasets"] = False
    return out


def run_training(cfg: CzechSFTConfig) -> dict[str, Any]:
    """Validate config & dataset, and execute GPU QLoRA SFT + GGUF export unless --dry-run."""
    validated = validate_training_config(cfg)
    train_records = load_and_validate_chatml_jsonl(cfg.train_jsonl)
    val_records = load_and_validate_chatml_jsonl(cfg.val_jsonl)

    gguf_out = cfg.gguf_out or (cfg.output_dir / "lora-lang-cs.gguf")
    convert_script = discover_convert_lora_script(cfg.convert_lora_script)
    convert_preview = build_convert_lora_to_gguf_command(
        convert_script or Path("llama.cpp/convert_lora_to_gguf.py"),
        cfg.output_dir,
        cfg.base_model,
        gguf_out,
    )

    if cfg.dry_run:
        return {
            "dry_run": True,
            "config": validated,
            "dataset": {
                "train_jsonl": cfg.train_jsonl.as_posix(),
                "val_jsonl": cfg.val_jsonl.as_posix(),
                "train_rows": len(train_records),
                "val_rows": len(val_records),
            },
            "gguf_export": {
                "gguf_out": gguf_out.as_posix(),
                "convert_script_found": convert_script is not None,
                "command_preview": convert_preview,
            },
            "runtime_packages": _probe_runtime_packages(),
        }

    # Live GPU execution path (Ampere SM86 CUDA 12.4 — Zero-RAM mmap PLE + Frozen INT4 Experts + GPU BF16 Dense)
    import gc
    import time
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch._dynamo.external_utils  # pre-init avoids circular import with transformers 5.27+
    import torch._dynamo
    from peft import LoraConfig, TaskType, get_peft_model
    from safetensors import safe_open
    from safetensors.torch import load_file as st_load_file
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from cartridge_forge.gguf_lora_trainer import write_gguf_lora_adapter

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for live QLoRA training (run with --dry-run on CPU).")

    snap_dir = Path(cfg.base_model)
    if not snap_dir.is_dir():
        from huggingface_hub import snapshot_download
        snap_dir = Path(snapshot_download(cfg.base_model))

    index_path = snap_dir / "model.safetensors.index.json"
    weight_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]

    class _ShardedMmapPLEEmbedding(nn.Module):
        """Zero-RAM, zero-VRAM mmap BF16 lookup over Qwen4's 128 sharded n-gram PLE tables."""

        def __init__(self, base_dir: Path, wmap: dict[str, str]) -> None:
            super().__init__()
            ple_keys = sorted(
                [k for k in wmap if "ngram_embedding.shard_" in k],
                key=lambda s: int(s.split("shard_")[1].split(".")[0]),
            )
            if not ple_keys:
                raise RuntimeError("No ngram_embedding.shard_*.weight keys found in safetensors index.")
            self._handles: dict[str, Any] = {}
            self._slices: list[Any] = []
            for k in ple_keys:
                fname = wmap[k]
                if fname not in self._handles:
                    self._handles[fname] = safe_open(str(base_dir / fname), framework="pt", device="cpu")
                self._slices.append(self._handles[fname].get_slice(k))
            first_shape = self._slices[0].get_shape()
            self.rows_per_shard = int(first_shape[0])
            self.embed_dim = int(first_shape[1])
            # Dummy 1-element buffer so transformers' `self.ngram_embedding.weight.device` check sees CPU
            self.register_buffer("weight", torch.empty(1, dtype=torch.bfloat16, device="cpu"), persistent=False)

        def forward(self, ngram_ids: torch.Tensor) -> torch.Tensor:
            orig_shape = ngram_ids.shape
            flat = ngram_ids.detach().to("cpu", dtype=torch.long).reshape(-1)
            out = torch.empty((flat.numel(), self.embed_dim), dtype=torch.bfloat16, device="cpu")
            shard_ids = torch.div(flat, self.rows_per_shard, rounding_mode="floor")
            local_rows = flat - shard_ids * self.rows_per_shard
            for sid in torch.unique(shard_ids).tolist():
                mask = shard_ids == sid
                rows = local_rows[mask]
                uniq_rows, inv = torch.unique(rows, return_inverse=True)
                sl = self._slices[int(sid)]
                gathered = torch.stack([sl[int(r)] for r in uniq_rows.tolist()], dim=0)
                out[mask] = gathered[inv]
            return out.reshape(*orig_shape, self.embed_dim)

    class _FrozenInt4Experts(nn.Module):
        """Frozen symmetric per-row INT4 MoE experts in CPU RAM (~404 MB/layer -> 16.2 GB total, 0 MB VRAM)."""

        def __init__(self, num_experts: int, act_fn: Any, gu_q: torch.Tensor, gu_s: torch.Tensor, dn_q: torch.Tensor, dn_s: torch.Tensor) -> None:
            super().__init__()
            self.num_experts = int(num_experts)
            self.act_fn = act_fn
            self.register_buffer("gu_q", gu_q, persistent=False)
            self.register_buffer("gu_s", gu_s, persistent=False)
            self.register_buffer("dn_q", dn_q, persistent=False)
            self.register_buffer("dn_s", dn_s, persistent=False)

        @staticmethod
        def _pack_int4(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            # w: [E, Out, In] in BF16/FP32, In even
            wf = w.to(torch.float32)
            amax = wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
            scale = (amax / 7.0).to(torch.bfloat16)
            q = torch.clamp(torch.round(wf / scale.to(torch.float32)), -8, 7).to(torch.int8)
            q_u = (q + 8).to(torch.uint8)
            packed = (q_u[..., 0::2] & 0x0F) | ((q_u[..., 1::2] & 0x0F) << 4)
            return packed.contiguous(), scale.squeeze(-1).contiguous()

        @staticmethod
        def _dequant_one(q_row: torch.Tensor, s_row: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
            q_dev = q_row.to(device, non_blocking=True)
            s_dev = s_row.to(device, dtype=dtype, non_blocking=True).unsqueeze(-1)
            lo = (q_dev & 0x0F).to(torch.int8) - 8
            hi = ((q_dev >> 4) & 0x0F).to(torch.int8) - 8
            unpacked = torch.stack((lo, hi), dim=-1).flatten(-2).to(dtype)
            return unpacked * s_dev

        def forward(
            self,
            hidden_states: torch.Tensor,
            top_k_index: torch.Tensor,
            top_k_weights: torch.Tensor,
        ) -> torch.Tensor:
            dev = hidden_states.device
            dt = hidden_states.dtype
            final_hidden_states = torch.zeros_like(hidden_states)
            # Single CPU sort eliminates ~440 GPU-CPU sync stalls (torch.where / .item) per layer!
            tk_np = top_k_index.detach().cpu().numpy()  # [N_tok, K]
            n_tok, k = tk_np.shape
            flat_e = tk_np.reshape(-1)
            flat_t = np.repeat(np.arange(n_tok, dtype=np.int64), k)
            flat_k = np.tile(np.arange(k, dtype=np.int64), n_tok)
            order = np.argsort(flat_e, kind="stable")
            se = flat_e[order]
            st = flat_t[order]
            sk = flat_k[order]
            valid = se < self.num_experts
            se, st, sk = se[valid], st[valid], sk[valid]
            if se.size == 0:
                return final_hidden_states
            uniq_e, starts, counts = np.unique(se, return_index=True, return_counts=True)
            # Transfer all sorted token/slot indices to GPU in 2 single transfers (zero per-expert syncs)
            st_gpu = torch.from_numpy(st).to(dev, non_blocking=True)
            sk_gpu = torch.from_numpy(sk).to(dev, non_blocking=True)
            # Batch-transfer all hit experts from CPU->GPU in 1 contiguous copy if CPU-resident
            uniq_e_t = torch.from_numpy(uniq_e.astype(np.int64))
            if self.gu_q.device.type == "cpu":
                gu_q_hit = self.gu_q[uniq_e_t].to(dev, non_blocking=True)
                gu_s_hit = self.gu_s[uniq_e_t].to(dev, dtype=dt, non_blocking=True)
                dn_q_hit = self.dn_q[uniq_e_t].to(dev, non_blocking=True)
                dn_s_hit = self.dn_s[uniq_e_t].to(dev, dtype=dt, non_blocking=True)
            else:
                uniq_e_dev = uniq_e_t.to(dev, non_blocking=True)
                gu_q_hit = self.gu_q[uniq_e_dev]
                gu_s_hit = self.gu_s[uniq_e_dev].to(dt)
                dn_q_hit = self.dn_q[uniq_e_dev]
                dn_s_hit = self.dn_s[uniq_e_dev].to(dt)

            for i in range(len(uniq_e)):
                s0 = int(starts[i])
                s1 = s0 + int(counts[i])
                tok_idx = st_gpu[s0:s1]
                k_pos = sk_gpu[s0:s1]
                cur = hidden_states[tok_idx]
                # Unpack INT4 on GPU (zero host sync)
                gq = gu_q_hit[i]
                gs = gu_s_hit[i].unsqueeze(-1)
                w_gu = torch.stack(((gq & 0x0F).to(torch.int8) - 8, ((gq >> 4) & 0x0F).to(torch.int8) - 8), dim=-1).flatten(-2).to(dt) * gs
                gate, up = F.linear(cur, w_gu).chunk(2, dim=-1)
                cur_h = self.act_fn(gate) * up
                dq = dn_q_hit[i]
                ds = dn_s_hit[i].unsqueeze(-1)
                w_dn = torch.stack(((dq & 0x0F).to(torch.int8) - 8, ((dq >> 4) & 0x0F).to(torch.int8) - 8), dim=-1).flatten(-2).to(dt) * ds
                cur_h = F.linear(cur_h, w_dn) * top_k_weights[tok_idx, k_pos, None]
                final_hidden_states.index_add_(0, tok_idx, cur_h.to(dt))
            return final_hidden_states

    t_load0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(str(snap_dir), trust_remote_code=True)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model_cfg = AutoConfig.from_pretrained(str(snap_dir), trust_remote_code=True)
    model_cfg.use_cache = False
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(model_cfg, trust_remote_code=True)

    class _RamQ40PLEEmbedding(nn.Module):
        """Fast RAM-resident Q4_0 PLE table (10.73 GiB sequential load -> 0.2ms vectorized lookup, zero 9P I/O)."""

        def __init__(self, ple_gguf: Path, num_rows: int = 160_003_584, data_offset: int = 192) -> None:
            super().__init__()
            t0 = time.perf_counter()
            raw = np.fromfile(str(ple_gguf), dtype=np.uint8, count=num_rows * 72, offset=data_offset)
            self._table = raw.reshape(num_rows, 4, 18)
            self.embed_dim = 128
            self.register_buffer("weight", torch.empty(1, dtype=torch.bfloat16, device="cpu"), persistent=False)
            print(f"[czech-sft] Loaded Q4_0 PLE table into RAM ({self._table.nbytes / (1024**3):.2f} GiB) in {time.perf_counter() - t0:.1f}s", flush=True)

        def forward(self, ngram_ids: torch.Tensor) -> torch.Tensor:
            orig_shape = ngram_ids.shape
            idx = ngram_ids.detach().to("cpu", dtype=torch.long).reshape(-1).numpy()
            blocks = self._table[idx]  # [N, 4, 18]
            d = blocks[:, :, :2].view(np.float16).astype(np.float32)  # [N, 4, 1]
            qs = blocks[:, :, 2:]  # [N, 4, 16]
            lo = (qs & 0x0F).astype(np.int8) - 8
            hi = ((qs >> 4) & 0x0F).astype(np.int8) - 8
            q = np.concatenate([lo, hi], axis=-1).astype(np.float32)  # [N, 4, 32]
            dec = (q * d).reshape(*orig_shape, 128)
            return torch.from_numpy(dec).to(dtype=torch.bfloat16)

    # Replace 40.96 GB PLE table with RAM-resident Q4_0 PLE (exact match to Strata inference, 0 9P page faults)
    ple_holder = getattr(model.model.layers[1], "ple", None)
    if ple_holder is not None and hasattr(ple_holder, "ple_embedding"):
        ple_gguf_cand = REPO_ROOT / "models" / "qwen4-35b-a3b" / "Qwen4-35B-A3B-UD-IQ3_S-00002-of-00002.gguf"
        if ple_gguf_cand.is_file():
            ple_holder.ple_embedding.ngram_embedding = _RamQ40PLEEmbedding(ple_gguf_cand)
        else:
            ple_holder.ple_embedding.ngram_embedding = _ShardedMmapPLEEmbedding(snap_dir, weight_map)

    # Map safetensors keys (strip `model.language_model.` -> `model.`)
    by_shard: dict[str, list[tuple[str, str]]] = {}
    for st_key, shard_file in weight_map.items():
        if "ngram_embedding.shard_" in st_key or st_key.startswith("model.visual.") or ".mtp." in st_key:
            continue
        if st_key.startswith("model.language_model."):
            dst_key = "model." + st_key[len("model.language_model."):]
        else:
            dst_key = st_key
        by_shard.setdefault(shard_file, []).append((st_key, dst_key))

    # Materialize all non-expert, non-PLE parameters/buffers on cuda:0 in BF16; quantize experts on-the-fly to INT4 CPU RAM
    expert_bufs: dict[int, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}
    state_params = dict(model.named_parameters())
    state_buffers = dict(model.named_buffers())
    loaded_dense = 0
    for shard_file in sorted(by_shard.keys()):
        with safe_open(str(snap_dir / shard_file), framework="pt", device="cpu") as sf:
            for st_key, dst_key in by_shard[shard_file]:
                if ".mlp.experts." in dst_key:
                    m_idx = _LAYER_IDX_RE.search(dst_key)
                    if m_idx is None:
                        continue
                    l_idx = int(m_idx.group(1))
                    t_cpu = sf.get_tensor(st_key)
                    q_pack, q_scale = _FrozenInt4Experts._pack_int4(t_cpu)
                    del t_cpu
                    kind = "gu" if dst_key.endswith("gate_up_proj") else "dn"
                    expert_bufs.setdefault(l_idx, {})[kind] = (q_pack, q_scale)
                    if "gu" in expert_bufs[l_idx] and "dn" in expert_bufs[l_idx]:
                        gu_q, gu_s = expert_bufs[l_idx]["gu"]
                        dn_q, dn_s = expert_bufs[l_idx]["dn"]
                        # Pin first 16 layers (~6.5 GiB) directly in GPU VRAM; remaining 24 in CPU RAM (avoid cudaHostAlloc under WSL2 RLIMIT_MEMLOCK)
                        if l_idx < 16:
                            gu_q, gu_s = gu_q.to("cuda:0"), gu_s.to("cuda:0")
                            dn_q, dn_s = dn_q.to("cuda:0"), dn_s.to("cuda:0")
                        orig_exp = model.model.layers[l_idx].mlp.experts
                        model.model.layers[l_idx].mlp.experts = _FrozenInt4Experts(
                            orig_exp.num_experts, orig_exp.act_fn, gu_q, gu_s, dn_q, dn_s
                        )
                        del expert_bufs[l_idx]
                    continue

                if dst_key in state_params:
                    parent_path, _, attr = dst_key.rpartition(".")
                    parent = model.get_submodule(parent_path) if parent_path else model
                    t_gpu = sf.get_tensor(st_key).to(device="cuda:0", dtype=torch.bfloat16)
                    setattr(parent, attr, nn.Parameter(t_gpu, requires_grad=False))
                    loaded_dense += 1
                elif dst_key in state_buffers:
                    parent_path, _, attr = dst_key.rpartition(".")
                    parent = model.get_submodule(parent_path) if parent_path else model
                    t_gpu = sf.get_tensor(st_key).to(device="cuda:0")
                    parent.register_buffer(attr, t_gpu)
        gc.collect()

    # Materialize any remaining meta buffers (e.g. rotary_emb inv_freq / ple layer_multipliers)
    for mod_name, mod in model.named_modules():
        for b_name, buf in list(mod.named_buffers(recurse=False)):
            if buf.device.type == "meta":
                if "inv_freq" in b_name and hasattr(mod, "rope_init_fn"):
                    inv_freq, _ = mod.rope_init_fn(model_cfg, device="cuda:0")
                    mod.register_buffer(b_name, inv_freq, persistent=False)
                else:
                    mod.register_buffer(b_name, torch.zeros(buf.shape, dtype=buf.dtype, device="cuda:0"), persistent=False)
        for p_name, p in list(mod.named_parameters(recurse=False)):
            if p.device.type == "meta":
                setattr(mod, p_name, nn.Parameter(torch.zeros(p.shape, dtype=torch.bfloat16, device="cuda:0"), requires_grad=False))

    # Re-initialize PLE deterministic buffers (layer_multipliers, ngram_heads_vocab_sizes, ngram_heads_offsets)
    if ple_holder is not None and hasattr(ple_holder, "ple_embedding"):
        from transformers.models.qwen4_moe.modeling_qwen4_moe import _build_layer_multipliers
        pe = ple_holder.ple_embedding
        pe.register_buffer(
            "layer_multipliers",
            _build_layer_multipliers(pe.unigram_vocab_size, pe.ngram_size, pe.ple_layer_index, pe.seed).to("cuda:0"),
        )
        pe.register_buffer("ngram_heads_vocab_sizes", torch.tensor(pe.head_vocab_sizes, dtype=torch.long, device="cuda:0"))
        pe.register_buffer("ngram_heads_offsets", torch.tensor(pe.head_offsets, dtype=torch.long, device="cuda:0"))

    torch.cuda.synchronize()
    vram_loaded_mib = torch.cuda.memory_allocated(0) / (1024 ** 2)
    print(f"[czech-sft] Loaded Qwen4-35B-A3B in {time.perf_counter() - t_load0:.1f}s (dense_tensors={loaded_dense}, GPU VRAM={vram_loaded_mib:.0f} MiB)", flush=True)

    all_module_names = [name for name, _ in model.named_modules()]
    safe_targets = filter_qwen4_target_module_names(all_module_names)
    if not safe_targets:
        raise ValueError("No eligible attention/shared_expert modules matched Qwen4 target filter.")

    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        target_modules=safe_targets,
    )
    model = get_peft_model(model, peft_config)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.print_trainable_parameters()

    # Tokenize with strict assistant-only loss masking (-100 for system/user prompt tokens)
    def _encode_example(msgs: list[dict[str, str]]) -> tuple[torch.Tensor, torch.Tensor] | None:
        full_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        prompt_msgs = msgs[:-1]
        prompt_text = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        full_ids = tokenizer(full_text, truncation=True, max_length=cfg.max_seq_length, add_special_tokens=False)["input_ids"]
        prompt_ids = tokenizer(prompt_text, truncation=True, max_length=cfg.max_seq_length, add_special_tokens=False)["input_ids"]
        if len(full_ids) <= len(prompt_ids) + 2:
            return None
        labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
        return (
            torch.tensor(full_ids, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
        )

    import bitsandbytes as bnb

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = bnb.optim.PagedAdamW8bit(trainable_params, lr=cfg.learning_rate, weight_decay=0.01)

    total_micro = len(train_records)
    steps_per_epoch = max(1, total_micro // cfg.gradient_accumulation_steps)
    total_steps = int(cfg.max_steps) if cfg.max_steps is not None else max(1, int(round(steps_per_epoch * cfg.num_train_epochs)))
    warmup_steps = max(1, int(total_steps * 0.05))

    def _lr_for_step(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return cfg.learning_rate * float(step_idx + 1) / float(warmup_steps)
        prog = min(1.0, float(step_idx - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        return cfg.learning_rate * 0.5 * (1.0 + math.cos(math.pi * prog))

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    order = rng.permutation(len(train_records)).tolist()

    model.train()
    optimizer.zero_grad(set_to_none=True)
    global_step = 0
    cursor = 0
    running_loss = 0.0
    last_train_loss = 0.0
    t_train0 = time.perf_counter()

    while global_step < total_steps:
        step_loss = 0.0
        valid_micro = 0
        t_step0 = time.perf_counter()
        while valid_micro < cfg.gradient_accumulation_steps:
            rec = train_records[order[cursor % len(order)]]
            cursor += 1
            enc = _encode_example(rec["messages"])
            if enc is None:
                continue
            inp_ids, lbls = enc
            inp_ids = inp_ids.unsqueeze(0).to("cuda:0")
            lbls = lbls.unsqueeze(0).to("cuda:0")
            t_m0 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=inp_ids, labels=lbls)
                loss = out.loss / float(cfg.gradient_accumulation_steps)
            check_loss_finite(float(loss.item()), step=global_step + 1)
            loss.backward()
            step_loss += float(loss.item())
            valid_micro += 1
            if global_step == 0 and valid_micro <= 2:
                print(
                    f"[czech-sft] micro {valid_micro}/{cfg.gradient_accumulation_steps} "
                    f"seq_len={inp_ids.shape[1]} dt={time.perf_counter() - t_m0:.2f}s",
                    flush=True,
                )

        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        cur_lr = _lr_for_step(global_step)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        global_step += 1
        last_train_loss = check_loss_finite(step_loss, step=global_step)
        running_loss += last_train_loss
        dt_step = time.perf_counter() - t_step0
        peak_mib = torch.cuda.max_memory_allocated(0) / (1024 ** 2)
        if global_step <= 5 or global_step % 10 == 0 or global_step == total_steps:
            avg_s = (time.perf_counter() - t_train0) / global_step
            eta_min = avg_s * (total_steps - global_step) / 60.0
            print(
                f"[czech-sft] step {global_step}/{total_steps} loss={last_train_loss:.4f} lr={cur_lr:.2e} "
                f"step_s={dt_step:.1f}s eta={eta_min:.1f}m peak_vram={peak_mib:.0f}MiB",
                flush=True,
            )
        if global_step % 50 == 0 and global_step < total_steps:
            ckpt_dir = cfg.output_dir / f"checkpoint-{global_step}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(ckpt_dir))

    # Validation loss on first 24 held-out validation samples
    model.eval()
    val_losses: list[float] = []
    with torch.no_grad():
        for rec in val_records[:24]:
            enc = _encode_example(rec["messages"])
            if enc is None:
                continue
            inp_ids, lbls = enc
            inp_ids = inp_ids.unsqueeze(0).to("cuda:0")
            lbls = lbls.unsqueeze(0).to("cuda:0")
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=inp_ids, labels=lbls)
            val_losses.append(check_loss_finite(float(out.loss.item()), step=global_step))
    eval_loss = float(sum(val_losses) / max(1, len(val_losses)))
    print(f"[czech-sft] DONE steps={global_step} train_loss={last_train_loss:.4f} eval_loss={eval_loss:.4f}", flush=True)

    model.save_pretrained(str(cfg.output_dir))
    tokenizer.save_pretrained(str(cfg.output_dir))

    adapter_safetensors = cfg.output_dir / "adapter_model.safetensors"
    if not adapter_safetensors.is_file():
        raise FileNotFoundError(f"Expected PEFT adapter weights at '{adapter_safetensors.as_posix()}'.")

    # Direct quantization-agnostic GGUF LoRA export (qwen4exp architecture, compatible with Strata + llama.cpp)
    proj_map = {
        "self_attn.q_proj": "attn_q.weight",
        "self_attn.k_proj": "attn_k.weight",
        "self_attn.v_proj": "attn_v.weight",
        "self_attn.o_proj": "attn_output.weight",
        "mlp.shared_expert.gate_proj": "ffn_gate_shexp.weight",
        "mlp.shared_expert.up_proj": "ffn_up_shexp.weight",
        "mlp.shared_expert.down_proj": "ffn_down_shexp.weight",
    }
    st_weights = st_load_file(str(adapter_safetensors), device="cpu")
    lora_pairs_raw: dict[str, dict[str, np.ndarray]] = {}
    for k, tensor in st_weights.items():
        m_l = _LAYER_IDX_RE.search(k)
        if m_l is None:
            continue
        l_idx = int(m_l.group(1))
        gguf_suffix = None
        for src_p, dst_p in proj_map.items():
            if src_p in k:
                gguf_suffix = dst_p
                break
        if gguf_suffix is None:
            continue
        base_name = f"blk.{l_idx}.{gguf_suffix}"
        arr = tensor.to(torch.float32).numpy()
        if ".lora_A." in k:
            lora_pairs_raw.setdefault(base_name, {})["a"] = arr
        elif ".lora_B." in k:
            lora_pairs_raw.setdefault(base_name, {})["b"] = arr
    lora_pairs = {
        bn: (pair["a"], pair["b"])
        for bn, pair in sorted(lora_pairs_raw.items())
        if "a" in pair and "b" in pair
    }
    write_gguf_lora_adapter(
        output_path=gguf_out,
        architecture="qwen4exp",
        alpha=float(cfg.lora_alpha),
        lora_pairs=lora_pairs,
    )
    gguf_tensors_checked = verify_gguf_lora_no_nan(gguf_out)

    return {
        "dry_run": False,
        "output_dir": cfg.output_dir.as_posix(),
        "adapter_model": adapter_safetensors.as_posix(),
        "gguf_out": gguf_out.as_posix() if gguf_out.is_file() else None,
        "gguf_tensors_checked": gguf_tensors_checked,
        "train_loss": float(last_train_loss),
        "eval_loss": float(eval_loss),
        "target_module_count": len(safe_targets),
        "global_steps": global_step,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="20 GB VRAM Ampere SM86 QLoRA SFT trainer for Qwen4-35B-A3B Czech LoRA.")
    ap.add_argument("--base-model", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--train-jsonl", default="datasets/czech_sft/train_cs_sft.jsonl")
    ap.add_argument("--val-jsonl", default="datasets/czech_sft/val_cs_sft.jsonl")
    ap.add_argument("--output-dir", default="artifacts/lora_lang_cs")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--max-seq-length", type=int, default=1536)
    ap.add_argument("--learning-rate", type=float, default=1e-4)
    ap.add_argument("--num-train-epochs", type=float, default=1.0)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--max-vram-gib", type=int, default=18)
    ap.add_argument("--cpu-mem-gib", type=int, default=64)
    ap.add_argument("--convert-lora-script", default=None)
    ap.add_argument("--gguf-out", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = CzechSFTConfig(
        base_model=args.base_model,
        train_jsonl=Path(args.train_jsonl),
        val_jsonl=Path(args.val_jsonl),
        output_dir=Path(args.output_dir),
        max_steps=args.max_steps,
        max_seq_length=args.max_seq_length,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        max_vram_gib=args.max_vram_gib,
        cpu_mem_gib=args.cpu_mem_gib,
        convert_lora_script=Path(args.convert_lora_script) if args.convert_lora_script else None,
        gguf_out=Path(args.gguf_out) if args.gguf_out else None,
        dry_run=bool(args.dry_run),
    )
    res = run_training(cfg)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
