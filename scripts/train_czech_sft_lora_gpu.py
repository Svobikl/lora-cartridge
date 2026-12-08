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

    # Live GPU execution path (Ampere SM86 CUDA 12.4)
    import torch
    from peft import LoraConfig, TaskType, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback
    from trl import SFTConfig, SFTTrainer

    Dataset = _import_hf_datasets().Dataset

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for live QLoRA training (run with --dry-run on CPU).")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    max_memory = {0: f"{cfg.max_vram_gib}GiB", "cpu": f"{cfg.cpu_mem_gib}GiB"}

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model,
        quantization_config=bnb_config,
        device_map="auto",
        max_memory=max_memory,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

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

    class _NaNAbortCallback(TrainerCallback):
        def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any) -> None:
            if not logs:
                return
            for key in ("loss", "eval_loss"):
                if key in logs and logs[key] is not None:
                    try:
                        check_loss_finite(float(logs[key]), step=int(getattr(state, "global_step", 0)))
                    except FloatingPointError:
                        control.should_training_stop = True
                        raise

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    sft_args = SFTConfig(
        output_dir=str(cfg.output_dir),
        num_train_epochs=cfg.num_train_epochs,
        max_steps=cfg.max_steps if cfg.max_steps is not None else -1,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        optim="paged_adamw_8bit",
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=cfg.max_seq_length,
        packing=False,
        assistant_only_loss=True,
        eval_strategy="steps",
        eval_steps=200,
        save_strategy="steps",
        save_steps=200,
        logging_steps=10,
        report_to="none",
    )

    train_ds = Dataset.from_list(train_records)
    val_ds = Dataset.from_list(val_records)

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
        callbacks=[_NaNAbortCallback()],
    )
    train_result = trainer.train()
    eval_metrics = trainer.evaluate()

    trainer.save_model(str(cfg.output_dir))
    tokenizer.save_pretrained(str(cfg.output_dir))

    adapter_safetensors = cfg.output_dir / "adapter_model.safetensors"
    if not adapter_safetensors.is_file():
        raise FileNotFoundError(f"Expected PEFT adapter weights at '{adapter_safetensors.as_posix()}'.")

    gguf_tensors_checked = 0
    if convert_script is not None:
        cmd = build_convert_lora_to_gguf_command(convert_script, cfg.output_dir, cfg.base_model, gguf_out)
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"convert_lora_to_gguf.py failed ({proc.returncode}): {proc.stderr[-1000:]}")
        gguf_tensors_checked = verify_gguf_lora_no_nan(gguf_out)

    return {
        "dry_run": False,
        "output_dir": cfg.output_dir.as_posix(),
        "adapter_model": adapter_safetensors.as_posix(),
        "gguf_out": gguf_out.as_posix() if gguf_out.is_file() else None,
        "gguf_tensors_checked": gguf_tensors_checked,
        "train_loss": float(train_result.training_loss),
        "eval_loss": float(eval_metrics.get("eval_loss", 0.0)),
        "target_module_count": len(safe_targets),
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
