"""CLI entrypoint for cartridge-forge (inspect-model, partition-swarm, benchmark-kvtc, verify-all)."""

from __future__ import annotations

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

from cartridge_forge.benchmark_gap_suite import (
    compute_ece_10bin,
    compute_pass_pow_k,
    detect_terminal_panic_loop,
    hash_eval_text,
    scan_eval_contamination,
)
from cartridge_forge.cartridge_spec import (
    SelfStudyPackIR,
    compose_cartridges,
    compute_numeric_span_weights,
)
from cartridge_forge.swarm_trainer import (
    load_swarm_gateway_from_index,
    train_all_swarm,
)
from cartridge_forge.installer import (
    INSTALL_ENGINES,
    INSTALL_MODELS,
    INSTALL_PROFILES,
    detect_hardware_profile,
    resolve_llama_cmake_flags,
    resolve_vllm_launch_spec,
    run_install,
)
from cartridge_forge.kvtc_codec import evaluate_kvtc_roundtrip, fit_kvtc_pca
from cartridge_forge.model_inspector import (
    audit_qwen38_template_and_quant,
    inspect_model_config,
)
from cartridge_forge.swarm_partitioner import (
    build_124_lora_taxonomy,
    build_245_cartridge_taxonomy,
    filter_orthogonal_subspaces,
)
from cartridge_forge.trajectory_ir import SwarmPartitionOrBenchmarkError, repair_tool_call_quotes
from cartridge_forge.vllm_orchestrator import (
    AutoOrchestratorMiddleware,
    OrchestratorError,
    compose_loras_direct_sum,
)


def _run_inspect_models(models_path: Path) -> dict[str, Any]:
    if not models_path.is_file():
        raise FileNotFoundError(f"Models config not found: {models_path.as_posix()}")
    data = json.loads(models_path.read_text(encoding="utf-8"))
    profiles = data.get("model_profiles", {})
    if not isinstance(profiles, dict) or not profiles:
        raise ValueError(f"No model_profiles found in {models_path.as_posix()}")

    inspected: dict[str, Any] = {}
    for name, profile in profiles.items():
        inspected[name] = inspect_model_config(
            profile,
            gpu_arch="SM86",
            vram_gb=20.0,
            quant_scheme="awq_marlin",
            seq_len=4096,
            lora_alpha=30.0,
            profiles_path=models_path,
        )

    qwen_profile = profiles.get("qwen3.8-27b", {})
    qwen_quant = qwen_profile.get("quantization", {}) if isinstance(qwen_profile, dict) else {}
    protected_modules = qwen_quant.get(
        "protected_modules",
        [
            "linear_attn.in_proj_ba",
            "linear_attn.out_proj",
            "linear_attn.dt_bias",
            "linear_attn.A_log",
            "mlp.down_proj",
        ],
    )
    template_audit = audit_qwen38_template_and_quant(
        "{%- set reasoning_effort = reasoning_effort | default('xhigh') -%}",
        quant_config={
            "quant_method": "unsloth_dynamic_4bit",
            "dynamic_quant": True,
            "modules_to_not_convert": list(protected_modules),
        },
        auto_patch=True,
    )
    return {
        "models_path": models_path.as_posix(),
        "profiles": inspected,
        "qwen38_template_audit": {
            "xhigh_detected": template_audit["xhigh_detected"],
            "patched": template_audit["patched"],
            "quant_status": template_audit["quant_status"],
        },
    }


def _run_partition_swarm(datasets_path: Path, commercial_only: bool) -> dict[str, Any]:
    loras = build_124_lora_taxonomy(datasets_path)
    cartridges = build_245_cartridge_taxonomy(datasets_path, commercial_only=commercial_only)
    homelab_count = sum(
        1 for c in cartridges if c.get("scope") == "personal_homelab_cartridge_only"
    )
    nc_in_loras = sum(
        1
        for lora in loras
        if any("cc-by-nc" in str(lic).lower() or "-nc-" in str(lic).lower() for lic in lora.get("licenses", []))
    )
    return {
        "datasets_path": datasets_path.as_posix(),
        "commercial_only": bool(commercial_only),
        "total_loras": len(loras),
        "total_cartridges": len(cartridges),
        "homelab_only_cartridges": homelab_count,
        "cc_by_nc_in_loras": nc_in_loras,
    }


def _run_benchmark_kvtc(
    dim: int = 256, n_eval: int = 4, target_bits_per_dim: float = 1.0
) -> dict[str, Any]:
    rng = np.random.default_rng(2026 + dim)
    rank = min(16, dim // 2)
    basis = np.linalg.qr(rng.standard_normal((dim, rank)))[0].T
    decay = np.geomspace(4.5, 0.25, rank)

    def _gen(rows: int) -> np.ndarray:
        coeffs = rng.standard_normal((rows, rank))
        signal = coeffs @ (decay[:, None] * basis)
        noise = 0.015 * rng.standard_normal((rows, dim))
        return (signal + noise).astype(np.float32)

    cal_kv = _gen(64)
    eval_kv = _gen(n_eval)
    cal_ids = {f"cal_{i}" for i in range(64)}
    eval_ids = {f"eval_{i}" for i in range(n_eval)}

    codec = fit_kvtc_pca(
        cal_kv,
        calibration_ids=cal_ids,
        eval_ids=eval_ids,
        target_bits_per_dim=target_bits_per_dim,
    )
    metrics = evaluate_kvtc_roundtrip(eval_kv, codec)
    if metrics["compression_ratio"] < 16.0 or metrics["cosine_similarity"] < 0.995:
        raise RuntimeError(
            f"KVTC gate failed: ratio={metrics['compression_ratio']:.2f}, "
            f"cos={metrics['cosine_similarity']:.5f}"
        )
    metrics["avx1_safe"] = bool(codec["avx1_safe"])
    return metrics


def _run_verify_all(
    models_path: Path,
    datasets_path: Path,
    benchmarks_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    benchmarks = json.loads(benchmarks_path.read_text(encoding="utf-8"))

    # M1: Model Inspector
    m1 = _run_inspect_models(models_path)

    # M2: Cartridges++ & KVTC Codec
    ir = SelfStudyPackIR(
        pack_id="sunspec_40071",
        domain="energy_modbus",
        license="apache-2.0",
        replay_ratio=0.15,
        k_tokens=128,
        hidden_size=5120,
        dtype="bfloat16",
    )
    span_weights = compute_numeric_span_weights(["Set", "40071", "under", "§12", "light.turn_on"])
    rng = np.random.default_rng(17)
    e1 = rng.standard_normal((4, 16)).astype(np.float32)
    e2 = rng.standard_normal((4, 16)).astype(np.float32)
    _, sha_ab, sorted_ab = compose_cartridges([("cart_z", e2, "bfloat16"), ("cart_a", e1, "bfloat16")])
    kvtc_256 = _run_benchmark_kvtc(dim=256, n_eval=4)
    kvtc_128 = _run_benchmark_kvtc(dim=128, n_eval=8)

    # M3: 124-LoRA & 245+-Cartridge Partitioner + Benchmark Gates
    all_part = _run_partition_swarm(datasets_path, commercial_only=False)
    comm_part = _run_partition_swarm(datasets_path, commercial_only=True)
    if all_part["total_loras"] < 120 or comm_part["total_cartridges"] < 240:
        raise SwarmPartitionOrBenchmarkError("Partition counts below M3 minimum thresholds.")

    ref_pk = benchmarks["pass_pow_k"]["reference_check"]
    pass_pow_4 = compute_pass_pow_k(int(ref_pk["n"]), int(ref_pk["c"]), int(ref_pk["k"]))
    ece_sample = compute_ece_10bin(
        np.array([0.9, 0.85, 0.2, 0.1], dtype=np.float64),
        np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float64),
    )
    loop_res = detect_terminal_panic_loop(["git status", "pytest", "pytest", "pytest"], threshold=3)
    eval_scan = scan_eval_contamination(
        ["Home Assistant automation YAML sample"],
        {hash_eval_text("MMLU-Pro held-out question")},
    )
    repaired_quote = repair_tool_call_quotes(
        '{"name": "edit_file", "arguments": {"text": "x = "ok""}}'
    )
    json.loads(repaired_quote)

    # Orthogonal subspace SVD filter proof
    q_orth, _ = np.linalg.qr(rng.standard_normal((64, 24)))
    orth_sel = filter_orthogonal_subspaces(
        [
            ("lora-a", q_orth[:, :8]),
            ("lora-a-dup", q_orth[:, :8] + 1e-4 * q_orth[:, 8:16]),
            ("lora-b", q_orth[:, 8:16]),
        ],
        max_overlap=0.70,
        max_k=3,
    )

    # Direct-Sum exact matrix parity check
    d_in, d_out = 32, 24
    a1 = rng.standard_normal((8, d_in))
    b1 = rng.standard_normal((d_out, 8))
    a2 = rng.standard_normal((12, d_in))
    b2 = rng.standard_normal((d_out, 12))
    a_comp, b_comp = compose_loras_direct_sum([("l1", a1, b1), ("l2", a2, b2)], max_k=3, max_rank=48)
    x_vec = rng.standard_normal((d_in, 5))
    ds_diff = float(np.max(np.abs((b_comp @ a_comp) @ x_vec - ((b1 @ a1) @ x_vec + (b2 @ a2) @ x_vec))))
    if ds_diff >= 1e-6:
        raise OrchestratorError(f"Direct-Sum parity diff {ds_diff} >= 1e-6")

    # M4: 3-Turn Home Assistant Zigbee APC Hit
    mw = AutoOrchestratorMiddleware(datasets_path=datasets_path)
    sys_msg = {"role": "system", "content": "Home Assistant expert."}
    u1 = {"role": "user", "content": "Create a Home Assistant Zigbee automation YAML using light.turn_on and ESPHome MQTT."}
    r1 = mw.route_chat_request({"model": "auto", "messages": [sys_msg, u1], "reasoning_effort": "xhigh"})
    a1_msg = {"role": "assistant", "content": "Draft ready."}
    u2 = {"role": "user", "content": "Add an illuminance below 50 lux condition."}
    r2 = mw.route_chat_request({"model": "auto", "messages": [sys_msg, u1, a1_msg, u2]})
    a2_msg = {"role": "assistant", "content": "Condition added."}
    u3 = {"role": "user", "content": "Verify final YAML."}
    r3 = mw.route_chat_request({"model": "auto", "messages": [sys_msg, u1, a1_msg, u2, a2_msg, u3]})

    apc_ok = (
        r2["orchestrator_meta"]["apc_hit"] is True
        and r3["orchestrator_meta"]["apc_hit"] is True
        and r1["messages"] == r2["messages"][:2]
        and r2["messages"] == r3["messages"][:4]
    )
    if not apc_ok:
        raise OrchestratorError("M4 3-turn APC prefix invariance check failed.")

    # M5: Off-context bypass
    r_m5 = mw.route_chat_request(
        {"model": "auto", "messages": [{"role": "user", "content": "Write quicksort in Python"}]}
    )
    if r_m5["orchestrator_meta"]["selected_cartridges"] or r_m5["reasoning_effort"] != "low":
        raise OrchestratorError("M5 off-context zero-interference bypass check failed.")

    manifest = {
        "schema_version": "5.0.0",
        "status": "PASS",
        "m1_model_inspector": {
            "profiles_inspected": sorted(m1["profiles"].keys()),
            "qwen38_max_num_seqs": m1["profiles"]["qwen3.8-27b"]["max_num_seqs"],
            "inkling_effective_lora_alpha": m1["profiles"]["inkling-2-mini"]["effective_lora_alpha"],
            "qwen4_qsa_enabled": m1["profiles"]["qwen4-hybrid-moe"]["qsa_enabled"],
            "qwen38_template_audit": m1["qwen38_template_audit"],
        },
        "m2_cartridge_kvtc": {
            "replay_ratio": ir.replay_ratio,
            "numeric_span_weights": [float(w) for w in span_weights],
            "sorted_cartridge_ids": sorted_ab,
            "composed_sha256": sha_ab,
            "kvtc_4x256": kvtc_256,
            "kvtc_8x128": kvtc_128,
        },
        "m3_swarm_partition": {
            "total_loras": all_part["total_loras"],
            "total_cartridges_all": all_part["total_cartridges"],
            "total_cartridges_commercial_only": comm_part["total_cartridges"],
            "homelab_only_cartridges": all_part["homelab_only_cartridges"],
            "cc_by_nc_in_loras": all_part["cc_by_nc_in_loras"],
            "orthogonal_selected": orth_sel,
        },
        "m3_benchmark_gates": {
            "pass_pow_4": pass_pow_4,
            "ece_10bin_sample": ece_sample,
            "panic_loop_detected": bool(loop_res["loop_detected"]),
            "eval_contamination_clean": not bool(eval_scan["contaminated"]),
        },
        "m4_orchestrator_apc": {
            "direct_sum_max_abs_diff": ds_diff,
            "selected_loras": r1["orchestrator_meta"]["selected_loras"],
            "selected_cartridges": r1["orchestrator_meta"]["selected_cartridges"],
            "cartridge_margin": r1["orchestrator_meta"]["cartridge_margin"],
            "first_user_idx": r1["orchestrator_meta"]["first_user_idx"],
            "turn_1_to_3_apc_hit": apc_ok,
            "stop_tokens": r1["stop"],
            "reasoning_effort": r1["reasoning_effort"],
        },
        "m5_off_context_bypass": {
            "selected_loras": r_m5["orchestrator_meta"]["selected_loras"],
            "selected_cartridges_count": len(r_m5["orchestrator_meta"]["selected_cartridges"]),
            "cartridge_margin": r_m5["orchestrator_meta"]["cartridge_margin"],
            "reasoning_effort": r_m5["reasoning_effort"],
            "messages_untouched": "prompt_embeds" not in r_m5["messages"][0],
        },
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _run_train_swarm(
    datasets_path: Path,
    datasets_root: Path,
    output_dir: Path,
    qwen_gguf: Path | None = None,
    inkling_gguf: Path | None = None,
    workers: int = 60,
    commercial_only: bool = False,
    max_loras: int | None = None,
    max_cartridges: int | None = None,
    rank: int = 16,
    steps: int = 24,
    dry_run: bool = False,
    *,
    qwen4_gguf: Path | None = None,
    reuse_cartridges_dir: Path | None = None,
    distill_super_mini: bool = False,
    alpha: float | None = None,
    lr: float = 0.08,
) -> dict[str, Any]:
    if dry_run:
        loras = build_124_lora_taxonomy(datasets_path)
        cartridges = build_245_cartridge_taxonomy(datasets_path, commercial_only=commercial_only)
        if max_loras is not None:
            loras = loras[:max_loras]
        if max_cartridges is not None:
            cartridges = cartridges[:max_cartridges]

        reg_data = json.loads(datasets_path.read_text(encoding="utf-8"))
        present_sources = 0
        for src in reg_data.get("sources", []):
            slug = str(src.get("manifest_key") or "")
            bucket = str(src.get("bucket") or "")
            if (
                (datasets_root / "huggingface_shards" / f"{slug}.jsonl.gz").is_file()
                or (datasets_root / bucket / slug).exists()
            ):
                present_sources += 1

        homelab_nc = sum(
            1 for c in cartridges if c.get("scope") == "personal_homelab_cartridge_only"
        )
        arch_key = (
            "qwen4_35b_a3b"
            if qwen4_gguf is not None
            else ("qwen35" if qwen_gguf is not None else ("inkling2" if inkling_gguf is not None else None))
        )
        lora_subdir = (
            "loras_qwen4_35b_a3b"
            if qwen4_gguf is not None
            else ("loras_qwen35" if qwen_gguf is not None else ("loras_inkling2" if inkling_gguf is not None else None))
        )
        plan = {
            "status": "DRY_RUN",
            "datasets_path": datasets_path.as_posix(),
            "datasets_root": datasets_root.as_posix(),
            "datasets_root_exists": datasets_root.is_dir(),
            "sources_present_on_disk": present_sources,
            "sources_total": len(reg_data.get("sources", [])),
            "commercial_only": bool(commercial_only),
            "workers": int(workers),
            "total_loras": len(loras),
            "total_cartridges": len(cartridges),
            "homelab_nc_cartridges": homelab_nc,
            "architecture": arch_key,
            "lora_subdir": lora_subdir,
            "qwen_gguf": qwen_gguf.as_posix() if qwen_gguf is not None else None,
            "inkling_gguf": inkling_gguf.as_posix() if inkling_gguf is not None else None,
            "qwen4_gguf": qwen4_gguf.as_posix() if qwen4_gguf is not None else None,
            "reuse_cartridges_dir": reuse_cartridges_dir.as_posix() if reuse_cartridges_dir is not None else None,
            "distill_super_mini": bool(distill_super_mini),
        }
        output_dir.mkdir(parents=True, exist_ok=True)
        plan_path = output_dir / "dry_run_plan.json"
        plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        plan["dry_run_plan_path"] = plan_path.as_posix()
        return plan

    return train_all_swarm(
        datasets_registry=datasets_path,
        datasets_root=datasets_root,
        qwen_gguf=qwen_gguf,
        inkling_gguf=inkling_gguf,
        output_dir=output_dir,
        workers=workers,
        commercial_only=commercial_only,
        max_loras=max_loras,
        max_cartridges=max_cartridges,
        rank=rank,
        steps=steps,
        qwen4_gguf=qwen4_gguf,
        alpha=alpha,
        lr=lr,
        reuse_cartridges_dir=reuse_cartridges_dir,
        distill_super_mini=distill_super_mini,
    )


def _create_gateway_http_server(
    swarm_index_path: Path,
    host: str = "127.0.0.1",
    port: int = 8090,
    qwen_url: str = "http://127.0.0.1:8080",
    inkling_url: str = "http://127.0.0.1:8081",
    lora_scale: float = 0.35,
    cartridge_lru_capacity: int = 16,
    qwen4_url: str | None = None,
    backend_engine: str = "llama-cpp",
) -> ThreadingHTTPServer:
    gateway = load_swarm_gateway_from_index(
        swarm_index_path=swarm_index_path,
        qwen_backend_url=qwen_url,
        inkling_backend_url=inkling_url,
        lazy_cartridges=True,
        default_lora_scale=lora_scale,
        cartridge_lru_capacity=cartridge_lru_capacity,
    )
    gateway.configure_backend(
        backend_engine=backend_engine,
        qwen4_backend_url=qwen4_url,
    )

    class _GatewayHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0].rstrip("/")
            if path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "qwen_backend_url": gateway.qwen_backend_url,
                        "qwen4_backend_url": gateway.qwen4_backend_url,
                        "inkling_backend_url": gateway.inkling_backend_url,
                        "backend_engine": gateway.backend_engine,
                        "supports_runtime_lora": gateway.supports_runtime_lora,
                        "indexed_loras": gateway.orchestrator.lora_manager.indexed_lora_count,
                        "indexed_cartridges": gateway.orchestrator.indexed_cartridge_count,
                        "kvtc_cartridges": len(gateway._kvtc_cartridges),
                        "loaded_cartridge_lru_size": len(gateway._decompressed_cartridge_lru),
                        "cartridge_lru_capacity": gateway.cartridge_lru_capacity,
                        "lora_hotswap_calls": gateway.lora_hotswap_calls,
                        "lora_hotswap_skipped": gateway.lora_hotswap_skipped,
                    },
                )
                return
            if path == "/v1/models":
                qwen4_primary = (
                    gateway.backend_engine in {"strata", "seppia"}
                    or (gateway.qwen4_backend_url and gateway.qwen4_backend_url == gateway.qwen_backend_url)
                    or ("qwen4" in str(gateway.swarm_index_path).lower())
                )
                ordered_ids = (
                    ["qwen4-35b-a3b", "qwen3.8-27b", "inkling-2-mini", "auto", "auto-inkling"]
                    if qwen4_primary
                    else ["qwen3.8-27b", "qwen4-35b-a3b", "inkling-2-mini", "auto", "auto-inkling"]
                )
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {"id": mid, "object": "model", "owned_by": "swarm-gateway"}
                            for mid in ordered_ids
                        ],
                    },
                )
                return
            self._send_json(404, {"error": {"message": "Not found", "code": 404}})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0].rstrip("/")
            if path != "/v1/chat/completions":
                self._send_json(404, {"error": {"message": "Not found", "code": 404}})
                return
            try:
                content_len = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                content_len = 0
            raw_body = self.rfile.read(max(0, content_len))
            try:
                payload = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(
                    400,
                    {"error": {"message": "Malformed JSON request body", "type": "invalid_request_error", "code": 400}},
                )
                return
            if not isinstance(payload, dict):
                self._send_json(
                    400,
                    {"error": {"message": "Request body must be a JSON object", "type": "invalid_request_error", "code": 400}},
                )
                return
            status, resp = gateway.handle_chat_completions(payload)
            self._send_json(status, resp)

    return ThreadingHTTPServer((host, int(port)), _GatewayHandler)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cartridge-forge",
        description="Universal 124-LoRA Swarm & 245+ Cartridges++ / KVTC CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect-model", help="Inspect model profiles for SM86 & guards")
    p_inspect.add_argument("--models", required=True, help="Path to supported_models_v5.json")

    p_part = sub.add_parser("partition-swarm", help="Build 124-LoRA & 245+-Cartridge manifests")
    p_part.add_argument("--datasets", required=True, help="Path to commercial_datasets_v5.json")
    p_part.add_argument(
        "--commercial-only",
        action="store_true",
        help="Exclude personal_homelab_cartridge_only packs",
    )

    p_kvtc = sub.add_parser("benchmark-kvtc", help="Run AVX1-safe KVTC round-trip benchmark")
    p_kvtc.add_argument("--dim", type=int, default=256)
    p_kvtc.add_argument("--rows", type=int, default=4)

    p_verify = sub.add_parser("verify-all", help="Run full M1..M5 verification and write receipt")
    p_verify.add_argument("--models", required=True, help="Path to supported_models_v5.json")
    p_verify.add_argument("--datasets", required=True, help="Path to commercial_datasets_v5.json")
    p_verify.add_argument("--benchmarks", required=True, help="Path to benchmark_matrix_2026.json")
    p_verify.add_argument("--output", required=True, help="Output manifest JSON path")

    p_train = sub.add_parser(
        "train-swarm",
        help="Train 248 LoRAs and 260 KVTC Cartridges with MeMo reflection QA",
    )
    p_train.add_argument("--datasets", required=True, help="Path to commercial_datasets_v5.json")
    p_train.add_argument("--datasets-root", required=True, help="Root directory containing dataset buckets")
    p_train.add_argument("--qwen-gguf", default=None, help="Base Qwen3.8 GGUF path")
    p_train.add_argument("--inkling-gguf", default=None, help="Base Inkling-2 GGUF path")
    p_train.add_argument("--qwen4-gguf", default=None, help="Base Qwen4-35B-A3B GGUF path (shard-1 or single)")
    p_train.add_argument("--output-dir", required=True, help="Output directory for LoRAs, Cartridges, and swarm_index.json")
    p_train.add_argument("--reuse-cartridges-dir", default=None, help="Verify and reuse existing .kvtc cartridges instead of re-distilling")
    p_train.add_argument("--distill-super-mini", action="store_true", help="QR-SVD distill r=24, alpha=48 Super-Mini-Adapter for Qwen4-35B-A3B")
    p_train.add_argument("--workers", type=int, default=60, help="Worker processes (default: 60)")
    p_train.add_argument("--commercial-only", action="store_true", help="Exclude NC homelab cartridges")
    p_train.add_argument("--max-loras", type=int, default=None, help="Optional cap on LoRAs to train")
    p_train.add_argument("--max-cartridges", type=int, default=None, help="Optional cap on Cartridges to distill")
    p_train.add_argument("--rank", type=int, default=16, help="LoRA rank (default: 16)")
    p_train.add_argument("--alpha", type=float, default=None, help="LoRA alpha (default: 2*rank)")
    p_train.add_argument("--steps", type=int, default=24, help="Adam steps per LoRA (default: 24)")
    p_train.add_argument("--lr", type=float, default=0.08, help="Adam learning rate (default: 0.08)")
    p_train.add_argument("--dry-run", action="store_true", help="Validate taxonomy and disk datasets without training")

    p_serve = sub.add_parser(
        "serve-gateway",
        help="Serve dual-model swarm gateway over stdlib ThreadingHTTPServer",
    )
    p_serve.add_argument("--swarm-index", required=True, help="Path to trained swarm_index.json")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_serve.add_argument("--port", type=int, default=8090, help="Bind port (default: 8090)")
    p_serve.add_argument("--qwen-url", default="http://127.0.0.1:8080", help="Upstream Qwen backend URL")
    p_serve.add_argument(
        "--qwen4-url",
        default=None,
        help="Upstream Qwen4-35B-A3B backend URL (defaults to --qwen-url)",
    )
    p_serve.add_argument("--inkling-url", default="http://127.0.0.1:8081", help="Upstream Inkling backend URL")
    p_serve.add_argument(
        "--backend-engine",
        default="llama-cpp",
        choices=["llama-cpp", "llama.cpp", "vllm", "strata", "seppia", "sglang"],
        help="Upstream inference backend engine (default: llama-cpp)",
    )
    p_serve.add_argument("--lora-scale", type=float, default=0.35, help="Active LoRA adapter scale (default: 0.35)")
    p_serve.add_argument("--cartridge-lru", type=int, default=16, help="Max decompressed KVTC Cartridges in RAM (default: 16)")

    sub.add_parser(
        "detect-hardware",
        help="Probe OS/WSL2, CPU ISA flags (AVX1/F16C/AVX2/Metal), RAM, and CUDA GPU readiness",
    )

    p_install = sub.add_parser(
        "install",
        help="Download upstream GGUFs + Svobikl/lora-cartridge HF bundle, patch Jinja & swarm_index",
    )
    p_install.add_argument("--install-dir", default=".", help="Destination install directory (default: .)")
    p_install.add_argument("--profile", choices=INSTALL_PROFILES, default="basic", help="Bundle profile")
    p_install.add_argument("-m", "--model", choices=INSTALL_MODELS, default="both", help="Model selection")
    p_install.add_argument("--quant", default=None, help="Base GGUF quantization")
    p_install.add_argument("--qwen-quant", default=None, help="Override quantization for Qwen3.8-27B")
    p_install.add_argument("--inkling-quant", default=None, help="Override quantization for Inkling-2-Mini")
    p_install.add_argument("--qwen4-quant", default=None, help="Override quantization for Qwen4-35B-A3B")
    p_install.add_argument(
        "--engine",
        choices=INSTALL_ENGINES,
        default="auto",
        help="Inference engine (auto|strata|llama-cpp)",
    )
    p_install.add_argument(
        "--lang_pack",
        "--lang-pack",
        dest="lang_pack",
        default="none",
        help="Optional language LoRA pack(s) outside basic/scientific_full: none (default), cz, or full",
    )
    p_install.add_argument("--include-homelab", action="store_true", help="Also download 15 CC-BY-NC homelab cartridges")
    p_install.add_argument("--dry-run", action="store_true", help="Resolve hardware & download plan without network I/O")
    p_install.add_argument("--build-llama-cpp", action="store_true", help="Clone & build pinned llama.cpp with ISA-safe flags")
    p_install.add_argument("--build-strata", action="store_true", help="Clone, apply GGUF LoRA overlay, and build pinned Strata")
    p_install.add_argument("--build-engine", action="store_true", help="Build whichever engine is selected")
    p_install.add_argument(
        "--with-mlx",
        action="store_true",
        help="Opt-in (experimental): integrate external MLX backend and convert LoRAs to MLX safetensors",
    )
    p_install.add_argument(
        "--mlx-only",
        action="store_true",
        help="Opt-in macOS MLX/oMLX-only mode: skip upstream Qwen4 GGUF downloads",
    )
    p_install.add_argument(
        "--macos-omlx",
        action="store_true",
        help="Shortcut for macOS oMLX v0.8.6rc1 (256K + Lightning MTP + MLX-only Qwen4)",
    )

    return parser


def _cmd_train_swarm(args: argparse.Namespace) -> dict[str, Any]:
    return _run_train_swarm(
        datasets_path=Path(args.datasets),
        datasets_root=Path(args.datasets_root),
        output_dir=Path(args.output_dir),
        qwen_gguf=Path(args.qwen_gguf) if args.qwen_gguf else None,
        inkling_gguf=Path(args.inkling_gguf) if args.inkling_gguf else None,
        qwen4_gguf=Path(args.qwen4_gguf) if args.qwen4_gguf else None,
        reuse_cartridges_dir=Path(args.reuse_cartridges_dir) if args.reuse_cartridges_dir else None,
        distill_super_mini=bool(args.distill_super_mini),
        workers=int(args.workers),
        commercial_only=bool(args.commercial_only),
        max_loras=args.max_loras,
        max_cartridges=args.max_cartridges,
        rank=int(args.rank),
        alpha=float(args.alpha) if args.alpha is not None else None,
        steps=int(args.steps),
        lr=float(args.lr),
        dry_run=bool(args.dry_run),
    )


def _cmd_serve_gateway(args: argparse.Namespace) -> int:
    server = _create_gateway_http_server(
        swarm_index_path=Path(args.swarm_index),
        host=str(args.host),
        port=int(args.port),
        qwen_url=str(args.qwen_url),
        inkling_url=str(args.inkling_url),
        lora_scale=float(args.lora_scale),
        cartridge_lru_capacity=int(args.cartridge_lru),
        qwen4_url=str(args.qwen4_url) if args.qwen4_url else None,
        backend_engine=str(args.backend_engine),
    )
    print(
        json.dumps(
            {
                "status": "SERVING",
                "host": args.host,
                "port": int(server.server_address[1]),
                "backend_engine": str(args.backend_engine),
                "qwen4_url": str(args.qwen4_url) if args.qwen4_url else str(args.qwen_url),
                "swarm_index": Path(args.swarm_index).as_posix(),
            }
        ),
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def _cmd_detect_hardware() -> dict[str, Any]:
    hw = detect_hardware_profile()
    return {
        "status": "OK",
        "hardware_profile": hw,
        "llama_cmake_flags": resolve_llama_cmake_flags(hw),
        "vllm_launch_spec": resolve_vllm_launch_spec(hw, "qwen3.8-27b") if hw.get("vllm_ready") else None,
    }


def _cmd_install(args: argparse.Namespace, argv: list[str] | None) -> dict[str, Any]:
    raw_tokens = list(sys.argv[1:] if argv is None else argv)
    explicit_model = any(
        tok in {"-m", "--model"} or tok.startswith(("--model=", "-m="))
        for tok in raw_tokens
    )
    eff_model = "qwen4" if (args.macos_omlx and not explicit_model) else str(args.model)
    eff_mlx_only = bool(args.mlx_only or args.macos_omlx)
    eff_with_mlx = bool(args.with_mlx or eff_mlx_only)
    return run_install(
        install_dir=Path(args.install_dir),
        profile=str(args.profile),
        model=eff_model,
        quant=args.quant,
        qwen_quant=args.qwen_quant,
        inkling_quant=args.inkling_quant,
        qwen4_quant=args.qwen4_quant,
        engine=str(args.engine),
        lang_pack=str(args.lang_pack),
        include_homelab=bool(args.include_homelab),
        dry_run=bool(args.dry_run),
        build_llama_cpp=bool(args.build_llama_cpp),
        build_strata=bool(args.build_strata),
        build_engine=bool(args.build_engine),
        with_mlx=eff_with_mlx,
        mlx_only=eff_mlx_only,
    )


def _dispatch_cli_command(
    args: argparse.Namespace, parser: argparse.ArgumentParser, argv: list[str] | None
) -> dict[str, Any] | int:
    handlers = {
        "inspect-model": lambda: _run_inspect_models(Path(args.models)),
        "partition-swarm": lambda: _run_partition_swarm(Path(args.datasets), commercial_only=args.commercial_only),
        "benchmark-kvtc": lambda: _run_benchmark_kvtc(dim=args.dim, n_eval=args.rows),
        "verify-all": lambda: _run_verify_all(
            Path(args.models), Path(args.datasets), Path(args.benchmarks), Path(args.output)
        ),
        "train-swarm": lambda: _cmd_train_swarm(args),
        "detect-hardware": _cmd_detect_hardware,
        "install": lambda: _cmd_install(args, argv),
    }
    handler = handlers.get(args.command)
    if handler is not None:
        return handler()
    parser.print_help()
    return 2


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "serve-gateway":
            return _cmd_serve_gateway(args)
        result = _dispatch_cli_command(args, parser, argv)
        if isinstance(result, int):
            return result
    except Exception as exc:
        print(json.dumps({"status": "ERROR", "error": str(exc)}), file=sys.stderr)
        return 1

    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
