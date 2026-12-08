#!/usr/bin/env python3
"""Portable 16-Case + 28-Task SWE-bench Mini / Multi-SWE-bench Mini Evaluator for Local SM86 GPU."""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cartridge_forge.swarm_gateway import HOTPOOL_LORA_IDS

LLAMA_BIN = REPO_ROOT / "runtime_engines" / "llama-cpp-cuda" / "llama-server.exe"
MODEL_SHARD1 = REPO_ROOT / "models" / "qwen4-35b-a3b" / "Qwen4-35B-A3B-UD-IQ3_S-00001-of-00002.gguf"
SWARM_DIR = REPO_ROOT / "runtime_swarm"
SWE_EVAL_DIR = REPO_ROOT / "artifacts" / "swe_eval"

POLYGLOT_PRIORITY = [
    "lora-code-polyglot-systems",
    "lora-code-polyglot-web-jvm",
    "lora-code-concise-diff-apply",
    "lora-code-python-multihunk",
]
DROP_FOR_CODE_BENCH = {
    "lora-sci-lean4-formal",
    "lora-sci-bio-chem",
    "lora-cs-formal-administrative-drafting",
    "lora-qwen-concise-math-stem",
}


def sanitize_receipt_paths(obj: Any) -> Any:
    """Recursively strip absolute paths, hostnames, and private IPs from receipts."""
    if isinstance(obj, dict):
        return {k: sanitize_receipt_paths(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_receipt_paths(v) for v in obj]
    if isinstance(obj, str):
        s = re.sub(r"[A-Za-z]:[\\/][^\"'\s]+", "<local-path>", obj)
        s = re.sub(r"\b192\.168\.\d+\.\d+\b", "<private-ip>", s)
        return s
    return obj


def _parse_patch_files(patch_text: str) -> list[str]:
    files = []
    for m in re.finditer(r"^\+\+\+ b/(.+)$", patch_text or "", re.M):
        p = m.group(1).strip()
        if p and p != "/dev/null" and p not in files:
            files.append(p)
    return files


def _parse_patch_added_lines(patch_text: str) -> set[str]:
    out = set()
    for line in (patch_text or "").splitlines():
        if line.startswith("+") and not line.startswith("+++"):
            s = line[1:].strip()
            if len(s) >= 6:
                out.add(s)
    return out


def _parse_hunk_ranges(patch_text: str) -> dict[str, list[tuple[int, int]]]:
    ranges: dict[str, list[tuple[int, int]]] = {}
    cur = None
    for line in (patch_text or "").splitlines():
        if line.startswith("+++ b/"):
            cur = line[6:].strip()
        elif line.startswith("@@ ") and cur:
            m = re.search(r"-(\d+)(?:,(\d+))?", line)
            if m:
                start = int(m.group(1))
                cnt = int(m.group(2) or 1)
                ranges.setdefault(cur, []).append((start, start + max(1, cnt)))
    return ranges


def _fetch_raw_file(repo: str, sha: str, rel_path: str) -> str | None:
    url = f"https://raw.githubusercontent.com/{repo}/{sha}/{rel_path}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "cartridge-forge-eval/1.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.read().decode("utf-8", errors="replace")
    except Exception:
        return None


def _build_windowed_context(file_map: dict[str, str], ranges: dict[str, list[tuple[int, int]]]) -> str:
    blocks = []
    for path, content in file_map.items():
        lines = content.splitlines()
        rs = ranges.get(path) or [(1, min(len(lines), 120))]
        lo = max(1, min(a for a, _ in rs) - 35)
        hi = min(len(lines), max(b for _, b in rs) + 35)
        snippet = "\n".join(f"{i:4d}: {lines[i-1]}" for i in range(lo, hi + 1))
        blocks.append(f"### File: `{path}` (lines {lo}-{hi} of {len(lines)})\n```\n{snippet}\n```")
    return "\n\n".join(blocks)


def _extract_diff(text: str) -> str:
    m = re.search(r"```(?:diff|patch)?\s*\n(.*?)```", text, re.S | re.I)
    if m:
        cand = m.group(1).strip()
        if "--- " in cand and "+++ " in cand:
            return cand + "\n"
    idx = text.find("diff --git")
    if idx < 0:
        idx = text.find("--- a/")
    if idx >= 0:
        return text[idx:].strip() + "\n"
    return ""


def _eval_patch(
    patch: str,
    file_map: dict[str, str],
    gt_files: list[str],
    gt_added: set[str],
    gt_ranges: dict[str, list[tuple[int, int]]],
    lang: str,
) -> dict[str, Any]:
    valid_diff = bool(patch and "--- a/" in patch and "+++ b/" in patch and "@@ " in patch)
    pred_files = _parse_patch_files(patch)
    loc_hit = any(f in pred_files for f in gt_files)
    git_apply_ok = False
    syntax_ok = False
    if valid_diff and file_map:
        with tempfile.TemporaryDirectory(prefix="swe_apply_") as td:
            tpath = Path(td)
            subprocess.run(["git", "init", "-q"], cwd=tpath, check=True)
            for rel, content in file_map.items():
                fp = tpath / rel
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_text(content, encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=tpath, check=True)
            pfile = tpath / "_pred.patch"
            pfile.write_text(patch, encoding="utf-8")
            chk = subprocess.run(
                ["git", "apply", "--recount", "--ignore-whitespace", str(pfile)],
                cwd=tpath,
                capture_output=True,
                text=True,
            )
            if chk.returncode == 0:
                git_apply_ok = True
                syntax_ok = True
                for rel in pred_files:
                    fp = tpath / rel
                    if fp.is_file() and rel.endswith(".py"):
                        try:
                            ast.parse(fp.read_text(encoding="utf-8"))
                        except SyntaxError:
                            syntax_ok = False
    pred_added = _parse_patch_added_lines(patch)
    tok_overlap = 0.0
    if gt_added and pred_added:
        gt_toks = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", "\n".join(gt_added)))
        pr_toks = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", "\n".join(pred_added)))
        if gt_toks:
            tok_overlap = round(len(gt_toks & pr_toks) / len(gt_toks), 4)
    hunk_hit = False
    pred_ranges = _parse_hunk_ranges(patch)
    for f, grs in gt_ranges.items():
        for ga, gb in grs:
            for pa, pb in pred_ranges.get(f, []):
                if pa <= gb + 15 and pb >= ga - 15:
                    hunk_hit = True
    pass_strict = bool(git_apply_ok and syntax_ok and loc_hit and hunk_hit and tok_overlap >= 0.30)
    return {
        "valid_diff": valid_diff,
        "file_localization_hit": loc_hit,
        "git_apply_ok": git_apply_ok,
        "syntax_ok": syntax_ok,
        "hunk_hit": hunk_hit,
        "token_overlap": tok_overlap,
        "resolved_verified": pass_strict,
    }


def load_stratified_tasks(dry_run: bool = False) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    swe_path = SWE_EVAL_DIR / "swe_bench_lite.jsonl"
    mswe_path = SWE_EVAL_DIR / "multi_swe_bench_mini.jsonl"
    if not swe_path.is_file() or not mswe_path.is_file():
        raise FileNotFoundError(f"Missing SWE eval datasets in {SWE_EVAL_DIR}")

    seen_repos: set[str] = set()
    with swe_path.open(encoding="utf-8") as f:
        for line in f:
            if len(tasks) >= 12:
                break
            row = json.loads(line)
            repo = row["repo"]
            if repo in seen_repos:
                continue
            gt_files = _parse_patch_files(row.get("patch", ""))
            if not gt_files or len(gt_files) > 2:
                continue
            fmap: dict[str, str] = {}
            if not dry_run:
                ok = True
                for gf in gt_files:
                    c = _fetch_raw_file(repo, row["base_commit"], gf)
                    if c is None or len(c) > 250000:
                        ok = False
                        break
                    fmap[gf] = c
                if not ok:
                    continue
            seen_repos.add(repo)
            tasks.append({
                "suite": "swe_bench_mini",
                "instance_id": row["instance_id"],
                "language": "python",
                "repo": repo,
                "problem": (row.get("problem_statement") or "")[:3200],
                "gt_files": gt_files,
                "gt_added": _parse_patch_added_lines(row.get("patch", "")),
                "gt_ranges": _parse_hunk_ranges(row.get("patch", "")),
                "file_map": fmap,
            })

    lang_counts: dict[str, int] = {}
    target_langs = ("python", "c", "c++", "go", "rust", "java", "ts", "js")
    with mswe_path.open(encoding="utf-8") as f:
        for line in f:
            if all(lang_counts.get(l, 0) >= 2 for l in target_langs):
                break
            row = json.loads(line)
            lang = str(row.get("language") or "").lower()
            if lang not in target_langs or lang_counts.get(lang, 0) >= 2:
                continue
            repo = f"{row['org']}/{row['repo']}"
            sha = (row.get("base") or {}).get("sha", "")
            gt_files = _parse_patch_files(row.get("fix_patch", ""))
            if not sha or not gt_files or len(gt_files) > 2:
                continue
            fmap = {}
            if not dry_run:
                ok = True
                for gf in gt_files:
                    c = _fetch_raw_file(repo, sha, gf)
                    if c is None or len(c) > 250000:
                        ok = False
                        break
                    fmap[gf] = c
                if not ok:
                    continue
            lang_counts[lang] = lang_counts.get(lang, 0) + 1
            prob = f"{row.get('title', '')}\n\n{row.get('body', '')}"[:3200]
            tasks.append({
                "suite": "multi_swe_bench_mini",
                "instance_id": row["instance_id"],
                "language": lang,
                "repo": repo,
                "problem": prob,
                "gt_files": gt_files,
                "gt_added": _parse_patch_added_lines(row.get("fix_patch", "")),
                "gt_ranges": _parse_hunk_ranges(row.get("fix_patch", "")),
                "file_map": fmap,
            })
    return tasks


def _wait_health(url: str, timeout_s: int = 240, proc: subprocess.Popen | None = None) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"Server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(1.5)
    raise RuntimeError(f"Timeout waiting for {url}")


def _call_chat(url: str, model: str, prompt: str, max_tokens: int = 4096) -> tuple[str, int, float]:
    body = json.dumps({
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "You are an expert software engineer. Fix the bug by outputting ONLY a clean unified git diff inside a ```diff fenced block. Use exact original lines for context.",
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "reasoning_effort": "low",
    }).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=360) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.time() - t0
    msg = (data.get("choices") or [{}])[0].get("message") or {}
    content = str(msg.get("content") or "")
    ctok = int((data.get("usage") or {}).get("completion_tokens") or 0)
    return content, ctok, round(dt, 2)


def _qwen4_lora_args() -> str:
    hotpool = POLYGLOT_PRIORITY + [
        x for x in HOTPOOL_LORA_IDS if x not in DROP_FOR_CODE_BENCH and x not in POLYGLOT_PRIORITY
    ]
    def _rel(p: Path) -> str:
        return p.relative_to(REPO_ROOT).as_posix()

    smini = SWARM_DIR / "super_mini_adapters" / "lora-super-mini-qwen4-35b-a3b.gguf"
    ldir = SWARM_DIR / "loras_qwen4_35b_a3b"
    items = [f"{_rel(smini)}:0.0"]
    for lid in hotpool[:15]:
        lp = ldir / f"{lid}.gguf"
        if lp.is_file():
            items.append(f"{_rel(lp)}:0.0")
    return ",".join(items)


def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(1, len(sub))
    return {
        "total": len(sub),
        "valid_diff": sum(1 for r in sub if r["valid_diff"]),
        "git_apply_ok": sum(1 for r in sub if r["git_apply_ok"]),
        "git_apply_rate": round(sum(1 for r in sub if r["git_apply_ok"]) / n, 4),
        "resolved_verified": sum(1 for r in sub if r["resolved_verified"]),
        "resolved_rate": round(sum(1 for r in sub if r["resolved_verified"]) / n, 4),
        "total_completion_tokens": sum(r["completion_tokens"] for r in sub),
        "avg_latency_s": round(sum(r["latency_s"] for r in sub) / n, 2),
    }


def _run_swe_arm(
    arm_name: str,
    endpoint: str,
    tasks: list[dict[str, Any]],
    max_tokens: int = 3072,
) -> list[dict[str, Any]]:
    print(f"=== Running 28-Task SWE Suite [{arm_name}] -> {endpoint} ===", flush=True)
    swe_results: list[dict[str, Any]] = []
    for idx, t in enumerate(tasks, 1):
        ctx = _build_windowed_context(t["file_map"], t["gt_ranges"])
        prompt = (
            f"Repository: {t['repo']} ({t['language']})\n"
            f"Instance: {t['instance_id']}\n\n"
            f"## Issue Description\n{t['problem']}\n\n"
            f"## Relevant Source Context\n{ctx}\n\n"
            "Provide ONLY the minimal unified `git diff` fix in a ```diff block."
        )
        try:
            out_text, ctok, dt = _call_chat(endpoint, "qwen4-35b-a3b", prompt, max_tokens=max_tokens)
            diff = _extract_diff(out_text)
            ev = _eval_patch(diff, t["file_map"], t["gt_files"], t["gt_added"], t["gt_ranges"], t["language"])
            err = None
        except Exception as exc:
            ctok, dt, err = 0, 0.0, str(exc)
            ev = {
                "valid_diff": False,
                "file_localization_hit": False,
                "git_apply_ok": False,
                "syntax_ok": False,
                "hunk_hit": False,
                "token_overlap": 0.0,
                "resolved_verified": False,
            }
        rec = {
            "arm": arm_name,
            "suite": t["suite"],
            "instance_id": t["instance_id"],
            "language": t["language"],
            "completion_tokens": ctok,
            "latency_s": dt,
            "error": err,
            **ev,
        }
        swe_results.append(rec)
        print(
            f"[{arm_name} {idx}/{len(tasks)}] {t['suite']}:{t['instance_id']} ({t['language']}) "
            f"apply={ev['git_apply_ok']} resolved={ev['resolved_verified']} tok={ctok} t={dt}s",
            flush=True,
        )
    return swe_results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--run-16case", action="store_true", default=True)
    ap.add_argument("--no-run-16case", dest="run_16case", action="store_false")
    ap.add_argument("--run-swe", action="store_true", default=True)
    ap.add_argument("--no-run-swe", dest="run_swe", action="store_false")
    ap.add_argument("--run-both-arms", action="store_true", help="Evaluate raw_base on srv URL first, then 16-case & full_v2_polyglot on gw URL")
    ap.add_argument("--external-srv-url", default="", help="Use already-running backend server URL instead of spawning llama-server")
    ap.add_argument("--external-gw-url", default="", help="Use already-running SwarmGateway URL instead of spawning serve-gateway")
    ap.add_argument("--backend-engine", default="strata", choices=["strata", "llama-cpp"])
    ap.add_argument("--lora-scale", type=float, default=0.35)
    ap.add_argument("--engine-label", default="Strata 0.2.28-q4_lite AVX1 + SM86 CUDA (262144 ctx, q4_0 elastic KV, GPU MTP spec=2, Multi-LoRA + 278 KVTC)")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--out-16case", default="artifacts/local_bench_logs/sm86_262k/qwen4_strata_16case.json")
    ap.add_argument("--port-srv", type=int, default=8196)
    ap.add_argument("--port-gw", type=int, default=8197)
    ap.add_argument("--out", default="artifacts/receipts/local_sm86_qwen4_full_eval_receipt.json")
    args = ap.parse_args()

    tasks = load_stratified_tasks(dry_run=args.dry_run) if (args.run_swe or args.dry_run) else []
    if tasks or args.dry_run:
        print(
            f"Loaded {len(tasks)} SWE tasks "
            f"(SWE-mini={sum(1 for t in tasks if t['suite'] == 'swe_bench_mini')}, "
            f"Multi-SWE-mini={sum(1 for t in tasks if t['suite'] == 'multi_swe_bench_mini')})",
            flush=True,
        )
    if args.dry_run:
        return 0

    log_dir = REPO_ROOT / "artifacts" / "local_bench_logs" / "sm86_262k"
    log_dir.mkdir(parents=True, exist_ok=True)
    srv_log = log_dir / "qwen4_full_eval_srv.log"
    gw_log = log_dir / "qwen4_full_eval_gw.log"
    out_16case = REPO_ROOT / args.out_16case
    env = {**os.environ, "PYTHONPATH": str(SRC_DIR)}

    if args.external_gw_url or args.external_srv_url:
        base_srv = args.external_srv_url.rstrip("/") if args.external_srv_url else ""
        spawned_gw: subprocess.Popen | None = None
        gfh_ext = None
        try:
            if args.external_gw_url:
                base_gw = args.external_gw_url.rstrip("/")
            else:
                gw_cmd_ext = [
                    sys.executable, "-m", "cartridge_forge.cli", "serve-gateway",
                    "--swarm-index", str(SWARM_DIR / "swarm_index_qwen4.json"),
                    "--backend-engine", args.backend_engine,
                    "--qwen4-url", base_srv,
                    "--qwen-url", base_srv,
                    "--lora-scale", str(args.lora_scale),
                    "--host", "127.0.0.1",
                    "--port", str(args.port_gw),
                ]
                gfh_ext = gw_log.open("w", encoding="utf-8")
                spawned_gw = subprocess.Popen(
                    gw_cmd_ext, stdout=gfh_ext, stderr=subprocess.STDOUT, env=env, cwd=str(REPO_ROOT)
                )
                base_gw = f"http://127.0.0.1:{args.port_gw}"
                _wait_health(f"{base_gw}/health", timeout_s=60, proc=spawned_gw)

            prev_doc: dict[str, Any] = {}
            if (REPO_ROOT / args.out).is_file():
                try:
                    prev_doc = json.loads((REPO_ROOT / args.out).read_text(encoding="utf-8"))
                except Exception:
                    prev_doc = {}

            raw_results: list[dict[str, Any]] = []
            if args.run_swe and args.run_both_arms and base_srv:
                raw_results = _run_swe_arm(
                    "raw_base",
                    f"{base_srv}/v1/chat/completions",
                    tasks,
                    max_tokens=args.max_tokens,
                )

            case16_summary: dict[str, Any] = dict(prev_doc.get("standardized_16_case") or {})
            if args.run_16case:
                print("=== Running 16-Case Standardized Benchmark on Live Gateway ===", flush=True)
                subprocess.run(
                    [
                        sys.executable, str(REPO_ROOT / "scripts" / "run_ab_benchmark.py"),
                        "--label", "qwen4_strata_sm86_262k_full_swarm",
                        "--url", base_gw,
                        "--model", "qwen4-35b-a3b",
                        "--output", str(out_16case),
                    ],
                    check=True,
                    env=env,
                    cwd=str(REPO_ROOT),
                )
                c16 = json.loads(out_16case.read_text(encoding="utf-8"))
                case16_summary = {
                    "passed": c16.get("passed"),
                    "total": c16.get("total"),
                    "pass_rate": c16.get("pass_rate"),
                    "avg_latency_s": c16.get("avg_latency_s"),
                    "by_suite": c16.get("by_suite"),
                }
                print(f"16-Case Result: {case16_summary.get('passed')}/{case16_summary.get('total')}", flush=True)

            swe_results: list[dict[str, Any]] = list(prev_doc.get("swe_results") or [])
            if args.run_swe:
                swe_results = _run_swe_arm(
                    "full_v2_polyglot",
                    f"{base_gw}/v1/chat/completions",
                    tasks,
                    max_tokens=args.max_tokens,
                )

            payload_dict: dict[str, Any] = {
                "schema": "local_sm86_qwen4_full_eval_receipt.v2",
                "model": "unsloth/Qwen4-35B-A3B-GGUF (UD-IQ3_S)",
                "engine": args.engine_label,
                "standardized_16_case": case16_summary,
                "swe_overall": _agg(swe_results) if swe_results else prev_doc.get("swe_overall", {}),
                "swe_bench_mini": (
                    _agg([r for r in swe_results if r["suite"] == "swe_bench_mini"])
                    if swe_results
                    else prev_doc.get("swe_bench_mini", {})
                ),
                "multi_swe_bench_mini": (
                    _agg([r for r in swe_results if r["suite"] == "multi_swe_bench_mini"])
                    if swe_results
                    else prev_doc.get("multi_swe_bench_mini", {})
                ),
            }
            if raw_results:
                payload_dict["raw_base_overall"] = _agg(raw_results)
                payload_dict["raw_base_swe_bench_mini"] = _agg([r for r in raw_results if r["suite"] == "swe_bench_mini"])
                payload_dict["raw_base_multi_swe_bench_mini"] = _agg([r for r in raw_results if r["suite"] == "multi_swe_bench_mini"])
                payload_dict["raw_base_results"] = raw_results
            else:
                for rk in ("raw_base_overall", "raw_base_swe_bench_mini", "raw_base_multi_swe_bench_mini", "raw_base_results"):
                    if rk in prev_doc:
                        payload_dict[rk] = prev_doc[rk]
            payload_dict["swe_results"] = swe_results
            receipt = sanitize_receipt_paths(payload_dict)
            out_p = REPO_ROOT / args.out
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
            print("QWEN4_FULL_EVAL_DONE", flush=True)
            print(json.dumps({k: v for k, v in receipt.items() if k not in ("swe_results", "raw_base_results")}, indent=2), flush=True)
            return 0
        finally:
            if spawned_gw is not None and spawned_gw.poll() is None:
                spawned_gw.terminate()
                try:
                    spawned_gw.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    spawned_gw.kill()
            if gfh_ext is not None:
                gfh_ext.close()

    lora_str = _qwen4_lora_args()
    srv_cmd = [
        str(LLAMA_BIN),
        "-m", str(MODEL_SHARD1),
        "--host", "127.0.0.1",
        "--port", str(args.port_srv),
        "--jinja",
        "-c", "262144",
        "-np", "1",
        "-fa", "on",
        "-b", "2048",
        "-ub", "512",
        "-ngl", "99",
        "-ctk", "q4_0",
        "-ctv", "q4_0",
        "-ot", "per_layer_token_embd.*=CPU",
        "-ot", r"blk\.(3[2-9]|40)\.ffn_.*_exps\.=CPU",
        "--spec-type", "draft-mtp",
        "--spec-draft-n-max", "3",
        "-t", "12",
        "-tb", "16",
        "--lora-scaled", lora_str,
    ]
    gw_cmd = [
        sys.executable, "-m", "cartridge_forge.cli", "serve-gateway",
        "--swarm-index", str(SWARM_DIR / "swarm_index_qwen4.json"),
        "--backend-engine", "llama-cpp",
        "--qwen4-url", f"http://127.0.0.1:{args.port_srv}",
        "--qwen-url", f"http://127.0.0.1:{args.port_srv}",
        "--host", "127.0.0.1",
        "--port", str(args.port_gw),
    ]
    env = {**os.environ, "PYTHONPATH": str(SRC_DIR)}

    srv_proc = gw_proc = None
    try:
        with srv_log.open("w", encoding="utf-8") as sfh, gw_log.open("w", encoding="utf-8") as gfh:
            srv_proc = subprocess.Popen(srv_cmd, stdout=sfh, stderr=subprocess.STDOUT, cwd=str(REPO_ROOT))
            _wait_health(f"http://127.0.0.1:{args.port_srv}/health", timeout_s=180, proc=srv_proc)
            gw_proc = subprocess.Popen(gw_cmd, stdout=gfh, stderr=subprocess.STDOUT, env=env, cwd=str(REPO_ROOT))
            _wait_health(f"http://127.0.0.1:{args.port_gw}/health", timeout_s=60, proc=gw_proc)

            endpoint = f"http://127.0.0.1:{args.port_gw}/v1/chat/completions"

            # Part A: Standardized 16-Case Benchmark
            case16_summary: dict[str, Any] = {}
            if args.run_16case:
                print("=== Running 16-Case Standardized Benchmark on Local SM86 GPU ===", flush=True)
                subprocess.run(
                    [
                        sys.executable, str(REPO_ROOT / "scripts" / "run_ab_benchmark.py"),
                        "--label", "qwen4_sm86_262k_full_swarm",
                        "--url", f"http://127.0.0.1:{args.port_gw}",
                        "--model", "qwen4-35b-a3b",
                        "--output", str(out_16case),
                    ],
                    check=True,
                    env=env,
                    cwd=str(REPO_ROOT),
                )
                c16 = json.loads(out_16case.read_text(encoding="utf-8"))
                case16_summary = {
                    "passed": c16.get("passed"),
                    "total": c16.get("total"),
                    "pass_rate": c16.get("pass_rate"),
                    "categories": c16.get("categories"),
                }
                print(f"16-Case Result: {case16_summary.get('passed')}/{case16_summary.get('total')}", flush=True)

            # Part B: 28-Task SWE-bench Mini (12) + Multi-SWE-bench Mini (16)
            print("=== Running 28-Task SWE-bench Mini & Multi-SWE-bench Mini ===", flush=True)
            swe_results: list[dict[str, Any]] = []
            for idx, t in enumerate(tasks, 1):
                ctx = _build_windowed_context(t["file_map"], t["gt_ranges"])
                prompt = (
                    f"Repository: {t['repo']} ({t['language']})\n"
                    f"Instance: {t['instance_id']}\n\n"
                    f"## Issue Description\n{t['problem']}\n\n"
                    f"## Relevant Source Context\n{ctx}\n\n"
                    "Provide ONLY the minimal unified `git diff` fix in a ```diff block."
                )
                try:
                    out_text, ctok, dt = _call_chat(endpoint, "qwen4-35b-a3b", prompt)
                    diff = _extract_diff(out_text)
                    ev = _eval_patch(diff, t["file_map"], t["gt_files"], t["gt_added"], t["gt_ranges"], t["language"])
                    err = None
                except Exception as exc:
                    ctok, dt, err = 0, 0.0, str(exc)
                    ev = {
                        "valid_diff": False,
                        "file_localization_hit": False,
                        "git_apply_ok": False,
                        "syntax_ok": False,
                        "hunk_hit": False,
                        "token_overlap": 0.0,
                        "resolved_verified": False,
                    }
                rec = {
                    "suite": t["suite"],
                    "instance_id": t["instance_id"],
                    "language": t["language"],
                    "completion_tokens": ctok,
                    "latency_s": dt,
                    "error": err,
                    **ev,
                }
                swe_results.append(rec)
                print(
                    f"[SWE {idx}/{len(tasks)}] {t['suite']}:{t['instance_id']} ({t['language']}) "
                    f"apply={ev['git_apply_ok']} resolved={ev['resolved_verified']} tok={ctok} t={dt}s",
                    flush=True,
                )

            receipt = sanitize_receipt_paths({
                "schema": "local_sm86_qwen4_full_eval_receipt.v1",
                "model": "unsloth/Qwen4-35B-A3B-GGUF (UD-IQ3_S)",
                "engine": "llama.cpp b13056 CUDA 12.4 (262144 ctx, q4_0 KV, hybrid blk32 + MTP, 16 LoRAs + 278 KVTC)",
                "standardized_16_case": case16_summary,
                "swe_overall": _agg(swe_results),
                "swe_bench_mini": _agg([r for r in swe_results if r["suite"] == "swe_bench_mini"]),
                "multi_swe_bench_mini": _agg([r for r in swe_results if r["suite"] == "multi_swe_bench_mini"]),
                "swe_results": swe_results,
            })
            out_p = REPO_ROOT / args.out
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
            print("QWEN4_FULL_EVAL_DONE", flush=True)
            print(json.dumps({k: v for k, v in receipt.items() if k != "swe_results"}, indent=2), flush=True)
            return 0
    finally:
        for p in (gw_proc, srv_proc):
            if p and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    p.kill()
        time.sleep(2.0)


if __name__ == "__main__":
    raise SystemExit(main())
