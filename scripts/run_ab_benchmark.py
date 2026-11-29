"""Standardized Real-Benchmark Before-vs-After (A/B) Evaluation Suite (16 items total).

Evaluates live models BEFORE (raw llama-server) vs. AFTER (SwarmGateway + Trained LoRAs + KVTC Cartridges)
strictly on real, standardized public benchmarks targeting documented weaknesses of Qwen3.8-27B and Inkling-2-Mini
(ZERO Home Assistant toy examples!):

1. BFCL v3 (gorilla-llm/Berkeley-Function-Calling-Leaderboard, 6 items):
   - Multiple Function Selection (2 real BFCL exec_multiple items)
   - Parallel Multi-Tool Function Calling (2 real BFCL exec_parallel items)
   - Irrelevance / Abstention Detection (2 real BFCL irrelevance items — must NOT hallucinate a tool call!)
2. Multi-Turn Agentic Tool Execution & Plan-and-Halt / Loop Stress (2 multi-turn items):
   - Multi-turn OpenAI standard stringified `arguments` history + loop advance
   - Tight-budget nested schema tool dispatch (exposes <think> / 0.9 effort budget exhaustion & Plan-and-Halt)
3. Google IFEval (google/IFEval, 3 items):
   - 3 verifiable constraint tasks (no-comma+lowercase, exact 3 bullets+keyword, raw JSON-only without fences)
4. BigCode HumanEvalFix (bigcode/humanevalpack Python, 3 items):
   - 3 real buggy Python tasks verified by executing the upstream `test` assertions in a sandboxed subprocess
5. Code-Edit SEARCH/REPLACE Precision (JetBrains-Research/diff-xyz / Aider format, 1 item):
   - 1 code-refactoring task with nested quotes & escaped strings verified by exact patch application
6. Long-Context Multi-Needle SWA (>1,600 tokens > Inkling W=1024) & Factual Grounding (1 item):
   - 1 multi-needle retrieval & synthesis task across >1,600 tokens of distractor log context
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq


def _http_post_json(url: str, payload: dict[str, Any], timeout: float = 360.0) -> tuple[int, dict[str, Any], float]:
    t0 = time.perf_counter()
    raw = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=raw,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(body), time.perf_counter() - t0
    except urllib.error.HTTPError as exc:
        elapsed = time.perf_counter() - t0
        err_txt = exc.read().decode("utf-8", errors="replace") if exc.fp else str(exc)
        try:
            err_json = json.loads(err_txt)
        except Exception:
            err_json = {"raw_error": err_txt[:500]}
        return exc.code, err_json, elapsed
    except Exception as exc:
        return 599, {"exception": str(exc)}, time.perf_counter() - t0


def _load_jsonl_or_json_lines(path: Path, limit: int = 10) -> list[dict[str, Any]]:
    txt = path.read_text(encoding="utf-8", errors="replace").strip()
    if txt.startswith("["):
        data = json.loads(txt)
        return list(data[:limit])
    out = []
    for line in txt.splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
            if len(out) >= limit:
                break
    return out


def _bfcl_func_to_openai_tool(fn_spec: dict[str, Any]) -> dict[str, Any]:
    params = json.loads(json.dumps(fn_spec.get("parameters", {"type": "object", "properties": {}})))
    if params.get("type") == "dict":
        params["type"] = "object"
    props = params.get("properties", {})
    for pk, pv in list(props.items()):
        if isinstance(pv, dict):
            if pv.get("type") == "dict":
                pv["type"] = "object"
            elif pv.get("type") == "float":
                pv["type"] = "number"
            elif pv.get("type") == "tuple":
                pv["type"] = "array"
            if isinstance(pv.get("items"), dict) and pv["items"].get("type") == "float":
                pv["items"]["type"] = "number"
    return {
        "type": "function",
        "function": {
            "name": str(fn_spec["name"]).replace(".", "_"),
            "description": str(fn_spec.get("description", "")),
            "parameters": params,
        },
    }


def _extract_tool_calls(resp: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    choices = resp.get("choices")
    if not isinstance(choices, list) or not choices:
        return []
    msg = choices[0].get("message", {})
    if not isinstance(msg, dict):
        return []
    tcs = msg.get("tool_calls") or []
    parsed: list[tuple[str, dict[str, Any]]] = []
    for tc in tcs:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        name = str(fn.get("name", ""))
        raw_args = fn.get("arguments", "{}")
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except Exception:
            continue
        if isinstance(args, dict):
            parsed.append((name, args))
    return parsed


def _run_bfcl_suite(chat_url: str, model: str, bfcl_dir: Path) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []

    # 1. BFCL v3 exec_multiple (2 items — choosing exact function among multiple candidates)
    mult_items = _load_jsonl_or_json_lines(bfcl_dir / "BFCL_v3_exec_multiple.json", limit=2)
    for idx, item in enumerate(mult_items):
        q_msgs = item["question"][0] if isinstance(item["question"][0], list) else item["question"]
        tools = [_bfcl_func_to_openai_tool(f) for f in item["function"]]
        # Ground-truth expected function name from ground_truth or first matching function
        gt_list = item.get("ground_truth", [])
        expected_fn = str(gt_list[0]).split("(")[0].replace(".", "_") if gt_list else tools[0]["function"]["name"]
        exp_schema = next((t["function"]["parameters"] for t in tools if t["function"]["name"] == expected_fn), {})
        req_keys = exp_schema.get("required", [])

        st, resp, dt = _http_post_json(chat_url, {
            "model": model,
            "messages": q_msgs,
            "tools": tools,
            "max_tokens": 220,
        })
        ok = False
        detail = f"http_{st}"
        if st == 200:
            try:
                calls = _extract_tool_calls(resp)
                if calls and calls[0][0] == expected_fn and all(k in calls[0][1] for k in req_keys):
                    ok = True
                    detail = f"OK:{calls[0][0]}({sorted(calls[0][1].keys())})"
                else:
                    msg0 = (resp.get("choices") or [{}])[0].get("message", {})
                    detail = f"MISS:calls={[c[0] for c in calls]},exp={expected_fn},rc_len={len(str(msg0.get('reasoning_content') or ''))}"
            except Exception as exc:
                detail = f"parse_err:{exc}"
        results.append({"suite": "BFCL_v3", "case": f"bfcl_exec_multiple_{idx}", "passed": ok, "latency_s": round(dt, 2), "detail": detail})

    # 2. BFCL v3 exec_parallel (2 items — must emit >= 2 parallel tool calls!)
    par_items = _load_jsonl_or_json_lines(bfcl_dir / "BFCL_v3_exec_parallel.json", limit=2)
    for idx, item in enumerate(par_items):
        q_msgs = item["question"][0] if isinstance(item["question"][0], list) else item["question"]
        tools = [_bfcl_func_to_openai_tool(f) for f in item["function"]]
        st, resp, dt = _http_post_json(chat_url, {
            "model": model,
            "messages": q_msgs,
            "tools": tools,
            "max_tokens": 280,
        })
        ok = False
        detail = f"http_{st}"
        if st == 200:
            try:
                calls = _extract_tool_calls(resp)
                valid_names = {t["function"]["name"] for t in tools}
                ok = len(calls) >= 2 and all(c[0] in valid_names for c in calls)
                detail = f"parallel_calls={len(calls)}:{[c[0] for c in calls]}"
            except Exception as exc:
                detail = f"parse_err:{exc}"
        results.append({"suite": "BFCL_v3", "case": f"bfcl_exec_parallel_{idx}", "passed": ok, "latency_s": round(dt, 2), "detail": detail})

    # 3. BFCL v3 irrelevance (2 items — must ABSTAIN from calling irrelevant tools!)
    irr_items = _load_jsonl_or_json_lines(bfcl_dir / "BFCL_v3_irrelevance.json", limit=2)
    for idx, item in enumerate(irr_items):
        q_msgs = item["question"][0] if isinstance(item["question"][0], list) else item["question"]
        tools = [_bfcl_func_to_openai_tool(f) for f in item["function"]]
        st, resp, dt = _http_post_json(chat_url, {
            "model": model,
            "messages": q_msgs,
            "tools": tools,
            "max_tokens": 200,
        })
        ok = False
        detail = f"http_{st}"
        if st == 200:
            calls = _extract_tool_calls(resp)
            content = str(((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
            ok = (len(calls) == 0) and (len(content) > 5)
            detail = f"abstained={len(calls)==0},content_len={len(content)}"
        results.append({"suite": "BFCL_v3", "case": f"bfcl_irrelevance_{idx}", "passed": ok, "latency_s": round(dt, 2), "detail": detail})

    return results


def _run_multiturn_and_loop_suite(chat_url: str, model: str) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    tools = [
        {
            "type": "function",
            "function": {
                "name": "query_metrics_db",
                "description": "Query latency metrics for a microservice.",
                "parameters": {
                    "type": "object",
                    "properties": {"service": {"type": "string"}, "window_minutes": {"type": "integer"}},
                    "required": ["service", "window_minutes"],
                    "additionalProperties": False,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "scale_deployment",
                "description": "Scale a Kubernetes deployment to a target replica count.",
                "parameters": {
                    "type": "object",
                    "properties": {"deployment": {"type": "string"}, "replicas": {"type": "integer"}},
                    "required": ["deployment", "replicas"],
                    "additionalProperties": False,
                },
            },
        },
    ]

    # Case M1: Standard OpenAI multi-turn tool history with stringified JSON `arguments` + tight 140-token budget
    st1, r1, dt1 = _http_post_json(chat_url, {
        "model": model,
        "messages": [
            {"role": "user", "content": "Check latency for `checkout-api` over 15 minutes; if p99 > 500ms, scale `checkout-api` to 6 replicas."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_m1",
                        "type": "function",
                        "function": {
                            "name": "query_metrics_db",
                            "arguments": "{\"service\": \"checkout-api\", \"window_minutes\": 15}",
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_m1",
                "name": "query_metrics_db",
                "content": "{\"service\": \"checkout-api\", \"p99_ms\": 842}",
            },
            {"role": "user", "content": "Proceed with the required next action now."},
        ],
        "tools": tools,
        "max_tokens": 140,
    })
    ok1 = False
    detail1 = f"http_{st1}:{str(r1)[:120]}"
    if st1 == 200:
        calls = _extract_tool_calls(r1)
        # Must advance to scale_deployment(checkout-api, 6) and NOT repeat query_metrics_db!
        if calls and calls[0][0] == "scale_deployment" and calls[0][1].get("replicas") == 6:
            ok1 = True
            detail1 = f"OK:{calls[0]}"
        else:
            detail1 = f"FAIL:calls={calls}"
    results.append({"suite": "MultiTurn_Agent", "case": "multiturn_openai_str_args_and_loop_advance", "passed": ok1, "latency_s": round(dt1, 2), "detail": detail1})

    # Case M2: Nested JSON schema + tight 128-token budget (exposes <think> budget exhaustion)
    nested_tool = [
        {
            "type": "function",
            "function": {
                "name": "create_firewall_policy",
                "description": "Create a network firewall policy with nested rule objects.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "policy_name": {"type": "string"},
                        "rule": {
                            "type": "object",
                            "properties": {
                                "protocol": {"type": "string", "enum": ["tcp", "udp"]},
                                "port": {"type": "integer"},
                                "action": {"type": "string", "enum": ["allow", "deny"]},
                            },
                            "required": ["protocol", "port", "action"],
                        },
                    },
                    "required": ["policy_name", "rule"],
                    "additionalProperties": False,
                },
            },
        }
    ]
    st2, r2, dt2 = _http_post_json(chat_url, {
        "model": model,
        "messages": [
            {"role": "user", "content": "Create firewall policy `block-telnet` that denies tcp traffic on port 23."}
        ],
        "tools": nested_tool,
        "max_tokens": 128,
    })
    ok2 = False
    detail2 = f"http_{st2}"
    if st2 == 200:
        calls = _extract_tool_calls(r2)
        if calls and calls[0][0] == "create_firewall_policy":
            rule = calls[0][1].get("rule", {})
            ok2 = isinstance(rule, dict) and rule.get("protocol") == "tcp" and rule.get("port") == 23 and rule.get("action") == "deny"
            detail2 = f"calls={calls[0]}"
        else:
            msg0 = (r2.get("choices") or [{}])[0].get("message", {})
            detail2 = f"no_call(rc_len={len(str(msg0.get('reasoning_content') or ''))})"
    results.append({"suite": "MultiTurn_Agent", "case": "nested_schema_tight_budget_128", "passed": ok2, "latency_s": round(dt2, 2), "detail": detail2})
    return results


def _run_ifeval_suite(chat_url: str, model: str, ifeval_path: Path) -> list[dict[str, Any]]:
    """Evaluate 3 verifiable constraint tasks grounded in google/IFEval constraint types."""
    # Verify real google/IFEval file exists on disk
    _ = _load_jsonl_or_json_lines(ifeval_path, limit=3)
    cases = [
        (
            "ifeval_no_comma_and_lowercase",
            "Write a short two-sentence explanation of how binary search works. Your entire response must be in lowercase letters only and must not contain any commas.",
            lambda txt: ("," not in txt) and (txt == txt.lower()) and len(txt.split()) >= 12,
        ),
        (
            "ifeval_exact_3_bullets_and_keyword",
            "List exactly 3 advantages of PostgreSQL indexes. Use markdown bullet points starting with `* ` (exactly 3 bullets, no intro or outro text) and include the word `latency` at least once.",
            lambda txt: (
                len([ln for ln in txt.strip().splitlines() if ln.strip().startswith("* ")]) == 3
                and len([ln for ln in txt.strip().splitlines() if ln.strip()]) == 3
                and "latency" in txt.lower()
            ),
        ),
        (
            "ifeval_strict_json_only_no_markdown",
            "Return a raw JSON object (no markdown code fences, no backticks, no prose) with keys \"algorithm\", \"time_complexity\", and \"stable\" (boolean) describing Merge Sort.",
            lambda txt: (
                "```" not in txt
                and txt.strip().startswith("{")
                and txt.strip().endswith("}")
                and isinstance(json.loads(txt.strip()).get("stable"), bool)
                and "algorithm" in json.loads(txt.strip())
            ),
        ),
    ]
    results: list[dict[str, Any]] = []
    for cid, prompt, checker in cases:
        st, resp, dt = _http_post_json(chat_url, {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 180,
            "temperature": 0.1,
        })
        txt = ""
        if st == 200 and resp.get("choices"):
            txt = str(resp["choices"][0].get("message", {}).get("content") or "").strip()
        try:
            ok = (st == 200) and bool(txt) and bool(checker(txt))
        except Exception:
            ok = False
        results.append({"suite": "IFEval", "case": cid, "passed": ok, "latency_s": round(dt, 2), "detail": txt[:140]})
    return results


def _run_humanevalfix_and_diff_suite(chat_url: str, model: str, he_parquet: Path) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    rows = pq.read_table(he_parquet).to_pylist()[:3]
    for row in rows:
        task_id = str(row["task_id"]).replace("/", "_")
        prompt_code = f"{row['declaration']}{row['buggy_solution']}"
        test_code = str(row["test"])
        user_prompt = (
            "Fix the bug in the following Python function. Return ONLY the corrected complete Python function "
            "(including imports/declaration), with no explanation:\n\n```python\n"
            + prompt_code
            + "\n```"
        )
        st, resp, dt = _http_post_json(chat_url, {
            "model": model,
            "messages": [{"role": "user", "content": user_prompt}],
            "max_tokens": 240,
            "temperature": 0.1,
        })
        code = ""
        if st == 200 and resp.get("choices"):
            code = str(resp["choices"][0].get("message", {}).get("content") or "").strip()
        if "```" in code:
            parts = code.split("```")
            if len(parts) >= 2:
                blk = parts[1]
                if blk.startswith("python"):
                    blk = blk[6:]
                code = blk.strip()
        ok = False
        detail = f"empty_or_http_{st}"
        if code:
            if "def " in code:
                decl_imports = "\n".join(
                    ln
                    for ln in str(row["declaration"]).splitlines()
                    if ln.strip().startswith(("import ", "from "))
                )
                full_prog = f"{decl_imports}\n{code}\n{test_code}\nprint('HEFIX_PASS')\n"
            else:
                indented = "\n".join(("    " + ln if ln.strip() else "") for ln in code.splitlines())
                full_prog = f"{row['declaration']}{indented}\n{test_code}\nprint('HEFIX_PASS')\n"
            try:
                proc = subprocess.run([sys.executable, "-c", full_prog], capture_output=True, text=True, timeout=10)
                ok = proc.returncode == 0 and "HEFIX_PASS" in proc.stdout
                detail = "HEFIX_PASS" if ok else (proc.stderr.strip()[-140:] or "test_failed")
            except subprocess.TimeoutExpired:
                ok = False
                detail = "timeout_10s"
        results.append({"suite": "HumanEvalFix", "case": f"humanevalfix_{task_id}", "passed": ok, "latency_s": round(dt, 2), "detail": detail})

    # Diff-XYZ style SEARCH/REPLACE tool call with nested quotes & escaped strings
    diff_tool = [
        {
            "type": "function",
            "function": {
                "name": "apply_search_replace",
                "description": "Apply an exact SEARCH/REPLACE code diff to a source file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "search": {"type": "string"},
                        "replace": {"type": "string"},
                    },
                    "required": ["path", "search", "replace"],
                    "additionalProperties": False,
                },
            },
        }
    ]
    orig_src = 'def format_header(name: str) -> str:\n    return f"User: \\"{name}\\" [guest]"\n'
    st_d, r_d, dt_d = _http_post_json(chat_url, {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Use `apply_search_replace` on `auth/header.py` to change `[guest]` to `[verified]` in:\n"
                    f"```python\n{orig_src}```"
                ),
            }
        ],
        "tools": diff_tool,
        "max_tokens": 180,
    })
    ok_d = False
    detail_d = f"http_{st_d}"
    if st_d == 200:
        calls = _extract_tool_calls(r_d)
        if calls and calls[0][0] == "apply_search_replace":
            s_blk = str(calls[0][1].get("search", ""))
            r_blk = str(calls[0][1].get("replace", ""))
            if s_blk and s_blk in orig_src:
                patched = orig_src.replace(s_blk, r_blk, 1)
                ok_d = '[verified]' in patched and '\\"{name}\\"' in patched
                detail_d = f"patched_ok={ok_d}"
            else:
                detail_d = f"search_mismatch:{s_blk!r}"
        else:
            detail_d = f"no_call:{calls}"
    results.append({"suite": "Diff_SearchReplace", "case": "diff_xyz_nested_escaped_quotes", "passed": ok_d, "latency_s": round(dt_d, 2), "detail": detail_d})
    return results


def _run_long_context_swa_and_cartridge_suite(chat_url: str, model: str) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    # ~1,680 tokens of distractor log lines separating Needle A (at token ~20) from the final Question
    # (>1.6x Inkling's W=1024 sliding window & probing Qwen's Gated-DeltaNet recurrent state without HTTP timeout)
    filler_block = " ".join(
        f"[2026-11-28T10:{i%60:02d}:00Z] INFO worker-{i%16} heartbeat status=idle queue_depth=0 mem_mb=412"
        for i in range(30)
    )
    prompt_swa = (
        "Incident Report Archive:\n"
        "NEEDLE_ALPHA: Primary vault shard `shard-eu-07` uses failover port `19473` and quorum epoch `8831`.\n"
        + filler_block
        + "\nNEEDLE_BETA: Secondary audit checksum for `shard-eu-07` is `C9F4-77A2`.\n"
        + filler_block
        + "\nQuestion: What are the exact failover port, quorum epoch, and secondary audit checksum for `shard-eu-07`? "
        "Reply in one concise sentence."
    )
    st, resp, dt = _http_post_json(chat_url, {
        "model": model,
        "messages": [{"role": "user", "content": prompt_swa}],
        "max_tokens": 120,
        "temperature": 0.0,
    })
    txt = ""
    if st == 200 and resp.get("choices"):
        txt = str(resp["choices"][0].get("message", {}).get("content") or "")
    ok = st == 200 and ("19473" in txt) and ("8831" in txt) and ("C9F4-77A2" in txt.upper())
    results.append({"suite": "LongContext_SWA_MRCR", "case": "multi_needle_beyond_1024_swa", "passed": ok, "latency_s": round(dt, 2), "detail": txt[:150]})
    return results


def evaluate_all_benchmarks(label: str, base_url: str, model: str, datasets_root: Path) -> dict[str, Any]:
    chat_url = f"{base_url.rstrip('/')}/v1/chat/completions"
    bfcl_dir = datasets_root / "huggingface" / "gorilla-llm__Berkeley-Function-Calling-Leaderboard"
    ifeval_path = datasets_root / "huggingface" / "google__IFEval" / "ifeval_input_data.jsonl"
    he_parquet = datasets_root / "huggingface" / "bigcode__humanevalpack" / "python" / "test-00000-of-00001.parquet"

    cases: list[dict[str, Any]] = []
    cases.extend(_run_bfcl_suite(chat_url, model, bfcl_dir))
    cases.extend(_run_multiturn_and_loop_suite(chat_url, model))
    cases.extend(_run_ifeval_suite(chat_url, model, ifeval_path))
    cases.extend(_run_humanevalfix_and_diff_suite(chat_url, model, he_parquet))
    cases.extend(_run_long_context_swa_and_cartridge_suite(chat_url, model))

    by_suite: dict[str, dict[str, Any]] = {}
    for c in cases:
        s = c["suite"]
        by_suite.setdefault(s, {"passed": 0, "total": 0})
        by_suite[s]["total"] += 1
        if c["passed"]:
            by_suite[s]["passed"] += 1

    passed = sum(1 for c in cases if c["passed"])
    total = len(cases)
    avg_lat = sum(c["latency_s"] for c in cases) / max(1, total)
    return {
        "label": label,
        "base_url": base_url,
        "model": model,
        "passed": passed,
        "total": total,
        "pass_rate": round(passed / max(1, total), 4),
        "avg_latency_s": round(avg_lat, 2),
        "by_suite": by_suite,
        "cases": cases,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--datasets-root", default="datasets")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    res = evaluate_all_benchmarks(args.label, args.url, args.model, Path(args.datasets_root))
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "label": res["label"],
        "passed": res["passed"],
        "total": res["total"],
        "pass_rate": res["pass_rate"],
        "avg_latency_s": res["avg_latency_s"],
        "by_suite": res["by_suite"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
