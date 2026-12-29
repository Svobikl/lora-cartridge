#!/usr/bin/env python3
"""Artificial Analysis / Agentic xhigh Benchmark Suite Runner & Planner.

Drives the 6 publicly accessible AA/Agentic xhigh suites using their real
harnesses/verifiers and reports fail-closed statuses for the 2 gated/proprietary
holdout suites:
  1. aa_briefcase_v11         (AA-Briefcase-Lite 4 public tasks)
  2. gdp_pdf_v11              (GDP.pdf v1.1 public sample tasks + judge.toml)
  3. automationbench_aa       (Zapier AutomationBench 15-task stratified subset)
  4. terminal_bench_science_01 (Harbor Terminal-Bench-Science 14-task subset)
  5. terminal_bench_41        (Harbor Terminal-Bench 4.1 14-task subset)
  6. deepswe_v11              (DeepSWE v1.1 14-task 5-language subset)
  7. ale_v11                  (BLOCKED_GATED_MANUAL_ARCHIVE)
  8. frontiercode_aa_20       (CLOSED_PROPRIETARY_HOLDOUT)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import tomllib
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from benchmark_runtime import sanitize_receipt_paths, to_wsl_path

DEFAULT_MANIFEST_PATH = REPO_ROOT / "configs" / "aa_xhigh_benchmarks_manifest.json"
ALLOWED_EFFORTS: frozenset[str] = frozenset(
    {"xhigh", "high", "medium", "low", "minimal", "off", "none"}
)
_THINK_CLOSED_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)
_SAFE_URL_RE = re.compile(r"https?://(?:127\.0\.0\.1|localhost|[A-Za-z0-9.-]+\.[A-Za-z]{2,})(?::\d+)?[^\s\"'`]*")


def _sanitize_preserving_urls(obj: Any) -> Any:
    """Apply sanitize_receipt_paths while preserving http(s)://localhost|127.0.0.1|public URLs."""
    placeholders: dict[str, str] = {}

    def _mask(node: Any) -> Any:
        if isinstance(node, dict):
            return {k: _mask(v) for k, v in node.items()}
        if isinstance(node, list):
            return [_mask(v) for v in node]
        if isinstance(node, str):
            def _rep(m: re.Match[str]) -> str:
                key = f"__URL_{len(placeholders)}__"
                placeholders[key] = m.group(0)
                return key

            return _SAFE_URL_RE.sub(_rep, node)
        return node

    def _unmask(node: Any) -> Any:
        if isinstance(node, dict):
            return {k: _unmask(v) for k, v in node.items()}
        if isinstance(node, list):
            return [_unmask(v) for v in node]
        if isinstance(node, str):
            out = node
            for key, url in placeholders.items():
                out = out.replace(key, url)
            return out
        return node

    return _unmask(sanitize_receipt_paths(_mask(obj), repo_root=REPO_ROOT))


def load_manifest(manifest_path: Path | None = None) -> dict[str, Any]:
    """Load and validate the AA xhigh benchmark manifest JSON."""
    path = manifest_path or DEFAULT_MANIFEST_PATH
    resolved = path if path.is_absolute() else (REPO_ROOT / path)
    data = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "benchmarks" not in data:
        raise ValueError(f"Invalid AA xhigh manifest structure in {resolved}")
    return data


def build_chat_completion_payload(
    *,
    model: str,
    messages: list[dict[str, Any]],
    reasoning_effort: str = "xhigh",
    tools: list[dict[str, Any]] | None = None,
    max_tokens: int = 8192,
    temperature: float = 0.2,
) -> dict[str, Any]:
    """Build an OpenAI-compatible chat completion payload with reasoning_effort injection."""
    if not str(model or "").strip():
        raise ValueError("model must be a non-empty string")
    effort = str(reasoning_effort or "").strip().lower()
    if effort not in ALLOWED_EFFORTS:
        raise ValueError(f"Unsupported reasoning_effort {reasoning_effort!r}; allowed={sorted(ALLOWED_EFFORTS)}")
    enable_thinking = effort not in {"off", "none"}
    payload: dict[str, Any] = {
        "model": model.strip(),
        "messages": messages,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "reasoning_effort": effort,
        "chat_template_kwargs": {
            "enable_thinking": enable_thinking,
            "reasoning_effort": effort,
        },
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    return payload


def strip_think_blocks(text: str | None) -> str:
    """Strip <think>...</think> reasoning blocks (and trailing unclosed <think>) cleanly."""
    if not text:
        return ""
    cleaned = _THINK_CLOSED_RE.sub("", str(text))
    cleaned = _THINK_OPEN_RE.sub("", cleaned)
    return cleaned.strip()


def resolve_wsl_api_base(api_base: str, *, probe_wsl: bool = False) -> str:
    """Resolve an API base reachable from WSL2 without hardcoding local IPs or usernames."""
    if not probe_wsl or "127.0.0.1" not in api_base:
        return api_base
    try:
        for cand_base in (api_base.replace(":8090", ":18090"), api_base):
            cand_health = cand_base.replace("/v1", "").rstrip("/") + "/health"
            chk = subprocess.run(
                [
                    "wsl",
                    "--exec",
                    "bash",
                    "-lc",
                    f"curl -sf --max-time 8 {shlex.quote(cand_health)} >/dev/null && echo OK",
                ],
                capture_output=True,
                text=True,
                timeout=15,
            )
            if chk.returncode == 0 and "OK" in chk.stdout:
                return cand_base
        proc = subprocess.run(
            ["wsl", "--exec", "bash", "-lc", "ip route show default | awk '/default/ {print $3}'"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        gw_ip = proc.stdout.strip().splitlines()[0].strip() if proc.returncode == 0 and proc.stdout.strip() else ""
        if gw_ip:
            return api_base.replace("127.0.0.1", gw_ip)
    except (OSError, subprocess.SubprocessError):
        pass
    return api_base


def compute_effective_max_input_tokens(context_limit: int) -> int:
    """Reserve thinking/summarization headroom inside model_info.max_input_tokens."""
    ctx = int(context_limit)
    if ctx <= 0:
        raise ValueError("context_limit must be > 0")
    if ctx >= 131072:
        return ctx - 65536
    return min(ctx, max(16384, int(ctx * 0.85)))


def build_harbor_run_command(
    *,
    task_dir: Path,
    jobs_dir: Path,
    api_base: str,
    model: str = "openai/qwen4-35b-a3b",
    reasoning_effort: str | None = "xhigh",
    agent: str = "terminus-2",
    max_turns: int | None = None,
    timeout_multiplier: float = 1.5,
    context_limit: int = 524288,
) -> list[str]:
    """Construct a WSL2 `harbor run` command resolving harbor binary and /mnt paths dynamically."""
    wsl_task_dir = to_wsl_path(task_dir.resolve())
    wsl_jobs_dir = to_wsl_path(jobs_dir.resolve())
    effective_max_input = compute_effective_max_input_tokens(context_limit)
    model_info_json = (
        f'{{"max_input_tokens":{effective_max_input},'
        '"max_output_tokens":32768,'
        '"input_cost_per_token":0.0,'
        '"output_cost_per_token":0.0}'
    )
    parts = [
        '"$HARBOR_BIN"',
        "run",
        "--agent",
        shlex.quote(agent),
        "-m",
        shlex.quote(model),
        "--ak",
        shlex.quote(f"api_base={api_base}"),
        "--ak",
        "temperature=0.2",
        "--ak",
        "parser_name=json",
    ]
    if reasoning_effort:
        parts.extend(["--ak", shlex.quote(f"reasoning_effort={reasoning_effort}")])
    parts.extend(["--ak", shlex.quote(f"model_info={model_info_json}")])
    if max_turns is not None:
        parts.extend(["--ak", shlex.quote(f"max_turns={int(max_turns)}")])
    parts.extend(
        [
            "-p",
            shlex.quote(wsl_task_dir),
            "--jobs-dir",
            shlex.quote(wsl_jobs_dir),
            "--timeout-multiplier",
            shlex.quote(str(float(timeout_multiplier))),
            "-n",
            "1",
            "-y",
        ]
    )
    harbor_args = " ".join(parts)
    bash_script = (
        'HARBOR_BIN="$(command -v harbor || echo "$HOME/.local/bin/harbor")"; '
        f'OPENAI_API_KEY="local-dummy" {harbor_args}'
    )
    return ["wsl", "--exec", "bash", "-lc", bash_script]


def normalize_pier_task_toml(raw_toml: str) -> str:
    """Normalize DeepSWE Pier-specific task.toml fields for Harbor v1.1 compatibility."""
    lines = raw_toml.splitlines()
    out_lines: list[str] = []
    skip_section = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("["):
            is_pier_only = stripped in {
                "[[verifier.collect]]",
                "[verifier.env]",
                "[verifier.environment]",
                "[environment.env]",
                "[solution.env]",
            }
            skip_section = is_pier_only
            if skip_section:
                continue
        if skip_section:
            continue
        if stripped.startswith("schema_version"):
            out_lines.append('schema_version = "1.1"')
            continue
        if stripped.startswith(("environment_mode", "artifacts =", "artifacts=")):
            continue
        out_lines.append(line)
    return "\n".join(out_lines) + "\n"


def build_docker_exec_fallback_command(
    *,
    docker_image: str,
    task_dir: Path,
    work_dir: Path,
) -> list[str]:
    """Build a lightweight container-exec verification command via docker for Pier tasks."""
    return [
        "docker",
        "run",
        "--rm",
        "-v",
        f"{work_dir.as_posix()}:/app",
        "-v",
        f"{(task_dir / 'tests').as_posix()}:/tests:ro",
        docker_image,
        "bash",
        "-lc",
        "mkdir -p /logs/verifier && bash /tests/test.sh",
    ]


def parse_harbor_trial_outcome(trial_dir: Path) -> dict[str, Any]:
    """Parse Harbor/Pier trial outcome from verifier reward.json, reward.txt, or result.json."""
    reward_json = trial_dir / "verifier" / "reward.json"
    if reward_json.is_file():
        try:
            data = json.loads(reward_json.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("reward.json must be a JSON object")
            val = float(data.get("reward", 0.0))
        except (json.JSONDecodeError, ValueError, TypeError, OSError):
            return {"status": "INVALID_REWARD", "reward": 0.0, "passed": False, "source": "reward.json"}
        return {"status": "COMPLETED", "reward": val, "passed": val >= 1.0, "source": "reward.json"}

    reward_txt = trial_dir / "verifier" / "reward.txt"
    if reward_txt.is_file():
        try:
            raw = reward_txt.read_text(encoding="utf-8").strip()
            val = float(raw)
        except (ValueError, OSError):
            return {"status": "INVALID_REWARD", "reward": 0.0, "passed": False, "source": "reward.txt"}
        return {"status": "COMPLETED", "reward": val, "passed": val >= 1.0, "source": "reward.txt"}

    result_json = trial_dir / "result.json"
    if result_json.is_file():
        try:
            data = json.loads(result_json.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("result.json must be a JSON object")
            verifier_res = data.get("verifier_result") or {}
            rewards = verifier_res.get("rewards") or {}
            if "reward" in rewards:
                val = float(rewards["reward"])
                return {"status": "COMPLETED", "reward": val, "passed": val >= 1.0, "source": "result.json"}
        except (json.JSONDecodeError, ValueError, TypeError, OSError):
            return {"status": "INVALID_REWARD", "reward": 0.0, "passed": False, "source": "result.json"}

    return {"status": "MISSING_VERIFIER_OUTPUT", "reward": 0.0, "passed": False, "source": None}


def _safe_resolve_under(workspace_dir: Path, rel_path: str) -> Path:
    base = workspace_dir.resolve()
    target = (base / rel_path).resolve()
    if target != base and base not in target.parents:
        raise ValueError(f"Path escapes workspace sandbox: {rel_path}")
    return target


def _extract_pdf_text(pdf_path: Path, max_pages: int = 30) -> str:
    try:
        import fitz

        doc = fitz.open(str(pdf_path))
        chunks: list[str] = []
        for idx, page in enumerate(doc):
            if idx >= max_pages:
                chunks.append(f"... [truncated after {max_pages} pages]")
                break
            chunks.append(f"--- Page {idx + 1} ---\n{page.get_text('text')}")
        doc.close()
        return "\n".join(chunks)
    except ImportError:
        from PyPDF2 import PdfReader

        reader = PdfReader(str(pdf_path))
        chunks = [
            f"--- Page {i + 1} ---\n{p.extract_text() or ''}"
            for i, p in enumerate(reader.pages[:max_pages])
        ]
        return "\n".join(chunks)


_RUN_PYTHON_ENV_ALLOWLIST: tuple[str, ...] = (
    "PATH",
    "SYSTEMROOT",
    "SYSTEMDRIVE",
    "COMSPEC",
    "WINDIR",
    "TEMP",
    "TMP",
    "VIRTUAL_ENV",
    "PYTHONPATH",
    "CONDA_PREFIX",
    "LANG",
    "LC_ALL",
)
_BINARY_SKIP_SUFFIXES: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".mp4", ".zip", ".pyc"})


def _extract_docx_text(path: Path) -> str | None:
    try:
        import docx

        doc = docx.Document(str(path))
        parts = [p.text for p in doc.paragraphs if p.text.strip()]
        for tbl in doc.tables[:20]:
            for row in tbl.rows:
                parts.append(" | ".join(c.text.strip().replace("\n", " ") for c in row.cells))
        return "\n".join(parts)
    except Exception:
        return None


def _extract_xlsx_sheet_lines(ws: Any, sheet_name: str) -> list[str]:
    lines = [f"=== Sheet: {sheet_name} ==="]
    row_count = 0
    for row in ws.iter_rows(values_only=True):
        if not any(v is not None for v in row):
            continue
        lines.append(" | ".join("" if v is None else str(v) for v in row[:20]))
        row_count += 1
        if row_count >= 120:
            lines.append("... [sheet truncated]")
            break
    return lines


def _extract_xlsx_text(path: Path) -> str | None:
    try:
        import openpyxl

        wb = openpyxl.load_workbook(str(path), data_only=True, read_only=True)
        parts: list[str] = []
        for sheet in wb.sheetnames[:15]:
            parts.extend(_extract_xlsx_sheet_lines(wb[sheet], sheet))
        wb.close()
        return "\n".join(parts)
    except Exception:
        return None


def _extract_pptx_slide_lines(slide: Any, slide_idx: int) -> list[str]:
    parts = [f"--- Slide {slide_idx} ---"]
    for shape in slide.shapes:
        if getattr(shape, "has_text_frame", False):
            txt = shape.text_frame.text.strip()
            if txt:
                parts.append(txt)
        if getattr(shape, "has_table", False):
            for row in shape.table.rows:
                parts.append(" | ".join(c.text.strip().replace("\n", " ") for c in row.cells))
    if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
        nt = slide.notes_slide.notes_text_frame.text.strip()
        if nt:
            parts.append(f"[Notes] {nt}")
    return parts


def _extract_pptx_text(path: Path) -> str | None:
    try:
        from pptx import Presentation

        prs = Presentation(str(path))
        parts: list[str] = []
        for s_idx, slide in enumerate(prs.slides, start=1):
            parts.extend(_extract_pptx_slide_lines(slide, s_idx))
        return "\n".join(parts)
    except Exception:
        return None


def _extract_document_text(path: Path, max_pages: int = 30) -> str:
    """Extract readable text from PDF, DOCX, XLSX, PPTX, or plain text files."""
    suf = path.suffix.lower()
    if suf == ".pdf":
        return _extract_pdf_text(path, max_pages=max_pages)
    extractors = {
        ".docx": _extract_docx_text,
        ".xlsx": _extract_xlsx_text,
        ".pptx": _extract_pptx_text,
    }
    extractor = extractors.get(suf)
    if extractor is not None:
        extracted = extractor(path)
        if extracted is not None:
            return extracted
    return path.read_text(encoding="utf-8", errors="replace")


def _tool_list_files(ws_root: Path, _arguments: dict[str, Any]) -> str:
    files = sorted(
        p.resolve().relative_to(ws_root).as_posix()
        for p in ws_root.rglob("*")
        if p.is_file()
    )
    return json.dumps({"files": files[:200], "total_files": len(files)})


def _search_single_file(p: Path, ws_root: Path, query: str) -> dict[str, Any] | None:
    rel = p.resolve().relative_to(ws_root).as_posix()
    name_hit = query in rel.lower()
    snippet = ""
    if p.stat().st_size <= 8_000_000:
        try:
            txt = _extract_document_text(p, max_pages=12)
            pos = txt.lower().find(query)
            if pos >= 0:
                lo = max(0, pos - 160)
                hi = min(len(txt), pos + 320)
                snippet = txt[lo:hi].replace("\n", " ")
        except Exception:
            pass
    if name_hit or snippet:
        return {"path": rel, "snippet": snippet[:450]}
    return None


def _tool_search_files(ws_root: Path, arguments: dict[str, Any]) -> str:
    query = str(arguments.get("query", "")).strip().lower()
    max_hits = max(1, min(30, int(arguments.get("max_results", 12))))
    if not query:
        return json.dumps({"error": "query must be non-empty"})
    hits: list[dict[str, Any]] = []
    for p in sorted(ws_root.rglob("*")):
        if not p.is_file() or p.suffix.lower() in _BINARY_SKIP_SUFFIXES:
            continue
        hit = _search_single_file(p, ws_root, query)
        if hit is not None:
            hits.append(hit)
            if len(hits) >= max_hits:
                break
    return json.dumps({"query": query, "matches": hits})


def _tool_read_file(ws_root: Path, arguments: dict[str, Any]) -> str:
    rel_arg = str(arguments.get("path", "")).strip()
    if not rel_arg:
        return json.dumps({"error": "path must be a non-empty relative file path"})
    target = _safe_resolve_under(ws_root, rel_arg)
    if not target.is_file():
        return json.dumps({"error": f"File not found: {rel_arg}"})
    return _extract_document_text(target, max_pages=int(arguments.get("max_pages", 30)))[:24000]


def _tool_write_file(ws_root: Path, arguments: dict[str, Any]) -> str:
    rel_arg = str(arguments.get("path", "")).strip()
    if not rel_arg or rel_arg in {".", "/", "\\"}:
        return json.dumps({"error": "path must be a valid relative filename, not workspace root"})
    target = _safe_resolve_under(ws_root, rel_arg)
    if target == ws_root or target.is_dir():
        return json.dumps({"error": f"Refusing to overwrite directory: {rel_arg}"})
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(str(arguments.get("content", "")), encoding="utf-8")
    return json.dumps({"written": target.relative_to(ws_root).as_posix()})


def _build_sandboxed_python_env() -> dict[str, str]:
    safe_env = {k: os.environ[k] for k in _RUN_PYTHON_ENV_ALLOWLIST if k in os.environ}
    safe_env["PYTHONIOENCODING"] = "utf-8"
    safe_env["PYTHONUTF8"] = "1"
    return safe_env


def _tool_run_python(ws_root: Path, arguments: dict[str, Any]) -> str:
    code = str(arguments.get("code", ""))
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ws_root),
        env=_build_sandboxed_python_env(),
        capture_output=True,
        text=True,
        timeout=120,
    )
    return json.dumps(
        {
            "returncode": proc.returncode,
            "stdout": proc.stdout[:12000],
            "stderr": proc.stderr[:4000],
        }
    )


def _tool_finish_task(name: str, arguments: dict[str, Any], finish_state: dict[str, Any]) -> str:
    finish_state["done"] = True
    finish_state["abandoned"] = name == "abandon_task_finish"
    finish_state["summary"] = str(arguments.get("summary") or arguments.get("reason") or "")
    finish_state["deliverables"] = list(arguments.get("deliverable_paths") or [])
    return json.dumps({"acknowledged": True, "status": name})


def _execute_workspace_tool(
    name: str,
    arguments: dict[str, Any],
    workspace_dir: Path,
    finish_state: dict[str, Any],
) -> str:
    ws_root = workspace_dir.resolve()
    handlers = {
        "list_files": _tool_list_files,
        "search_files": _tool_search_files,
        "read_file": _tool_read_file,
        "write_file": _tool_write_file,
        "run_python": _tool_run_python,
    }
    try:
        if name in {"finish_task", "abandon_task_finish"}:
            return _tool_finish_task(name, arguments, finish_state)
        handler = handlers.get(name)
        if handler is None:
            return json.dumps({"error": f"Unknown tool: {name}"})
        return handler(ws_root, arguments)
    except Exception as exc:
        return json.dumps({"error": f"{type(exc).__name__}: {str(exc)[:300]}"})


_WORKSPACE_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files inside the sandboxed task workspace.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_files",
            "description": "Search filenames and extracted text across PDF, DOCX, XLSX, PPTX, EML, CSV, and text files in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "max_results": {"type": "integer"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text, PDF, DOCX, XLSX, or PPTX file relative to the workspace root.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "max_pages": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write a deliverable text file inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "Execute Python code inside the task workspace (openpyxl, python-pptx, python-docx, fitz/PyMuPDF, pandas available).",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish_task",
            "description": "Submit final deliverables and summary.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string"},
                    "deliverable_paths": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["summary"],
            },
        },
    },
]


def _post_chat_completion(api_base: str, api_key: str, payload: dict[str, Any], timeout_s: int = 600) -> dict[str, Any]:
    url = api_base.rstrip("/") + "/chat/completions"
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")[:500]
        except Exception:
            pass
        raise RuntimeError(f"HTTP {exc.code} {exc.reason}: {err_body}") from exc


def _trim_messages_for_budget(messages: list[dict[str, Any]], max_chars: int = 180000) -> None:
    """Keep system + first user + recent turns intact by trimming oldest large tool outputs if needed."""
    def _total() -> int:
        return sum(len(str(m.get("content") or "")) for m in messages)

    if _total() <= max_chars:
        return
    for idx in range(2, max(2, len(messages) - 6)):
        m = messages[idx]
        if m.get("role") == "tool" and len(str(m.get("content") or "")) > 2400:
            m["content"] = str(m["content"])[:2000] + "\n... [earlier tool output trimmed to keep context budget]"
            if _total() <= max_chars:
                return


def _parse_tool_call_args(raw_args: Any) -> dict[str, Any]:
    if not isinstance(raw_args, str):
        return dict(raw_args or {})
    try:
        parsed = json.loads(raw_args)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def _run_single_tool_call(
    tc: dict[str, Any],
    turn: int,
    max_turns: int,
    ws_root: Path,
    finish_state: dict[str, Any],
    seen_tool_calls: dict[str, int],
) -> dict[str, Any]:
    fn = tc.get("function") or {}
    fn_name = str(fn.get("name", ""))
    args = _parse_tool_call_args(fn.get("arguments", "{}"))
    call_sig = f"{fn_name}:{json.dumps(args, sort_keys=True)}"
    seen_tool_calls[call_sig] = seen_tool_calls.get(call_sig, 0) + 1
    if seen_tool_calls[call_sig] >= 2 and fn_name in {"list_files", "read_file", "search_files"}:
        result_str = json.dumps(
            {
                "warning": (
                    f"Duplicate call to {fn_name} skipped (already called {seen_tool_calls[call_sig]} times "
                    "with identical arguments). Proceed to synthesize findings, write deliverables, and call finish_task."
                )
            }
        )
    else:
        result_str = _execute_workspace_tool(fn_name, args, ws_root, finish_state)
    remaining = max_turns - turn
    if 0 < remaining <= 4 and not finish_state["done"]:
        result_str = (
            f"{result_str}\n[TURN BUDGET NOTICE: Only {remaining} turns left. "
            "Write your deliverable files immediately and call finish_task.]"
        )
    return {
        "role": "tool",
        "tool_call_id": str(tc.get("id", f"call_{turn}")),
        "content": result_str,
    }


def _request_final_wrapup(
    api_base: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
) -> str:
    _trim_messages_for_budget(messages)
    messages.append(
        {
            "role": "user",
            "content": (
                "Provide your complete, structured final analytical answer and deliverable summary "
                "directly in your response now (do not call any more tools)."
            ),
        }
    )
    wrap_payload = build_chat_completion_payload(
        model=model,
        messages=messages,
        reasoning_effort="low",
        tools=_WORKSPACE_TOOLS,
        max_tokens=8192,
    )
    wrap_payload["tool_choice"] = "none"
    wrap_resp = _post_chat_completion(api_base, api_key, wrap_payload)
    wrap_msg = ((wrap_resp.get("choices") or [{}])[0]).get("message") or {}
    return strip_think_blocks(wrap_msg.get("content"))


def run_workspace_agent_loop(
    *,
    api_base: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    workspace_dir: Path,
    reasoning_effort: str = "xhigh",
    max_turns: int = 24,
    max_tokens: int = 16384,
    api_key: str = "local-dummy",
) -> dict[str, Any]:
    """Run an OpenAI multi-turn tool-enabled workspace agent loop with xhigh + <think> stripping."""
    ws_root = workspace_dir.resolve()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    finish_state: dict[str, Any] = {"done": False, "abandoned": False, "summary": "", "deliverables": []}
    final_output = ""
    turns_used = 0
    seen_tool_calls: dict[str, int] = {}

    for turn in range(1, max_turns + 1):
        turns_used = turn
        _trim_messages_for_budget(messages)
        payload = build_chat_completion_payload(
            model=model,
            messages=messages,
            reasoning_effort=reasoning_effort,
            tools=_WORKSPACE_TOOLS,
            max_tokens=max_tokens,
        )
        resp = _post_chat_completion(api_base, api_key, payload)
        msg = ((resp.get("choices") or [{}])[0]).get("message") or {}
        clean_content = strip_think_blocks(msg.get("content"))
        tool_calls = msg.get("tool_calls") or []

        if not tool_calls:
            if clean_content:
                messages.append({"role": "assistant", "content": clean_content})
                final_output = clean_content
            break

        messages.append({"role": "assistant", "content": clean_content, "tool_calls": tool_calls})
        for tc in tool_calls:
            messages.append(_run_single_tool_call(tc, turn, max_turns, ws_root, finish_state, seen_tool_calls))
        if finish_state["done"]:
            final_output = clean_content or finish_state["summary"]
            break

    if not final_output and not finish_state["done"]:
        final_output = _request_final_wrapup(api_base, api_key, model, messages)

    return {
        "final_output": final_output,
        "turns": turns_used,
        "finish_state": finish_state,
    }


def _judge_binary_criteria(
    *,
    criteria: list[dict[str, str]],
    submission_text: str,
    judge_api_base: str | None,
    judge_model: str | None,
    judge_api_key: str | None,
) -> dict[str, Any]:
    if not judge_api_base or not judge_model or not judge_api_key:
        return {
            "status": "UNGRADED_NO_JUDGE_CONFIGURED",
            "passed_criteria": 0,
            "total_criteria": len(criteria),
            "criteria_results": [],
        }
    results: list[dict[str, Any]] = []
    passed = 0
    for crit in criteria:
        prompt = (
            f"Criterion {crit['name']}:\n{crit['description']}\n\n"
            f"Submission:\n{submission_text[:24000]}\n\n"
            'Reply with JSON: {"passed": true|false, "reasoning": "..."}'
        )
        payload = build_chat_completion_payload(
            model=judge_model,
            messages=[{"role": "user", "content": prompt}],
            reasoning_effort="low",
            max_tokens=512,
            temperature=0.0,
        )
        resp = _post_chat_completion(judge_api_base, judge_api_key, payload)
        raw = strip_think_blocks(((resp.get("choices") or [{}])[0].get("message") or {}).get("content"))
        verdict = False
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                verdict = parsed.get("passed") is True
        except (json.JSONDecodeError, TypeError, ValueError):
            verdict = False
        if verdict:
            passed += 1
        results.append({"name": crit["name"], "passed": verdict, "raw": raw[:300]})
    return {
        "status": "GRADED",
        "passed_criteria": passed,
        "total_criteria": len(criteria),
        "pass_rate": round(passed / max(1, len(criteria)), 4),
        "criteria_results": results,
    }


def _collect_workspace_deliverables_text(workspace_dir: Path, initial_dir: Path | None = None) -> str:
    """Collect readable text of newly created or modified deliverable files inside workspace before cleanup."""
    initial_files: dict[str, bytes] = {}
    if initial_dir is not None and initial_dir.is_dir():
        for p0 in initial_dir.rglob("*"):
            if p0.is_file() and p0.stat().st_size <= 5_000_000:
                initial_files[p0.relative_to(initial_dir).as_posix()] = p0.read_bytes()
    parts: list[str] = []
    for p in sorted(workspace_dir.rglob("*")):
        if not p.is_file() or p.suffix.lower() in {".png", ".jpg", ".jpeg", ".mp4", ".zip", ".pyc"}:
            continue
        rel = p.relative_to(workspace_dir).as_posix()
        if rel.startswith("source_files/"):
            continue
        if p.stat().st_size > 5_000_000:
            continue
        raw = p.read_bytes()
        if rel in initial_files and initial_files[rel] == raw:
            continue
        try:
            txt = _extract_document_text(p, max_pages=25).strip()
        except Exception:
            txt = raw.decode("utf-8", errors="replace").strip()
        if txt:
            parts.append(f"\n--- Deliverable File: {rel} ---\n{txt[:16000]}")
    return "\n".join(parts)


def run_gdp_pdf_suite(
    entry: dict[str, Any],
    *,
    api_base: str,
    model: str,
    reasoning_effort: str,
    judge_api_base: str | None = None,
    judge_model: str | None = None,
    judge_api_key: str | None = None,
) -> dict[str, Any]:
    """Run GDP.pdf v1.1 public sample tasks using PyMuPDF workspace loop + judge.toml criteria."""
    repo_dir = REPO_ROOT / str(entry["local_root"])
    eff_judge_base = judge_api_base or api_base
    eff_judge_model = judge_model or model
    eff_judge_key = judge_api_key or "local-dummy"
    judge_mode = "external_llm_judge" if judge_api_base else "local_rubric_llm_judge"
    task_results: list[dict[str, Any]] = []
    for t in entry["tasks"]:
        print(f"[AA-XHIGH][gdp_pdf_v11] Running {t['task_id']}...", flush=True)
        t_dir = repo_dir / str(t["task_rel_path"])
        instruction = (t_dir / "instruction.md").read_text(encoding="utf-8")
        judge_cfg = tomllib.loads((repo_dir / str(t["judge_toml_rel_path"])).read_text(encoding="utf-8"))
        criteria = [
            {"name": str(c["name"]), "description": str(c["description"])}
            for c in judge_cfg.get("criterion", [])
        ]
        init_ws = t_dir / "environment" / "initial_workspace"
        ascii_tmp = REPO_ROOT / ".asw" / "state" / "aa_tmp"
        ascii_tmp.mkdir(parents=True, exist_ok=True)
        try:
            with tempfile.TemporaryDirectory(
                dir=str(ascii_tmp), prefix=f"gdp_{t['task_id']}_", ignore_cleanup_errors=True
            ) as tmp_dir:
                ws = (Path(tmp_dir) / "workspace").resolve()
                shutil.copytree(init_ws, ws)
                run_out = run_workspace_agent_loop(
                    api_base=api_base,
                    model=model,
                    system_prompt="You are a careful analyst. Inspect the PDF files in the workspace and answer accurately.",
                    user_prompt=instruction,
                    workspace_dir=ws,
                    reasoning_effort=reasoning_effort,
                    max_turns=20,
                )
                deliv_txt = _collect_workspace_deliverables_text(ws, initial_dir=init_ws)
            combined_sub = f"{run_out['final_output']}\n{deliv_txt}".strip()
            grade = _judge_binary_criteria(
                criteria=criteria,
                submission_text=combined_sub,
                judge_api_base=eff_judge_base,
                judge_model=eff_judge_model,
                judge_api_key=eff_judge_key,
            )
            task_results.append(
                {
                    "task_id": t["task_id"],
                    "turns": run_out["turns"],
                    "final_output_chars": len(combined_sub),
                    "grade": grade,
                }
            )
            print(
                f"[AA-XHIGH][gdp_pdf_v11] {t['task_id']}: turns={run_out['turns']} "
                f"pass={grade.get('passed_criteria')}/{grade.get('total_criteria')} "
                f"({round(float(grade.get('pass_rate', 0.0)) * 100.0, 2)}%)",
                flush=True,
            )
        except Exception as exc:
            print(f"[AA-XHIGH][gdp_pdf_v11] {t['task_id']} ERROR: {exc}", flush=True)
            task_results.append(
                {
                    "task_id": t["task_id"],
                    "turns": 0,
                    "error": str(exc)[:400],
                    "grade": {"status": "ERROR", "passed_criteria": 0, "total_criteria": len(criteria), "pass_rate": 0.0},
                }
            )
    mean_rate = round(
        sum(float(tr["grade"].get("pass_rate", 0.0)) for tr in task_results) / max(1, len(task_results)),
        4,
    )
    total_crit = sum(int(tr["grade"].get("total_criteria", 0)) for tr in task_results)
    passed_crit = sum(int(tr["grade"].get("passed_criteria", 0)) for tr in task_results)
    return {
        "status": "EXECUTED",
        "judge_mode": judge_mode,
        "tasks_executed": len(task_results),
        "passed_criteria": passed_crit,
        "total_criteria": total_crit,
        "mean_criteria_pass_rate": mean_rate,
        "mean_criteria_pass_rate_pct": round(mean_rate * 100.0, 2),
        "tasks": task_results,
    }


def run_aa_briefcase_suite(
    entry: dict[str, Any],
    *,
    api_base: str,
    model: str,
    reasoning_effort: str,
    judge_api_base: str | None = None,
    judge_model: str | None = None,
    judge_api_key: str | None = None,
) -> dict[str, Any]:
    """Run AA-Briefcase-Lite 4 public tasks in sandboxed workspace copies + rubric checks."""
    root = REPO_ROOT / str(entry["local_root"])
    eff_judge_base = judge_api_base or api_base
    eff_judge_model = judge_model or model
    eff_judge_key = judge_api_key or "local-dummy"
    judge_mode = "external_llm_judge" if judge_api_base else "local_rubric_llm_judge"
    checks = [json.loads(line) for line in (root / "checks.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    sys_tmpl = (root / "prompts" / "eval_system.txt").read_text(encoding="utf-8")
    scenario_ov = (root / "summary_docs" / "scenario_overview.md").read_text(encoding="utf-8")
    week_ov = (root / "summary_docs" / "week_1" / "week_1_overview.md").read_text(encoding="utf-8")

    task_results: list[dict[str, Any]] = []
    for t in entry["tasks"]:
        tid = str(t["task_id"])
        print(f"[AA-XHIGH][aa_briefcase_v11] Running {tid}...", flush=True)
        task_md = (root / str(t["task_md_path"])).read_text(encoding="utf-8")
        binary_checks = [
            {"name": str(c["check_id"]), "description": str(c["score_1_criteria"])}
            for c in checks
            if c.get("task_id") == tid and c.get("scoring_type") == "binary"
        ]
        ascii_tmp = REPO_ROOT / ".asw" / "state" / "aa_tmp"
        ascii_tmp.mkdir(parents=True, exist_ok=True)
        try:
            with tempfile.TemporaryDirectory(
                dir=str(ascii_tmp), prefix=f"briefcase_{tid}_", ignore_cleanup_errors=True
            ) as tmp_dir:
                ws = (Path(tmp_dir) / "workspace").resolve()
                ws.mkdir(parents=True, exist_ok=True)
                shutil.copytree(root / "source_files", ws / "source_files")
                sys_prompt = sys_tmpl.format(
                    max_turns=30,
                    finish_tool_name="finish_task",
                    abandon_task_finish="abandon_task_finish",
                )
                user_prompt = f"{scenario_ov}\n\n{week_ov}\n\n{task_md}\n\nDeliverables: {t['deliverable_filenames']}"
                run_out = run_workspace_agent_loop(
                    api_base=api_base,
                    model=model,
                    system_prompt=sys_prompt,
                    user_prompt=user_prompt,
                    workspace_dir=ws,
                    reasoning_effort=reasoning_effort,
                    max_turns=30,
                )
                produced = [fn for fn in t["deliverable_filenames"] if (ws / fn).is_file()]
                deliv_txt = _collect_workspace_deliverables_text(ws)
            combined_sub = f"{run_out['final_output']}\n{deliv_txt}".strip()
            grade = _judge_binary_criteria(
                criteria=binary_checks,
                submission_text=combined_sub,
                judge_api_base=eff_judge_base,
                judge_model=eff_judge_model,
                judge_api_key=eff_judge_key,
            )
            task_results.append(
                {
                    "task_id": tid,
                    "turns": run_out["turns"],
                    "produced_deliverables": produced,
                    "grade": grade,
                }
            )
            print(
                f"[AA-XHIGH][aa_briefcase_v11] {tid}: turns={run_out['turns']} deliverables={produced} "
                f"pass={grade.get('passed_criteria')}/{grade.get('total_criteria')} "
                f"({round(float(grade.get('pass_rate', 0.0)) * 100.0, 2)}%)",
                flush=True,
            )
        except Exception as exc:
            print(f"[AA-XHIGH][aa_briefcase_v11] {tid} ERROR: {exc}", flush=True)
            task_results.append(
                {
                    "task_id": tid,
                    "turns": 0,
                    "produced_deliverables": [],
                    "error": str(exc)[:400],
                    "grade": {"status": "ERROR", "passed_criteria": 0, "total_criteria": len(binary_checks), "pass_rate": 0.0},
                }
            )
    mean_rate = round(
        sum(float(tr["grade"].get("pass_rate", 0.0)) for tr in task_results) / max(1, len(task_results)),
        4,
    )
    total_crit = sum(int(tr["grade"].get("total_criteria", 0)) for tr in task_results)
    passed_crit = sum(int(tr["grade"].get("passed_criteria", 0)) for tr in task_results)
    return {
        "status": "EXECUTED",
        "judge_mode": judge_mode,
        "tasks_executed": len(task_results),
        "passed_criteria": passed_crit,
        "total_criteria": total_crit,
        "mean_criteria_pass_rate": mean_rate,
        "mean_criteria_pass_rate_pct": round(mean_rate * 100.0, 2),
        "tasks": task_results,
    }


def build_automationbench_command(
    entry: dict[str, Any],
    *,
    api_base: str,
    model: str,
    reasoning_effort: str,
    export_path: Path,
    api_key: str = "local-dummy",
    max_concurrent: int = 1,
) -> list[str]:
    """Build the `uv run --project ... auto-bench` command for the stratified 15-task subset."""
    repo_dir = REPO_ROOT / str(entry["local_root"])
    task_csv = ",".join(str(t["task_id"]) for t in entry["tasks"])
    return [
        "uv",
        "run",
        "--project",
        repo_dir.as_posix(),
        "auto-bench",
        "--model",
        model,
        "--base-url",
        api_base,
        "--api-key",
        api_key,
        "--api",
        "chat_completions",
        "--domains",
        "all",
        "--tasks",
        task_csv,
        "--toolset",
        str(entry.get("toolset", "limited_zapier")),
        "--max-steps",
        str(int(entry.get("max_steps", 50))),
        "--reasoning-effort",
        reasoning_effort,
        "--max-concurrent",
        str(int(max_concurrent)),
        "--save-every",
        "1",
        "--export-json",
        export_path.as_posix(),
    ]


def build_automationbench_wsl_command(
    entry: dict[str, Any],
    *,
    api_base: str,
    model: str,
    reasoning_effort: str,
    export_path: Path,
    api_key: str = "local-dummy",
    max_concurrent: int = 1,
) -> list[str]:
    """Build a WSL2 POSIX `auto-bench` command (required because telemetry.py imports fcntl)."""
    repo_dir = (REPO_ROOT / str(entry["local_root"])).resolve()
    wsl_repo = to_wsl_path(repo_dir)
    wsl_export = to_wsl_path(export_path.resolve())
    task_csv = ",".join(str(t["task_id"]) for t in entry["tasks"])
    toolset = str(entry.get("toolset", "limited_zapier"))
    max_steps = int(entry.get("max_steps", 50))
    common_flags = (
        f"--model {shlex.quote(model)} --base-url {shlex.quote(api_base)} "
        f"--api-key {shlex.quote(api_key)} --api chat_completions "
        f"--domains all --tasks {shlex.quote(task_csv)} --toolset {shlex.quote(toolset)} "
        f"--max-steps {max_steps} --reasoning-effort {shlex.quote(reasoning_effort)} "
        f"--max-concurrent {int(max_concurrent)} --save-every 1 --export-json {shlex.quote(wsl_export)}"
    )
    q_repo = shlex.quote(wsl_repo)
    bash_script = (
        f"cd {q_repo} && "
        'AB_BIN="$HOME/.venvs/automationbench/bin/auto-bench"; '
        'if [ ! -x "$AB_BIN" ]; then '
        'UV_BIN="$(command -v uv || echo "$HOME/.local/bin/uv")"; '
        f'UV_PROJECT_ENVIRONMENT="$HOME/.venvs/automationbench" "$UV_BIN" run --project {q_repo} auto-bench {common_flags}; '
        "else "
        f'"$AB_BIN" {common_flags}; '
        "fi"
    )
    return ["wsl", "--exec", "bash", "-lc", bash_script]


def evaluate_blocked_suite(suite_id: str, entry: dict[str, Any]) -> dict[str, Any]:
    """Fail closed for gated or proprietary benchmarks without synthesizing fake tasks."""
    return {
        "suite_id": suite_id,
        "status": str(entry["status"]),
        "baseline_xhigh": str(entry["baseline_xhigh"]),
        "reasoning_effort": str(entry.get("reasoning_effort", "xhigh")),
        "tasks_executed": 0,
        "passed": 0,
        "block_reason": str(entry.get("block_reason", "Gated or proprietary holdout")),
    }


def _check_local_suite_staged(entry: dict[str, Any]) -> dict[str, Any]:
    local_root = entry.get("local_root")
    if not local_root:
        return {"staged": False, "missing_tasks": []}
    root_path = REPO_ROOT / str(local_root)
    if not root_path.exists():
        return {"staged": False, "missing_tasks": ["<root_missing>"]}
    missing: list[str] = []
    for t in entry.get("tasks", []):
        rel = t.get("task_rel_path") or t.get("task_md_path")
        if rel and not (root_path / str(rel)).exists():
            missing.append(str(t.get("task_id", rel)))
    return {"staged": len(missing) == 0, "missing_tasks": missing}


def build_dry_run_report(
    manifest: dict[str, Any],
    *,
    api_base: str,
    model: str,
    reasoning_effort: str,
) -> dict[str, Any]:
    """Construct a deterministic sanitized dry-run plan covering all 8 benchmarks."""
    suites_report: dict[str, Any] = {}
    for suite_id, entry in manifest["benchmarks"].items():
        status = str(entry["status"])
        if status != "PUBLIC_AVAILABLE":
            suites_report[suite_id] = evaluate_blocked_suite(suite_id, entry)
            continue

        staging = _check_local_suite_staged(entry)
        runner_type = str(entry["runner_type"])
        sample_cmd: list[str] = []
        if runner_type in {"harbor", "harbor_or_docker"} and entry.get("tasks"):
            first_task_dir = REPO_ROOT / str(entry["local_root"]) / str(entry["tasks"][0]["task_rel_path"])
            sample_cmd = build_harbor_run_command(
                task_dir=first_task_dir,
                jobs_dir=REPO_ROOT / "artifacts" / "aa_xhigh_jobs" / suite_id,
                api_base=api_base,
                model=f"openai/{model}",
                reasoning_effort=reasoning_effort,
                agent=str(entry.get("agent", "terminus-2")),
            )
        elif runner_type == "automationbench":
            sample_cmd = build_automationbench_command(
                entry,
                api_base=api_base,
                model=model,
                reasoning_effort=reasoning_effort,
                export_path=REPO_ROOT / "artifacts" / "aa_xhigh_jobs" / "automationbench_results.json",
            )

        suites_report[suite_id] = {
            "suite_id": suite_id,
            "status": status,
            "runner_type": runner_type,
            "baseline_xhigh": str(entry["baseline_xhigh"]),
            "reasoning_effort": reasoning_effort,
            "task_count": len(entry.get("tasks", [])),
            "staged": staging["staged"],
            "missing_tasks": staging["missing_tasks"],
            "sample_command": sample_cmd,
        }

    return _sanitize_preserving_urls(
        {
            "mode": "dry-run",
            "model": model,
            "api_base": api_base,
            "reasoning_effort": reasoning_effort,
            "suites": suites_report,
        }
    )


def _save_live_checkpoint(json_out: Path | None, model: str, reasoning_effort: str, suites: dict[str, Any]) -> None:
    if json_out is None:
        return
    report = _sanitize_preserving_urls(
        {"mode": "live", "model": model, "reasoning_effort": reasoning_effort, "suites": suites}
    )
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def _extract_automationbench_items(payload: dict[str, Any]) -> list[Any]:
    for key in ("results", "tasks", "examples"):
        raw = payload.get(key)
        if raw:
            if isinstance(raw, dict):
                return list(raw.values())
            if isinstance(raw, list):
                return raw
    return []


def _is_automationbench_item_passed(item: Any) -> bool:
    if not isinstance(item, dict):
        return False
    if item.get("passed") or item.get("success"):
        return True
    try:
        return float(item.get("score") or 0.0) >= 1.0
    except (TypeError, ValueError):
        return False


def _summarize_automationbench_payload(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return {"tasks_executed": 0, "passed": 0, "pass_rate_pct": 0.0}
    raw_tasks = _extract_automationbench_items(payload)
    passed = sum(1 for item in raw_tasks if _is_automationbench_item_passed(item))
    total = len(raw_tasks)
    summary = payload.get("summary")
    if total == 0 and isinstance(summary, dict):
        total = int(summary.get("total") or summary.get("num_tasks") or 0)
        passed = int(summary.get("passed") or summary.get("num_passed") or 0)
    pass_rate_pct = round((100.0 * passed / total), 2) if total > 0 else 0.0
    return {"tasks_executed": total, "passed": passed, "pass_rate_pct": pass_rate_pct}


def _prune_harbor_docker_in_wsl(*, keep_layout_cache: bool = False) -> None:
    """Safely prune unused Harbor Docker containers/images/build-cache without touching Hermes/Honcho."""
    if os.name != "nt":
        return
    builder_cmd = "" if keep_layout_cache else "docker builder prune -a -f >/dev/null 2>&1 || true; "
    keep_pat = (
        "*searxng*|*pgvector*|*redis*|*mariadb*|*tb41-layout-cache-warmup*|*playwright*"
        if keep_layout_cache
        else "*searxng*|*pgvector*|*redis*|*mariadb*"
    )
    script = (
        "docker container prune -f >/dev/null 2>&1 || true; "
        f"{builder_cmd}"
        "for img in $(docker images --format '{{.Repository}}:{{.Tag}}|{{.ID}}'); do "
        "name=${img%%|*}; id=${img##*|}; "
        f"case \"$name\" in {keep_pat}) ;; "
        "*) docker rmi -f \"$id\" >/dev/null 2>&1 || true ;; esac; "
        "done; "
        "docker image prune -f >/dev/null 2>&1 || true"
    )
    try:
        subprocess.run(["wsl", "--exec", "bash", "-lc", script], capture_output=True, text=True, timeout=180)
    except (OSError, subprocess.SubprocessError):
        pass


def _prepare_harbor_task_dir(src_task: Path, tmp_dir: str, tid: str, runner_type: str) -> Path:
    if runner_type != "harbor_or_docker":
        return src_task
    run_task_dir = Path(tmp_dir) / tid
    shutil.copytree(src_task, run_task_dir)
    raw_toml = (run_task_dir / "task.toml").read_text(encoding="utf-8")
    (run_task_dir / "task.toml").write_text(normalize_pier_task_toml(raw_toml), encoding="utf-8")
    return run_task_dir


def _should_retry_harbor_without_effort(returncode: int, err_txt: str) -> bool:
    if returncode == 0 or "reasoning_effort" not in err_txt:
        return False
    lower = err_txt.lower()
    return "unexpected keyword" in lower or "unrecognized" in lower or "extra inputs" in lower


def _run_harbor_task_uncached(
    *,
    suite_id: str,
    tid: str,
    src_task: Path,
    jobs_dir: Path,
    runner_type: str,
    agent: str,
    wsl_api: str,
    model: str,
    reasoning_effort: str,
    context_limit: int,
    ascii_tmp_base: Path,
    keep_layout_cache: bool,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(dir=str(ascii_tmp_base), prefix=f"hb_{tid}_") as tmp_dir:
        run_task_dir = _prepare_harbor_task_dir(src_task, tmp_dir, tid, runner_type)
        cmd_kwargs: dict[str, Any] = {
            "task_dir": run_task_dir,
            "jobs_dir": jobs_dir,
            "api_base": wsl_api,
            "model": f"openai/{model}",
            "agent": agent,
            "context_limit": context_limit,
        }
        proc = subprocess.run(
            build_harbor_run_command(**cmd_kwargs, reasoning_effort=reasoning_effort),
            capture_output=True,
            text=True,
        )
        err_txt = (proc.stderr or "") + "\n" + (proc.stdout or "")
        if "execvpe(" in err_txt and "I/O error" in err_txt:
            raise RuntimeError(f"WSL2 I/O error aborted {suite_id}/{tid}: {err_txt[-300:].strip()}")
        if _should_retry_harbor_without_effort(proc.returncode, err_txt):
            proc = subprocess.run(
                build_harbor_run_command(**cmd_kwargs, reasoning_effort=None),
                capture_output=True,
                text=True,
            )
        trial_dirs = sorted([p for p in jobs_dir.glob("*/*") if p.is_dir()])
        if trial_dirs:
            outcome = parse_harbor_trial_outcome(trial_dirs[-1])
        else:
            outcome = {
                "status": f"NO_TRIAL_DIR_RC_{proc.returncode}",
                "passed": False,
                "reward": 0.0,
                "stderr_tail": (proc.stderr or proc.stdout or "")[-300:].strip(),
            }
    _prune_harbor_docker_in_wsl(keep_layout_cache=keep_layout_cache)
    return outcome


def _run_harbor_task_entry(
    *,
    suite_id: str,
    idx: int,
    total_tasks: int,
    task_cfg: dict[str, Any],
    entry: dict[str, Any],
    wsl_api: str,
    model: str,
    reasoning_effort: str,
    jobs_root: Path,
    ascii_tmp_base: Path,
    force_rerun: bool,
    forced: set[str],
    context_limit: int,
) -> dict[str, Any]:
    tid = str(task_cfg["task_id"])
    src_task = REPO_ROOT / str(entry["local_root"]) / str(task_cfg["task_rel_path"])
    jobs_dir = jobs_root / suite_id / tid
    jobs_dir.mkdir(parents=True, exist_ok=True)

    existing_trials = sorted([p for p in jobs_dir.glob("*/*") if p.is_dir()])
    existing_outcome = parse_harbor_trial_outcome(existing_trials[-1]) if existing_trials else None
    if not force_rerun and tid not in forced and existing_outcome and existing_outcome.get("status") == "COMPLETED":
        print(
            f"[AA-XHIGH][{suite_id} {idx}/{total_tasks}] {tid}: CACHED passed={existing_outcome['passed']} reward={existing_outcome['reward']}",
            flush=True,
        )
        return existing_outcome

    print(f"[AA-XHIGH][{suite_id} {idx}/{total_tasks}] Running {tid}...", flush=True)
    keep_layout_cache = bool(task_cfg.get("keep_layout_cache", entry.get("keep_layout_cache", False)))
    outcome = _run_harbor_task_uncached(
        suite_id=suite_id,
        tid=tid,
        src_task=src_task,
        jobs_dir=jobs_dir,
        runner_type=str(entry["runner_type"]),
        agent=str(entry.get("agent", "terminus-2")),
        wsl_api=wsl_api,
        model=model,
        reasoning_effort=reasoning_effort,
        context_limit=context_limit,
        ascii_tmp_base=ascii_tmp_base,
        keep_layout_cache=keep_layout_cache,
    )
    print(
        f"[AA-XHIGH][{suite_id} {idx}/{total_tasks}] {tid}: status={outcome['status']} passed={outcome['passed']} reward={outcome['reward']}",
        flush=True,
    )
    return outcome


def _run_harbor_suite_live(
    suite_id: str,
    entry: dict[str, Any],
    *,
    api_base: str,
    model: str,
    reasoning_effort: str,
    jobs_root: Path,
    checkpoint_cb: Any = None,
    force_rerun: bool = False,
    force_tasks: set[str] | None = None,
    context_limit: int = 524288,
) -> dict[str, Any]:
    wsl_api = resolve_wsl_api_base(api_base, probe_wsl=True)
    print(f"[AA-XHIGH][{suite_id}] WSL API base resolved -> {wsl_api}", flush=True)
    ascii_tmp_base = REPO_ROOT / ".asw" / "state" / "harbor_tmp"
    ascii_tmp_base.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    passed = 0
    total_tasks = len(entry["tasks"])
    forced = force_tasks or set()
    for idx, task_cfg in enumerate(entry["tasks"], start=1):
        tid = str(task_cfg["task_id"])
        outcome = _run_harbor_task_entry(
            suite_id=suite_id,
            idx=idx,
            total_tasks=total_tasks,
            task_cfg=task_cfg,
            entry=entry,
            wsl_api=wsl_api,
            model=model,
            reasoning_effort=reasoning_effort,
            jobs_root=jobs_root,
            ascii_tmp_base=ascii_tmp_base,
            force_rerun=force_rerun,
            forced=forced,
            context_limit=context_limit,
        )
        if outcome["passed"]:
            passed += 1
        results.append({"task_id": tid, **outcome})
        if checkpoint_cb is not None:
            checkpoint_cb(
                suite_id,
                {
                    "status": "IN_PROGRESS" if idx < total_tasks else "EXECUTED",
                    "tasks_executed": len(results),
                    "total_selected": total_tasks,
                    "passed": passed,
                    "pass_rate_pct": round((100.0 * passed / max(1, len(results))), 2),
                    "tasks": results,
                },
            )
    return {
        "status": "EXECUTED",
        "tasks_executed": len(results),
        "total_selected": total_tasks,
        "passed": passed,
        "pass_rate_pct": round((100.0 * passed / max(1, len(results))), 2),
        "tasks": results,
    }


def _load_matching_live_checkpoint(json_out: Path | None, *, model: str, reasoning_effort: str) -> dict[str, Any]:
    if json_out is None or not json_out.is_file():
        return {}
    try:
        prev = json.loads(json_out.read_text(encoding="utf-8"))
        if (
            isinstance(prev, dict)
            and prev.get("mode") == "live"
            and prev.get("model") == model
            and prev.get("reasoning_effort") == reasoning_effort
            and isinstance(prev.get("suites"), dict)
        ):
            return dict(prev["suites"])
    except Exception:
        pass
    return {}


def _run_automationbench_suite_live(
    entry: dict[str, Any],
    *,
    api_base: str,
    model: str,
    reasoning_effort: str,
    jobs_root: Path,
) -> dict[str, Any]:
    export_path = jobs_root / "automationbench_results.json"
    export_path.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        wsl_api = resolve_wsl_api_base(api_base, probe_wsl=True)
        print(f"[AA-XHIGH][automationbench_aa] Running 15 tasks via WSL2 -> {wsl_api}", flush=True)
        cmd = build_automationbench_wsl_command(
            entry,
            api_base=wsl_api,
            model=model,
            reasoning_effort=reasoning_effort,
            export_path=export_path,
            max_concurrent=1,
        )
    else:
        cmd = build_automationbench_command(
            entry,
            api_base=api_base,
            model=model,
            reasoning_effort=reasoning_effort,
            export_path=export_path,
            max_concurrent=1,
        )
    proc = subprocess.run(cmd)
    payload = json.loads(export_path.read_text(encoding="utf-8")) if export_path.is_file() else {}
    stats = _summarize_automationbench_payload(payload)
    print(
        f"[AA-XHIGH][automationbench_aa] rc={proc.returncode} passed={stats['passed']}/{stats['tasks_executed']} ({stats['pass_rate_pct']}%)",
        flush=True,
    )
    return {
        "status": "EXECUTED" if stats["tasks_executed"] > 0 or proc.returncode == 0 else f"ERROR_RC_{proc.returncode}",
        "returncode": proc.returncode,
        **stats,
        "results": payload,
    }


def _dispatch_live_suite(
    suite_id: str,
    entry: dict[str, Any],
    *,
    api_base: str,
    model: str,
    reasoning_effort: str,
    jobs_root: Path,
    checkpoint_cb: Any,
    force_rerun: bool,
    force_tasks: set[str] | None,
    context_limit: int,
    judge_cfg: tuple[str | None, str | None, str | None],
) -> dict[str, Any]:
    if entry["status"] != "PUBLIC_AVAILABLE":
        return evaluate_blocked_suite(suite_id, entry)
    runner_type = entry["runner_type"]
    if runner_type in {"harbor", "harbor_or_docker"}:
        return _run_harbor_suite_live(
            suite_id,
            entry,
            api_base=api_base,
            model=model,
            reasoning_effort=reasoning_effort,
            jobs_root=jobs_root,
            checkpoint_cb=checkpoint_cb,
            force_rerun=force_rerun,
            force_tasks=force_tasks,
            context_limit=context_limit,
        )
    if runner_type == "automationbench":
        return _run_automationbench_suite_live(
            entry,
            api_base=api_base,
            model=model,
            reasoning_effort=reasoning_effort,
            jobs_root=jobs_root,
        )
    judge_api_base, judge_model, judge_api_key = judge_cfg
    if runner_type == "workspace_agent":
        return run_aa_briefcase_suite(
            entry,
            api_base=api_base,
            model=model,
            reasoning_effort=reasoning_effort,
            judge_api_base=judge_api_base,
            judge_model=judge_model,
            judge_api_key=judge_api_key,
        )
    if runner_type == "pdf_agent":
        return run_gdp_pdf_suite(
            entry,
            api_base=api_base,
            model=model,
            reasoning_effort=reasoning_effort,
            judge_api_base=judge_api_base,
            judge_model=judge_model,
            judge_api_key=judge_api_key,
        )
    raise ValueError(f"Unsupported runner_type {runner_type!r} for suite {suite_id}")


def _execute_live_suites(
    manifest: dict[str, Any],
    *,
    selected: list[str],
    api_base: str,
    model: str,
    reasoning_effort: str,
    jobs_root: Path,
    json_out: Path | None = None,
    force_rerun: bool = False,
    force_tasks: set[str] | None = None,
    context_limit: int = 524288,
) -> dict[str, Any]:
    results = _load_matching_live_checkpoint(json_out, model=model, reasoning_effort=reasoning_effort)
    judge_cfg = (
        os.environ.get("AA_JUDGE_API_BASE"),
        os.environ.get("AA_JUDGE_MODEL"),
        os.environ.get("AA_JUDGE_API_KEY") or os.environ.get("GEMINI_API_KEY"),
    )

    def _checkpoint(sid: str, payload_obj: dict[str, Any]) -> None:
        results[sid] = payload_obj
        _save_live_checkpoint(json_out, model, reasoning_effort, results)

    for suite_id in selected:
        results[suite_id] = _dispatch_live_suite(
            suite_id,
            manifest["benchmarks"][suite_id],
            api_base=api_base,
            model=model,
            reasoning_effort=reasoning_effort,
            jobs_root=jobs_root,
            checkpoint_cb=_checkpoint,
            force_rerun=force_rerun,
            force_tasks=force_tasks,
            context_limit=context_limit,
            judge_cfg=judge_cfg,
        )
        _save_live_checkpoint(json_out, model, reasoning_effort, results)

    return _sanitize_preserving_urls(
        {"mode": "live", "model": model, "reasoning_effort": reasoning_effort, "suites": results}
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Artificial Analysis / Agentic xhigh benchmarks.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--suites", default="all", help="Comma-separated suite IDs or 'all'.")
    parser.add_argument("--api-base", default="http://127.0.0.1:8090/v1")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--reasoning-effort", default="xhigh")
    parser.add_argument("--jobs-root", type=Path, default=REPO_ROOT / "artifacts" / "aa_xhigh_jobs")
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--context-limit", type=int, default=524288)
    parser.add_argument("--force-rerun", action="store_true")
    parser.add_argument("--force-tasks", default="", help="Comma-separated task IDs to rerun even if cached.")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = load_manifest(args.manifest)
    if args.dry_run:
        report = build_dry_run_report(
            manifest,
            api_base=args.api_base,
            model=args.model,
            reasoning_effort=args.reasoning_effort,
        )
    else:
        all_ids = list(manifest["benchmarks"].keys())
        selected = all_ids if args.suites == "all" else [s.strip() for s in args.suites.split(",") if s.strip()]
        unknown = [s for s in selected if s not in manifest["benchmarks"]]
        if unknown:
            raise ValueError(f"Unknown suite IDs: {unknown}")
        forced = {t.strip() for t in str(args.force_tasks or "").split(",") if t.strip()}
        report = _execute_live_suites(
            manifest,
            selected=selected,
            api_base=args.api_base,
            model=args.model,
            reasoning_effort=args.reasoning_effort,
            jobs_root=args.jobs_root,
            json_out=args.json_out,
            force_rerun=args.force_rerun,
            force_tasks=forced,
            context_limit=args.context_limit,
        )

    rendered = json.dumps(report, indent=2)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
