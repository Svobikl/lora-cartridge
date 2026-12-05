"""Model-agnostic CanonicalTrajectoryIR, commercial license gates, quote repair, and Jinja2 transpiler."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from jinja2 import Environment
from pydantic import BaseModel, Field, field_validator


class SwarmPartitionOrBenchmarkError(Exception):
    """Raised when license, swarm partition, trajectory dialect, or benchmark gates fail."""


COMMERCIAL_LICENSE_ALLOWLIST: frozenset[str] = frozenset(
    {
        "apache-2.0",
        "apache-2.0-with-llvm-exception",
        "mit",
        "cc-by-4.0",
        "cc-by-sa-4.0",
        "cc-by-sa-3.0",
        "odc-by",
        "cc0-1.0",
        "cz-public-domain-s3-121-2000",
        "bsd-3-clause",
        "bsd-2-clause",
        "isc",
        "psf-2.0",
        "postgresql",
    }
)

_SUPPORTED_DIALECTS: frozenset[str] = frozenset({"qwen_xml", "json_tools", "inkling_loop"})
_VALID_LICENSE_TARGETS: frozenset[str] = frozenset({"lora", "cartridge_commercial", "homelab_cartridge"})


class ToolCallSpec(BaseModel):
    """Model-agnostic tool invocation specification."""

    id: str = "call_1"
    name: str = Field(min_length=1)
    arguments: dict[str, Any] | str = Field(default_factory=dict)


class TrajectoryMessage(BaseModel):
    """Single message turn inside a canonical trajectory."""

    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[ToolCallSpec] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None
    thinking: str | None = None


class CanonicalTrajectoryIR(BaseModel):
    """Model-agnostic conversation and tool-call intermediate representation."""

    trajectory_id: str = Field(min_length=1)
    system_prompt: str = ""
    messages: list[TrajectoryMessage]
    tools: list[dict[str, Any]] = Field(default_factory=list)
    reasoning_effort: Literal["none", "low", "medium", "high", "xhigh"] = "low"
    source_dataset: str | None = None
    license: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("messages")
    @classmethod
    def _validate_non_empty_messages(cls, value: list[TrajectoryMessage]) -> list[TrajectoryMessage]:
        if not value:
            raise ValueError("CanonicalTrajectoryIR.messages must contain at least one turn.")
        return value


def verify_dataset_license(dataset_entry: dict[str, Any], target: str = "lora") -> bool:
    """Verify dataset licensing and quarantine gates for the requested target.

    - Rejects ``eval_only`` datasets across all targets.
    - Rejects ``cc-by-nc-*`` and ``personal_homelab_cartridge_only`` for ``lora``
      and ``cartridge_commercial``.
    - Allows ``personal_homelab_cartridge_only`` strictly when ``target == "homelab_cartridge"``.
    """
    if target not in _VALID_LICENSE_TARGETS:
        raise SwarmPartitionOrBenchmarkError(
            f"Unsupported license verification target '{target}'. Expected one of {sorted(_VALID_LICENSE_TARGETS)}."
        )

    ds_id = str(dataset_entry.get("id") or dataset_entry.get("manifest_key") or "<unknown>")
    license_str = str(dataset_entry.get("license", "")).strip().lower()
    role = str(dataset_entry.get("role", "")).strip().lower()
    scope = str(dataset_entry.get("scope", "")).strip().lower()

    if role == "eval_only" or scope in {"eval_only", "eval_only_quarantined"}:
        raise SwarmPartitionOrBenchmarkError(
            f"Dataset '{ds_id}' is quarantined as eval_only and cannot be used for '{target}'."
        )

    is_nc = "cc-by-nc" in license_str or "-nc-" in license_str or license_str.endswith("-nc")
    is_homelab_only = role == "personal_homelab_cartridge_only" or scope.startswith("personal_homelab_cartridge_only")

    if target in {"lora", "cartridge_commercial"}:
        if is_nc or is_homelab_only:
            raise SwarmPartitionOrBenchmarkError(
                f"Dataset '{ds_id}' (license='{license_str}', role='{role}') is restricted to "
                f"personal_homelab_cartridge_only and forbidden for '{target}'."
            )
        if license_str not in COMMERCIAL_LICENSE_ALLOWLIST:
            raise SwarmPartitionOrBenchmarkError(
                f"Dataset '{ds_id}' has unapproved or missing commercial license '{license_str}' for '{target}'."
            )
        return True

    # target == "homelab_cartridge"
    if not license_str:
        raise SwarmPartitionOrBenchmarkError(f"Dataset '{ds_id}' is missing a license tag.")
    if not is_nc and not is_homelab_only and license_str not in COMMERCIAL_LICENSE_ALLOWLIST:
        raise SwarmPartitionOrBenchmarkError(
            f"Dataset '{ds_id}' has unrecognized license '{license_str}' for homelab_cartridge."
        )
    return True


_NEXT_KEY_RE = re.compile(r'^,\s*"[^"\n\r\\]*"\s*:')
_NEXT_ARR_VAL_RE = re.compile(r'^,\s*(?:"|\{|\[|-?\d|true\b|false\b|null\b)')


def _repair_json_string_quotes(raw_json: str) -> str:
    """Repair unescaped double quotes and literal newlines inside JSON string literals."""
    stripped = raw_json.strip()
    try:
        json.loads(stripped)
        return raw_json
    except json.JSONDecodeError:
        pass

    out: list[str] = []
    stack: list[str] = []  # "OBJ_EXPECT_KEY", "OBJ_EXPECT_COLON", "OBJ_EXPECT_VAL", "ARR_EXPECT_VAL"
    in_string = False
    string_is_key = False
    n = len(stripped)
    i = 0

    while i < n:
        ch = stripped[i]
        if not in_string:
            out.append(ch)
            if ch == "{":
                stack.append("OBJ_EXPECT_KEY")
            elif ch == "[":
                stack.append("ARR_EXPECT_VAL")
            elif ch in {"}", "]"}:
                if stack:
                    stack.pop()
            elif ch == ":" and stack and stack[-1] == "OBJ_EXPECT_COLON":
                stack[-1] = "OBJ_EXPECT_VAL"
            elif ch == "," and stack:
                if stack[-1] == "OBJ_EXPECT_VAL":
                    stack[-1] = "OBJ_EXPECT_KEY"
            elif ch == '"':
                in_string = True
                string_is_key = bool(stack and stack[-1] == "OBJ_EXPECT_KEY")
            i += 1
            continue

        # Inside JSON string literal
        if ch == "\\":
            if i + 1 < n:
                out.append(ch)
                out.append(stripped[i + 1])
                i += 2
            else:
                out.append("\\\\")
                i += 1
            continue

        if ch == "\n":
            out.append("\\n")
            i += 1
            continue
        if ch == "\r":
            out.append("\\r")
            i += 1
            continue
        if ch == "\t":
            out.append("\\t")
            i += 1
            continue

        if ch == '"':
            rest = stripped[i + 1 :].lstrip()
            top = stack[-1] if stack else ""
            is_closing = False

            if string_is_key:
                is_closing = rest.startswith(":")
            elif not rest:
                is_closing = True
            elif rest[0] == "}" and top == "OBJ_EXPECT_VAL":
                after_brace = rest[1:].lstrip()
                is_closing = (not after_brace) or (after_brace[0] in {",", "}", "]"})
            elif rest[0] == "]" and top == "ARR_EXPECT_VAL":
                after_bracket = rest[1:].lstrip()
                is_closing = (not after_bracket) or (after_bracket[0] in {",", "}", "]"})
            elif rest[0] == ",":
                if top == "OBJ_EXPECT_VAL":
                    is_closing = bool(_NEXT_KEY_RE.match(rest))
                elif top == "ARR_EXPECT_VAL":
                    is_closing = bool(_NEXT_ARR_VAL_RE.match(rest))

            if is_closing:
                out.append('"')
                in_string = False
                if string_is_key and stack and stack[-1] == "OBJ_EXPECT_KEY":
                    stack[-1] = "OBJ_EXPECT_COLON"
                string_is_key = False
            else:
                out.append('\\"')
            i += 1
            continue

        out.append(ch)
        i += 1

    repaired = "".join(out)
    try:
        json.loads(repaired)
        return repaired
    except json.JSONDecodeError:
        return repaired


_PARAM_BLOCK_RE = re.compile(r"(<parameter=([^>\s]+)>)(.*?)(</parameter>)", re.DOTALL)
_ATTR_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_-]*=")([^<\n]*?)("(?=\s+[a-zA-Z_]|/?>))')


def repair_tool_call_quotes(raw_tool_call: str) -> str:
    """Deterministically repair unescaped inner quotes in JSON or XML code-edit tool calls."""
    if not raw_tool_call:
        return raw_tool_call

    stripped = raw_tool_call.strip()

    # Case 1: Pure JSON object or array tool call
    if stripped.startswith("{") or stripped.startswith("["):
        return _repair_json_string_quotes(raw_tool_call)

    # Case 2: <tool_call>...</tool_call> wrapper
    if "<tool_call" in stripped:
        open_idx = stripped.find(">")
        if open_idx != -1:
            header = stripped[: open_idx + 1]
            # Repair unescaped quotes inside tag attributes if any
            header = _ATTR_RE.sub(
                lambda m: m.group(1) + m.group(2).replace('\\"', '"').replace('"', "&quot;") + m.group(3),
                header,
            )
            close_tag = "</tool_call>"
            has_close = stripped.endswith(close_tag)
            body = stripped[open_idx + 1 : -len(close_tag) if has_close else len(stripped)]
            body_stripped = body.strip()

            if body_stripped.startswith("{") or body_stripped.startswith("["):
                repaired_body = _repair_json_string_quotes(body_stripped)
                leading_ws = body[: len(body) - len(body.lstrip())]
                trailing_ws = body[len(body.rstrip()) :]
                suffix = close_tag if has_close else ""
                return f"{header}{leading_ws}{repaired_body}{trailing_ws}{suffix}"

            # XML <parameter=...> blocks whose values may contain JSON or quoted strings
            def _repair_param(match: re.Match[str]) -> str:
                open_p, _pname, pval, close_p = match.groups()
                pval_s = pval.strip()
                if pval_s.startswith("{") or pval_s.startswith("["):
                    repaired_val = _repair_json_string_quotes(pval_s)
                    lws = pval[: len(pval) - len(pval.lstrip())]
                    tws = pval[len(pval.rstrip()) :]
                    return f"{open_p}{lws}{repaired_val}{tws}{close_p}"
                return match.group(0)

            repaired_body = _PARAM_BLOCK_RE.sub(_repair_param, body)
            suffix = close_tag if has_close else ""
            return f"{header}{repaired_body}{suffix}"

    return raw_tool_call


_JINJA_ENV = Environment(autoescape=False, trim_blocks=True, lstrip_blocks=True)

_QWEN_XML_TEMPLATE = _JINJA_ENV.from_string(
    """{% if system_prompt %}<|im_start|>system
{{ system_prompt }}<|im_end|>
{% endif %}{% for msg in messages %}{% if msg.role == 'tool' %}<|im_start|>user
<tool_response>
{{ msg.content }}
</tool_response><|im_end|>
{% elif msg.role == 'assistant' %}<|im_start|>assistant
{% if msg.thinking %}<think>
{{ msg.thinking }}
</think>
{% endif %}{% if msg.content %}{{ msg.content }}
{% endif %}{% for tc in msg.tool_calls %}<tool_call>
<function={{ tc.name }}>
{% for k, v in tc.arg_items %}<parameter={{ k }}>
{{ v }}
</parameter>
{% endfor %}</function>
</tool_call>
{% endfor %}<|im_end|>
{% else %}<|im_start|>{{ msg.role }}
{{ msg.content }}<|im_end|>
{% endif %}{% endfor %}"""
)

_JSON_TOOLS_TEMPLATE = _JINJA_ENV.from_string(
    """{% if system_prompt %}<|im_start|>system
{{ system_prompt }}<|im_end|>
{% endif %}{% for msg in messages %}{% if msg.role == 'tool' %}<|im_start|>tool
{"tool_call_id": {{ msg.tool_call_id_json }}, "name": {{ msg.name_json }}, "content": {{ msg.content_json }}}<|im_end|>
{% elif msg.role == 'assistant' %}<|im_start|>assistant
{% if msg.thinking %}<think>{{ msg.thinking }}</think>
{% endif %}{% if msg.content %}{{ msg.content }}
{% endif %}{% for tc in msg.tool_calls %}<tool_call>
{{ tc.json_payload }}
</tool_call>
{% endfor %}<|im_end|>
{% else %}<|im_start|>{{ msg.role }}
{{ msg.content }}<|im_end|>
{% endif %}{% endfor %}"""
)

_INKLING_LOOP_TEMPLATE = _JINJA_ENV.from_string(
    """<|effort:{{ reasoning_effort }}|>
{% if system_prompt %}<|system|>{{ system_prompt }}<|/system|>
{% endif %}{% for msg in messages %}{% if msg.role == 'tool' %}<|tool_result name="{{ msg.name or 'tool' }}">{{ msg.content }}<|/tool_result|>
{% elif msg.role == 'assistant' %}<|assistant|>{% if msg.thinking %}<thought>{{ msg.thinking }}</thought>{% endif %}{% if msg.content %}{{ msg.content }}{% endif %}{% for tc in msg.tool_calls %}<call name="{{ tc.name }}">{{ tc.json_args }}</call>{% endfor %}<|/assistant|>
{% else %}<|{{ msg.role }}|>{{ msg.content }}<|/{{ msg.role }}|>
{% endif %}{% endfor %}"""
)


def _prepare_template_context(ir: CanonicalTrajectoryIR) -> dict[str, Any]:
    """Normalize CanonicalTrajectoryIR messages into Jinja2-ready structures."""
    prepared_messages: list[dict[str, Any]] = []
    for msg in ir.messages:
        prepared_calls: list[dict[str, Any]] = []
        for tc in msg.tool_calls:
            if isinstance(tc.arguments, str):
                repaired = repair_tool_call_quotes(tc.arguments)
                try:
                    args_dict = json.loads(repaired)
                    if not isinstance(args_dict, dict):
                        args_dict = {"value": args_dict}
                except json.JSONDecodeError:
                    args_dict = {"raw": tc.arguments}
            else:
                args_dict = tc.arguments

            arg_items = [
                (k, v if isinstance(v, str) else json.dumps(v, ensure_ascii=False))
                for k, v in args_dict.items()
            ]
            json_payload = json.dumps({"name": tc.name, "arguments": args_dict}, ensure_ascii=False)
            json_args = json.dumps(args_dict, ensure_ascii=False)
            prepared_calls.append(
                {
                    "id": tc.id,
                    "name": tc.name,
                    "arg_items": arg_items,
                    "json_payload": json_payload,
                    "json_args": json_args,
                }
            )

        prepared_messages.append(
            {
                "role": msg.role,
                "content": msg.content,
                "thinking": msg.thinking if ir.reasoning_effort != "none" else None,
                "tool_calls": prepared_calls,
                "tool_call_id": msg.tool_call_id,
                "name": msg.name,
                "tool_call_id_json": json.dumps(msg.tool_call_id or ""),
                "name_json": json.dumps(msg.name or ""),
                "content_json": json.dumps(msg.content, ensure_ascii=False),
            }
        )

    return {
        "trajectory_id": ir.trajectory_id,
        "system_prompt": ir.system_prompt,
        "reasoning_effort": ir.reasoning_effort,
        "messages": prepared_messages,
    }


def transpile_trajectory(ir: CanonicalTrajectoryIR, dialect: str = "qwen_xml") -> str:
    """Render CanonicalTrajectoryIR via Jinja2 into qwen_xml, json_tools, or inkling_loop."""
    if dialect not in _SUPPORTED_DIALECTS:
        raise SwarmPartitionOrBenchmarkError(
            f"Unsupported trajectory dialect '{dialect}'. Expected one of {sorted(_SUPPORTED_DIALECTS)}."
        )

    ctx = _prepare_template_context(ir)
    if dialect == "qwen_xml":
        return _QWEN_XML_TEMPLATE.render(**ctx)
    if dialect == "json_tools":
        return _JSON_TOOLS_TEMPLATE.render(**ctx)
    return _INKLING_LOOP_TEMPLATE.render(**ctx)
