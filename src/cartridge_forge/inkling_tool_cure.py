"""Inkling-2-Mini multi-turn Jinja cure, effort/temp clamp, and tool-JSON output repair (AD-7 / M3)."""

from __future__ import annotations

import copy
import json
import math
import re
from typing import Any

from cartridge_forge.trajectory_ir import repair_tool_call_quotes
from cartridge_forge.vllm_orchestrator import UNIVERSAL_ALLOWED_REASONING_EFFORTS

_INKLING_INVOKE_RE = re.compile(
    r"(?:<\|message_model\|>[A-Za-z0-9_.\-]*)?<\|content_invoke_tool_json\|>(.*?)(?:<\|end_message\|>|<\|content_model_end_sampling\|>|$)",
    re.DOTALL,
)
_XML_TOOL_CALL_RE = re.compile(r"<tool_call\b[^>]*>(.*?)</tool_call>", re.DOTALL)
_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", re.DOTALL | re.IGNORECASE)
_LEAKED_INKLING_TAG_RE = re.compile(
    r"<\|(?:message_model|end_message|content_model_end_sampling|content_model|"
    r"start_message|content_invoke_tool_json|content_thinking|message_user|"
    r"message_system|message_tool|content_image)\|>"
)

_EFFORT_09_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(default\(\s*['\"]?)0\.9(['\"]?\s*\))"),
    re.compile(r"((?:reasoning_effort|effort)\s*=\s*[^;\n%}]*?)\b0\.9\b"),
    re.compile(r"(,\s*)0\.9(\s*\))"),
    re.compile(r"(\belse\s+)0\.9\b"),
)

_RAISE_STR_GUARD_WITH_TOJSON_RE = re.compile(
    r"\{%-?\s*if\s+([A-Za-z_][A-Za-z0-9_.]*)\s+is\s+(?:string|not\s+mapping)\s*-?%\}"
    r"\s*\{\{-?\s*raise_exception\(\s*['\"]tool call arguments must be a parsed object[^)]*\)\s*-?\}\}"
    r"\s*\{%-?\s*endif\s*-?%\}"
    r"\s*\{\{-?\s*\1\s*\|\s*tojson\s*-?\}\}",
    re.DOTALL | re.IGNORECASE,
)

_RAISE_STR_GUARD_ONLY_RE = re.compile(
    r"\{%-?\s*if\s+([A-Za-z_][A-Za-z0-9_.]*)\s+is\s+(?:string|not\s+mapping)\s*-?%\}"
    r"\s*\{\{-?\s*raise_exception\(\s*['\"]tool call arguments must be a parsed object[^)]*\)\s*-?\}\}"
    r"\s*\{%-?\s*endif\s*-?%\}",
    re.DOTALL | re.IGNORECASE,
)

_REAL_GGUF_DICTSORT_BLOCK_RE = re.compile(
    r"\{%-?\s*if\s+args\s+is\s+string\s*-?%\}.*?\{%-?\s*for\s+key,\s*value\s+in\s+args\s*\|\s*dictsort[^%]*%\}.*?\{\{-?\s*['\"]\}\}<\|end_message\|>['\"]\s*-?\}\}",
    re.DOTALL,
)

_GUIDANCE_MARKER = "[Tool Guidance]"


class InklingCureError(Exception):
    """Raised when Inkling request normalization, schema validation, or Jinja patching fails."""


def _parse_json_object(raw: str, context: str) -> dict[str, Any]:
    """Parse a JSON object string, repairing unescaped inner quotes before failing closed."""
    stripped = raw.strip()
    if not stripped:
        raise InklingCureError(f"Empty JSON string for {context}.")
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        repaired = repair_tool_call_quotes(stripped)
        try:
            parsed = json.loads(repaired)
        except json.JSONDecodeError as exc:
            raise InklingCureError(f"Malformed JSON in {context}: {exc}") from exc

    if not isinstance(parsed, dict):
        raise InklingCureError(
            f"{context} must parse to a JSON object/dict, got {type(parsed).__name__}."
        )
    return parsed


def _is_lower_effort(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"none", "minimal"}
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        fval = float(value)
        return math.isfinite(fval) and 0.0 <= fval <= 0.2
    return False


def _parse_inkling_effort(value: Any) -> str | float | int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise InklingCureError(
            f"Invalid reasoning_effort {value!r}; boolean is not allowed."
        )
    if isinstance(value, str):
        norm = value.strip().lower()
        if not norm:
            return None
        if norm in UNIVERSAL_ALLOWED_REASONING_EFFORTS:
            return norm
        raise InklingCureError(
            f"Invalid reasoning_effort {value!r}; allowed: {UNIVERSAL_ALLOWED_REASONING_EFFORTS}."
        )
    if isinstance(value, (int, float)):
        fval = float(value)
        if math.isfinite(fval) and 0.0 <= fval <= 1.0:
            return value
        raise InklingCureError(
            f"Numeric reasoning_effort must be finite in [0.0, 1.0], got {value!r}."
        )
    raise InklingCureError(
        f"Invalid reasoning_effort type {type(value).__name__}: {value!r}."
    )


def _apply_inkling_effort_config(
    cured: dict[str, Any], ensure_ct_kwargs: bool
) -> None:
    raw_ctk = cured.get("chat_template_kwargs")
    if raw_ctk is not None and not isinstance(raw_ctk, dict):
        raise InklingCureError("chat_template_kwargs must be a dictionary.")
    ct_kwargs = dict(raw_ctk) if isinstance(raw_ctk, dict) else None

    top_eff = _parse_inkling_effort(cured.get("reasoning_effort"))
    ctk_eff = (
        _parse_inkling_effort(ct_kwargs.get("reasoning_effort"))
        if ct_kwargs is not None
        else None
    )

    resolved_eff = top_eff if top_eff is not None else (ctk_eff if ctk_eff is not None else "low")
    cured["reasoning_effort"] = resolved_eff

    if ensure_ct_kwargs and ct_kwargs is None:
        ct_kwargs = {}
    if ct_kwargs is not None:
        ct_kwargs["reasoning_effort"] = ctk_eff if ctk_eff is not None else resolved_eff
        cured["chat_template_kwargs"] = ct_kwargs


def _build_tool_guidance(tools: list[dict[str, Any]]) -> str:
    summaries: list[str] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        name = str(fn.get("name", "")).strip()
        if not name:
            continue
        params = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {}
        req = params.get("required") if isinstance(params.get("required"), list) else []
        req_str = ", ".join(str(r) for r in req)
        summaries.append(f"{name}({req_str})")

    tools_desc = "; ".join(summaries) if summaries else "declared functions"
    return (
        f"{_GUIDANCE_MARKER} Invoke declared tools directly via structured tool JSON "
        f"when actions or lookups are needed; if multiple independent calls are required, emit all of them; "
        f"if none of the declared tools is relevant to the request, do NOT call any tool and reply in plain text. "
        f"Keep reasoning concise. Tools: {tools_desc}."
    )


def normalize_inkling_request(payload: dict[str, Any]) -> dict[str, Any]:
    """Normalize OpenAI Chat Completions payload for Inkling-2-Mini (Bug #1 & Bug #2 cure)."""
    if not isinstance(payload, dict):
        raise InklingCureError("Chat completions payload must be a dictionary.")

    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        raise InklingCureError("Payload must include a non-empty 'messages' list.")

    cured = copy.deepcopy(payload)
    call_id_to_name: dict[str, str] = {}

    for idx, msg in enumerate(cured["messages"]):
        if not isinstance(msg, dict):
            raise InklingCureError(f"Message at index {idx} must be a dictionary.")

        role = msg.get("role")
        tool_calls = msg.get("tool_calls")

        if role == "assistant" and isinstance(tool_calls, list) and tool_calls:
            tc_names: list[str] = []
            for tc_idx, tc in enumerate(tool_calls):
                if not isinstance(tc, dict):
                    raise InklingCureError(
                        f"tool_calls[{tc_idx}] in assistant message {idx} must be a dict."
                    )
                fn = tc.get("function")
                if isinstance(fn, dict):
                    fn_name = str(fn.get("name", "")).strip()
                    if fn_name:
                        tc_names.append(fn_name)
                        if tc.get("id") is not None:
                            call_id_to_name[str(tc["id"])] = fn_name

                    raw_args = fn.get("arguments")
                    if isinstance(raw_args, str):
                        fn["arguments"] = _parse_json_object(
                            raw_args, f"messages[{idx}].tool_calls[{tc_idx}].function.arguments"
                        )
                    elif isinstance(raw_args, dict):
                        pass
                    elif raw_args is None:
                        fn["arguments"] = {}
                    else:
                        raise InklingCureError(
                            f"Unsupported arguments type {type(raw_args).__name__} in "
                            f"messages[{idx}].tool_calls[{tc_idx}]."
                        )
                elif "arguments" in tc:
                    raw_args = tc.get("arguments")
                    if isinstance(raw_args, str):
                        tc["arguments"] = _parse_json_object(
                            raw_args, f"messages[{idx}].tool_calls[{tc_idx}].arguments"
                        )
                    elif not isinstance(raw_args, dict):
                        raise InklingCureError(
                            f"Unsupported arguments type {type(raw_args).__name__} in "
                            f"messages[{idx}].tool_calls[{tc_idx}]."
                        )

            if "name" in msg and msg["name"] is not None:
                assistant_name = str(msg["name"]).strip()
                if not tc_names or any(name != assistant_name for name in tc_names):
                    msg.pop("name", None)

        elif role == "tool":
            if not msg.get("name") and msg.get("tool_call_id") is not None:
                matched = call_id_to_name.get(str(msg["tool_call_id"]))
                if matched:
                    msg["name"] = matched

    tools = cured.get("tools")
    tool_choice = cured.get("tool_choice")
    tool_choice_none = tool_choice == "none" or (
        isinstance(tool_choice, dict) and tool_choice.get("type") == "none"
    )
    has_active_tools = isinstance(tools, list) and bool(tools) and not tool_choice_none
    _apply_inkling_effort_config(cured, ensure_ct_kwargs=has_active_tools)

    if has_active_tools:

        temp = cured.get("temperature")
        if temp is None:
            cured["temperature"] = 0.15
        elif isinstance(temp, bool):
            raise InklingCureError(f"Boolean temperature is invalid: {temp!r}")
        else:
            try:
                temp_val = float(temp)
            except (TypeError, ValueError) as exc:
                raise InklingCureError(f"Invalid temperature value: {temp!r}") from exc
            if not math.isfinite(temp_val) or temp_val < 0.0:
                raise InklingCureError(f"Temperature must be finite >= 0.0, got {temp!r}")
            cured["temperature"] = min(temp_val, 0.2)

        # Detect completed prior tool calls to prevent Inkling's `think -> same tool` death loop
        completed_calls: list[str] = []
        returned_ids = {
            str(m.get("tool_call_id"))
            for m in cured["messages"]
            if isinstance(m, dict) and m.get("role") == "tool" and m.get("tool_call_id") is not None
        }
        for m in cured["messages"]:
            if not isinstance(m, dict) or m.get("role") != "assistant":
                continue
            for tc in m.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                tc_id = str(tc.get("id", ""))
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                fn_name = str(fn.get("name", "")).strip()
                if fn_name and (not returned_ids or tc_id in returned_ids):
                    args_str = json.dumps(fn.get("arguments", {}), sort_keys=True, separators=(",", ":"))
                    sig = f"{fn_name}({args_str})"
                    if sig not in completed_calls:
                        completed_calls.append(sig)

        guidance = _build_tool_guidance(tools)
        if completed_calls:
            guidance += (
                " [Loop Guard] Already executed in prior turn(s): "
                + "; ".join(completed_calls[-4:])
                + ". Use their returned results and advance to the next step; do NOT repeat identical calls."
            )
        already_guided = any(
            isinstance(m, dict)
            and m.get("role") == "system"
            and _GUIDANCE_MARKER in str(m.get("content", ""))
            for m in cured["messages"]
        )
        if not already_guided:
            sys_idx = next(
                (i for i, m in enumerate(cured["messages"]) if m.get("role") == "system"),
                None,
            )
            if sys_idx is not None:
                existing = str(cured["messages"][sys_idx].get("content", "")).rstrip()
                cured["messages"][sys_idx]["content"] = (
                    f"{existing}\n\n{guidance}" if existing else guidance
                )
            else:
                cured["messages"].insert(0, {"role": "system", "content": guidance})

    return cured


def _build_tool_schema_map(declared_tools: list[dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    schema_map: dict[str, dict[str, Any]] = {}
    if not declared_tools:
        return schema_map
    for tool in declared_tools:
        if not isinstance(tool, dict):
            continue
        fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
        name = str(fn.get("name", "")).strip()
        if not name:
            continue
        params = fn.get("parameters")
        schema_map[name] = params if isinstance(params, dict) else {}
    return schema_map


def _matches_json_type(value: Any, expected_type: str) -> bool:
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "object":
        return isinstance(value, dict)
    if expected_type == "null":
        return value is None
    return True


def _validate_and_sanitize_args(
    tool_name: str,
    args_dict: dict[str, Any],
    schema_map: dict[str, dict[str, Any]],
    has_declared_tools: bool,
    strict_validation: bool,
) -> dict[str, Any]:
    if not has_declared_tools:
        return dict(args_dict)

    if tool_name not in schema_map:
        if strict_validation:
            raise InklingCureError(f"Tool '{tool_name}' is not in declared_tools.")
        return dict(args_dict)

    schema = schema_map[tool_name]
    props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
    cleaned = dict(args_dict)

    if schema.get("additionalProperties") is False and props:
        cleaned = {k: v for k, v in cleaned.items() if k in props}

    required = schema.get("required")
    if isinstance(required, list):
        missing = [str(req) for req in required if str(req) not in cleaned]
        if missing and strict_validation:
            raise InklingCureError(
                f"Tool '{tool_name}' missing required parameter(s): {missing}"
            )

    for key, val in cleaned.items():
        prop_schema = props.get(key)
        if not isinstance(prop_schema, dict):
            continue
        expected_type = prop_schema.get("type")
        if isinstance(expected_type, str):
            if not _matches_json_type(val, expected_type) and strict_validation:
                raise InklingCureError(
                    f"Tool '{tool_name}' argument '{key}' expected type '{expected_type}', "
                    f"got {type(val).__name__}."
                )
        elif isinstance(expected_type, list) and expected_type:
            if not any(_matches_json_type(val, str(t)) for t in expected_type) and strict_validation:
                raise InklingCureError(
                    f"Tool '{tool_name}' argument '{key}' expected one of {expected_type}, "
                    f"got {type(val).__name__}."
                )

        enum_vals = prop_schema.get("enum")
        if isinstance(enum_vals, list) and val not in enum_vals and strict_validation:
            raise InklingCureError(
                f"Tool '{tool_name}' argument '{key}'={val!r} not in enum {enum_vals}."
            )

    return cleaned


def _parse_extracted_tool_payload(raw_json: str, context: str) -> list[dict[str, Any]]:
    stripped = raw_json.strip()
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        repaired = repair_tool_call_quotes(stripped)
        try:
            parsed = json.loads(repaired)
        except json.JSONDecodeError as exc:
            raise InklingCureError(f"Malformed JSON in {context}: {exc}") from exc

    if isinstance(parsed, dict):
        return [parsed]
    if isinstance(parsed, list) and all(isinstance(x, dict) for x in parsed):
        return parsed
    raise InklingCureError(f"{context} must decode to a JSON object or list of objects.")


def _extract_raw_tool_calls(
    text: str,
    schema_map: dict[str, dict[str, Any]],
    strict_validation: bool,
) -> tuple[list[tuple[str, dict[str, Any]]], str]:
    extracted: list[tuple[str, dict[str, Any]]] = []
    cleaned_text = text

    def _consume_candidate(raw_json: str, explicit_marker: bool) -> bool:
        try:
            items = _parse_extracted_tool_payload(raw_json, "extracted Inkling tool JSON")
        except InklingCureError:
            if explicit_marker and strict_validation:
                raise
            return False

        matched_any = False
        for item in items:
            fn_obj = item.get("function") if isinstance(item.get("function"), dict) else None
            name = (
                item.get("name")
                or item.get("tool")
                or (fn_obj.get("name") if fn_obj else None)
            )
            has_arg_key = any(k in item for k in ("arguments", "args", "parameters")) or (
                fn_obj is not None and any(k in fn_obj for k in ("arguments", "args"))
            )

            if not explicit_marker:
                if not isinstance(name, str) or not name.strip():
                    continue
                if not has_arg_key and name.strip() not in schema_map:
                    continue

            if not isinstance(name, str) or not name.strip():
                if strict_validation:
                    raise InklingCureError("Extracted tool JSON missing 'name' field.")
                continue

            if fn_obj is not None:
                raw_args = fn_obj.get("arguments", fn_obj.get("args", {}))
            elif "arguments" in item:
                raw_args = item["arguments"]
            elif "args" in item:
                raw_args = item["args"]
            elif "parameters" in item:
                raw_args = item["parameters"]
            else:
                raw_args = {}

            if isinstance(raw_args, str):
                args_dict = _parse_json_object(raw_args, f"tool '{name}' arguments")
            elif isinstance(raw_args, dict):
                args_dict = raw_args
            else:
                if strict_validation:
                    raise InklingCureError(
                        f"Tool '{name}' arguments must be an object, got {type(raw_args).__name__}."
                    )
                continue

            extracted.append((name.strip(), args_dict))
            matched_any = True
        return matched_any

    def _on_invoke(match: re.Match[str]) -> str:
        _consume_candidate(match.group(1), explicit_marker=True)
        return ""

    cleaned_text = _INKLING_INVOKE_RE.sub(_on_invoke, cleaned_text)

    def _on_xml(match: re.Match[str]) -> str:
        _consume_candidate(match.group(1), explicit_marker=True)
        return ""

    cleaned_text = _XML_TOOL_CALL_RE.sub(_on_xml, cleaned_text)

    if not extracted:
        def _on_fenced(match: re.Match[str]) -> str:
            if _consume_candidate(match.group(1), explicit_marker=False):
                return ""
            return match.group(0)

        cleaned_text = _FENCED_JSON_RE.sub(_on_fenced, cleaned_text)

    return extracted, cleaned_text


def _strip_leaked_inkling_tags(text: str) -> str:
    if not text:
        return ""
    stripped = _LEAKED_INKLING_TAG_RE.sub("", text)
    return stripped.strip()


def repair_inkling_tool_output(
    response_payload: dict[str, Any],
    declared_tools: list[dict[str, Any]] | None = None,
    strict_validation: bool = True,
) -> dict[str, Any]:
    """Repair Inkling /v1/chat/completions tool_calls, validate schemas, and strip raw tags."""
    if not isinstance(response_payload, dict) or not isinstance(response_payload.get("choices"), list):
        raise InklingCureError("Response payload must be a dict containing a 'choices' list.")

    repaired = copy.deepcopy(response_payload)
    schema_map = _build_tool_schema_map(declared_tools)
    has_declared = declared_tools is not None

    for choice in repaired["choices"]:
        if not isinstance(choice, dict):
            continue
        msg = choice.get("message")
        if not isinstance(msg, dict):
            continue

        existing_calls = msg.get("tool_calls")
        if isinstance(existing_calls, list) and existing_calls:
            normalized_calls: list[dict[str, Any]] = []
            for idx, tc in enumerate(existing_calls, start=1):
                if not isinstance(tc, dict):
                    raise InklingCureError(f"Choice tool_calls[{idx - 1}] must be a dict.")
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                name = str(fn.get("name") or tc.get("name") or "").strip()
                if not name:
                    raise InklingCureError(f"Choice tool_calls[{idx - 1}] missing function name.")
                raw_args = fn.get("arguments", tc.get("arguments", {}))
                if isinstance(raw_args, str):
                    args_dict = _parse_json_object(raw_args, f"tool '{name}' arguments")
                elif isinstance(raw_args, dict):
                    args_dict = raw_args
                else:
                    raise InklingCureError(
                        f"Unsupported tool arguments type {type(raw_args).__name__} for '{name}'."
                    )

                sanitized = _validate_and_sanitize_args(
                    name, args_dict, schema_map, has_declared, strict_validation
                )
                normalized_calls.append(
                    {
                        "id": str(tc.get("id") or f"call_{idx}"),
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": json.dumps(sanitized, ensure_ascii=False),
                        },
                    }
                )
            msg["tool_calls"] = normalized_calls
            if isinstance(msg.get("content"), str):
                msg["content"] = _strip_leaked_inkling_tags(msg["content"])
            continue

        content_str = msg.get("content") if isinstance(msg.get("content"), str) else ""
        reasoning_str = (
            msg.get("reasoning_content") if isinstance(msg.get("reasoning_content"), str) else ""
        )

        extracted, cleaned_content = _extract_raw_tool_calls(
            content_str, schema_map, strict_validation
        )
        if not extracted and reasoning_str:
            extracted, cleaned_reasoning = _extract_raw_tool_calls(
                reasoning_str, schema_map, strict_validation
            )
            if extracted:
                msg["reasoning_content"] = _strip_leaked_inkling_tags(cleaned_reasoning)

        if extracted:
            built_calls: list[dict[str, Any]] = []
            for idx, (name, args_dict) in enumerate(extracted, start=1):
                sanitized = _validate_and_sanitize_args(
                    name, args_dict, schema_map, has_declared, strict_validation
                )
                built_calls.append(
                    {
                        "id": f"call_{idx}",
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": json.dumps(sanitized, ensure_ascii=False),
                        },
                    }
                )
            msg["tool_calls"] = built_calls
            choice["finish_reason"] = "tool_calls"
            msg["content"] = _strip_leaked_inkling_tags(cleaned_content)
        elif isinstance(msg.get("content"), str):
            msg["content"] = _strip_leaked_inkling_tags(cleaned_content)

    return repaired


def build_inkling_jinja_patch(raw_template: str) -> str:
    """Patch Inkling Jinja chat template while preserving llama.cpp is_inkling_template() markers."""
    if not isinstance(raw_template, str) or not raw_template.strip():
        raise InklingCureError("raw_template must be a non-empty Jinja template string.")

    if "<|message_user|>" not in raw_template or "<|content_image|>" not in raw_template:
        raise InklingCureError(
            "Inkling Jinja template must preserve '<|message_user|>' and '<|content_image|>' "
            "for llama.cpp is_inkling_template() detection."
        )

    patched = raw_template
    for pattern in _EFFORT_09_PATTERNS:
        patched = pattern.sub(r"\g<1>0.2\g<2>" if pattern.groups >= 2 else r"\g<1>0.2", patched)

    patched = _REAL_GGUF_DICTSORT_BLOCK_RE.sub(
        '{%- if args is string -%}'
        '{{- "<|message_model|>" ~ fn.name ~ "<|content_invoke_tool_json|>" -}}'
        '{{- \'{"name":\' ~ (fn.name | tojson(sort_keys=true, separators=(",", ":"))) ~ \',"args":\' ~ (args if (args | trim) else "{}") ~ "}<|end_message|>" -}}'
        '{%- elif args is mapping -%}'
        '{{- "<|message_model|>" ~ fn.name ~ "<|content_invoke_tool_json|>" -}}'
        '{{- \'{"name":\' ~ (fn.name | tojson(sort_keys=true, separators=(",", ":"))) ~ \',"args":{\' -}}'
        '{%- for key, value in args | dictsort(case_sensitive=true) -%}'
        '{{- (key | tojson) ~ ":" ~ (value | tojson(separators=(",", ":"))) -}}'
        '{%- if not loop.last -%},{%- endif -%}'
        '{%- endfor -%}'
        '{{- "}}<|end_message|>" -}}'
        '{%- else -%}'
        '{{- "<|message_model|>" ~ fn.name ~ "<|content_invoke_tool_json|>" -}}'
        '{{- \'{"name":\' ~ (fn.name | tojson(sort_keys=true, separators=(",", ":"))) ~ \',"args":{}}<|end_message|>\' -}}'
        '{%- endif -%}',
        patched,
    )
    patched = _RAISE_STR_GUARD_WITH_TOJSON_RE.sub(
        r"{%- if \1 is mapping -%}{{ \1 | tojson }}{%- elif \1 is string -%}{{ \1 }}{%- else -%}{{ \1 | tojson }}{%- endif -%}",
        patched,
    )
    patched = _RAISE_STR_GUARD_ONLY_RE.sub("", patched)

    # Also ensure any remaining `<var> | tojson` in tool-call arguments handles strings cleanly
    patched = re.sub(
        r"\{\{-?\s*([A-Za-z_][A-Za-z0-9_.]*\.arguments)\s*\|\s*tojson\s*-?\}\}",
        r"{%- if \1 is mapping -%}{{ \1 | tojson }}{%- elif \1 is string -%}{{ \1 }}{%- else -%}{{ \1 | tojson }}{%- endif -%}",
        patched,
    )

    # Bug #4 Cure: Pre-close `<|content_thinking|>` when `add_generation_prompt` is active and
    # `reasoning_effort` is `"none"` / `0.0` (prevents 3-bit quantized Inkling from ignoring
    # `Thinking effort level: 0` and exhausting tight token budgets inside `<|content_thinking|>`).
    zero_think_guard = (
        "\n{%- if add_generation_prompt -%}"
        "{%- set _gen_eff = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 0.2 -%}"
        '{%- if (_gen_eff is string and (_gen_eff | trim | lower) == "none") or (_gen_eff is number and not (_gen_eff is boolean) and (_gen_eff | float) == 0.0) -%}'
        '{{- "<|message_model|><|content_thinking|><|end_message|><|message_model|><|content_text|>" -}}'
        "{%- endif -%}"
        "{%- endif -%}"
    )
    if "_gen_eff" not in patched:
        patched = patched.rstrip() + zero_think_guard + "\n"

    if "<|message_user|>" not in patched or "<|content_image|>" not in patched:
        raise InklingCureError("Patched template lost mandatory Inkling markers.")
    return patched


__all__ = [
    "InklingCureError",
    "build_inkling_jinja_patch",
    "normalize_inkling_request",
    "repair_inkling_tool_output",
]
