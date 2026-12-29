"""Dual-Model ASGI Swarm Gateway (:8080 Qwen3.8-27B & :8081 Inkling-2-Mini) (AD-7 / M4)."""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import os
import re
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from cartridge_forge.cartridge_spec import (
    CartridgeOrKVTCCodecError,
    _float32_to_bf16_uint16,
    compose_cartridges,
)
from cartridge_forge.inkling_tool_cure import (
    InklingCureError,
    normalize_inkling_request,
    repair_inkling_tool_output,
)
from cartridge_forge.kvtc_codec import compress_kv_state, decompress_kv_state, fit_kvtc_pca
from cartridge_forge.trajectory_ir import repair_tool_call_quotes
from cartridge_forge.vllm_orchestrator import (
    UNIVERSAL_ALLOWED_REASONING_EFFORTS,
    AutoOrchestratorMiddleware,
    LRUCompositeLoRAManager,
    OrchestratorError,
    _embed_text,
    extract_message_text_and_modality,
    extract_messages_text_and_modality,
)

_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call\b[^>]*>.*?</tool_call>", re.DOTALL)
_LORA_SCALE_MATCH_TOL = 1e-6
QWEN4_ALLOWED_REASONING_EFFORTS: tuple[str, ...] = ("xhigh", "high", "low", "off")
SUPPORTED_GATEWAY_ENGINES: tuple[str, ...] = ("llama-cpp", "vllm", "strata", "seppia", "sglang")
_GATEWAY_ENGINE_ALIASES: dict[str, str] = {
    "llama-cpp": "llama-cpp",
    "llama.cpp": "llama-cpp",
    "llama_cpp": "llama-cpp",
    "llamacpp": "llama-cpp",
    "vllm": "vllm",
    "strata": "strata",
    "seppia": "seppia",
    "sglang": "sglang",
}

ULTRATERMINALS_LORA_ID = "lora-terminal-ultraterminals-agent"
CZECH_LORA_ID = "lora-lang-cs"
DEFAULT_CZECH_LORA_SCALE = 0.45
_CZECH_DISTINCTIVE_DIACRITICS_RE = re.compile(r"[ěščřžůťďňĚŠČŘŽŮŤĎŇ]")
_CZECH_UNIQUE_DIACRITICS_RE = re.compile(r"[ěřůĚŘŮ]")
_CZECH_ALPHA_WORD_RE = re.compile(r"[^\W\d_]+")
_CZECH_JAKE_LOWER_RE = re.compile(r"\b(?:jake|[Jj]aké)\b")
_CZECH_FOLD_MAP = str.maketrans(
    "ěščřžýáíéůúťďňĚŠČŘŽÝÁÍÉŮÚŤĎŇ",
    "escrzyaieuutdnESCRZYAIEUUTDN",
)
_CZECH_WORD_RE = re.compile(r"[a-z]+")
_CZECH_STRONG_WORDS: frozenset[str] = frozenset(
    {
        "ahoj",
        "cau",
        "ceske",
        "cesky",
        "cestina",
        "cestine",
        "cestiny",
        "ceskeho",
        "dekuji",
        "dekuju",
        "diky",
        "funguje",
        "jaka",
        "jake",
        "jaky",
        "jsem",
        "jsme",
        "jsou",
        "jste",
        "kolik",
        "ktera",
        "ktere",
        "kteri",
        "ktereho",
        "kteremu",
        "kterou",
        "ktery",
        "mesto",
        "muzeme",
        "muzes",
        "muzete",
        "napiste",
        "nefunguje",
        "nejsou",
        "nekdy",
        "nemuzu",
        "nemuzete",
        "nikdy",
        "odkud",
        "odpovez",
        "opravte",
        "potrebuji",
        "potrebuju",
        "preloz",
        "prelozte",
        "prosim",
        "protoze",
        "rekni",
        "reknete",
        "shrn",
        "shrnte",
        "sklonovani",
        "takze",
        "tento",
        "tohle",
        "udelat",
        "udelej",
        "udelejte",
        "uprav",
        "upravte",
        "vsechno",
        "vysvetli",
        "vysvetlete",
        "zdravim",
        "zkontroluj",
    }
)
_CZECH_BIGRAMS: frozenset[str] = frozenset(
    {
        "aby se",
        "chtel bych",
        "chtela bych",
        "co je",
        "co to",
        "co znamena",
        "dekuji za",
        "dekuju za",
        "do cestiny",
        "dobre rano",
        "dobry den",
        "dobry vecer",
        "jak je",
        "jak se",
        "jak to",
        "jak udelat",
        "jaka je",
        "jake je",
        "jaky je",
        "je to",
        "kdyz se",
        "ktera se",
        "ktere se",
        "ktery se",
        "muzes mi",
        "muzete mi",
        "muzu se",
        "neni to",
        "proc je",
        "proc se",
        "proc to",
        "prosim o",
        "prosim te",
        "prosim vas",
        "rad bych",
        "rada bych",
        "to je",
        "to neni",
        "v cestine",
        "v pythonu",
        "z cestiny",
    }
)


def _has_czech_diacritic_density(text: str, tokens: list[str]) -> bool:
    if _CZECH_DISTINCTIVE_DIACRITICS_RE.search(text) is None:
        return False
    # Ignore Titlecase/ALL-CAPS foreign proper nouns ("Antonín Dvořák", "Bedřich Smetana");
    # genuine Czech sentences either contain lowercase Czech diacritic words or Czech lexical cues.
    non_prop_diac_words = [
        word
        for word in _CZECH_ALPHA_WORD_RE.findall(text)
        if not word[0].isupper() and _CZECH_DISTINCTIVE_DIACRITICS_RE.search(word) is not None
    ]
    if not non_prop_diac_words:
        return False
    if len(tokens) <= 25:
        return (len(non_prop_diac_words) / len(tokens)) >= 0.12
    unique_count = sum(
        len(_CZECH_UNIQUE_DIACRITICS_RE.findall(word))
        for word in non_prop_diac_words
    )
    if unique_count >= 2:
        return True
    return len(non_prop_diac_words) >= 3 and (len(non_prop_diac_words) / len(tokens)) >= 0.12


def _has_czech_ascii_cues(text: str) -> bool:
    folded = text.translate(_CZECH_FOLD_MAP).lower()
    words = _CZECH_WORD_RE.findall(folded)
    if not words:
        return False
    for word in words:
        if word in _CZECH_STRONG_WORDS:
            if word == "jake" and _CZECH_JAKE_LOWER_RE.search(text) is None:
                continue
            return True
    for idx in range(len(words) - 1):
        if f"{words[idx]} {words[idx + 1]}" in _CZECH_BIGRAMS:
            return True
    return False


def detect_czech_prompt(text: str) -> bool:
    """Detect Czech prompts via distinctive Czech diacritics or ASCII-folded Czech cues."""
    if not isinstance(text, str) or not text.strip():
        return False
    tokens = text.split()
    if _has_czech_diacritic_density(text, tokens):
        return True
    return _has_czech_ascii_cues(text)


HOTPOOL_LORA_IDS: tuple[str, ...] = (
    "lora-agent-xml-json-function-calling",
    "lora-agent-parallel-tool-dispatch",
    "lora-agent-when2call-clarification",
    "lora-ni-f1-45-multi-constraint-following",
    "lora-swe-python-backend",
    "lora-code-diff-search-replace",
    "lora-qwen-concise-math-stem",
    "lora-grounding-calibrated-abstention",
    "lora-cs-formal-administrative-drafting",
    ULTRATERMINALS_LORA_ID,
    "lora-sci-terminal-agent",
    "lora-sci-algo-vectorize",
    "lora-sci-stem-reasoning",
    "lora-sci-lean4-formal",
    "lora-sci-bio-chem",
)
if len(HOTPOOL_LORA_IDS) > 16:
    raise ValueError(f"HOTPOOL_LORA_IDS exceeds max 16 budget: {len(HOTPOOL_LORA_IDS)}")

CODE_POLYGLOT_ROUTING_KEYWORDS: tuple[str, ...] = (
    "cmake",
    "googletest",
    "cargo",
    "borrow",
    "cobra",
    "tsconfig",
    "mockito",
    "jackson",
    "clang",
    "gitdiff",
)
ULTRATERMINALS_ROUTING_KEYWORDS: tuple[str, ...] = (
    "terminal",
    "bash",
    "docker",
    "cli",
    "shell",
    "permissions",
    "debug",
    "filesystem",
    "harbor",
    "script",
    "patch",
    "fix",
)
SCIENCE_ROUTING_KEYWORDS: tuple[str, ...] = (
    "scipy",
    "pysam",
    "samtools",
    "bcftools",
    "astropy",
    "rdkit",
    "scanpy",
    "lean",
    "mathlib",
    "gdal",
    "xarray",
    "Rscript",
)


def _extract_user_prompt_text(messages: list[Any]) -> str:
    text, _ = extract_messages_text_and_modality(messages, role="user")
    return text


def _error_payload(message: str, err_type: str, code: int) -> dict[str, Any]:
    return {
        "error": {
            "message": message,
            "type": err_type,
            "code": code,
        }
    }


def _normalize_adapter_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.strip().lower()).strip("-")


def _parse_qwen4_json_dict(raw: str, context: str) -> dict[str, Any]:
    stripped = raw.strip()
    if not stripped:
        raise ValueError(f"Empty JSON string for {context}.")
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        repaired = repair_tool_call_quotes(stripped)
        try:
            parsed = json.loads(repaired)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON in {context}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(
            f"{context} must parse to a JSON object/dict, got {type(parsed).__name__}."
        )
    return parsed


def _parse_universal_effort(val: Any) -> str:
    if not isinstance(val, str):
        raise ValueError(
            f"Invalid reasoning_effort {val!r}; allowed: {UNIVERSAL_ALLOWED_REASONING_EFFORTS}."
        )
    norm = val.strip().lower()
    if norm not in UNIVERSAL_ALLOWED_REASONING_EFFORTS:
        raise ValueError(
            f"Invalid reasoning_effort {val!r}; allowed: {UNIVERSAL_ALLOWED_REASONING_EFFORTS}."
        )
    return norm


def _resolve_universal_gateway_effort(
    routed: dict[str, Any],
    ct_kwargs: dict[str, Any],
    caller_set_effort: bool,
) -> str:
    raw_ctk_eff = ct_kwargs.get("reasoning_effort")
    if raw_ctk_eff is not None:
        return _parse_universal_effort(raw_ctk_eff)
    if caller_set_effort:
        return _parse_universal_effort(routed.get("reasoning_effort"))
    env_eff = os.environ.get("SWARM_DEFAULT_REASONING_EFFORT", "").strip()
    if env_eff:
        return _parse_universal_effort(env_eff)
    return _parse_universal_effort(routed.get("reasoning_effort", "low"))


def _detect_caller_effort_and_thinking(
    payload: Any, ct_kwargs: dict[str, Any]
) -> tuple[bool, bool | None]:
    if not isinstance(payload, dict):
        return False, None
    raw_ctk = payload.get("chat_template_kwargs")
    if raw_ctk is not None and not isinstance(raw_ctk, dict):
        raise ValueError("chat_template_kwargs must be a dictionary.")
    top_eff = payload.get("reasoning_effort")
    ctk_eff = raw_ctk.get("reasoning_effort") if isinstance(raw_ctk, dict) else None
    caller_set = any(
        val is not None and (not isinstance(val, str) or bool(val.strip()))
        for val in (top_eff, ctk_eff)
    )
    explicit_et = _extract_qwen4_explicit_thinking(payload, ct_kwargs)
    return caller_set, explicit_et


def _apply_recovery_effort(
    retry_req: dict[str, Any], ctk: dict[str, Any], target_backend: str
) -> None:
    eff = "low" if target_backend == "qwen3.8" else ("off" if target_backend == "qwen4" else "none")
    retry_req["reasoning_effort"] = eff
    ctk["reasoning_effort"] = eff
    if target_backend != "inkling":
        ctk["enable_thinking"] = False


def _parse_qwen4_effort(val: Any) -> str:
    if not isinstance(val, str):
        raise ValueError(
            f"Invalid qwen4 reasoning_effort {val!r}; allowed: {QWEN4_ALLOWED_REASONING_EFFORTS}."
        )
    norm = val.strip().lower()
    if norm not in QWEN4_ALLOWED_REASONING_EFFORTS:
        raise ValueError(
            f"Invalid qwen4 reasoning_effort {val!r}; allowed: {QWEN4_ALLOWED_REASONING_EFFORTS}."
        )
    return norm


def _normalize_qwen4_tool_calls(messages: list[Any]) -> None:
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise ValueError(f"Message at index {idx} must be a dictionary.")
        if msg.get("role") != "assistant":
            continue
        tool_calls = msg.get("tool_calls")
        if not isinstance(tool_calls, list):
            continue
        for tc_idx, tc in enumerate(tool_calls):
            if not isinstance(tc, dict):
                raise ValueError(f"tool_calls[{tc_idx}] in assistant message {idx} must be a dict.")
            target = tc.get("function") if isinstance(tc.get("function"), dict) else tc
            if "arguments" not in target and target is tc:
                continue
            raw_args = target.get("arguments")
            loc = f"messages[{idx}].tool_calls[{tc_idx}]"
            if isinstance(raw_args, str):
                target["arguments"] = _parse_qwen4_json_dict(raw_args, f"{loc}.arguments")
            elif raw_args is None:
                target["arguments"] = {}
            elif not isinstance(raw_args, dict):
                raise ValueError(
                    f"Unsupported arguments type {type(raw_args).__name__} in {loc}."
                )


def _extract_qwen4_explicit_thinking(
    prepared: dict[str, Any], ctk_in: dict[str, Any]
) -> bool | None:
    top_et = prepared.get("enable_thinking")
    ctk_et = ctk_in.get("enable_thinking")
    for et_val in (top_et, ctk_et):
        if et_val is not None and not isinstance(et_val, bool):
            raise ValueError(f"enable_thinking must be a boolean, got {et_val!r}.")
    return ctk_et if ctk_et is not None else top_et


def _resolve_qwen4_effort_and_thinking(prepared: dict[str, Any]) -> tuple[str, bool]:
    raw_ctk = prepared.get("chat_template_kwargs")
    if raw_ctk is not None and not isinstance(raw_ctk, dict):
        raise ValueError("chat_template_kwargs must be a dictionary.")
    ctk_in = dict(raw_ctk) if isinstance(raw_ctk, dict) else {}
    explicit_enable_thinking = _extract_qwen4_explicit_thinking(prepared, ctk_in)

    top_eff = prepared.get("reasoning_effort")
    ctk_eff = ctk_in.get("reasoning_effort")
    parsed_eff = (
        _parse_qwen4_effort(ctk_eff)
        if ctk_eff is not None
        else (_parse_qwen4_effort(top_eff) if top_eff is not None else None)
    )

    if explicit_enable_thinking is False:
        return "off", False
    if parsed_eff is None:
        env_raw = (
            os.environ.get("SWARM_DEFAULT_QWEN4_EFFORT", "").strip()
            or os.environ.get("SWARM_DEFAULT_REASONING_EFFORT", "").strip()
        )
        qwen4_effort = _parse_qwen4_effort(env_raw) if env_raw else "low"
    else:
        qwen4_effort = parsed_eff
    if qwen4_effort == "off":
        return "off", False
    return qwen4_effort, (True if explicit_enable_thinking is None else bool(explicit_enable_thinking))


def _normalize_qwen4_request(payload: dict[str, Any]) -> tuple[dict[str, Any], str, bool]:
    prepared = copy.deepcopy(payload)
    _normalize_qwen4_tool_calls(prepared["messages"])
    qwen4_effort, qwen4_enable_thinking = _resolve_qwen4_effort_and_thinking(prepared)
    return prepared, qwen4_effort, qwen4_enable_thinking


class _LoraAdapterGatewayError(RuntimeError):
    """Internal fail-closed error raised when backend /lora-adapters returns HTTP >= 400."""


class SwarmGateway:
    """ASGI gateway + sync/async chat handler fronting :8080 Qwen3.8 and :8081 Inkling-2-Mini."""

    def __init__(
        self,
        qwen_backend_url: str | None = None,
        inkling_backend_url: str | None = None,
        orchestrator: AutoOrchestratorMiddleware | None = None,
        lora_manager: LRUCompositeLoRAManager | None = None,
        commercial_only: bool = False,
        datasets_path: str | Path | None = None,
        transport: httpx.BaseTransport | httpx.AsyncBaseTransport | None = None,
        lora_timeout_s: float = 30.0,
        request_timeout_s: float = 720.0,
        default_lora_scale: float = 1.0,
        inject_text_anchors: bool = True,
        cartridge_lru_capacity: int = 16,
        qwen4_backend_url: str | None = None,
        backend_engine: str = "llama-cpp",
        supports_runtime_lora: bool | None = None,
        czech_lora_scale: float = DEFAULT_CZECH_LORA_SCALE,
    ) -> None:
        self.qwen_backend_url = (
            qwen_backend_url
            or os.environ.get("QWEN_BACKEND_URL")
            or "http://127.0.0.1:8080"
        ).rstrip("/")
        self.inkling_backend_url = (
            inkling_backend_url
            or os.environ.get("INKLING_BACKEND_URL")
            or "http://127.0.0.1:8081"
        ).rstrip("/")
        self.qwen4_backend_url = self.qwen_backend_url
        self.backend_engine = "llama-cpp"
        self.supports_runtime_lora = True
        self._state_lock = threading.RLock()
        self._last_applied_lora_scales: dict[str, dict[int, float]] = {}
        self.lora_hotswap_calls = 0
        self.lora_hotswap_skipped = 0
        self.configure_backend(
            backend_engine=backend_engine,
            qwen4_backend_url=qwen4_backend_url or os.environ.get("QWEN4_BACKEND_URL"),
            supports_runtime_lora=supports_runtime_lora,
        )
        self.orchestrator = (
            orchestrator
            if orchestrator is not None
            else AutoOrchestratorMiddleware(
                lora_manager=lora_manager,
                commercial_only=commercial_only,
                datasets_path=datasets_path,
            )
        )
        self.transport = transport
        self.lora_timeout_s = float(lora_timeout_s)
        self.request_timeout_s = float(request_timeout_s)
        self.default_lora_scale = float(default_lora_scale)
        czech_scale_val = float(czech_lora_scale)
        if czech_scale_val < 0.0:
            raise ValueError(f"czech_lora_scale must be >= 0.0, got {czech_lora_scale!r}.")
        self.czech_lora_scale = czech_scale_val
        self.inject_text_anchors = bool(inject_text_anchors)
        self.cartridge_lru_capacity = max(1, int(cartridge_lru_capacity))
        self._kvtc_cartridges: dict[str, dict[str, Any]] = {}
        self._decompressed_cartridge_lru: OrderedDict[str, tuple[np.ndarray, str | None]] = OrderedDict()
        self.cartridge_lru_hits = 0
        self.cartridge_lru_misses = 0

    def register_kvtc_cartridge(
        self,
        cartridge_id: str,
        kvtc_payload: bytes | None = None,
        codec: dict[str, Any] | None = None,
        domain_anchor: str | None = None,
        *,
        kvtc_path: str | Path | None = None,
        codec_path: str | Path | None = None,
    ) -> None:
        """Register an eager or lazy disk-backed KVTC cartridge for on-demand decompression at messages[first_user_idx]."""
        if not isinstance(cartridge_id, str) or not cartridge_id.strip():
            raise ValueError("cartridge_id must be a non-empty string.")
        if kvtc_payload is None and kvtc_path is None:
            raise ValueError("Either kvtc_payload or kvtc_path must be provided.")
        if codec is None and codec_path is None:
            raise ValueError("Either codec or codec_path must be provided.")
        with self._state_lock:
            self._decompressed_cartridge_lru.pop(cartridge_id, None)
            self._kvtc_cartridges[cartridge_id] = {
                "payload": bytes(kvtc_payload) if kvtc_payload is not None else None,
                "codec": codec,
                "kvtc_path": Path(kvtc_path) if kvtc_path is not None else None,
                "codec_path": Path(codec_path) if codec_path is not None else None,
                "domain_anchor": domain_anchor,
            }

    @staticmethod
    def _load_codec_npz(codec_path: Path) -> dict[str, Any]:
        with np.load(codec_path, allow_pickle=False) as npz:
            return {
                "mean": npz["mean"],
                "components": npz["components"],
                "singular_values": npz["singular_values"],
                "variances": npz["variances"],
                "bit_allocation": npz["bit_allocation"],
                "pc_bounds": npz["pc_bounds"],
                "input_dim": int(npz["meta_ints"][0]),
                "n_retained": int(npz["meta_ints"][1]),
                "target_bits_per_dim": float(npz["target_bits_per_dim"][0]),
                "avx1_safe": True,
            }

    def _get_decompressed_cartridge_bf16(self, cid: str) -> tuple[np.ndarray, str | None]:
        """Fetch or lazily load+decompress a KVTC cartridge within bounded LRU RAM capacity."""
        with self._state_lock:
            if cid in self._decompressed_cartridge_lru:
                self._decompressed_cartridge_lru.move_to_end(cid)
                self.cartridge_lru_hits += 1
                return self._decompressed_cartridge_lru[cid]
            kv_entry = dict(self._kvtc_cartridges[cid])

        payload_bytes = kv_entry.get("payload")
        if payload_bytes is None:
            kpath = kv_entry.get("kvtc_path")
            if kpath is None or not Path(kpath).is_file():
                raise CartridgeOrKVTCCodecError(f"Missing KVTC payload file for '{cid}'.")
            payload_bytes = Path(kpath).read_bytes()

        codec_obj = kv_entry.get("codec")
        if codec_obj is None:
            cpath = kv_entry.get("codec_path")
            if cpath is None or not Path(cpath).is_file():
                raise CartridgeOrKVTCCodecError(f"Missing KVTC codec file for '{cid}'.")
            codec_obj = self._load_codec_npz(Path(cpath))

        recon_f32 = decompress_kv_state(payload_bytes, codec_obj)
        bf16_arr = _float32_to_bf16_uint16(recon_f32)
        anchor = str(kv_entry["domain_anchor"]) if kv_entry.get("domain_anchor") else None

        with self._state_lock:
            self.cartridge_lru_misses += 1
            while len(self._decompressed_cartridge_lru) >= self.cartridge_lru_capacity:
                self._decompressed_cartridge_lru.popitem(last=False)
            self._decompressed_cartridge_lru[cid] = (bf16_arr, anchor)
        return bf16_arr, anchor

    @staticmethod
    def _normalize_backend_engine(backend_engine: str) -> str:
        key = str(backend_engine or "").strip().lower()
        canonical = _GATEWAY_ENGINE_ALIASES.get(key)
        if canonical is None:
            raise ValueError(
                f"Unsupported backend_engine {backend_engine!r}. "
                f"Supported: {', '.join(SUPPORTED_GATEWAY_ENGINES)}."
            )
        return canonical

    def configure_backend(
        self,
        *,
        backend_engine: str | None = None,
        qwen4_backend_url: str | None = None,
        supports_runtime_lora: bool | None = None,
    ) -> None:
        """Configure upstream backend engine, Qwen4 URL override, and runtime LoRA capability."""
        if backend_engine is not None:
            self.backend_engine = self._normalize_backend_engine(backend_engine)
        if qwen4_backend_url is not None and str(qwen4_backend_url).strip():
            self.qwen4_backend_url = str(qwen4_backend_url).strip().rstrip("/")
        if supports_runtime_lora is not None:
            self.supports_runtime_lora = bool(supports_runtime_lora)
        else:
            self.supports_runtime_lora = self.backend_engine in {"llama-cpp", "strata", "seppia"}
        self.invalidate_lora_scale_cache()

    @staticmethod
    def _normalize_backend_url_key(backend_url: str) -> str:
        return str(backend_url).strip().rstrip("/")

    @staticmethod
    def _updates_to_scale_map(updates: list[dict[str, Any]]) -> dict[int, float]:
        return {int(item["id"]): float(item["scale"]) for item in updates}

    @staticmethod
    def _scales_match(
        cached: dict[int, float] | None,
        target: dict[int, float],
        tol: float = _LORA_SCALE_MATCH_TOL,
    ) -> bool:
        if cached is None or cached.keys() != target.keys():
            return False
        return all(abs(float(cached[aid]) - float(target[aid])) <= tol for aid in target)

    def invalidate_lora_scale_cache(self, backend_url: str | None = None) -> None:
        """Clear cached LoRA scales for one backend URL or all backends (fail-closed)."""
        with self._state_lock:
            if backend_url is None:
                self._last_applied_lora_scales.clear()
            else:
                self._last_applied_lora_scales.pop(
                    self._normalize_backend_url_key(backend_url),
                    None,
                )

    def _try_mark_lora_scale_cache_hit(
        self,
        backend_key: str,
        target_scales: dict[int, float],
    ) -> bool:
        with self._state_lock:
            if self._scales_match(self._last_applied_lora_scales.get(backend_key), target_scales):
                self.lora_hotswap_skipped += 1
                return True
        return False

    def _record_lora_scale_applied(
        self,
        backend_key: str,
        target_scales: dict[int, float],
    ) -> None:
        with self._state_lock:
            self._last_applied_lora_scales[backend_key] = dict(target_scales)
            self.lora_hotswap_calls += 1

    def _apply_lora_scales(
        self,
        client: httpx.Client,
        backend_url: str,
        selected_loras: list[str],
        *,
        czech_detected: bool = False,
        qualified_ranked_loras: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Apply LoRA scales synchronously, skipping POST /lora-adapters on cache hit (AD-37)."""
        backend_key = self._normalize_backend_url_key(backend_url)
        try:
            lora_get = client.get(
                f"{backend_key}/lora-adapters",
                timeout=self.lora_timeout_s,
            )
        except Exception:
            self.invalidate_lora_scale_cache(backend_key)
            raise
        if lora_get.status_code >= 400:
            self.invalidate_lora_scale_cache(backend_key)
            raise _LoraAdapterGatewayError(
                f"Backend GET /lora-adapters failed with HTTP {lora_get.status_code}."
            )
        try:
            updates, active_scales = self._build_lora_scale_updates(
                lora_get.json(),
                selected_loras,
                czech_detected=czech_detected,
                qualified_ranked_loras=qualified_ranked_loras,
            )
        except Exception:
            self.invalidate_lora_scale_cache(backend_key)
            raise
        if not updates:
            return active_scales

        target_scales = self._updates_to_scale_map(updates)
        if self._try_mark_lora_scale_cache_hit(backend_key, target_scales):
            return active_scales

        try:
            lora_post = client.post(
                f"{backend_key}/lora-adapters",
                json=updates,
                timeout=self.lora_timeout_s,
            )
        except Exception:
            self.invalidate_lora_scale_cache(backend_key)
            raise
        if lora_post.status_code >= 400:
            self.invalidate_lora_scale_cache(backend_key)
            raise _LoraAdapterGatewayError(
                f"Backend POST /lora-adapters failed with HTTP {lora_post.status_code}."
            )
        self._record_lora_scale_applied(backend_key, target_scales)
        return active_scales

    async def _apply_lora_scales_async(
        self,
        client: httpx.AsyncClient,
        backend_url: str,
        selected_loras: list[str],
        *,
        czech_detected: bool = False,
        qualified_ranked_loras: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Apply LoRA scales asynchronously, skipping POST /lora-adapters on cache hit (AD-37)."""
        backend_key = self._normalize_backend_url_key(backend_url)
        try:
            lora_get = await client.get(
                f"{backend_key}/lora-adapters",
                timeout=self.lora_timeout_s,
            )
        except Exception:
            self.invalidate_lora_scale_cache(backend_key)
            raise
        if lora_get.status_code >= 400:
            self.invalidate_lora_scale_cache(backend_key)
            raise _LoraAdapterGatewayError(
                f"Backend GET /lora-adapters failed with HTTP {lora_get.status_code}."
            )
        try:
            updates, active_scales = self._build_lora_scale_updates(
                lora_get.json(),
                selected_loras,
                czech_detected=czech_detected,
                qualified_ranked_loras=qualified_ranked_loras,
            )
        except Exception:
            self.invalidate_lora_scale_cache(backend_key)
            raise
        if not updates:
            return active_scales

        target_scales = self._updates_to_scale_map(updates)
        if self._try_mark_lora_scale_cache_hit(backend_key, target_scales):
            return active_scales

        try:
            lora_post = await client.post(
                f"{backend_key}/lora-adapters",
                json=updates,
                timeout=self.lora_timeout_s,
            )
        except Exception:
            self.invalidate_lora_scale_cache(backend_key)
            raise
        if lora_post.status_code >= 400:
            self.invalidate_lora_scale_cache(backend_key)
            raise _LoraAdapterGatewayError(
                f"Backend POST /lora-adapters failed with HTTP {lora_post.status_code}."
            )
        self._record_lora_scale_applied(backend_key, target_scales)
        return active_scales

    def _select_backend(self, model_name: Any) -> tuple[str, str]:
        model_str = str(model_name or "").strip().lower()
        if "inkling" in model_str:
            return "inkling", self.inkling_backend_url
        if "qwen4" in model_str or "qwen35moe" in model_str:
            return "qwen4", self.qwen4_backend_url
        if (
            "qwen3.8" in model_str
            or "qwen35" in model_str
            or "qwen3.5" in model_str
            or model_str in {"", "auto", "qwen"}
        ):
            return "qwen3.8", self.qwen_backend_url
        return "generic", self.qwen_backend_url

    def _collect_cartridges_for_composition(
        self,
        selected: list[str],
    ) -> tuple[list[tuple[str, np.ndarray, str]], list[str]]:
        to_compose: list[tuple[str, np.ndarray, str]] = []
        anchors: list[str] = []
        for cid in selected:
            if cid in self._kvtc_cartridges:
                bf16_arr, anchor = self._get_decompressed_cartridge_bf16(cid)
                to_compose.append((cid, bf16_arr, "bfloat16"))
                if anchor:
                    anchors.append(anchor)
            else:
                cart_entry = self.orchestrator._cartridges[cid]
                to_compose.append((cid, cart_entry["embeds"], cart_entry["dtype"]))
        return to_compose, anchors

    def _inject_cartridge_context_anchors(
        self,
        user_msg: dict[str, Any],
        anchors: list[str],
    ) -> None:
        user_msg["cartridge_context_anchors"] = anchors
        if not self.inject_text_anchors:
            return
        joined_anchors = "\n".join(a.strip() for a in anchors if a and a.strip())
        if not joined_anchors:
            return
        raw_content = user_msg.get("content")
        if isinstance(raw_content, str):
            if "[Cartridge Context]" not in raw_content:
                user_msg["content"] = (
                    f"[Cartridge Context]\n{joined_anchors}\n[/Cartridge Context]\n\n"
                    f"{raw_content}"
                )
        elif isinstance(raw_content, list):
            existing_text, _ = extract_message_text_and_modality(raw_content)
            if "[Cartridge Context]" not in existing_text:
                ctx_block = {
                    "type": "text",
                    "text": f"[Cartridge Context]\n{joined_anchors}\n[/Cartridge Context]\n\n",
                }
                user_msg["content"] = [ctx_block, *raw_content]

    def _apply_kvtc_decompression_if_registered(
        self,
        routed: dict[str, Any],
    ) -> bool:
        meta = routed.get("orchestrator_meta")
        if not isinstance(meta, dict):
            return False
        selected = meta.get("selected_cartridges") or []
        first_user_idx = meta.get("first_user_idx")
        if not selected or not isinstance(first_user_idx, int):
            return False

        if not any(cid in self._kvtc_cartridges for cid in selected):
            return False

        to_compose, anchors = self._collect_cartridges_for_composition(selected)
        composed_embeds, cart_sha256, ordered_ids = compose_cartridges(to_compose)
        bf16_u16 = (
            composed_embeds
            if composed_embeds.dtype == np.uint16
            else _float32_to_bf16_uint16(composed_embeds)
        )
        embeds_b64 = base64.b64encode(bf16_u16.tobytes()).decode("ascii")
        user_msg = routed["messages"][first_user_idx]
        user_msg["prompt_embeds"] = {
            "cartridge_ids": ordered_ids,
            "sha256": cart_sha256,
            "shape": [int(composed_embeds.shape[0]), int(composed_embeds.shape[1])],
            "dtype": "bfloat16",
            "data_b64": embeds_b64,
            "kvtc_decompressed": True,
        }
        if anchors:
            self._inject_cartridge_context_anchors(user_msg, anchors)

        prefix_slice = json.dumps(
            routed["messages"][: first_user_idx + 1], sort_keys=True, ensure_ascii=False
        )
        prefix_hash = hashlib.sha256(prefix_slice.encode("utf-8")).hexdigest()
        apc_hit = prefix_hash in self.orchestrator._apc_prefix_cache
        self.orchestrator._apc_prefix_cache.add(prefix_hash)
        meta["cartridge_sha256"] = cart_sha256
        meta["apc_prefix_hash"] = prefix_hash
        meta["apc_hit"] = apc_hit
        return True

    @staticmethod
    def _extract_top_swa_facts(raw_clauses: list[str]) -> list[str]:
        salient_re = re.compile(
            r"(?:`[^`\n]+`|\b[A-Z]{2,}[A-Z0-9_\-]{2,}\b|\b\d{4,}\b|\b[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}\b|§\s*\d+)"
        )
        tmpl_counts: dict[str, int] = {}
        norm_templates: list[str] = []
        for cl in raw_clauses:
            tmpl = re.sub(r"\d+", "#", cl)[:60]
            tmpl_counts[tmpl] = tmpl_counts.get(tmpl, 0) + 1
            norm_templates.append(tmpl)
        scored_clauses: list[tuple[int, int, str]] = []
        for idx, (cl, tmpl) in enumerate(zip(raw_clauses, norm_templates)):
            if tmpl_counts.get(tmpl, 0) > 3:
                continue
            hits = salient_re.findall(cl)
            if hits:
                scored_clauses.append((len(hits) * 3, idx, cl[:240]))
        scored_clauses.sort(key=lambda item: (-item[0], item[1]))
        return [cl for _, _, cl in sorted(scored_clauses[:6], key=lambda x: x[1])]

    @classmethod
    def _distill_swa_kvtc_payload(
        cls,
        content: str,
        ctx_hash: str,
    ) -> tuple[np.ndarray, str] | None:
        raw_clauses = [
            ln.strip()
            for ln in re.split(r"[\r\n]+|(?<=[.!?])\s+", content)
            if len(ln.strip()) >= 16
        ]
        top_facts = cls._extract_top_swa_facts(raw_clauses)
        if not top_facts:
            return None
        anchor = " | ".join(top_facts)[:900]

        rng = np.random.default_rng(int.from_bytes(bytes.fromhex(ctx_hash[:8]), "little"))
        feat_cols = [
            _embed_text(fc, dim=64) + 0.1 * rng.standard_normal(64)
            for fc in (top_facts * 8)[:8]
        ]
        basis = np.linalg.qr(np.stack(feat_cols, axis=1))[0].T
        decay = np.geomspace(4.5, 0.35, 8)
        cal_pool = raw_clauses[:32] if len(raw_clauses) >= 8 else (raw_clauses * 8)[:16]
        cal_coeffs = np.stack(
            [(basis @ _embed_text(c, dim=64)) * 4.0 + 0.2 * rng.standard_normal(8) for c in cal_pool],
            axis=0,
        )
        eval_coeffs = np.stack(
            [(basis @ _embed_text(c, dim=64)) * 4.5 for c in (top_facts * 4)[:4]],
            axis=0,
        )
        cal_kv = (
            cal_coeffs @ (decay[:, None] * basis) + 0.01 * rng.standard_normal((len(cal_pool), 64))
        ).astype(np.float32)
        eval_kv = (eval_coeffs @ (decay[:, None] * basis)).astype(np.float32)
        codec = fit_kvtc_pca(cal_kv, target_bits_per_dim=2.0)
        kvtc_bytes = compress_kv_state(eval_kv, codec)
        recon_f32 = decompress_kv_state(kvtc_bytes, codec)
        return _float32_to_bf16_uint16(recon_f32), anchor

    def _get_or_distill_swa_cartridge(
        self,
        eph_id: str,
        content: str,
        ctx_hash: str,
    ) -> tuple[np.ndarray, str] | None:
        with self._state_lock:
            cached = self._decompressed_cartridge_lru.get(eph_id)
            if cached is not None:
                self._decompressed_cartridge_lru.move_to_end(eph_id)
                self.cartridge_lru_hits += 1
                return cached

        distilled = self._distill_swa_kvtc_payload(content, ctx_hash)
        if distilled is None:
            return None

        with self._state_lock:
            self.cartridge_lru_misses += 1
            while len(self._decompressed_cartridge_lru) >= self.cartridge_lru_capacity:
                self._decompressed_cartridge_lru.popitem(last=False)
            self._decompressed_cartridge_lru[eph_id] = distilled
        return distilled

    @staticmethod
    def _inject_swa_anchor_into_message(
        user_msg: dict[str, Any],
        raw_content: Any,
        anchor: str,
    ) -> None:
        anchor_block = f"\n[Cartridge SWA Context]\n{anchor}\n[/Cartridge SWA Context]\n"
        if isinstance(raw_content, str):
            q_match = re.search(r"\n(?:Question:|Otázka:|Task:)", raw_content)
            if q_match is not None:
                pos = q_match.start()
                user_msg["content"] = raw_content[:pos] + anchor_block + raw_content[pos:]
            else:
                user_msg["content"] = f"{raw_content}\n{anchor_block}"
        elif isinstance(raw_content, list):
            swa_block = {
                "type": "text",
                "text": f"[Cartridge SWA Context]\n{anchor}\n[/Cartridge SWA Context]\n",
            }
            user_msg["content"] = [*raw_content, swa_block]

    def _apply_ephemeral_swa_kvtc_cartridge(
        self,
        routed: dict[str, Any],
        first_user_idx: int,
    ) -> bool:
        """Distill an on-the-fly KVTC Context Cartridge for Inkling's W=1024 Sliding Window Attention
        when user context exceeds >2,400 chars (>800 tokens), keeping distant facts inside W=1024."""
        user_msg = routed["messages"][first_user_idx]
        raw_content = user_msg.get("content")
        if isinstance(raw_content, str):
            content = raw_content
        elif isinstance(raw_content, list):
            content, _ = extract_message_text_and_modality(raw_content)
        else:
            return False
        if len(content) < 2400 or "[Cartridge " in content:
            return False

        ctx_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]
        eph_id = f"ephemeral-swa-{ctx_hash}"
        distilled = self._get_or_distill_swa_cartridge(eph_id, content, ctx_hash)
        if distilled is None:
            return False
        bf16_arr, anchor = distilled

        if anchor and self.inject_text_anchors:
            self._inject_swa_anchor_into_message(user_msg, raw_content, anchor)
        user_msg["prompt_embeds"] = {
            "cartridge_ids": [eph_id],
            "shape": [int(bf16_arr.shape[0]), int(bf16_arr.shape[1])],
            "dtype": "bfloat16",
            "data_b64": base64.b64encode(bf16_arr.tobytes()).decode("ascii"),
            "kvtc_decompressed": True,
            "ephemeral_swa": True,
        }
        meta = routed.get("orchestrator_meta")
        if isinstance(meta, dict):
            meta["selected_cartridges"] = [eph_id]
        return True

    @staticmethod
    def _pack_loras_within_budget(
        candidates: list[str],
        host_loras: dict[str, Any],
        max_k: int,
        max_rank: int,
    ) -> list[str]:
        packed: list[str] = []
        used_rank = 0
        for lid in candidates:
            if lid in packed:
                continue
            if len(packed) >= max_k:
                break
            lid_rank = int(host_loras.get(lid, {}).get("rank", 16))
            if used_rank + lid_rank <= max_rank:
                packed.append(lid)
                used_rank += lid_rank
        return packed

    @classmethod
    def _apply_tool_lora_boosts(
        cls,
        sel_loras: list[str],
        payload: dict[str, Any],
        host_loras: dict[str, Any],
        max_k: int,
        has_tools_active: bool,
        max_rank: int | None = None,
    ) -> list[str]:
        if not has_tools_active:
            return sel_loras
        has_f3 = any(
            int(host_loras.get(lid, {}).get("metadata", {}).get("family_id", 0)) == 3
            and "agentic_tool" in str(host_loras.get(lid, {}).get("metadata", {}).get("family", "")).lower()
            for lid in sel_loras
        )
        candidates: list[str] = []
        if not has_f3 and "lora-agent-xml-json-function-calling" in host_loras:
            candidates.append("lora-agent-xml-json-function-calling")
        candidates.extend(sel_loras)
        if (
            len(payload.get("tools") or []) >= 2
            and "lora-agent-parallel-tool-dispatch" in host_loras
        ):
            candidates.append("lora-agent-parallel-tool-dispatch")
        eff_max_rank = int(max_rank) if max_rank is not None else 48
        return cls._pack_loras_within_budget(candidates, host_loras, max_k, eff_max_rank)

    def _apply_czech_lora_packing(
        self,
        sel_loras: list[str],
        user_prompt_text: str,
        meta_obj: dict[str, Any],
        host_loras: dict[str, Any],
        is_lora_available: Any,
        max_k: int,
    ) -> list[str]:
        czech_detected = bool(user_prompt_text) and detect_czech_prompt(user_prompt_text)
        meta_obj["czech_prompt_detected"] = czech_detected
        sel_loras = [lid for lid in sel_loras if lid != CZECH_LORA_ID]
        if not (czech_detected and self.czech_lora_scale > 0.0 and is_lora_available(CZECH_LORA_ID)):
            return sel_loras
        czech_rank = int(host_loras[CZECH_LORA_ID].get("rank", 16))
        max_rank = int(self.orchestrator.lora_manager.max_rank)
        if czech_rank > max_rank:
            return sel_loras
        domain_packed: list[str] = []
        used_rank = czech_rank
        for lid in sel_loras:
            if len(domain_packed) + 1 >= max_k:
                break
            lid_rank = int(host_loras.get(lid, {}).get("rank", 16))
            if used_rank + lid_rank <= max_rank:
                domain_packed.append(lid)
                used_rank += lid_rank
        return domain_packed + [CZECH_LORA_ID]

    def _apply_gateway_lora_routing(
        self,
        routed: dict[str, Any],
        payload: dict[str, Any],
        messages: list[Any],
        meta_obj: dict[str, Any],
    ) -> None:
        orig_sel_loras = list(meta_obj.get("selected_loras") or [])
        host_loras = self.orchestrator.lora_manager._host_loras
        max_k = self.orchestrator.lora_manager.max_k
        tc_choice = payload.get("tool_choice")
        has_tools_active = bool(payload.get("tools")) and tc_choice != "none" and not (
            isinstance(tc_choice, dict) and tc_choice.get("type") == "none"
        )
        sel_loras = self._apply_tool_lora_boosts(
            list(orig_sel_loras),
            payload,
            host_loras,
            max_k,
            has_tools_active,
            max_rank=self.orchestrator.lora_manager.max_rank,
        )
        user_prompt_text = _extract_user_prompt_text(messages)
        swarm_idx = getattr(self, "_swarm_index", None)
        idx_loras = swarm_idx.get("loras") if isinstance(swarm_idx, dict) else None
        idx_lora_ids = (
            {str(item.get("id", "")) for item in idx_loras if isinstance(item, dict)}
            if isinstance(idx_loras, list)
            else None
        )

        def _is_lora_available(lid: str) -> bool:
            return lid in host_loras and (idx_lora_ids is None or lid in idx_lora_ids)

        sel_loras = self._apply_czech_lora_packing(sel_loras, user_prompt_text, meta_obj, host_loras, _is_lora_available, max_k)
        meta_obj["selected_loras"] = sel_loras
        if sel_loras == orig_sel_loras:
            return
        if sel_loras:
            comp = self.orchestrator.lora_manager.get_or_compose(sel_loras)
            meta_obj["direct_sum_rank"] = int(comp["rank"])
            routed["model"] = str(comp["composite_key"])
        else:
            meta_obj["direct_sum_rank"] = 0
            routed["model"] = self.orchestrator.base_model

    @staticmethod
    def _configure_qwen38_thinking(
        routed: dict[str, Any],
        ct_kwargs: dict[str, Any],
        has_tools: bool,
        tight_budget: bool,
        caller_set_effort: bool = False,
        explicit_enable_thinking: bool | None = None,
    ) -> None:
        qwen_eff = _resolve_universal_gateway_effort(routed, ct_kwargs, caller_set_effort)
        if "enable_thinking" not in ct_kwargs:
            if explicit_enable_thinking is not None:
                ct_kwargs["enable_thinking"] = explicit_enable_thinking
            else:
                ct_kwargs["enable_thinking"] = (
                    qwen_eff not in {"off", "none"}
                ) and not (has_tools or tight_budget)
        ct_kwargs["reasoning_effort"] = qwen_eff
        routed["reasoning_effort"] = qwen_eff

    @staticmethod
    def _configure_generic_thinking(
        routed: dict[str, Any],
        ct_kwargs: dict[str, Any],
        caller_set_effort: bool = False,
        explicit_enable_thinking: bool | None = None,
    ) -> None:
        eff = _resolve_universal_gateway_effort(routed, ct_kwargs, caller_set_effort)
        if "enable_thinking" not in ct_kwargs:
            if explicit_enable_thinking is not None:
                ct_kwargs["enable_thinking"] = explicit_enable_thinking
            else:
                ct_kwargs["enable_thinking"] = eff not in {"off", "none"}
        ct_kwargs["reasoning_effort"] = eff
        routed["reasoning_effort"] = eff

    @staticmethod
    def _configure_qwen4_thinking(
        routed: dict[str, Any],
        payload: dict[str, Any],
        ct_kwargs: dict[str, Any],
        qwen4_effort: str | None,
        qwen4_enable_thinking: bool | None,
        max_tok: Any,
        has_tools: bool,
        caller_set_effort: bool,
    ) -> None:
        raw_ctk = payload.get("chat_template_kwargs") if isinstance(payload, dict) else None
        caller_set_et = (isinstance(payload, dict) and payload.get("enable_thinking") is not None) or (
            isinstance(raw_ctk, dict)
            and (raw_ctk.get("enable_thinking") is not None or raw_ctk.get("reasoning_effort") is not None)
        )
        env_forced_eff = bool(
            os.environ.get("SWARM_DEFAULT_QWEN4_EFFORT", "").strip()
            or os.environ.get("SWARM_DEFAULT_REASONING_EFFORT", "").strip()
        )
        qwen4_tight_budget = isinstance(max_tok, int) and max_tok <= 150
        if qwen4_tight_budget and not caller_set_effort and not caller_set_et and not env_forced_eff:
            eff_final, qwen4_enable_thinking = "off", False
        else:
            eff_final = str(qwen4_effort or "low")
        if has_tools and "temperature" not in payload:
            routed.setdefault("temperature", 0.0)
        ct_kwargs["enable_thinking"] = bool(qwen4_enable_thinking)
        ct_kwargs["reasoning_effort"] = eff_final
        routed["reasoning_effort"] = eff_final

    @staticmethod
    def _configure_inkling_thinking(
        routed: dict[str, Any],
        ct_kwargs: dict[str, Any],
        has_tools: bool,
        tight_budget: bool,
        caller_set_effort: bool,
    ) -> None:
        raw_ctk_eff = ct_kwargs.get("reasoning_effort")
        if caller_set_effort:
            eff_val = routed.get("reasoning_effort", "low")
            ct_kwargs["reasoning_effort"] = raw_ctk_eff if raw_ctk_eff is not None else eff_val
        elif tight_budget:
            eff_val = "minimal" if has_tools else "none"
            ct_kwargs["reasoning_effort"] = eff_val
        else:
            env_eff = os.environ.get("SWARM_DEFAULT_REASONING_EFFORT", "").strip()
            eff_val = _parse_universal_effort(env_eff) if env_eff else routed.get("reasoning_effort", "low")
            ct_kwargs["reasoning_effort"] = eff_val
        routed["reasoning_effort"] = eff_val

    @classmethod
    def _configure_backend_thinking_params(
        cls,
        routed: dict[str, Any],
        payload: dict[str, Any],
        target_backend: str,
        qwen4_effort: str | None,
        qwen4_enable_thinking: bool | None,
    ) -> None:
        raw_ctk = routed.get("chat_template_kwargs")
        if raw_ctk is not None and not isinstance(raw_ctk, dict):
            raise ValueError("chat_template_kwargs must be a dictionary.")
        ct_kwargs = dict(raw_ctk) if isinstance(raw_ctk, dict) else {}
        max_tok = routed.get("max_tokens")
        has_tools = bool(routed.get("tools"))
        tight_budget = isinstance(max_tok, int) and max_tok <= 280
        caller_set_effort, explicit_et = _detect_caller_effort_and_thinking(payload, ct_kwargs)

        caller_stop = payload.get("stop")
        caller_had_tc_stop = caller_stop == "</tool_call>" or (isinstance(caller_stop, list) and "</tool_call>" in caller_stop)
        if has_tools and not caller_had_tc_stop and isinstance(routed.get("stop"), list):
            cleaned_stop = [s for s in routed["stop"] if s != "</tool_call>"]
            if cleaned_stop:
                routed["stop"] = cleaned_stop
            else:
                routed.pop("stop", None)

        if target_backend == "qwen3.8":
            cls._configure_qwen38_thinking(
                routed, ct_kwargs, has_tools, tight_budget, caller_set_effort, explicit_et
            )
        elif target_backend == "qwen4":
            cls._configure_qwen4_thinking(
                routed, payload, ct_kwargs, qwen4_effort, qwen4_enable_thinking, max_tok, has_tools, caller_set_effort
            )
        elif target_backend == "inkling":
            cls._configure_inkling_thinking(routed, ct_kwargs, has_tools, tight_budget, caller_set_effort)
        else:
            cls._configure_generic_thinking(routed, ct_kwargs, caller_set_effort, explicit_et)
        routed["chat_template_kwargs"] = ct_kwargs

    def _prepare_routed_request(
        self, payload: dict[str, Any]
    ) -> tuple[str, str, dict[str, Any], dict[str, Any], bool]:
        if not isinstance(payload, dict):
            raise ValueError("Request body must be a JSON object.")
        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("Request must include a non-empty 'messages' list.")

        target_backend, backend_url = self._select_backend(payload.get("model"))
        qwen4_effort: str | None = None
        qwen4_enable_thinking: bool | None = None
        if target_backend == "inkling":
            prepared = normalize_inkling_request(payload)
        elif target_backend == "qwen4":
            prepared, qwen4_effort, qwen4_enable_thinking = _normalize_qwen4_request(payload)
        else:
            prepared = copy.deepcopy(payload)

        with self._state_lock:
            routed = self.orchestrator.route_chat_request(prepared)
        kvtc_decompressed = self._apply_kvtc_decompression_if_registered(routed)
        if (
            not kvtc_decompressed
            and target_backend == "inkling"
            and not bool(payload.get("tools"))
            and isinstance(routed.get("orchestrator_meta"), dict)
            and isinstance(routed["orchestrator_meta"].get("first_user_idx"), int)
        ):
            kvtc_decompressed = self._apply_ephemeral_swa_kvtc_cartridge(
                routed, int(routed["orchestrator_meta"]["first_user_idx"])
            )

        meta_obj = routed.get("orchestrator_meta")
        if isinstance(meta_obj, dict):
            self._apply_gateway_lora_routing(routed, payload, messages, meta_obj)

        self._configure_backend_thinking_params(
            routed, payload, target_backend, qwen4_effort, qwen4_enable_thinking
        )
        meta = dict(routed.pop("orchestrator_meta", {}))
        return target_backend, backend_url, routed, meta, kvtc_decompressed

    @staticmethod
    def _matches_adapter_norm(sel_norm: str, adapter_norm: str) -> bool:
        return bool(
            sel_norm
            and adapter_norm
            and (
                sel_norm == adapter_norm
                or sel_norm in adapter_norm
                or adapter_norm in sel_norm
            )
        )

    @staticmethod
    def _parse_registered_adapters(registered_adapters: Any) -> list[tuple[int, str]]:
        if isinstance(registered_adapters, dict):
            adapters_list = (
                registered_adapters.get("adapters")
                or registered_adapters.get("data")
                or []
            )
        elif isinstance(registered_adapters, list):
            adapters_list = registered_adapters
        else:
            raise ValueError("Invalid /lora-adapters response payload from backend.")

        parsed_mounted: list[tuple[int, str]] = []
        for adapter in adapters_list:
            if not isinstance(adapter, dict) or "id" not in adapter:
                continue
            adapter_idx = int(adapter["id"])
            raw_label = str(
                adapter.get("name")
                or Path(str(adapter.get("path", ""))).stem
                or adapter_idx
            )
            parsed_mounted.append((adapter_idx, _normalize_adapter_key(raw_label)))
        return parsed_mounted

    def _find_matching_mounted_idx(
        self,
        cand_id: str,
        parsed_mounted: list[tuple[int, str]],
        matched_by_idx: dict[int, str],
    ) -> int | None:
        cand_norm = _normalize_adapter_key(cand_id)
        if not cand_norm:
            return None
        for adapter_idx, adapter_norm in parsed_mounted:
            if (
                adapter_idx in matched_by_idx
                or adapter_norm == CZECH_LORA_ID
                or "super-mini" in adapter_norm
            ):
                continue
            if self._matches_adapter_norm(cand_norm, adapter_norm):
                return adapter_idx
        return None

    def _is_orthogonal_candidate(
        self,
        cand_id: str,
        selected_ids: list[str],
        host_loras: dict[str, Any],
    ) -> bool:
        if cand_id not in host_loras:
            return True
        known_selected = [sid for sid in selected_ids if sid in host_loras]
        if not known_selected:
            return True
        kept = self.orchestrator.lora_manager.select_orthogonal_loras(
            [*known_selected, cand_id],
            max_k=len(known_selected) + 1,
        )
        return cand_id in kept

    def _fill_ranked_mounted_matches(
        self,
        parsed_mounted: list[tuple[int, str]],
        qualified_ranked_loras: list[str],
        matched_by_idx: dict[int, str],
        matched_selected_ids: set[str],
        domain_budget: int,
    ) -> None:
        host_loras = self.orchestrator.lora_manager._host_loras
        for cand_id in qualified_ranked_loras:
            if len(matched_by_idx) >= domain_budget:
                break
            if not cand_id or cand_id == CZECH_LORA_ID or cand_id in matched_selected_ids:
                continue
            idx = self._find_matching_mounted_idx(cand_id, parsed_mounted, matched_by_idx)
            if idx is None:
                continue
            if not self._is_orthogonal_candidate(cand_id, list(matched_by_idx.values()), host_loras):
                continue
            matched_by_idx[idx] = cand_id
            matched_selected_ids.add(cand_id)

    def _resolve_domain_adapter_matches(
        self,
        parsed_mounted: list[tuple[int, str]],
        domain_selected_loras: list[str],
        qualified_ranked_loras: list[str] | None,
        domain_budget: int,
    ) -> dict[int, str]:
        matched_by_idx: dict[int, str] = {}
        matched_selected_ids: set[str] = set()
        if domain_budget <= 0:
            return matched_by_idx

        # Pass 1: Exact / normalized ID match in priority order
        for sel_orig in domain_selected_loras:
            if len(matched_by_idx) >= domain_budget:
                break
            if sel_orig in matched_selected_ids:
                continue
            idx = self._find_matching_mounted_idx(sel_orig, parsed_mounted, matched_by_idx)
            if idx is not None:
                matched_by_idx[idx] = sel_orig
                matched_selected_ids.add(sel_orig)

        # Pass 2: Score-ranked mounted resolution respecting subspace orthogonality
        if len(matched_by_idx) < domain_budget and qualified_ranked_loras:
            self._fill_ranked_mounted_matches(
                parsed_mounted=parsed_mounted,
                qualified_ranked_loras=qualified_ranked_loras,
                matched_by_idx=matched_by_idx,
                matched_selected_ids=matched_selected_ids,
                domain_budget=domain_budget,
            )

        return matched_by_idx

    def _format_lora_scale_updates(
        self,
        parsed_mounted: list[tuple[int, str]],
        matched_by_idx: dict[int, str],
        *,
        czech_active: bool,
        czech_mounted: bool,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        n_active = len(matched_by_idx)
        per_adapter_scale = (
            self.default_lora_scale / float(n_active ** 0.5)
            if n_active > 1
            else self.default_lora_scale
        )
        super_mini_factor = 0.4 if (n_active > 0 or (czech_active and czech_mounted)) else 0.8

        updates: list[dict[str, Any]] = []
        active_meta: list[dict[str, Any]] = []
        for adapter_idx, adapter_norm in parsed_mounted:
            matched_lora_id = matched_by_idx.get(adapter_idx)
            if adapter_norm == CZECH_LORA_ID:
                scale = round(float(self.czech_lora_scale), 4) if czech_active else 0.0
                active_label = CZECH_LORA_ID if czech_active else ""
            elif matched_lora_id is not None:
                scale = round(float(per_adapter_scale), 4)
                active_label = matched_lora_id
            elif "super-mini" in adapter_norm:
                scale = round(float(self.default_lora_scale * super_mini_factor), 4)
                active_label = adapter_norm
            else:
                scale = 0.0
                active_label = ""
            updates.append({"id": adapter_idx, "scale": scale})
            if scale > 0.0:
                active_meta.append(
                    {
                        "id": adapter_idx,
                        "lora_id": active_label,
                        "scale": scale,
                    }
                )
        return updates, active_meta

    def _build_lora_scale_updates(
        self,
        registered_adapters: Any,
        selected_loras: list[str],
        *,
        czech_detected: bool | None = None,
        qualified_ranked_loras: list[str] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        parsed_mounted = self._parse_registered_adapters(registered_adapters)
        if not parsed_mounted:
            return [], []

        czech_flag = (
            (CZECH_LORA_ID in selected_loras)
            if czech_detected is None
            else bool(czech_detected)
        )
        czech_active = czech_flag and (self.czech_lora_scale > 0.0)
        czech_mounted = any(an == CZECH_LORA_ID for _, an in parsed_mounted)
        max_k = self.orchestrator.lora_manager.max_k
        domain_budget = max(0, max_k - 1) if (czech_active and czech_mounted) else max_k
        domain_selected_loras = [lid for lid in selected_loras if lid != CZECH_LORA_ID]

        matched_by_idx = self._resolve_domain_adapter_matches(
            parsed_mounted=parsed_mounted,
            domain_selected_loras=domain_selected_loras,
            qualified_ranked_loras=qualified_ranked_loras,
            domain_budget=domain_budget,
        )
        return self._format_lora_scale_updates(
            parsed_mounted,
            matched_by_idx,
            czech_active=czech_active,
            czech_mounted=czech_mounted,
        )

    @staticmethod
    def _normalize_inline_think_blocks(resp_json: dict[str, Any]) -> dict[str, Any]:
        """Extract leading `<think>...</think>` traces from `message.content` into `message.reasoning_content`."""
        choices = resp_json.get("choices")
        if not isinstance(choices, list):
            return resp_json
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            msg = choice.get("message")
            if not isinstance(msg, dict):
                continue
            content = msg.get("content")
            if not isinstance(content, str):
                continue
            lead_match = re.match(r"^\s*<think\b[^>]*>", content, flags=re.IGNORECASE)
            if lead_match is None:
                continue
            low = content.lower()
            end_idx = low.find("</think>", lead_match.end())
            existing_rc = str(msg.get("reasoning_content") or "").strip()
            if end_idx >= 0:
                raw_think = content[lead_match.end() : end_idx].strip()
                post_think = content[end_idx + len("</think>") :].strip()
                msg["reasoning_content"] = f"{existing_rc}\n{raw_think}".strip() if existing_rc else raw_think
                msg["content"] = post_think
            elif str(choice.get("finish_reason") or "").strip().lower() == "length":
                raw_think = content[lead_match.end() :].strip()
                msg["reasoning_content"] = f"{existing_rc}\n{raw_think}".strip() if existing_rc else raw_think
                msg["content"] = ""
        return resp_json

    @staticmethod
    def _repair_qwen_response(resp_json: dict[str, Any]) -> dict[str, Any]:
        choices = resp_json.get("choices")
        if not isinstance(choices, list):
            return resp_json
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            msg = choice.get("message")
            if not isinstance(msg, dict):
                continue
            content = msg.get("content")
            if isinstance(content, str) and "<tool_call" in content:
                msg["content"] = _TOOL_CALL_BLOCK_RE.sub(
                    lambda m: repair_tool_call_quotes(m.group(0)), content
                )
            tool_calls = msg.get("tool_calls")
            if isinstance(tool_calls, list):
                for tc in tool_calls:
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function")
                    if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                        fn["arguments"] = repair_tool_call_quotes(fn["arguments"])
        return resp_json

    @staticmethod
    def _build_recovery_request(
        routed: dict[str, Any],
        resp_json: dict[str, Any],
        declared_tools: list[dict[str, Any]] | None,
        target_backend: str,
    ) -> dict[str, Any] | None:
        """Detect thinking-budget exhaustion (`finish_reason=='length'` with empty output)
        or Inkling Plan-and-Halt (mentions declared tool with action intent but emits 0 tool_calls),
        and build a single fast `reasoning_effort='none'` recovery request without breaking irrelevance."""
        choices = resp_json.get("choices")
        if not isinstance(choices, list) or not choices:
            return None
        c0 = choices[0] if isinstance(choices[0], dict) else {}
        msg = c0.get("message") if isinstance(c0.get("message"), dict) else {}
        tcs = msg.get("tool_calls")
        if isinstance(tcs, list) and len(tcs) > 0:
            return None

        content = str(msg.get("content") or "").strip()
        reasoning = str(msg.get("reasoning_content") or "").strip()
        finish_reason = str(c0.get("finish_reason") or "").strip().lower()

        # Check if raw tool call tags already exist in content (handled by repair_inkling_tool_output)
        if "<|content_invoke_tool_json|>" in content or "<tool_call" in content:
            return None

        # Case A: Thinking loop exhausted max_tokens before emitting any answer or tool call
        thinking_exhausted = (finish_reason == "length") and (not content) and bool(reasoning)

        # Case B: Inkling Plan-and-Halt — announces tool invocation in short lead-in/reasoning
        # then halts WITHOUT emitting a full plain-text answer or abstention.
        plan_and_halt = False
        matched_tool_names: list[str] = []
        if declared_tools and len(content) < 160:
            combined_low = f"{reasoning}\n{content}".lower()
            abstain_cues = (
                "not relevant",
                "irrelevant",
                "none of the",
                "cannot use",
                "do not apply",
                "doesn't apply",
                "don't need to call",
                "no tool",
                "answer directly",
            )
            intent_cues = (
                "let me call",
                "let's call",
                "i will call",
                "i'll call",
                "calling function",
                "invoke the tool",
                "call the function",
            )
            if not any(ab in combined_low for ab in abstain_cues):
                for t in declared_tools:
                    if not isinstance(t, dict):
                        continue
                    fn = t.get("function") if isinstance(t.get("function"), dict) else t
                    tname = str(fn.get("name", "")).strip()
                    if tname and re.search(rf"\b{re.escape(tname.lower())}\b", combined_low):
                        matched_tool_names.append(tname)
                if matched_tool_names and (
                    not content
                    or content.endswith((":", "...", "…"))
                    or any(cue in content.lower() for cue in intent_cues)
                ):
                    plan_and_halt = True

        if not (thinking_exhausted or plan_and_halt):
            return None

        retry_req = copy.deepcopy(routed)
        ctk = dict(retry_req.get("chat_template_kwargs") or {})
        _apply_recovery_effort(retry_req, ctk, target_backend)
        retry_req["chat_template_kwargs"] = ctk
        explicit_call_cue = bool(content) and (
            content.endswith((":", "...", "…"))
            or any(cue in content.lower() for cue in intent_cues)
        )
        if plan_and_halt and explicit_call_cue and not thinking_exhausted and retry_req.get("tool_choice") in (None, "auto"):
            retry_req["tool_choice"] = "required"
        return retry_req

    def _finalize_response(
        self,
        resp_json: dict[str, Any],
        target_backend: str,
        backend_url: str,
        declared_tools: list[dict[str, Any]] | None,
        meta: dict[str, Any],
        active_scales: list[dict[str, Any]],
        kvtc_decompressed: bool,
    ) -> dict[str, Any]:
        if target_backend == "inkling":
            final_resp = repair_inkling_tool_output(resp_json, declared_tools=declared_tools)
        else:
            final_resp = self._repair_qwen_response(resp_json)

        final_resp["_swarm_meta"] = {
            "backend": target_backend,
            "backend_url": backend_url,
            "backend_engine": self.backend_engine,
            "supports_runtime_lora": self.supports_runtime_lora,
            "selected_loras": meta.get("selected_loras", []),
            "active_lora_scales": active_scales,
            "selected_cartridges": meta.get("selected_cartridges", []),
            "first_user_idx": meta.get("first_user_idx"),
            "apc_hit": meta.get("apc_hit", False),
            "kvtc_decompressed": kvtc_decompressed,
            "inkling_cured": target_backend == "inkling",
            "czech_prompt_detected": bool(meta.get("czech_prompt_detected", False)),
            "has_visual_input": bool(meta.get("has_visual_input", False)),
        }
        return final_resp

    def _parse_backend_chat_response(
        self,
        chat_resp: httpx.Response,
        backend_url: str,
        target_backend: str,
        *,
        is_retry: bool = False,
    ) -> tuple[int | None, dict[str, Any]]:
        if chat_resp.status_code >= 500:
            self.invalidate_lora_scale_cache(backend_url)
            prefix = "Backend recovery /v1/chat/completions" if is_retry else "Backend /v1/chat/completions"
            return 502, _error_payload(f"{prefix} returned HTTP {chat_resp.status_code}.", "bad_gateway", 502)
        if not is_retry and chat_resp.status_code >= 400:
            try:
                err_json = chat_resp.json()
            except ValueError:
                err_json = _error_payload(chat_resp.text, "backend_error", chat_resp.status_code)
            return chat_resp.status_code, err_json
        if is_retry and chat_resp.status_code != 200:
            return chat_resp.status_code, {}
        resp_json = chat_resp.json()
        if target_backend != "inkling":
            self._normalize_inline_think_blocks(resp_json)
        return None, resp_json

    def _finalize_chat_result(
        self,
        resp_json: dict[str, Any],
        target_backend: str,
        backend_url: str,
        payload: dict[str, Any],
        meta: dict[str, Any],
        active_scales: list[dict[str, Any]],
        kvtc_decompressed: bool,
    ) -> tuple[int, dict[str, Any]]:
        try:
            final_resp = self._finalize_response(
                resp_json=resp_json,
                target_backend=target_backend,
                backend_url=backend_url,
                declared_tools=payload.get("tools") if isinstance(payload, dict) else None,
                meta=meta,
                active_scales=active_scales,
                kvtc_decompressed=kvtc_decompressed,
            )
        except InklingCureError as exc:
            return 502, _error_payload(f"Upstream Inkling tool validation failed: {exc}", "bad_gateway", 502)
        return 200, final_resp

    def handle_chat_completions(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Synchronous /v1/chat/completions handler for direct Python callers and tests."""
        try:
            target_backend, backend_url, routed, meta, kvtc_decompressed = (
                self._prepare_routed_request(payload)
            )
        except (ValueError, InklingCureError, OrchestratorError, CartridgeOrKVTCCodecError) as exc:
            return 400, _error_payload(str(exc), "invalid_request_error", 400)

        selected_loras = list(meta.get("selected_loras", []))
        qualified_ranked_loras = list(meta.get("qualified_ranked_loras") or [])
        active_scales: list[dict[str, Any]] = []
        client_kwargs = {"transport": self.transport} if isinstance(self.transport, httpx.BaseTransport) else {}

        try:
            with httpx.Client(**client_kwargs) as client:
                if self.supports_runtime_lora:
                    active_scales = self._apply_lora_scales(
                        client,
                        backend_url,
                        selected_loras,
                        czech_detected=bool(meta.get("czech_prompt_detected", False)),
                        qualified_ranked_loras=qualified_ranked_loras,
                    )
                chat_resp = client.post(f"{backend_url}/v1/chat/completions", json=routed, timeout=self.request_timeout_s)
                err_code, resp_json = self._parse_backend_chat_response(chat_resp, backend_url, target_backend)
                if err_code is not None:
                    return err_code, resp_json
                declared_tools = payload.get("tools") if isinstance(payload, dict) else None
                retry_req = self._build_recovery_request(routed=routed, resp_json=resp_json, declared_tools=declared_tools, target_backend=target_backend)
                if retry_req is not None:
                    retry_resp = client.post(f"{backend_url}/v1/chat/completions", json=retry_req, timeout=self.request_timeout_s)
                    retry_err, retry_json = self._parse_backend_chat_response(retry_resp, backend_url, target_backend, is_retry=True)
                    if retry_err == 502:
                        return 502, retry_json
                    if retry_err is None:
                        resp_json, meta["loop_or_halt_recovered"] = retry_json, True
                    else:
                        meta["loop_or_halt_retry_status"] = retry_err
        except _LoraAdapterGatewayError as exc:
            return 502, _error_payload(str(exc), "bad_gateway", 502)
        except (httpx.TimeoutException, httpx.RequestError, ValueError) as exc:
            self.invalidate_lora_scale_cache(backend_url)
            return 502, _error_payload(f"Backend transport failure: {exc}", "bad_gateway", 502)

        return self._finalize_chat_result(resp_json, target_backend, backend_url, payload, meta, active_scales, kvtc_decompressed)

    async def ahandle_chat_completions(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Async /v1/chat/completions handler used by ASGI __call__."""
        try:
            target_backend, backend_url, routed, meta, kvtc_decompressed = (
                self._prepare_routed_request(payload)
            )
        except (ValueError, InklingCureError, OrchestratorError, CartridgeOrKVTCCodecError) as exc:
            return 400, _error_payload(str(exc), "invalid_request_error", 400)

        selected_loras = list(meta.get("selected_loras", []))
        qualified_ranked_loras = list(meta.get("qualified_ranked_loras") or [])
        active_scales: list[dict[str, Any]] = []
        client_kwargs = {"transport": self.transport} if self.transport is not None else {}

        try:
            async with httpx.AsyncClient(**client_kwargs) as client:
                if self.supports_runtime_lora:
                    active_scales = await self._apply_lora_scales_async(
                        client,
                        backend_url,
                        selected_loras,
                        czech_detected=bool(meta.get("czech_prompt_detected", False)),
                        qualified_ranked_loras=qualified_ranked_loras,
                    )
                chat_resp = await client.post(f"{backend_url}/v1/chat/completions", json=routed, timeout=self.request_timeout_s)
                err_code, resp_json = self._parse_backend_chat_response(chat_resp, backend_url, target_backend)
                if err_code is not None:
                    return err_code, resp_json
                declared_tools = payload.get("tools") if isinstance(payload, dict) else None
                retry_req = self._build_recovery_request(routed=routed, resp_json=resp_json, declared_tools=declared_tools, target_backend=target_backend)
                if retry_req is not None:
                    retry_resp = await client.post(f"{backend_url}/v1/chat/completions", json=retry_req, timeout=self.request_timeout_s)
                    retry_err, retry_json = self._parse_backend_chat_response(retry_resp, backend_url, target_backend, is_retry=True)
                    if retry_err == 502:
                        return 502, retry_json
                    if retry_err is None:
                        resp_json, meta["loop_or_halt_recovered"] = retry_json, True
                    else:
                        meta["loop_or_halt_retry_status"] = retry_err
        except _LoraAdapterGatewayError as exc:
            return 502, _error_payload(str(exc), "bad_gateway", 502)
        except (httpx.TimeoutException, httpx.RequestError, ValueError) as exc:
            self.invalidate_lora_scale_cache(backend_url)
            return 502, _error_payload(f"Backend transport failure: {exc}", "bad_gateway", 502)

        return self._finalize_chat_result(resp_json, target_backend, backend_url, payload, meta, active_scales, kvtc_decompressed)

    @staticmethod
    async def _send_json(send: Any, status: int, data: dict[str, Any]) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})

    @staticmethod
    async def _read_body(receive: Any) -> bytes:
        chunks: list[bytes] = []
        while True:
            event = await receive()
            if event.get("type") == "http.request":
                chunks.append(event.get("body", b""))
                if not event.get("more_body", False):
                    break
            else:
                break
        return b"".join(chunks)

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            return

        method = str(scope.get("method", "GET")).upper()
        path = str(scope.get("path", "")).rstrip("/")

        if method == "GET" and path == "/health":
            await self._send_json(
                send,
                200,
                {
                    "status": "ok",
                    "qwen_backend_url": self.qwen_backend_url,
                    "qwen4_backend_url": self.qwen4_backend_url,
                    "inkling_backend_url": self.inkling_backend_url,
                    "backend_engine": self.backend_engine,
                    "supports_runtime_lora": self.supports_runtime_lora,
                    "indexed_loras": self.orchestrator.lora_manager.indexed_lora_count,
                    "indexed_cartridges": self.orchestrator.indexed_cartridge_count,
                    "loaded_cartridge_lru_size": len(self._decompressed_cartridge_lru),
                    "cartridge_lru_capacity": self.cartridge_lru_capacity,
                    "lora_hotswap_calls": self.lora_hotswap_calls,
                    "lora_hotswap_skipped": self.lora_hotswap_skipped,
                    "lora_scale_cache_entries": len(self._last_applied_lora_scales),
                },
            )
            return

        if method == "GET" and path == "/v1/models":
            qwen4_primary = (
                self.backend_engine in {"strata", "seppia"}
                or (self.qwen4_backend_url and self.qwen4_backend_url == self.qwen_backend_url)
                or ("qwen4" in str(self.swarm_index_path).lower())
            )
            ordered_ids = (
                ["qwen4-35b-a3b", "qwen3.8-27b", "inkling-2-mini", "auto", "auto-inkling"]
                if qwen4_primary
                else ["qwen3.8-27b", "qwen4-35b-a3b", "inkling-2-mini", "auto", "auto-inkling"]
            )
            await self._send_json(
                send,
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

        if method == "POST" and path == "/v1/chat/completions":
            raw_body = await self._read_body(receive)
            try:
                payload = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                await self._send_json(
                    send,
                    400,
                    _error_payload("Malformed JSON request body", "invalid_request_error", 400),
                )
                return

            if not isinstance(payload, dict):
                await self._send_json(
                    send,
                    400,
                    _error_payload("Request body must be a JSON object", "invalid_request_error", 400),
                )
                return

            status, resp_dict = await self.ahandle_chat_completions(payload)
            await self._send_json(send, status, resp_dict)
            return

        await self._send_json(send, 404, _error_payload("Not found", "not_found", 404))


__all__ = [
    "CODE_POLYGLOT_ROUTING_KEYWORDS",
    "CZECH_LORA_ID",
    "DEFAULT_CZECH_LORA_SCALE",
    "HOTPOOL_LORA_IDS",
    "QWEN4_ALLOWED_REASONING_EFFORTS",
    "SCIENCE_ROUTING_KEYWORDS",
    "SUPPORTED_GATEWAY_ENGINES",
    "SwarmGateway",
    "ULTRATERMINALS_LORA_ID",
    "ULTRATERMINALS_ROUTING_KEYWORDS",
    "UNIVERSAL_ALLOWED_REASONING_EFFORTS",
    "detect_czech_prompt",
]
