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
    AutoOrchestratorMiddleware,
    LRUCompositeLoRAManager,
    OrchestratorError,
    _embed_text,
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
_CZECH_FOLD_MAP = str.maketrans(
    "ěščřžýáíéůúťďňĚŠČŘŽÝÁÍÉŮÚŤĎŇ",
    "escrzyaieuutdnESCRZYAIEUUTDN",
)
_CZECH_WORD_RE = re.compile(r"[a-z]+")
_CZECH_STRONG_WORDS: frozenset[str] = frozenset(
    {
        "ahoj",
        "cestina",
        "cestine",
        "cestiny",
        "ceskeho",
        "dekuji",
        "dekuju",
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
        "opravte",
        "potrebuji",
        "potrebuju",
        "preloz",
        "prelozte",
        "prosim",
        "protoze",
        "sklonovani",
        "takze",
        "tento",
        "tohle",
        "udelat",
        "udelej",
        "udelejte",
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


def detect_czech_prompt(text: str) -> bool:
    """Detect Czech prompts via distinctive Czech diacritics or ASCII-folded Czech cues."""
    if not isinstance(text, str) or not text.strip():
        return False
    if _CZECH_DISTINCTIVE_DIACRITICS_RE.search(text) is not None:
        return True
    folded = text.translate(_CZECH_FOLD_MAP).lower()
    words = _CZECH_WORD_RE.findall(folded)
    if not words:
        return False
    if any(word in _CZECH_STRONG_WORDS for word in words):
        return True
    for idx in range(len(words) - 1):
        if f"{words[idx]} {words[idx + 1]}" in _CZECH_BIGRAMS:
            return True
    return False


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
_CODE_POLYGLOT_KEYWORD_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(kw) for kw in CODE_POLYGLOT_ROUTING_KEYWORDS + ("udiff", "multihunk")) + r")\b"
    + r"|\bunified\s+(?:git\s+)?diff\b",
    re.IGNORECASE,
)
_UNIFIED_DIFF_SWE_RE = re.compile(
    r"\bunified\s+(?:git\s+)?diff\b|```(?:diff|patch)\b|\bgit\s+diff\b",
    re.IGNORECASE,
)
_TERMINAL_STRICT_CUE_RE = re.compile(
    r"\b(?:tmux|harbor|dockerfile|chmod|chown|systemctl|journalctl|apt-get)\b",
    re.IGNORECASE,
)
_CODE_POLYGLOT_KEYWORD_TO_LORAS: dict[str, tuple[str, ...]] = {
    "cmake": ("lora-code-polyglot-systems", "lora-code-concise-diff-apply"),
    "googletest": ("lora-code-polyglot-systems", "lora-code-concise-diff-apply"),
    "cargo": ("lora-code-polyglot-systems", "lora-code-concise-diff-apply"),
    "borrow": ("lora-code-polyglot-systems", "lora-code-concise-diff-apply"),
    "cobra": ("lora-code-polyglot-systems", "lora-code-concise-diff-apply"),
    "clang": ("lora-code-polyglot-systems", "lora-code-concise-diff-apply"),
    "tsconfig": ("lora-code-polyglot-web-jvm", "lora-code-concise-diff-apply"),
    "mockito": ("lora-code-polyglot-web-jvm", "lora-code-concise-diff-apply"),
    "jackson": ("lora-code-polyglot-web-jvm", "lora-code-concise-diff-apply"),
    "gitdiff": ("lora-code-concise-diff-apply", "lora-code-polyglot-systems"),
    "udiff": ("lora-code-concise-diff-apply",),
    "unified diff": ("lora-code-concise-diff-apply",),
    "multihunk": ("lora-code-python-multihunk", "lora-code-concise-diff-apply"),
}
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
_ULTRATERMINALS_KEYWORD_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(kw) for kw in ULTRATERMINALS_ROUTING_KEYWORDS) + r")\b",
    re.IGNORECASE,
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
_NON_LEAN_SCIENCE_KEYWORDS: tuple[str, ...] = tuple(
    kw for kw in SCIENCE_ROUTING_KEYWORDS if kw.lower() != "lean"
)
_LEAN4_FORMAL_PATTERN = (
    r"\blean\s*4\b|\bmathlib4?\b"
    r"|\b(?:theorem|lemma|proof|tactic|mathlib4?|formal|sorry)\b[^\n]{0,80}\blean\b"
    r"|\blean\b[^\n]{0,80}\b(?:proof|tactic|theorem|lemma|mathlib4?|formal|sorry)\b"
)
_SCIENCE_KEYWORD_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(kw) for kw in _NON_LEAN_SCIENCE_KEYWORDS) + r")\b"
    + r"|"
    + _LEAN4_FORMAL_PATTERN,
    re.IGNORECASE,
)
_SCIENCE_KEYWORD_TO_LORAS: dict[str, tuple[str, ...]] = {
    "scipy": ("lora-sci-algo-vectorize", "lora-sci-stem-reasoning"),
    "pysam": ("lora-sci-bio-chem", "lora-sci-terminal-agent"),
    "samtools": ("lora-sci-bio-chem", "lora-sci-terminal-agent"),
    "bcftools": ("lora-sci-bio-chem", "lora-sci-terminal-agent"),
    "astropy": ("lora-sci-stem-reasoning", "lora-sci-algo-vectorize"),
    "rdkit": ("lora-sci-bio-chem", "lora-sci-stem-reasoning"),
    "scanpy": ("lora-sci-bio-chem", "lora-sci-algo-vectorize"),
    "lean": ("lora-sci-lean4-formal",),
    "mathlib": ("lora-sci-lean4-formal",),
    "gdal": ("lora-sci-terminal-agent", "lora-sci-algo-vectorize"),
    "xarray": ("lora-sci-algo-vectorize", "lora-sci-stem-reasoning"),
    "rscript": ("lora-sci-terminal-agent", "lora-sci-bio-chem"),
}


def _extract_user_prompt_text(messages: list[Any]) -> str:
    parts: list[str] = []
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and isinstance(block.get("text"), str):
                    parts.append(block["text"])
                elif isinstance(block, str):
                    parts.append(block)
    return "\n".join(parts)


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


def _normalize_qwen4_request(payload: dict[str, Any]) -> tuple[dict[str, Any], str, bool]:
    prepared = copy.deepcopy(payload)
    for idx, msg in enumerate(prepared["messages"]):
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
            fn = tc.get("function")
            if isinstance(fn, dict):
                raw_args = fn.get("arguments")
                if isinstance(raw_args, str):
                    fn["arguments"] = _parse_qwen4_json_dict(
                        raw_args, f"messages[{idx}].tool_calls[{tc_idx}].function.arguments"
                    )
                elif isinstance(raw_args, dict):
                    pass
                elif raw_args is None:
                    fn["arguments"] = {}
                else:
                    raise ValueError(
                        f"Unsupported arguments type {type(raw_args).__name__} in "
                        f"messages[{idx}].tool_calls[{tc_idx}]."
                    )
            elif "arguments" in tc:
                raw_args = tc.get("arguments")
                if isinstance(raw_args, str):
                    tc["arguments"] = _parse_qwen4_json_dict(
                        raw_args, f"messages[{idx}].tool_calls[{tc_idx}].arguments"
                    )
                elif raw_args is None:
                    tc["arguments"] = {}
                elif not isinstance(raw_args, dict):
                    raise ValueError(
                        f"Unsupported arguments type {type(raw_args).__name__} in "
                        f"messages[{idx}].tool_calls[{tc_idx}]."
                    )

    raw_ctk = prepared.get("chat_template_kwargs")
    if raw_ctk is not None and not isinstance(raw_ctk, dict):
        raise ValueError("chat_template_kwargs must be a dictionary.")
    ctk_in = dict(raw_ctk) if isinstance(raw_ctk, dict) else {}

    top_et = prepared.get("enable_thinking")
    ctk_et = ctk_in.get("enable_thinking")
    for et_val in (top_et, ctk_et):
        if et_val is not None and not isinstance(et_val, bool):
            raise ValueError(f"enable_thinking must be a boolean, got {et_val!r}.")
    explicit_enable_thinking = ctk_et if ctk_et is not None else top_et

    top_eff = prepared.get("reasoning_effort")
    ctk_eff = ctk_in.get("reasoning_effort")
    parsed_top_eff = _parse_qwen4_effort(top_eff) if top_eff is not None else None
    parsed_ctk_eff = _parse_qwen4_effort(ctk_eff) if ctk_eff is not None else None

    if explicit_enable_thinking is False:
        qwen4_effort = "off"
        qwen4_enable_thinking = False
    else:
        qwen4_effort = parsed_ctk_eff or parsed_top_eff or "low"
        if qwen4_effort == "off":
            qwen4_enable_thinking = False
        else:
            qwen4_enable_thinking = True if explicit_enable_thinking is None else bool(explicit_enable_thinking)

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
        return "qwen3.8", self.qwen_backend_url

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

        has_kvtc = any(cid in self._kvtc_cartridges for cid in selected)
        if not has_kvtc:
            return False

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
            user_msg["cartridge_context_anchors"] = anchors
            if self.inject_text_anchors and isinstance(user_msg.get("content"), str):
                joined_anchors = "\n".join(a.strip() for a in anchors if a and a.strip())
                if joined_anchors and "[Cartridge Context]" not in user_msg["content"]:
                    user_msg["content"] = (
                        f"[Cartridge Context]\n{joined_anchors}\n[/Cartridge Context]\n\n"
                        f"{user_msg['content']}"
                    )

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

    def _apply_ephemeral_swa_kvtc_cartridge(
        self,
        routed: dict[str, Any],
        first_user_idx: int,
    ) -> bool:
        """Distill an on-the-fly KVTC Context Cartridge for Inkling's W=1024 Sliding Window Attention
        when user context exceeds >2,400 chars (>800 tokens), keeping distant facts inside W=1024."""
        user_msg = routed["messages"][first_user_idx]
        content = user_msg.get("content")
        if not isinstance(content, str) or len(content) < 2400 or "[Cartridge " in content:
            return False

        ctx_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()[:12]
        eph_id = f"ephemeral-swa-{ctx_hash}"

        with self._state_lock:
            cached = self._decompressed_cartridge_lru.get(eph_id)
            if cached is not None:
                self._decompressed_cartridge_lru.move_to_end(eph_id)
                self.cartridge_lru_hits += 1
                bf16_arr, anchor = cached
            else:
                bf16_arr = None
                anchor = None

        if bf16_arr is None:
            # Split long document/log into lines/clauses and score salience (w_t=3.0 on identifiers/numbers/key=val)
            raw_clauses = [ln.strip() for ln in re.split(r"[\r\n]+|(?<=[.!?])\s+", content) if len(ln.strip()) >= 16]
            salient_re = re.compile(
                r"(?:`[^`\n]+`|\b[A-Z]{2,}[A-Z0-9_\-]{2,}\b|\b\d{4,}\b|\b[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}\b|§\s*\d+)"
            )
            scored_clauses: list[tuple[int, int, str]] = []
            # Exclude repeated boilerplate log lines (>3 near-identical normalized templates)
            tmpl_counts: dict[str, int] = {}
            norm_templates: list[str] = []
            for cl in raw_clauses:
                tmpl = re.sub(r"\d+", "#", cl)[:60]
                tmpl_counts[tmpl] = tmpl_counts.get(tmpl, 0) + 1
                norm_templates.append(tmpl)
            for idx, (cl, tmpl) in enumerate(zip(raw_clauses, norm_templates)):
                if tmpl_counts.get(tmpl, 0) > 3:
                    continue
                hits = salient_re.findall(cl)
                if hits:
                    scored_clauses.append((len(hits) * 3, idx, cl[:240]))
            scored_clauses.sort(key=lambda item: (-item[0], item[1]))
            top_facts = [cl for _, _, cl in sorted(scored_clauses[:6], key=lambda x: x[1])]
            if not top_facts:
                return False
            anchor = " | ".join(top_facts)[:900]

            rng = np.random.default_rng(int.from_bytes(bytes.fromhex(ctx_hash[:8]), "little"))
            feat_cols = [
                _embed_text(fc, dim=64) + 0.1 * rng.standard_normal(64)
                for fc in (top_facts * 8)[:8]
            ]
            basis = np.linalg.qr(np.stack(feat_cols, axis=1))[0].T
            decay = np.geomspace(4.5, 0.35, 8)
            cal_pool = raw_clauses[:32] if len(raw_clauses) >= 8 else (raw_clauses * 8)[:16]
            cal_coeffs = np.stack([(basis @ _embed_text(c, dim=64)) * 4.0 + 0.2 * rng.standard_normal(8) for c in cal_pool], axis=0)
            eval_coeffs = np.stack([(basis @ _embed_text(c, dim=64)) * 4.5 for c in (top_facts * 4)[:4]], axis=0)
            cal_kv = (cal_coeffs @ (decay[:, None] * basis) + 0.01 * rng.standard_normal((len(cal_pool), 64))).astype(np.float32)
            eval_kv = (eval_coeffs @ (decay[:, None] * basis)).astype(np.float32)
            codec = fit_kvtc_pca(cal_kv, target_bits_per_dim=2.0)
            kvtc_bytes = compress_kv_state(eval_kv, codec)
            recon_f32 = decompress_kv_state(kvtc_bytes, codec)
            bf16_arr = _float32_to_bf16_uint16(recon_f32)

            with self._state_lock:
                self.cartridge_lru_misses += 1
                while len(self._decompressed_cartridge_lru) >= self.cartridge_lru_capacity:
                    self._decompressed_cartridge_lru.popitem(last=False)
                self._decompressed_cartridge_lru[eph_id] = (bf16_arr, anchor)

        if anchor and self.inject_text_anchors:
            # Place the compact KVTC SWA memory anchor right before the trailing question (inside W=1024!)
            q_match = re.search(r"\n(?:Question:|Otázka:|Task:)", content)
            anchor_block = f"\n[Cartridge SWA Context]\n{anchor}\n[/Cartridge SWA Context]\n"
            if q_match is not None:
                pos = q_match.start()
                user_msg["content"] = content[:pos] + anchor_block + content[pos:]
            else:
                user_msg["content"] = f"{content}\n{anchor_block}"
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

        # Tool-aware & strict-constraint LoRA activation boost (keeps active set <= max_k)
        meta_obj = routed.get("orchestrator_meta")
        if isinstance(meta_obj, dict):
            orig_sel_loras = list(meta_obj.get("selected_loras") or [])
            sel_loras = list(orig_sel_loras)
            host_loras = self.orchestrator.lora_manager._host_loras
            max_k = self.orchestrator.lora_manager.max_k
            tc_choice = payload.get("tool_choice")
            tc_is_none = tc_choice == "none" or (
                isinstance(tc_choice, dict) and tc_choice.get("type") == "none"
            )
            has_tools_active = bool(payload.get("tools")) and not tc_is_none
            if has_tools_active:
                has_f3 = any(
                    int(host_loras.get(lid, {}).get("metadata", {}).get("family_id", 0)) == 3
                    for lid in sel_loras
                )
                if not has_f3 and "lora-agent-xml-json-function-calling" in host_loras:
                    sel_loras = (["lora-agent-xml-json-function-calling"] + sel_loras)[:max_k]
                if (
                    len(payload.get("tools") or []) >= 2
                    and len(sel_loras) < max_k
                    and "lora-agent-parallel-tool-dispatch" in host_loras
                    and "lora-agent-parallel-tool-dispatch" not in sel_loras
                ):
                    sel_loras = (sel_loras + ["lora-agent-parallel-tool-dispatch"])[:max_k]

            user_prompt_text = _extract_user_prompt_text(messages)
            swarm_idx = getattr(self, "_swarm_index", None)
            idx_lora_ids: set[str] | None = None
            if isinstance(swarm_idx, dict) and isinstance(swarm_idx.get("loras"), list):
                idx_lora_ids = {
                    str(item.get("id", ""))
                    for item in swarm_idx["loras"]
                    if isinstance(item, dict)
                }

            def _is_lora_available(lid: str) -> bool:
                return lid in host_loras and (idx_lora_ids is None or lid in idx_lora_ids)

            is_unified_diff_swe = (
                not has_tools_active
                and bool(user_prompt_text)
                and _UNIFIED_DIFF_SWE_RE.search(user_prompt_text) is not None
            )
            ut_matched = (
                _is_lora_available(ULTRATERMINALS_LORA_ID)
                and bool(user_prompt_text)
                and _ULTRATERMINALS_KEYWORD_RE.search(user_prompt_text) is not None
                and (
                    not is_unified_diff_swe
                    or _TERMINAL_STRICT_CUE_RE.search(user_prompt_text) is not None
                )
            )
            if ut_matched and ULTRATERMINALS_LORA_ID not in sel_loras:
                if (
                    has_tools_active
                    and sel_loras
                    and sel_loras[0] == "lora-agent-xml-json-function-calling"
                    and max_k >= 2
                ):
                    sel_loras = [sel_loras[0], ULTRATERMINALS_LORA_ID, *sel_loras[1:]][:max_k]
                else:
                    sel_loras = [ULTRATERMINALS_LORA_ID, *sel_loras][:max_k]

            if user_prompt_text:
                code_boost: list[str] = []
                if is_unified_diff_swe:
                    header_slice = user_prompt_text[:480]
                    if re.search(r"\(\s*python\s*\)|\bpython\b|\.py\b|\bpytest\b", header_slice, re.IGNORECASE):
                        for lid in ("lora-code-python-multihunk", "lora-code-concise-diff-apply"):
                            if _is_lora_available(lid) and lid not in code_boost:
                                code_boost.append(lid)
                    elif re.search(
                        r"\(\s*(?:java|ts|typescript|js|javascript)\s*\)|\b(?:mockito|jackson|tsconfig|axios|dayjs)\b|\.(?:java|ts|tsx|js|jsx)\b",
                        header_slice,
                        re.IGNORECASE,
                    ):
                        for lid in ("lora-code-polyglot-web-jvm", "lora-code-concise-diff-apply"):
                            if _is_lora_available(lid) and lid not in code_boost:
                                code_boost.append(lid)
                    elif re.search(
                        r"\(\s*(?:c|c\+\+|cpp|rust|go|golang)\s*\)|\b(?:cargo|cmake|clang|cobra|googletest)\b|\.(?:rs|c|cc|cpp|h|hpp|go)\b",
                        header_slice,
                        re.IGNORECASE,
                    ):
                        for lid in ("lora-code-polyglot-systems", "lora-code-concise-diff-apply"):
                            if _is_lora_available(lid) and lid not in code_boost:
                                code_boost.append(lid)
                for match in _CODE_POLYGLOT_KEYWORD_RE.finditer(user_prompt_text):
                    matched_low = re.sub(r"\s+", " ", match.group(0).lower().strip())
                    if matched_low == "unified git diff":
                        matched_low = "unified diff"
                    for lid in _CODE_POLYGLOT_KEYWORD_TO_LORAS.get(matched_low, ()):
                        if _is_lora_available(lid) and lid not in code_boost:
                            code_boost.append(lid)

                sci_boost: list[str] = []
                for match in _SCIENCE_KEYWORD_RE.finditer(user_prompt_text):
                    matched_low = match.group(0).lower()
                    if "mathlib" in matched_low:
                        kw_key = "mathlib"
                    elif "lean" in matched_low:
                        kw_key = "lean"
                    else:
                        kw_key = matched_low
                    for lid in _SCIENCE_KEYWORD_TO_LORAS.get(kw_key, ()):
                        if _is_lora_available(lid) and lid not in sci_boost:
                            sci_boost.append(lid)

                combined_boost = (
                    code_boost + [x for x in sci_boost if x not in code_boost]
                    if is_unified_diff_swe
                    else sci_boost + [x for x in code_boost if x not in sci_boost]
                )
                if combined_boost:
                    prefix: list[str] = []
                    if (
                        has_tools_active
                        and sel_loras
                        and sel_loras[0] == "lora-agent-xml-json-function-calling"
                    ):
                        prefix.append("lora-agent-xml-json-function-calling")
                    if (
                        ut_matched
                        and ULTRATERMINALS_LORA_ID in sel_loras
                        and len(prefix) + 1 < max_k
                    ):
                        prefix.append(ULTRATERMINALS_LORA_ID)
                    boost_to_add = [lid for lid in combined_boost if lid not in prefix]
                    remaining = [
                        lid
                        for lid in sel_loras
                        for _ in (0,)
                        if lid not in prefix and lid not in boost_to_add
                    ]
                    sel_loras = (prefix + boost_to_add + remaining)[:max_k]

            czech_detected = bool(user_prompt_text) and detect_czech_prompt(user_prompt_text)
            meta_obj["czech_prompt_detected"] = czech_detected
            sel_loras = [lid for lid in sel_loras if lid != CZECH_LORA_ID]
            if (
                czech_detected
                and self.czech_lora_scale > 0.0
                and _is_lora_available(CZECH_LORA_ID)
            ):
                czech_rank = int(host_loras[CZECH_LORA_ID].get("rank", 16))
                max_rank = int(self.orchestrator.lora_manager.max_rank)
                if czech_rank <= max_rank:
                    domain_packed: list[str] = []
                    used_rank = czech_rank
                    for lid in sel_loras:
                        if len(domain_packed) + 1 >= max_k:
                            break
                        lid_rank = int(host_loras.get(lid, {}).get("rank", 16))
                        if used_rank + lid_rank <= max_rank:
                            domain_packed.append(lid)
                            used_rank += lid_rank
                    sel_loras = domain_packed + [CZECH_LORA_ID]

            meta_obj["selected_loras"] = sel_loras
            if sel_loras != orig_sel_loras:
                if sel_loras:
                    comp = self.orchestrator.lora_manager.get_or_compose(sel_loras)
                    meta_obj["direct_sum_rank"] = int(comp["rank"])
                    routed["model"] = str(comp["composite_key"])
                else:
                    meta_obj["direct_sum_rank"] = 0
                    routed["model"] = self.orchestrator.base_model

        ct_kwargs = routed.get("chat_template_kwargs")
        if not isinstance(ct_kwargs, dict):
            ct_kwargs = {}
        else:
            ct_kwargs = dict(ct_kwargs)

        max_tok = routed.get("max_tokens")
        has_tools = bool(routed.get("tools"))
        tight_budget = isinstance(max_tok, int) and max_tok <= 280
        caller_set_effort = "reasoning_effort" in payload and payload.get("reasoning_effort") is not None

        # When native OpenAI `tools` are supplied to llama-server /v1/chat/completions,
        # strip the single-call `</tool_call>` stop string unless caller explicitly requested it,
        # otherwise llama-server halts after the 1st `</tool_call>` and drops parallel tool calls!
        caller_stop = payload.get("stop")
        caller_had_tc_stop = (
            caller_stop == "</tool_call>"
            or (isinstance(caller_stop, list) and "</tool_call>" in caller_stop)
        )
        if has_tools and not caller_had_tc_stop and isinstance(routed.get("stop"), list):
            cleaned_stop = [s for s in routed["stop"] if s != "</tool_call>"]
            if cleaned_stop:
                routed["stop"] = cleaned_stop
            else:
                routed.pop("stop", None)

        if target_backend == "qwen3.8":
            eff_str = str(routed.get("reasoning_effort", "low")).strip().lower()
            if "enable_thinking" not in ct_kwargs:
                ct_kwargs["enable_thinking"] = (eff_str != "none") and not (has_tools or tight_budget)
            # Qwen3.8 Jinja only accepts ('xhigh', 'medium', 'low') for reasoning_effort
            qwen_eff = str(ct_kwargs.get("reasoning_effort") or eff_str).strip().lower()
            if qwen_eff not in {"low", "medium"}:
                qwen_eff = "low"
            ct_kwargs["reasoning_effort"] = qwen_eff
            routed["reasoning_effort"] = qwen_eff
            routed["chat_template_kwargs"] = ct_kwargs
        elif target_backend == "qwen4":
            raw_payload_ctk = payload.get("chat_template_kwargs") if isinstance(payload, dict) else None
            caller_set_et = (
                (isinstance(payload, dict) and payload.get("enable_thinking") is not None)
                or (
                    isinstance(raw_payload_ctk, dict)
                    and (
                        raw_payload_ctk.get("enable_thinking") is not None
                        or raw_payload_ctk.get("reasoning_effort") is not None
                    )
                )
            )
            qwen4_tight_budget = isinstance(max_tok, int) and max_tok <= 150
            if qwen4_tight_budget and not caller_set_effort and not caller_set_et:
                eff_final = "off"
                qwen4_enable_thinking = False
            else:
                eff_final = str(qwen4_effort or "low")
            if has_tools and "temperature" not in payload:
                routed.setdefault("temperature", 0.0)
            ct_kwargs["enable_thinking"] = bool(qwen4_enable_thinking)
            ct_kwargs["reasoning_effort"] = eff_final
            routed["reasoning_effort"] = eff_final
            routed["chat_template_kwargs"] = ct_kwargs
        elif target_backend == "inkling":
            eff_val = routed.get("reasoning_effort", "low")
            if str(eff_val).strip().lower() in {"xhigh", "high"}:
                eff_val = "low"
            if tight_budget and not caller_set_effort:
                eff_val = "minimal" if has_tools else "none"
                routed["reasoning_effort"] = eff_val
                ct_kwargs["reasoning_effort"] = eff_val
            else:
                routed["reasoning_effort"] = eff_val
                ct_kwargs.setdefault("reasoning_effort", eff_val)
            routed["chat_template_kwargs"] = ct_kwargs

        meta = dict(routed.pop("orchestrator_meta", {}))
        return target_backend, backend_url, routed, meta, kvtc_decompressed

    def _build_lora_scale_updates(
        self,
        registered_adapters: Any,
        selected_loras: list[str],
        *,
        czech_detected: bool | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        if isinstance(registered_adapters, dict):
            adapters_list = registered_adapters.get("adapters") or registered_adapters.get("data") or []
        elif isinstance(registered_adapters, list):
            adapters_list = registered_adapters
        else:
            raise ValueError("Invalid /lora-adapters response payload from backend.")

        if not adapters_list:
            return [], []

        if czech_detected is None:
            czech_active = (CZECH_LORA_ID in selected_loras) and (self.czech_lora_scale > 0.0)
        else:
            czech_active = bool(czech_detected) and (self.czech_lora_scale > 0.0)

        domain_selected_loras = [lid for lid in selected_loras if lid != CZECH_LORA_ID]
        host_loras = self.orchestrator.lora_manager._host_loras
        max_k = self.orchestrator.lora_manager.max_k
        selected_norm = {_normalize_adapter_key(lid): lid for lid in domain_selected_loras}
        selected_families: dict[int, str] = {}
        for lid in domain_selected_loras:
            fam_id = int(host_loras.get(lid, {}).get("metadata", {}).get("family_id", 0))
            if fam_id > 0 and fam_id not in selected_families:
                selected_families[fam_id] = lid

        norm_to_fam = {
            _normalize_adapter_key(k): int(v.get("metadata", {}).get("family_id", 0))
            for k, v in host_loras.items()
        }
        parsed_mounted: list[tuple[int, str, int]] = []
        for adapter in adapters_list:
            if not isinstance(adapter, dict) or "id" not in adapter:
                continue
            adapter_idx = int(adapter["id"])
            raw_label = str(
                adapter.get("name")
                or Path(str(adapter.get("path", ""))).stem
                or adapter_idx
            )
            adapter_norm = _normalize_adapter_key(raw_label)
            mounted_fam = int(host_loras.get(raw_label, {}).get("metadata", {}).get("family_id", 0))
            if mounted_fam == 0:
                mounted_fam = norm_to_fam.get(adapter_norm, 0)
            parsed_mounted.append((adapter_idx, adapter_norm, mounted_fam))

        matched_by_idx: dict[int, str] = {}
        matched_selected_ids: set[str] = set()

        # Pass 1: Exact / normalized ID match
        for adapter_idx, adapter_norm, _ in parsed_mounted:
            if adapter_norm == CZECH_LORA_ID:
                continue
            if len(matched_by_idx) >= max_k:
                break
            for sel_norm, sel_orig in selected_norm.items():
                if sel_norm and (
                    sel_norm == adapter_norm
                    or sel_norm in adapter_norm
                    or adapter_norm in sel_norm
                ):
                    matched_by_idx[adapter_idx] = sel_orig
                    matched_selected_ids.add(sel_orig)
                    break

        # Pass 2: Lean Hot-Pool family fallback when fine-grained LoRA isn't mounted directly
        if len(matched_by_idx) < max_k and selected_families:
            for adapter_idx, adapter_norm, mounted_fam in parsed_mounted:
                if adapter_norm == CZECH_LORA_ID:
                    continue
                if len(matched_by_idx) >= max_k:
                    break
                if adapter_idx in matched_by_idx or mounted_fam <= 0:
                    continue
                fam_orig = selected_families.get(mounted_fam)
                if fam_orig is not None and fam_orig not in matched_selected_ids:
                    matched_by_idx[adapter_idx] = fam_orig
                    matched_selected_ids.add(fam_orig)

        # Normalize scale across k active adapters so combined norm never over-steers 3-bit GGUFs
        n_active = len(matched_by_idx)
        per_adapter_scale = (
            self.default_lora_scale / float(n_active ** 0.5)
            if n_active > 1
            else self.default_lora_scale
        )
        czech_mounted = any(an == CZECH_LORA_ID for _, an, _ in parsed_mounted)
        total_active = n_active + (1 if czech_active and czech_mounted else 0)

        updates: list[dict[str, Any]] = []
        active_meta: list[dict[str, Any]] = []
        for adapter_idx, adapter_norm, _ in parsed_mounted:
            matched_lora_id = matched_by_idx.get(adapter_idx)
            if adapter_norm == CZECH_LORA_ID:
                if czech_active:
                    scale = round(float(self.czech_lora_scale), 4)
                    active_label = CZECH_LORA_ID
                else:
                    scale = 0.0
                    active_label = ""
            elif matched_lora_id is not None:
                scale = round(float(per_adapter_scale), 4)
                active_label = matched_lora_id
            elif "super-mini" in adapter_norm:
                scale = round(
                    float(self.default_lora_scale * (0.4 if total_active > 0 else 0.8)),
                    4,
                )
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
        if target_backend == "qwen3.8":
            retry_req["reasoning_effort"] = "low"
            ctk["enable_thinking"] = False
            ctk["reasoning_effort"] = "low"
        elif target_backend == "qwen4":
            retry_req["reasoning_effort"] = "off"
            ctk["enable_thinking"] = False
            ctk["reasoning_effort"] = "off"
        else:
            retry_req["reasoning_effort"] = "none"
            ctk["reasoning_effort"] = "none"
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
        }
        return final_resp

    def handle_chat_completions(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Synchronous /v1/chat/completions handler for direct Python callers and tests."""
        try:
            target_backend, backend_url, routed, meta, kvtc_decompressed = (
                self._prepare_routed_request(payload)
            )
        except (ValueError, InklingCureError, OrchestratorError, CartridgeOrKVTCCodecError) as exc:
            return 400, _error_payload(str(exc), "invalid_request_error", 400)

        selected_loras = list(meta.get("selected_loras", []))
        active_scales: list[dict[str, Any]] = []
        client_kwargs: dict[str, Any] = {}
        if isinstance(self.transport, httpx.BaseTransport):
            client_kwargs["transport"] = self.transport

        try:
            with httpx.Client(**client_kwargs) as client:
                if self.supports_runtime_lora:
                    active_scales = self._apply_lora_scales(
                        client,
                        backend_url,
                        selected_loras,
                        czech_detected=bool(meta.get("czech_prompt_detected", False)),
                    )

                chat_resp = client.post(
                    f"{backend_url}/v1/chat/completions",
                    json=routed,
                    timeout=self.request_timeout_s,
                )
                if chat_resp.status_code >= 500:
                    self.invalidate_lora_scale_cache(backend_url)
                    return 502, _error_payload(
                        f"Backend /v1/chat/completions returned HTTP {chat_resp.status_code}.",
                        "bad_gateway",
                        502,
                    )
                if chat_resp.status_code >= 400:
                    try:
                        err_json = chat_resp.json()
                    except ValueError:
                        err_json = _error_payload(chat_resp.text, "backend_error", chat_resp.status_code)
                    return chat_resp.status_code, err_json

                resp_json = chat_resp.json()
                declared_tools = payload.get("tools") if isinstance(payload, dict) else None
                retry_req = self._build_recovery_request(
                    routed=routed,
                    resp_json=resp_json,
                    declared_tools=declared_tools,
                    target_backend=target_backend,
                )
                if retry_req is not None:
                    retry_resp = client.post(
                        f"{backend_url}/v1/chat/completions",
                        json=retry_req,
                        timeout=self.request_timeout_s,
                    )
                    if retry_resp.status_code >= 500:
                        self.invalidate_lora_scale_cache(backend_url)
                        return 502, _error_payload(
                            f"Backend recovery /v1/chat/completions returned HTTP {retry_resp.status_code}.",
                            "bad_gateway",
                            502,
                        )
                    if retry_resp.status_code == 200:
                        resp_json = retry_resp.json()
                        meta["loop_or_halt_recovered"] = True
                    else:
                        meta["loop_or_halt_retry_status"] = retry_resp.status_code
        except _LoraAdapterGatewayError as exc:
            return 502, _error_payload(str(exc), "bad_gateway", 502)
        except (httpx.TimeoutException, httpx.RequestError, ValueError) as exc:
            self.invalidate_lora_scale_cache(backend_url)
            return 502, _error_payload(f"Backend transport failure: {exc}", "bad_gateway", 502)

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

    async def ahandle_chat_completions(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Async /v1/chat/completions handler used by ASGI __call__."""
        try:
            target_backend, backend_url, routed, meta, kvtc_decompressed = (
                self._prepare_routed_request(payload)
            )
        except (ValueError, InklingCureError, OrchestratorError, CartridgeOrKVTCCodecError) as exc:
            return 400, _error_payload(str(exc), "invalid_request_error", 400)

        selected_loras = list(meta.get("selected_loras", []))
        active_scales: list[dict[str, Any]] = []
        client_kwargs: dict[str, Any] = {}
        if self.transport is not None:
            client_kwargs["transport"] = self.transport

        try:
            async with httpx.AsyncClient(**client_kwargs) as client:
                if self.supports_runtime_lora:
                    active_scales = await self._apply_lora_scales_async(
                        client,
                        backend_url,
                        selected_loras,
                        czech_detected=bool(meta.get("czech_prompt_detected", False)),
                    )

                chat_resp = await client.post(
                    f"{backend_url}/v1/chat/completions",
                    json=routed,
                    timeout=self.request_timeout_s,
                )
                if chat_resp.status_code >= 500:
                    self.invalidate_lora_scale_cache(backend_url)
                    return 502, _error_payload(
                        f"Backend /v1/chat/completions returned HTTP {chat_resp.status_code}.",
                        "bad_gateway",
                        502,
                    )
                if chat_resp.status_code >= 400:
                    try:
                        err_json = chat_resp.json()
                    except ValueError:
                        err_json = _error_payload(chat_resp.text, "backend_error", chat_resp.status_code)
                    return chat_resp.status_code, err_json

                resp_json = chat_resp.json()
                declared_tools = payload.get("tools") if isinstance(payload, dict) else None
                retry_req = self._build_recovery_request(
                    routed=routed,
                    resp_json=resp_json,
                    declared_tools=declared_tools,
                    target_backend=target_backend,
                )
                if retry_req is not None:
                    retry_resp = await client.post(
                        f"{backend_url}/v1/chat/completions",
                        json=retry_req,
                        timeout=self.request_timeout_s,
                    )
                    if retry_resp.status_code >= 500:
                        self.invalidate_lora_scale_cache(backend_url)
                        return 502, _error_payload(
                            f"Backend recovery /v1/chat/completions returned HTTP {retry_resp.status_code}.",
                            "bad_gateway",
                            502,
                        )
                    if retry_resp.status_code == 200:
                        resp_json = retry_resp.json()
                        meta["loop_or_halt_recovered"] = True
                    else:
                        meta["loop_or_halt_retry_status"] = retry_resp.status_code
        except _LoraAdapterGatewayError as exc:
            return 502, _error_payload(str(exc), "bad_gateway", 502)
        except (httpx.TimeoutException, httpx.RequestError, ValueError) as exc:
            self.invalidate_lora_scale_cache(backend_url)
            return 502, _error_payload(f"Backend transport failure: {exc}", "bad_gateway", 502)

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
    "detect_czech_prompt",
]
