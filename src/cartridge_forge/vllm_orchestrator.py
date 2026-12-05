"""Scalable 124-LoRA LRU Direct-Sum & 245+-Cartridge AutoOrchestratorMiddleware (AD-4 / M4 / M5)."""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import re
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import safetensors

from cartridge_forge.cartridge_spec import _float32_to_bf16_uint16, compose_cartridges
from cartridge_forge.swarm_partitioner import (
    build_124_lora_taxonomy,
    build_245_cartridge_taxonomy,
    filter_orthogonal_subspaces,
)
from cartridge_forge.trajectory_ir import repair_tool_call_quotes

_DEFAULT_DATASETS_PATH = (
    Path(__file__).resolve().parents[2] / "configs" / "commercial_datasets_v5.json"
)
_TOOL_CALL_STOP = "</tool_call>"
_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call\b[^>]*>.*?</tool_call>", re.DOTALL)
_TOKEN_RE = re.compile(r"[\w.\-§]+", re.UNICODE)
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "in",
        "on",
        "at",
        "for",
        "to",
        "of",
        "and",
        "or",
        "with",
        "using",
        "use",
        "create",
        "write",
        "make",
        "add",
        "build",
        "get",
        "set",
        "how",
        "what",
        "when",
        "where",
        "why",
        "is",
        "are",
        "be",
        "can",
        "you",
        "please",
        "me",
        "my",
        "this",
        "that",
        "it",
        "below",
        "above",
        "final",
        "output",
        "verify",
        "format",
        "condition",
    }
)

_CARTRIDGE_PILLAR_KEYWORDS: dict[int, list[str]] = {
    1: ["czech", "law", "legislation", "eurlex", "regulation", "statute", "zakon", "zákon", "zákona", "českého", "právní", "jednání", "§", "eu"],
    2: ["wikipedia", "encyclopedia", "czech", "reference", "biography", "history", "geography"],
    3: ["cybersecurity", "mitre", "att&ck", "owasp", "asvs", "cve", "sigma", "vulnerability", "siem", "exploit"],
    4: ["catboost", "jax", "keras", "lightgbm", "numpy", "pandas", "pytorch", "scikit-learn", "tensorflow", "transformers", "xgboost", "ml"],
    5: ["vllm", "modelcontextprotocol", "mcp", "peft", "trl", "fastapi", "pydantic", "sqlalchemy", "polars", "rust", "react", "nextjs", "docker", "kubernetes", "postgresql"],
    6: ["sunspec", "modbus", "40071", "victron", "fve", "solar", "inverter", "onvif", "mediamtx", "frigate", "rtsp"],
    7: ["contract", "cuad", "nda", "clause", "indemnity", "pubmed", "clinical", "biomed"],
    8: ["home", "assistant", "home-assistant", "zigbee", "esphome", "mqtt", "light.turn_on", "automation", "automations.yaml", "climate", "illuminance", "entity_id", "yaml"],
    9: [
        "science",
        "stem",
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
        "rscript",
        "codata",
        "bioconductor",
        "anndata",
        "rasterio",
        "pymatgen",
        "ase",
        "arxiv",
        "openstax",
    ],
    10: [
        "cmake",
        "googletest",
        "gtest",
        "cpp",
        "c++",
        "cargo",
        "borrow",
        "rust",
        "rustc",
        "lifetime",
        "cobra",
        "golang",
        "go.mod",
        "tsconfig",
        "typescript",
        "mockito",
        "jackson",
        "java",
        "clang",
        "gitdiff",
        "udiff",
        "diff",
        "patch",
    ],
}


class OrchestratorError(Exception):
    """Raised when Direct-Sum composition, LRU eviction, or routing safety guards fail."""


def _deterministic_seed(label: str) -> int:
    digest = hashlib.sha256(label.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def _embed_text(text: str, dim: int = 1024) -> np.ndarray:
    """Compute a deterministic normalized embedding vector over domain tokens."""
    vec = np.zeros((dim,), dtype=np.float64)
    raw_tokens = _TOKEN_RE.findall(text.lower())
    tokens: list[str] = []
    for tok in raw_tokens:
        if tok in _STOPWORDS:
            continue
        tokens.append(tok)
        if "." in tok or "-" in tok or "_" in tok:
            for part in re.split(r"[._\-]+", tok):
                if part and part not in _STOPWORDS and part != tok:
                    tokens.append(part)

    if not tokens:
        return vec

    for tok in tokens:
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=16).digest()
        idx1 = int.from_bytes(digest[0:4], "little") % dim
        sign1 = 1.0 if (digest[4] & 1) == 0 else -1.0
        idx2 = int.from_bytes(digest[5:9], "little") % dim
        sign2 = 1.0 if (digest[9] & 1) == 0 else -1.0
        vec[idx1] += sign1
        vec[idx2] += 0.5 * sign2

    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return vec


def compose_loras_direct_sum(
    adapters: list[tuple[str, np.ndarray, np.ndarray]],
    max_k: int = 3,
    max_rank: int = 48,
) -> tuple[np.ndarray, np.ndarray]:
    """Compose up to max_k LoRAs via exact block-diagonal Direct-Sum (zero cross terms)."""
    if max_k < 1:
        raise OrchestratorError(f"max_k must be >= 1, got {max_k}.")
    if max_rank < 1:
        raise OrchestratorError(f"max_rank must be >= 1, got {max_rank}.")
    if not adapters:
        raise OrchestratorError("Cannot compose an empty LoRA adapter list.")
    if len(adapters) > max_k:
        raise OrchestratorError(
            f"Requested {len(adapters)} LoRAs exceeds max_k={max_k}."
        )

    seen_ids: set[str] = set()
    a_mats: list[np.ndarray] = []
    b_mats: list[np.ndarray] = []
    expected_d_in: int | None = None
    expected_d_out: int | None = None
    total_rank = 0

    for lora_id, a_raw, b_raw in adapters:
        if not isinstance(lora_id, str) or not lora_id.strip():
            raise OrchestratorError("LoRA adapter ID must be a non-empty string.")
        if lora_id in seen_ids:
            raise OrchestratorError(f"Duplicate LoRA adapter ID in Direct-Sum composition: {lora_id!r}")
        seen_ids.add(lora_id)

        a_arr = np.asarray(a_raw)
        b_arr = np.asarray(b_raw)
        if a_arr.ndim != 2 or b_arr.ndim != 2:
            raise OrchestratorError(
                f"LoRA '{lora_id}' A and B matrices must be 2D, got {a_arr.shape} and {b_arr.shape}."
            )
        r_a, d_in = a_arr.shape
        d_out, r_b = b_arr.shape
        if r_a < 1 or r_a != r_b:
            raise OrchestratorError(
                f"LoRA '{lora_id}' rank mismatch between A {a_arr.shape} and B {b_arr.shape}."
            )
        if not (np.all(np.isfinite(a_arr)) and np.all(np.isfinite(b_arr))):
            raise OrchestratorError(f"LoRA '{lora_id}' contains NaN or Inf values.")

        if expected_d_in is None:
            expected_d_in = d_in
            expected_d_out = d_out
        elif d_in != expected_d_in or d_out != expected_d_out:
            raise OrchestratorError(
                f"LoRA '{lora_id}' dimension mismatch: expected ({expected_d_out}, {expected_d_in}), "
                f"got ({d_out}, {d_in})."
            )

        total_rank += r_a
        a_mats.append(a_arr)
        b_mats.append(b_arr)

    if total_rank > max_rank:
        raise OrchestratorError(
            f"Total Direct-Sum rank {total_rank} exceeds max_rank={max_rank}."
        )

    out_dtype = np.result_type(*(m.dtype for m in a_mats), *(m.dtype for m in b_mats))
    if not np.issubdtype(out_dtype, np.floating):
        out_dtype = np.float32

    a_comp = np.ascontiguousarray(np.vstack(a_mats), dtype=out_dtype)
    b_comp = np.ascontiguousarray(np.hstack(b_mats), dtype=out_dtype)
    return a_comp, b_comp


class LRUCompositeLoRAManager:
    """Indexes up to 128 Host-RAM LoRAs and caches LRU Direct-Sum composites (capacity=64)."""

    def __init__(
        self,
        lora_specs: list[dict[str, Any]] | None = None,
        capacity: int = 64,
        max_cpu_loras: int = 128,
        max_k: int = 3,
        max_rank: int = 48,
        max_overlap: float = 0.70,
        cache_dir: str | Path | None = None,
        embed_dim: int = 128,
        datasets_path: str | Path | None = None,
    ) -> None:
        if capacity < 1:
            raise OrchestratorError(f"capacity must be >= 1, got {capacity}.")
        if max_cpu_loras < 1:
            raise OrchestratorError(f"max_cpu_loras must be >= 1, got {max_cpu_loras}.")
        if max_k < 1:
            raise OrchestratorError(f"max_k must be >= 1, got {max_k}.")
        if max_rank < 1:
            raise OrchestratorError(f"max_rank must be >= 1, got {max_rank}.")
        if max_overlap <= 0.0 or max_overlap > 1.0:
            raise OrchestratorError(f"max_overlap must lie in (0.0, 1.0], got {max_overlap}.")

        self.capacity = int(capacity)
        self.max_cpu_loras = int(max_cpu_loras)
        self.max_k = int(max_k)
        self.max_rank = int(max_rank)
        self.max_overlap = float(max_overlap)
        self.embed_dim = int(embed_dim)
        self.centroid_dim = 1024
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        self._host_loras: dict[str, dict[str, Any]] = {}
        self._cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._active_files: set[Path] = set()
        self.cache_hits = 0
        self.cache_misses = 0
        self.eviction_count = 0

        if lora_specs is None:
            ds_path = Path(datasets_path) if datasets_path is not None else _DEFAULT_DATASETS_PATH
            specs = build_124_lora_taxonomy(ds_path)
        else:
            specs = lora_specs

        if len(specs) > self.max_cpu_loras:
            raise OrchestratorError(
                f"LoRA count {len(specs)} exceeds max_cpu_loras={self.max_cpu_loras}."
            )

        for spec in specs:
            lora_id = str(spec["id"])
            if not lora_id.strip():
                raise OrchestratorError("LoRA spec 'id' must be a non-empty string.")
            if "A" in spec and "B" in spec:
                a_raw, b_raw = spec["A"], spec["B"]
            else:
                rank = int(spec.get("rank", 16))
                if rank < 1 or rank > self.max_rank:
                    raise OrchestratorError(
                        f"LoRA '{lora_id}' rank {rank} violates allowed range [1, {self.max_rank}]."
                    )
                a_raw, b_raw = self._synthesize_lora_weights(lora_id, rank, self.embed_dim)
            text_desc = " ".join(
                [
                    lora_id.replace("-", " "),
                    str(spec.get("family", "")).replace("_", " "),
                    " ".join(str(k) for k in spec.get("keywords", [])),
                ]
            )
            a_arr, b_arr, centroid_vec = self._validate_lora_entry(
                lora_id=lora_id,
                a_mat=a_raw,
                b_mat=b_raw,
                centroid=spec.get("centroid"),
                fallback_text=text_desc,
            )
            self._host_loras[lora_id] = {
                "id": lora_id,
                "A": a_arr,
                "B": b_arr,
                "rank": int(a_arr.shape[0]),
                "centroid": centroid_vec,
                "metadata": dict(spec),
            }

    def _validate_lora_entry(
        self,
        lora_id: str,
        a_mat: np.ndarray,
        b_mat: np.ndarray,
        centroid: np.ndarray | None,
        fallback_text: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        a_arr = np.ascontiguousarray(np.asarray(a_mat, dtype=np.float32))
        b_arr = np.ascontiguousarray(np.asarray(b_mat, dtype=np.float32))
        if a_arr.ndim != 2 or b_arr.ndim != 2 or a_arr.shape[0] != b_arr.shape[1]:
            raise OrchestratorError(
                f"Invalid LoRA matrix shapes for '{lora_id}': A={a_arr.shape}, B={b_arr.shape}."
            )
        if a_arr.shape[0] < 1 or a_arr.shape[0] > self.max_rank:
            raise OrchestratorError(
                f"LoRA '{lora_id}' rank {a_arr.shape[0]} exceeds max_rank={self.max_rank}."
            )
        if not (np.all(np.isfinite(a_arr)) and np.all(np.isfinite(b_arr))):
            raise OrchestratorError(f"LoRA '{lora_id}' contains non-finite weights.")

        if centroid is not None:
            c_vec = np.ascontiguousarray(np.asarray(centroid, dtype=np.float64))
            if c_vec.ndim != 1 or c_vec.shape[0] != self.centroid_dim:
                raise OrchestratorError(
                    f"LoRA '{lora_id}' centroid must be 1D of length {self.centroid_dim}, got shape {c_vec.shape}."
                )
            if not np.all(np.isfinite(c_vec)):
                raise OrchestratorError(f"LoRA '{lora_id}' centroid contains NaN or Inf values.")
        else:
            c_vec = _embed_text(fallback_text, dim=self.centroid_dim)

        return a_arr, b_arr, c_vec

    def _invalidate_cache_for_lora(self, lora_id: str) -> None:
        stale_keys = [
            key
            for key, entry in self._cache.items()
            if lora_id in entry.get("lora_ids", ())
        ]
        for key in stale_keys:
            stale_entry = self._cache.pop(key)
            self._release_entry(stale_entry)

    @staticmethod
    def _synthesize_lora_weights(
        lora_id: str, rank: int, dim: int
    ) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(_deterministic_seed(lora_id))
        raw = rng.standard_normal((dim, rank))
        q, _ = np.linalg.qr(raw)
        a_mat = np.ascontiguousarray(q.T, dtype=np.float32)
        b_mat = np.ascontiguousarray(
            (0.05 * rng.standard_normal((dim, rank))).astype(np.float32)
        )
        return a_mat, b_mat

    @property
    def indexed_lora_count(self) -> int:
        return len(self._host_loras)

    @property
    def cache_size(self) -> int:
        return len(self._cache)

    @property
    def active_artifact_paths(self) -> list[str]:
        return sorted(p.as_posix() for p in self._active_files)

    def list_lora_ids(self) -> list[str]:
        return list(self._host_loras.keys())

    def register_lora(
        self,
        lora_id: str,
        a_mat: np.ndarray,
        b_mat: np.ndarray,
        centroid: np.ndarray | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if not isinstance(lora_id, str) or not lora_id.strip():
            raise OrchestratorError("lora_id must be a non-empty string.")
        if lora_id not in self._host_loras and len(self._host_loras) >= self.max_cpu_loras:
            raise OrchestratorError(
                f"Cannot register '{lora_id}': Host-RAM capacity max_cpu_loras={self.max_cpu_loras} reached."
            )

        a_arr, b_arr, c_vec = self._validate_lora_entry(
            lora_id=lora_id,
            a_mat=a_mat,
            b_mat=b_mat,
            centroid=centroid,
            fallback_text=lora_id.replace("-", " "),
        )
        self._invalidate_cache_for_lora(lora_id)
        self._host_loras[lora_id] = {
            "id": lora_id,
            "A": a_arr,
            "B": b_arr,
            "rank": int(a_arr.shape[0]),
            "centroid": c_vec,
            "metadata": dict(metadata or {}),
        }

    def select_orthogonal_loras(
        self,
        candidate_ids: list[str],
        max_k: int | None = None,
        max_overlap: float | None = None,
    ) -> list[str]:
        k_eff = self.max_k if max_k is None else int(max_k)
        ov_eff = self.max_overlap if max_overlap is None else float(max_overlap)
        if k_eff < 1 or k_eff > self.max_k:
            raise OrchestratorError(
                f"Requested max_k={k_eff} violates allowed range [1, {self.max_k}]."
            )

        candidates: list[tuple[str, np.ndarray]] = []
        for lid in candidate_ids:
            if lid not in self._host_loras:
                raise OrchestratorError(f"Unknown LoRA ID '{lid}' not in Host-RAM index.")
            candidates.append((lid, self._host_loras[lid]["A"].T))

        return filter_orthogonal_subspaces(candidates, max_overlap=ov_eff, max_k=k_eff)

    def _serialize_composite(
        self, cache_key: str, a_comp: np.ndarray, b_comp: np.ndarray
    ) -> Path | None:
        if self.cache_dir is None:
            return None
        digest = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()[:16]
        out_path = self.cache_dir / f"composite_{digest}.safetensors"
        a_f32 = np.ascontiguousarray(a_comp, dtype=np.float32)
        b_f32 = np.ascontiguousarray(b_comp, dtype=np.float32)
        payload = safetensors.serialize(
            {
                "lora_A": safetensors.TensorSpec(
                    dtype="float32",
                    shape=[int(a_f32.shape[0]), int(a_f32.shape[1])],
                    data_ptr=a_f32.ctypes.data,
                    data_len=a_f32.nbytes,
                ),
                "lora_B": safetensors.TensorSpec(
                    dtype="float32",
                    shape=[int(b_f32.shape[0]), int(b_f32.shape[1])],
                    data_ptr=b_f32.ctypes.data,
                    data_len=b_f32.nbytes,
                ),
            },
            metadata={"composite_key": cache_key},
        )
        fh = open(out_path, "wb")
        try:
            fh.write(payload)
        finally:
            fh.close()
        self._active_files.add(out_path)
        return out_path

    def _release_entry(self, entry: dict[str, Any]) -> None:
        raw_path = entry.get("artifact_path")
        try:
            if raw_path is not None:
                artifact = Path(raw_path)
                try:
                    if artifact.exists():
                        artifact.unlink()
                finally:
                    self._active_files.discard(artifact)
                if artifact.exists():
                    raise OrchestratorError(
                        f"LRU eviction leak: failed to remove '{artifact.as_posix()}'."
                    )
        finally:
            entry.clear()

    def _evict_oldest(self) -> None:
        if not self._cache:
            return
        _, old_entry = self._cache.popitem(last=False)
        self._release_entry(old_entry)
        self.eviction_count += 1

    def get_or_compose(self, lora_ids: list[str]) -> dict[str, Any]:
        if len(self._cache) > self.capacity:
            raise OrchestratorError(
                f"LRU eviction invariant breached: cache_size={len(self._cache)} > capacity={self.capacity}."
            )
        if not lora_ids:
            raise OrchestratorError("lora_ids must be non-empty.")
        if len(lora_ids) > self.max_k:
            raise OrchestratorError(
                f"Requested {len(lora_ids)} LoRAs exceeds max_k={self.max_k}."
            )

        canonical_ids = sorted(lora_ids)
        cache_key = "+".join(canonical_ids)

        if cache_key in self._cache:
            self._cache.move_to_end(cache_key)
            self.cache_hits += 1
            entry = self._cache[cache_key]
            return {**entry, "cache_hit": True}

        self.cache_misses += 1
        adapters: list[tuple[str, np.ndarray, np.ndarray]] = []
        for lid in canonical_ids:
            if lid not in self._host_loras:
                raise OrchestratorError(f"Unknown LoRA ID '{lid}' not in Host-RAM index.")
            item = self._host_loras[lid]
            adapters.append((lid, item["A"], item["B"]))

        a_comp, b_comp = compose_loras_direct_sum(
            adapters, max_k=self.max_k, max_rank=self.max_rank
        )

        while len(self._cache) >= self.capacity:
            self._evict_oldest()

        if len(self._cache) >= self.capacity:
            raise OrchestratorError("LRU eviction failed to free cache slot.")

        artifact_path = self._serialize_composite(cache_key, a_comp, b_comp)
        entry = {
            "composite_key": cache_key,
            "lora_ids": canonical_ids,
            "A_comp": a_comp,
            "B_comp": b_comp,
            "rank": int(a_comp.shape[0]),
            "artifact_path": artifact_path.as_posix() if artifact_path is not None else None,
        }
        self._cache[cache_key] = entry

        if len(self._cache) > self.capacity or len(self._active_files) > self.capacity:
            raise OrchestratorError("LRU eviction invariant breached after cache insert.")

        return {**entry, "cache_hit": False}

    def select_and_compose(
        self,
        candidate_ids: list[str],
        k: int = 3,
        enforce_orthogonality: bool = True,
    ) -> dict[str, Any]:
        if k < 1 or k > self.max_k:
            raise OrchestratorError(
                f"Requested k={k} exceeds max_k={self.max_k}."
            )
        if enforce_orthogonality:
            selected = self.select_orthogonal_loras(candidate_ids, max_k=k)
        else:
            if len(candidate_ids) > k:
                raise OrchestratorError(
                    f"Candidate count {len(candidate_ids)} exceeds k={k}."
                )
            selected = list(candidate_ids)
        return self.get_or_compose(selected)

    def close(self) -> None:
        """Release all cached composite buffers and unlink temporary .safetensors files."""
        try:
            while self._cache:
                _, entry = self._cache.popitem(last=False)
                self._release_entry(entry)
            for leftover in list(self._active_files):
                try:
                    if leftover.exists():
                        leftover.unlink()
                finally:
                    self._active_files.discard(leftover)
        finally:
            self._cache.clear()
            self._active_files.clear()


_P9_NOISE_TOKENS: frozenset[str] = frozenset(
    {
        "cart", "p9", "p10", "sci", "dev", "test", "common", "pile", "crumb",
        "dougiefresh", "filtered", "papers", "text", "docs", "documentation",
    }
)
_P9_LEAN_CONTEXT_RE = re.compile(
    r"\blean\s*4\b|\bmathlib4?\b"
    r"|\b(?:theorem|lemma|proof|tactic|mathlib4?|formal|sorry)\b[^\n]{0,80}\blean\b"
    r"|\blean\b[^\n]{0,80}\b(?:proof|tactic|theorem|lemma|mathlib4?|formal|sorry)\b",
    re.IGNORECASE,
)


def _extract_p9_domain_tokens(spec: dict[str, Any]) -> list[str]:
    cid = str(spec.get("id") or "")
    spec_kw = [str(k).strip().lower() for k in (spec.get("keywords") or []) if str(k).strip()]
    id_slug_tokens = [
        tok
        for tok in re.split(r"[-_]+", cid.lower())
        if tok and tok not in _P9_NOISE_TOKENS and not tok.isdigit() and len(tok) >= 2
    ]
    ds_leaf_tokens: list[str] = []
    for ds in spec.get("datasets", []):
        leaf = str(ds).split("/")[-1]
        for tok in re.split(r"[-_.\s]+", leaf.lower()):
            if tok and tok not in _P9_NOISE_TOKENS and not tok.isdigit() and len(tok) >= 2:
                ds_leaf_tokens.append(tok)
    title_tokens = [
        tok
        for tok in re.split(r"[^a-z0-9]+", str(spec.get("title") or "").lower())
        if tok and tok not in _P9_NOISE_TOKENS and not tok.isdigit() and len(tok) >= 2
    ]
    focused = list(dict.fromkeys(spec_kw + id_slug_tokens + ds_leaf_tokens + title_tokens))
    if not focused:
        pid = int(spec.get("pillar_id", 9) or 9)
        focused = list(_CARTRIDGE_PILLAR_KEYWORDS.get(pid, _CARTRIDGE_PILLAR_KEYWORDS[9]))
    return focused


class AutoOrchestratorMiddleware:
    """Pure Python ASGI & request routing middleware over 124 LoRAs + 245+ Cartridges."""

    def __init__(
        self,
        app: Any = None,
        lora_manager: LRUCompositeLoRAManager | None = None,
        cartridge_specs: list[dict[str, Any]] | None = None,
        commercial_only: bool = False,
        datasets_path: str | Path | None = None,
        base_model: str = "Qwen/Qwen3.8-27B",
        lora_min_cosine: float = 0.32,
        cartridge_baseline_floor: float = 0.25,
        cartridge_margin_min: float = 0.15,
        max_active_cartridges: int = 2,
    ) -> None:
        self.app = app
        self.base_model = base_model
        self.lora_min_cosine = float(lora_min_cosine)
        self.cartridge_baseline_floor = float(cartridge_baseline_floor)
        self.cartridge_margin_min = float(cartridge_margin_min)
        self.max_active_cartridges = int(max_active_cartridges)

        ds_path = Path(datasets_path) if datasets_path is not None else _DEFAULT_DATASETS_PATH
        self.lora_manager = (
            lora_manager
            if lora_manager is not None
            else LRUCompositeLoRAManager(datasets_path=ds_path)
        )

        if cartridge_specs is None:
            c_specs = build_245_cartridge_taxonomy(ds_path, commercial_only=commercial_only)
        else:
            c_specs = cartridge_specs

        self._cartridges: dict[str, dict[str, Any]] = {}
        for spec in c_specs:
            cid = str(spec["id"])
            pillar_id = int(spec.get("pillar_id", 0))
            spec_kw = [str(k) for k in (spec.get("keywords") or []) if str(k).strip()]
            ds_tokens = [
                str(ds).replace("_", " ").replace("/", " ")
                for ds in spec.get("datasets", [])
            ]
            domain_tokens: frozenset[str] = frozenset()
            if pillar_id in (9, 10):
                p_tokens = _extract_p9_domain_tokens(spec)
                domain_tokens = frozenset(p_tokens)
                desc = " ".join(p_tokens)
            else:
                pillar_kw = _CARTRIDGE_PILLAR_KEYWORDS.get(pillar_id, [])
                desc = " ".join(
                    [
                        str(spec.get("pillar", "")).replace("_", " "),
                        " ".join(pillar_kw),
                        " ".join(spec_kw),
                        " ".join(ds_tokens),
                    ]
                )
            centroid = _embed_text(desc, dim=1024)
            embeds = self._synthesize_cartridge_embeds(cid, rows=4, hidden_size=16)
            self._cartridges[cid] = {
                "id": cid,
                "spec": dict(spec),
                "centroid": centroid,
                "domain_tokens": domain_tokens,
                "embeds": embeds,
                "dtype": "bfloat16",
            }

        self._apc_prefix_cache: set[str] = set()
        self.request_count = 0

    @staticmethod
    def _synthesize_cartridge_embeds(
        cartridge_id: str, rows: int = 4, hidden_size: int = 16
    ) -> np.ndarray:
        rng = np.random.default_rng(_deterministic_seed(f"cart:{cartridge_id}"))
        f32 = np.ascontiguousarray((0.1 * rng.standard_normal((rows, hidden_size))).astype(np.float32))
        return _float32_to_bf16_uint16(f32)

    @property
    def indexed_cartridge_count(self) -> int:
        return len(self._cartridges)

    def _rank_loras(self, query_text: str) -> list[tuple[str, float]]:
        q_vec = _embed_text(query_text, dim=1024)
        if float(np.linalg.norm(q_vec)) == 0.0:
            return []
        scored: list[tuple[str, float]] = []
        for lid in self.lora_manager.list_lora_ids():
            c_vec = self.lora_manager._host_loras[lid]["centroid"]
            sim = float(np.dot(q_vec, c_vec))
            scored.append((lid, sim))
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored

    def _rank_cartridges(self, query_text: str) -> tuple[list[tuple[str, float]], float]:
        q_vec = _embed_text(query_text, dim=1024)
        if float(np.linalg.norm(q_vec)) == 0.0 or not self._cartridges:
            return [], 0.0
        q_tokens: set[str] = set()
        for raw_tok in _TOKEN_RE.findall(query_text.lower()):
            tok = raw_tok.strip(".,;:()[]{}\"'`")
            if not tok or tok in _STOPWORDS:
                continue
            q_tokens.add(tok)
            if "." in tok or "-" in tok or "_" in tok:
                for part in re.split(r"[._\-]+", tok):
                    if part and part not in _STOPWORDS:
                        q_tokens.add(part)
        lean_formal = _P9_LEAN_CONTEXT_RE.search(query_text) is not None
        if not lean_formal:
            q_tokens.discard("lean")
        scored: list[tuple[str, float]] = []
        for cid, entry in self._cartridges.items():
            sim = float(np.dot(q_vec, entry["centroid"]))
            d_tokens = entry.get("domain_tokens")
            if d_tokens:
                hits = len(q_tokens & d_tokens)
                if hits > 0:
                    sim += min(0.45, 0.30 * hits)
            scored.append((cid, sim))
        scored.sort(key=lambda item: (-item[1], item[0]))
        all_sims = np.array([s for _, s in scored], dtype=np.float64)
        baseline = max(self.cartridge_baseline_floor, float(np.median(all_sims)))
        top_margin = scored[0][1] - baseline
        return [(cid, sim - baseline) for cid, sim in scored], float(top_margin)

    @staticmethod
    def _repair_messages_tool_calls(messages: list[dict[str, Any]]) -> None:
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            tool_calls = msg.get("tool_calls")
            if isinstance(tool_calls, list):
                for tc in tool_calls:
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function")
                    if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
                        fn["arguments"] = repair_tool_call_quotes(fn["arguments"])
                    elif isinstance(tc.get("arguments"), str):
                        tc["arguments"] = repair_tool_call_quotes(tc["arguments"])
            content = msg.get("content")
            if isinstance(content, str) and "<tool_call" in content:
                msg["content"] = _TOOL_CALL_BLOCK_RE.sub(
                    lambda m: repair_tool_call_quotes(m.group(0)), content
                )

    def validate_routed_payload(self, routed_payload: dict[str, Any]) -> None:
        stop = routed_payload.get("stop")
        if isinstance(stop, str):
            stop_list = [stop]
        elif isinstance(stop, list):
            stop_list = [str(s) for s in stop]
        else:
            stop_list = []

        if _TOOL_CALL_STOP not in stop_list:
            raise OrchestratorError(
                f"Missing required tool stop guard '{_TOOL_CALL_STOP}' in routed stop={stop_list!r}."
            )

    def route_chat_request(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise OrchestratorError("Chat completion payload must be a JSON object.")

        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages:
            raise OrchestratorError("Chat completion payload must include a non-empty 'messages' list.")

        if payload.get("disable_stop_guard") is True or payload.get("strip_tool_stop") is True:
            raise OrchestratorError(
                f"Cannot disable mandatory '{_TOOL_CALL_STOP}' stop guard."
            )

        routed = copy.deepcopy(payload)
        self._repair_messages_tool_calls(routed["messages"])

        first_user_idx: int | None = None
        for idx, msg in enumerate(routed["messages"]):
            if isinstance(msg, dict) and msg.get("role") == "user":
                first_user_idx = idx
                break

        if first_user_idx is None:
            raise OrchestratorError("No 'user' role message found for prefix-anchor routing.")

        anchor_content = str(routed["messages"][first_user_idx].get("content", ""))

        # 1. LoRA routing (top-k <= 3 orthogonal LoRAs via LRU Direct-Sum manager)
        lora_scores = self._rank_loras(anchor_content)
        candidate_loras = [lid for lid, sim in lora_scores if sim >= self.lora_min_cosine][:12]
        selected_loras: list[str] = []
        direct_sum_rank = 0
        composite_key = self.base_model

        if candidate_loras:
            selected_loras = self.lora_manager.select_orthogonal_loras(
                candidate_loras, max_k=self.lora_manager.max_k
            )
            if selected_loras:
                comp = self.lora_manager.get_or_compose(selected_loras)
                direct_sum_rank = int(comp["rank"])
                composite_key = str(comp["composite_key"])

        # 2. Cartridge routing (top-M <= 2, margin >= 0.15, injected at messages[first_user_idx])
        cart_margins, top_margin = self._rank_cartridges(anchor_content)
        qualified_carts = [
            cid for cid, margin in cart_margins if margin >= self.cartridge_margin_min
        ][: self.max_active_cartridges]

        selected_cartridges: list[str] = []
        cart_sha256: str | None = None
        apc_hit = False

        if qualified_carts:
            to_compose = [
                (cid, self._cartridges[cid]["embeds"], self._cartridges[cid]["dtype"])
                for cid in qualified_carts
            ]
            composed_embeds, cart_sha256, selected_cartridges = compose_cartridges(to_compose)
            bf16_u16 = (
                composed_embeds
                if composed_embeds.dtype == np.uint16
                else _float32_to_bf16_uint16(composed_embeds)
            )
            embeds_b64 = base64.b64encode(bf16_u16.tobytes()).decode("ascii")
            routed["messages"][first_user_idx]["prompt_embeds"] = {
                "cartridge_ids": selected_cartridges,
                "sha256": cart_sha256,
                "shape": [int(composed_embeds.shape[0]), int(composed_embeds.shape[1])],
                "dtype": "bfloat16",
                "data_b64": embeds_b64,
            }

            prefix_slice = json.dumps(
                routed["messages"][: first_user_idx + 1], sort_keys=True, ensure_ascii=False
            )
            prefix_hash = hashlib.sha256(prefix_slice.encode("utf-8")).hexdigest()
            apc_hit = prefix_hash in self._apc_prefix_cache
            self._apc_prefix_cache.add(prefix_hash)
        else:
            prefix_hash = None

        # 3. Stop guard injection
        existing_stop = routed.get("stop")
        if existing_stop is None:
            stop_list: list[str] = [_TOOL_CALL_STOP]
        elif isinstance(existing_stop, str):
            stop_list = [existing_stop]
            if _TOOL_CALL_STOP not in stop_list:
                stop_list.append(_TOOL_CALL_STOP)
        elif isinstance(existing_stop, list):
            stop_list = [str(s) for s in existing_stop]
            if _TOOL_CALL_STOP not in stop_list:
                stop_list.append(_TOOL_CALL_STOP)
        else:
            raise OrchestratorError(f"Unsupported 'stop' field type: {type(existing_stop).__name__}")
        routed["stop"] = stop_list
        self.validate_routed_payload(routed)

        # 4. Task-adaptive reasoning_effort (never unpatched xhigh)
        req_effort = str(routed.get("reasoning_effort", "")).strip().lower()
        if req_effort in {"none", "low", "medium"}:
            routed["reasoning_effort"] = req_effort
        elif req_effort in {"xhigh", "high"}:
            routed["reasoning_effort"] = "low"
        else:
            routed["reasoning_effort"] = (
                "medium" if (selected_cartridges or len(selected_loras) >= 2) else "low"
            )

        # 5. Anti-loop sampler guard on free chat (temperature=0.0, repetition_penalty=1.0)
        has_tools = bool(routed.get("tools"))
        temp = routed.get("temperature")
        rep_pen = routed.get("repetition_penalty", 1.0)
        if not has_tools and temp == 0.0 and rep_pen == 1.0:
            routed["temperature"] = 0.6
            routed["top_p"] = 0.95
            routed["presence_penalty"] = 0.4

        routed["model"] = composite_key
        routed["orchestrator_meta"] = {
            "original_model": payload.get("model"),
            "selected_loras": selected_loras,
            "direct_sum_rank": direct_sum_rank,
            "selected_cartridges": selected_cartridges,
            "cartridge_margin": round(top_margin, 6),
            "cartridge_sha256": cart_sha256,
            "first_user_idx": first_user_idx,
            "apc_prefix_hash": prefix_hash,
            "apc_hit": apc_hit,
        }
        self.request_count += 1
        return routed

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
            if self.app is not None:
                await self.app(scope, receive, send)
            return

        method = str(scope.get("method", "GET")).upper()
        path = str(scope.get("path", "")).rstrip("/")

        if method == "POST" and path == "/v1/chat/completions":
            raw_body = await self._read_body(receive)
            try:
                payload = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                await self._send_json(
                    send,
                    400,
                    {
                        "error": {
                            "message": "Malformed JSON request body",
                            "type": "invalid_request_error",
                            "code": 400,
                        }
                    },
                )
                return

            if not isinstance(payload, dict):
                await self._send_json(
                    send,
                    400,
                    {
                        "error": {
                            "message": "Request body must be a JSON object",
                            "type": "invalid_request_error",
                            "code": 400,
                        }
                    },
                )
                return

            if payload.get("model") == "auto":
                try:
                    routed_payload = self.route_chat_request(payload)
                except OrchestratorError as exc:
                    await self._send_json(
                        send,
                        400,
                        {
                            "error": {
                                "message": str(exc),
                                "type": "orchestrator_error",
                                "code": 400,
                            }
                        },
                    )
                    return
                forward_bytes = json.dumps(routed_payload, ensure_ascii=False).encode("utf-8")
            else:
                routed_payload = payload
                forward_bytes = raw_body

            if self.app is None:
                await self._send_json(send, 200, routed_payload)
                return

            sent_forward = False

            async def forward_receive() -> dict[str, Any]:
                nonlocal sent_forward
                if not sent_forward:
                    sent_forward = True
                    return {"type": "http.request", "body": forward_bytes, "more_body": False}
                return {"type": "http.disconnect"}

            forwarded_scope = dict(scope)
            headers = [
                (k, v)
                for k, v in scope.get("headers", [])
                if k.lower() != b"content-length"
            ]
            headers.append((b"content-length", str(len(forward_bytes)).encode("ascii")))
            forwarded_scope["headers"] = headers
            await self.app(forwarded_scope, forward_receive, send)
            return

        if self.app is not None:
            await self.app(scope, receive, send)
        else:
            await self._send_json(send, 404, {"error": {"message": "Not found", "code": 404}})


__all__ = [
    "AutoOrchestratorMiddleware",
    "LRUCompositeLoRAManager",
    "OrchestratorError",
    "compose_loras_direct_sum",
]
