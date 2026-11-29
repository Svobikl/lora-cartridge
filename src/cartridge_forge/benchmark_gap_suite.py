"""2026 benchmark gates: Pass^k, 10-bin ECE, terminal panic loop detector, and eval_only SHA-256 quarantine."""

from __future__ import annotations

import difflib
import hashlib
import math
import re
from typing import Any

import numpy as np

from cartridge_forge.trajectory_ir import SwarmPartitionOrBenchmarkError

_WHITESPACE_RE = re.compile(r"\s+")


def compute_pass_pow_k(n: int, c: int, k: int) -> float:
    """Compute exact Pass^k = C(c, k) / C(n, k) reliability over n independent trials."""
    if n <= 0 or k <= 0 or k > n or c < 0 or c > n:
        raise SwarmPartitionOrBenchmarkError(
            f"Invalid Pass^k parameters: n={n}, c={c}, k={k} (require n >= k >= 1 and 0 <= c <= n)."
        )
    if c < k:
        return 0.0
    return float(math.comb(c, k) / math.comb(n, k))


def compute_ece_10bin(
    confidences: np.ndarray,
    accuracies: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute exact Expected Calibration Error across uniform [0, 1] bins."""
    if n_bins < 1:
        raise SwarmPartitionOrBenchmarkError(f"n_bins must be >= 1, got {n_bins}.")

    conf = np.asarray(confidences, dtype=np.float64)
    acc = np.asarray(accuracies, dtype=np.float64)

    if conf.ndim != 1 or acc.ndim != 1 or conf.size == 0 or conf.size != acc.size:
        raise SwarmPartitionOrBenchmarkError(
            "confidences and accuracies must be non-empty 1D arrays of equal length."
        )
    if not (np.all(np.isfinite(conf)) and np.all(np.isfinite(acc))):
        raise SwarmPartitionOrBenchmarkError("confidences and accuracies must be finite.")
    if np.any((conf < 0.0) | (conf > 1.0)) or np.any((acc < 0.0) | (acc > 1.0)):
        raise SwarmPartitionOrBenchmarkError("confidences and accuracies must lie in [0.0, 1.0].")

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    n_samples = float(conf.size)
    ece = 0.0

    for idx in range(n_bins):
        low = bin_edges[idx]
        high = bin_edges[idx + 1]
        if idx == 0:
            mask = (conf >= low) & (conf <= high)
        else:
            mask = (conf > low) & (conf <= high)

        count = int(np.count_nonzero(mask))
        if count > 0:
            bin_acc = float(np.mean(acc[mask]))
            bin_conf = float(np.mean(conf[mask]))
            ece += (count / n_samples) * abs(bin_acc - bin_conf)

    return float(ece)


def _normalize_shell_command(cmd: str) -> str:
    return _WHITESPACE_RE.sub(" ", cmd.strip())


def _is_near_identical_command(a: str, b: str, similarity_threshold: float = 0.92) -> bool:
    if a == b:
        return True
    if not a or not b:
        return False
    return difflib.SequenceMatcher(None, a, b).ratio() >= similarity_threshold


def detect_terminal_panic_loop(commands: list[str], threshold: int = 3) -> dict[str, Any]:
    """Detect consecutive identical or near-identical shell command streaks >= threshold."""
    if threshold < 2:
        raise SwarmPartitionOrBenchmarkError(f"Loop threshold must be >= 2, got {threshold}.")

    if not commands:
        return {
            "loop_detected": False,
            "max_streak": 0,
            "threshold": threshold,
            "repeated_command": None,
            "streak_start_index": None,
            "streaks": [],
        }

    norm_cmds = [_normalize_shell_command(c) for c in commands]
    streaks: list[dict[str, Any]] = []

    current_anchor = norm_cmds[0]
    current_start = 0
    current_len = 1
    max_streak = 1
    best_cmd: str | None = current_anchor
    best_start: int | None = 0

    for idx in range(1, len(norm_cmds)):
        cmd = norm_cmds[idx]
        if _is_near_identical_command(current_anchor, cmd):
            current_len += 1
        else:
            if current_len >= threshold:
                streaks.append(
                    {"command": current_anchor, "length": current_len, "start_index": current_start}
                )
            current_anchor = cmd
            current_start = idx
            current_len = 1

        if current_len > max_streak:
            max_streak = current_len
            best_cmd = current_anchor
            best_start = current_start

    if current_len >= threshold:
        streaks.append(
            {"command": current_anchor, "length": current_len, "start_index": current_start}
        )

    loop_detected = max_streak >= threshold
    return {
        "loop_detected": loop_detected,
        "max_streak": max_streak,
        "threshold": threshold,
        "repeated_command": best_cmd if loop_detected else None,
        "streak_start_index": best_start if loop_detected else None,
        "streaks": streaks,
    }


def hash_eval_text(text: str, normalize: bool = True) -> str:
    """Compute SHA-256 hex digest of eval text (whitespace/case-normalized by default)."""
    payload = _WHITESPACE_RE.sub(" ", text.strip().lower()) if normalize else text
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def scan_eval_contamination(train_texts: list[str], eval_hashes: set[str]) -> dict[str, Any]:
    """Scan training texts against held-out eval_only SHA-256 hashes (MMLU-Pro / frames-benchmark)."""
    normalized_eval_hashes = {h.strip().lower() for h in eval_hashes if h}
    matched: list[dict[str, Any]] = []

    for idx, text in enumerate(train_texts):
        norm_hash = hash_eval_text(text, normalize=True)
        raw_hash = hash_eval_text(text, normalize=False)
        if norm_hash in normalized_eval_hashes:
            matched.append({"index": idx, "sha256": norm_hash, "mode": "normalized"})
        elif raw_hash in normalized_eval_hashes:
            matched.append({"index": idx, "sha256": raw_hash, "mode": "raw"})

    if matched:
        raise SwarmPartitionOrBenchmarkError(
            f"Eval contamination detected: {len(matched)} training text(s) matched quarantined eval_only hashes."
        )

    return {
        "contaminated": False,
        "scanned_count": len(train_texts),
        "eval_hash_count": len(normalized_eval_hashes),
        "matched_hashes": [],
    }


__all__ = [
    "SwarmPartitionOrBenchmarkError",
    "compute_ece_10bin",
    "compute_pass_pow_k",
    "detect_terminal_panic_loop",
    "hash_eval_text",
    "scan_eval_contamination",
]
