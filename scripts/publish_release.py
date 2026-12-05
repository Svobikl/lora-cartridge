"""Deterministic HuggingFace & GitHub Release Packager with Strict NC Isolation (AD-11 / M4 / M6)."""

from __future__ import annotations

import argparse
import copy
import getpass
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from cartridge_forge.kvtc_codec import decompress_kv_state
from cartridge_forge.swarm_gateway import HOTPOOL_LORA_IDS, SwarmGateway

_NC_INDICATORS = (
    "cc-by-nc",
    "by-nc",
    "non-commercial",
    "noncommercial",
    "personal_homelab_cartridge_only",
    "personal_homelab",
    "homelab_nc",
)
_ABS_DRIVE_OR_UNIX_RE = re.compile(r"(?<![A-Za-z0-9])(?:[A-Za-z]:[/\\]|(?<![:/])/(?:opt|home|mnt|Users)/)")
_RFC1918_RE = re.compile(
    r"\b(?:192\.168\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[0-1])\.\d{1,3}\.\d{1,3})\b"
)


def is_nc_entry(entry: dict[str, Any], meta: dict[str, Any] | None = None) -> bool:
    """Return True if an entry or its metadata carries an NC / personal_homelab_cartridge_only restriction."""
    fields: list[Any] = []
    for src in (entry, meta or {}):
        if not isinstance(src, dict):
            continue
        for key in ("scope", "license", "licenses", "source_license", "dataset_license"):
            val = src.get(key)
            if val is not None:
                fields.append(val)

    text_parts: list[str] = []
    for f in fields:
        if isinstance(f, list):
            text_parts.extend(str(x).lower() for x in f)
        else:
            text_parts.append(str(f).lower())
    combined = " ".join(text_parts)
    return any(tok in combined for tok in _NC_INDICATORS)


def _rewrite_rel_posix(raw_path: str, prefix: str) -> str:
    norm = str(raw_path).replace("\\", "/").strip()
    if not norm:
        return norm
    name = PurePosixPath(norm).name
    if not name:
        raise ValueError(f"Cannot extract filename from path: {raw_path!r}")
    return f"{prefix.strip('/')}/{name}"


def _resolve_file_in_swarm(swarm_dir: Path, raw_path: str | None, fallback_subdirs: tuple[str, ...]) -> Path:
    if raw_path:
        norm = str(raw_path).replace("\\", "/").strip()
        p = Path(norm)
        if p.is_file():
            return p
        rel_cand = swarm_dir / norm.lstrip("/")
        if rel_cand.is_file():
            return rel_cand
        fname = PurePosixPath(norm).name
    else:
        fname = ""

    if fname:
        for sub in fallback_subdirs:
            cand = swarm_dir / sub / fname
            if cand.is_file():
                return cand

    raise FileNotFoundError(
        f"Artifact not found in swarm_dir='{swarm_dir.as_posix()}' for raw_path={raw_path!r} "
        f"(checked {fallback_subdirs})."
    )


def _assert_clean_public_index(clean_obj: dict[str, Any], serialized: str, label: str) -> None:
    def _check_paths(node: Any) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                if k in {
                    "qwen_gguf",
                    "qwen4_gguf",
                    "inkling_gguf",
                    "dspark_gguf",
                    "qwen35_path",
                    "qwen4_35b_a3b_path",
                    "inkling2_path",
                    "output_path",
                    "kvtc_path",
                    "codec_path",
                    "meta_path",
                } and isinstance(v, str):
                    if _ABS_DRIVE_OR_UNIX_RE.search(v) or v.startswith("/"):
                        raise ValueError(f"Absolute path leaked in key '{k}' of {label}: {v!r}")
                elif k == "qwen4_gguf_shards" and isinstance(v, list):
                    for sv in v:
                        if isinstance(sv, str) and (_ABS_DRIVE_OR_UNIX_RE.search(sv) or sv.startswith("/")):
                            raise ValueError(f"Absolute path leaked in qwen4_gguf_shards: {sv!r}")
                elif k == "super_mini_adapters" and isinstance(v, dict):
                    for sk, sv in v.items():
                        if isinstance(sv, str) and (_ABS_DRIVE_OR_UNIX_RE.search(sv) or sv.startswith("/")):
                            raise ValueError(f"Absolute path leaked in super_mini_adapters.{sk}: {sv!r}")
                else:
                    _check_paths(v)
        elif isinstance(node, list):
            for item in node:
                _check_paths(item)

    _check_paths(clean_obj)
    win_u_fwd = "C:/" + "Users/"
    win_u_bwd = "C:\\" + "Users\\"
    for machine_marker in ("/opt/cartridge-forge", "/opt/models", "Workspace/LLM", win_u_fwd, win_u_bwd):
        if machine_marker in serialized:
            raise ValueError(f"Machine-local path '{machine_marker}' leaked into {label}.")
    if _RFC1918_RE.search(serialized):
        raise ValueError(f"RFC1918 IP address leaked into {label}.")
    forbidden_users = {"Svob\u00edk"}
    try:
        u = getpass.getuser()
        if u and len(u) >= 3:
            forbidden_users.add(u)
    except Exception:
        pass
    for tok in forbidden_users:
        if tok in serialized:
            raise ValueError(f"Private username leaked into {label}.")


def sanitize_swarm_index(raw_index: dict[str, Any]) -> dict[str, Any]:
    """Rewrite all paths in swarm_index.json to clean relative POSIX paths with zero leaks."""
    clean = copy.deepcopy(raw_index)

    if isinstance(clean.get("qwen_gguf"), str) and clean["qwen_gguf"]:
        clean["qwen_gguf"] = _rewrite_rel_posix(clean["qwen_gguf"], "models/qwen3.8-27b")
    if isinstance(clean.get("qwen4_gguf"), str) and clean["qwen4_gguf"]:
        clean["qwen4_gguf"] = _rewrite_rel_posix(clean["qwen4_gguf"], "models/qwen4-35b-a3b")
    if isinstance(clean.get("qwen4_gguf_shards"), list):
        clean["qwen4_gguf_shards"] = [
            _rewrite_rel_posix(s, "models/qwen4-35b-a3b") if isinstance(s, str) and s else s
            for s in clean["qwen4_gguf_shards"]
        ]
    if isinstance(clean.get("inkling_gguf"), str) and clean["inkling_gguf"]:
        clean["inkling_gguf"] = _rewrite_rel_posix(clean["inkling_gguf"], "models/inkling-2-mini")
    if isinstance(clean.get("dspark_gguf"), str) and clean["dspark_gguf"]:
        clean["dspark_gguf"] = _rewrite_rel_posix(clean["dspark_gguf"], "models/inkling-2-mini")

    sm = clean.get("super_mini_adapters")
    if isinstance(sm, dict):
        for k, v in list(sm.items()):
            if isinstance(v, str) and v:
                sm[k] = _rewrite_rel_posix(v, "super_mini_adapters")
    elif isinstance(sm, list):
        clean["super_mini_adapters"] = [
            _rewrite_rel_posix(v, "super_mini_adapters") if isinstance(v, str) and v else v
            for v in sm
        ]

    for entry in clean.get("loras", []):
        if not isinstance(entry, dict):
            continue
        if isinstance(entry.get("qwen35_path"), str) and entry["qwen35_path"]:
            entry["qwen35_path"] = _rewrite_rel_posix(entry["qwen35_path"], "loras_qwen35")
        if isinstance(entry.get("qwen35"), dict) and isinstance(entry["qwen35"].get("output_path"), str):
            entry["qwen35"]["output_path"] = _rewrite_rel_posix(
                entry["qwen35"]["output_path"], "loras_qwen35"
            )
        if isinstance(entry.get("qwen4_35b_a3b_path"), str) and entry["qwen4_35b_a3b_path"]:
            entry["qwen4_35b_a3b_path"] = _rewrite_rel_posix(
                entry["qwen4_35b_a3b_path"], "loras_qwen4_35b_a3b"
            )
        if isinstance(entry.get("qwen4_35b_a3b"), dict) and isinstance(entry["qwen4_35b_a3b"].get("output_path"), str):
            entry["qwen4_35b_a3b"]["output_path"] = _rewrite_rel_posix(
                entry["qwen4_35b_a3b"]["output_path"], "loras_qwen4_35b_a3b"
            )
        if isinstance(entry.get("inkling2_path"), str) and entry["inkling2_path"]:
            entry["inkling2_path"] = _rewrite_rel_posix(entry["inkling2_path"], "loras_inkling2")
        if isinstance(entry.get("inkling2"), dict) and isinstance(entry["inkling2"].get("output_path"), str):
            entry["inkling2"]["output_path"] = _rewrite_rel_posix(
                entry["inkling2"]["output_path"], "loras_inkling2"
            )

    for c_entry in clean.get("cartridges", []):
        if not isinstance(c_entry, dict):
            continue
        for key in ("kvtc_path", "codec_path", "meta_path"):
            val = c_entry.get(key)
            if isinstance(val, str) and val:
                c_entry[key] = _rewrite_rel_posix(val, "cartridges")
        if isinstance(c_entry.get("anchor_summary"), str):
            c_entry["anchor_summary"] = _RFC1918_RE.sub("<lan-ip>", c_entry["anchor_summary"])

    serialized = json.dumps(clean, indent=2, ensure_ascii=False)
    _assert_clean_public_index(clean, serialized, "swarm_index.json")
    return clean


def _write_deterministic_tar_gz(out_path: Path, files: list[tuple[Path, str]]) -> Path:
    """Create a byte-deterministic .tar.gz archive (mtime=0, sorted archive paths)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    seen_arc: set[str] = set()
    ordered: list[tuple[Path, str]] = []
    for src_path, arc_name in sorted(files, key=lambda pair: pair[1]):
        norm_arc = PurePosixPath(arc_name.replace("\\", "/")).as_posix().lstrip("/")
        if not norm_arc or norm_arc.startswith("/") or ".." in PurePosixPath(norm_arc).parts:
            raise ValueError(f"Unsafe archive member path: {arc_name!r}")
        if norm_arc in seen_arc:
            continue
        seen_arc.add(norm_arc)
        if not src_path.is_file():
            raise FileNotFoundError(f"Missing source file for archive '{out_path.name}': {src_path.as_posix()}")
        ordered.append((src_path, norm_arc))

    with gzip.GzipFile(filename=out_path, mode="wb", mtime=0, compresslevel=6) as gz:
        with tarfile.open(fileobj=gz, mode="w") as tf:
            for src_path, arc_name in ordered:
                data = src_path.read_bytes()
                info = tarfile.TarInfo(name=arc_name)
                info.size = len(data)
                info.mtime = 0
                info.mode = 0o644
                info.uid = 0
                info.gid = 0
                info.uname = ""
                info.gname = ""
                tf.addfile(info, fileobj=_BytesReader(data))
    return out_path


class _BytesReader:
    def __init__(self, payload: bytes) -> None:
        self._buf = memoryview(payload)
        self._pos = 0

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            out = bytes(self._buf[self._pos :])
            self._pos = len(self._buf)
            return out
        out = bytes(self._buf[self._pos : self._pos + n])
        self._pos += len(out)
        return out


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def validate_commercial_archive_no_nc(
    commercial_tar: Path,
    cartridge_entries: list[dict[str, Any]],
) -> None:
    """Verify commercial cartridge archive contains ZERO personal_homelab_cartridge_only / CC-BY-NC data."""
    nc_ids = {
        str(c["id"])
        for c in cartridge_entries
        if isinstance(c, dict) and c.get("id") and is_nc_entry(c)
    }
    with tarfile.open(commercial_tar, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            stem = PurePosixPath(member.name).name.split(".", 1)[0]
            if stem in nc_ids or any(tok in member.name.lower() for tok in ("homelab-nc", "homelab_nc", "cc-by-nc")):
                raise ValueError(
                    f"NC contamination detected in commercial archive '{commercial_tar.name}': {member.name}"
                )
            if member.name.endswith(".meta.json"):
                fh = tf.extractfile(member)
                if fh is not None:
                    meta_obj = json.loads(fh.read().decode("utf-8"))
                    if is_nc_entry(meta_obj):
                        raise ValueError(
                            f"NC contamination (personal_homelab_cartridge_only / cc-by-nc) in {member.name}"
                        )


def _validate_homelab_archive_only_nc(
    homelab_tar: Path,
    cartridge_entries: list[dict[str, Any]],
) -> None:
    comm_ids = {
        str(c["id"])
        for c in cartridge_entries
        if isinstance(c, dict) and c.get("id") and not is_nc_entry(c)
    }
    with tarfile.open(homelab_tar, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            stem = PurePosixPath(member.name).name.split(".", 1)[0]
            if stem in comm_ids:
                raise ValueError(
                    f"Non-NC commercial cartridge leaked into homelab NC archive '{homelab_tar.name}': {member.name}"
                )
            if member.name.endswith(".meta.json"):
                fh = tf.extractfile(member)
                if fh is not None:
                    meta_obj = json.loads(fh.read().decode("utf-8"))
                    if not is_nc_entry(meta_obj):
                        raise ValueError(
                            f"Non-NC cartridge found inside homelab NC archive: {member.name}"
                        )


DELTA_LORA_IDS = (
    "lora-terminal-ultraterminals-agent",
    "lora-sci-terminal-agent",
    "lora-sci-algo-vectorize",
    "lora-sci-stem-reasoning",
    "lora-sci-lean4-formal",
    "lora-sci-bio-chem",
    "lora-code-polyglot-systems",
    "lora-code-polyglot-web-jvm",
    "lora-code-concise-diff-apply",
    "lora-code-python-multihunk",
)

_SUPER_MINI_BY_ARCH: dict[str, str] = {
    "qwen35": "lora-super-mini-qwen35.gguf",
    "inkling2": "lora-super-mini-inkling2.gguf",
    "qwen4_35b_a3b": "lora-super-mini-qwen4-35b-a3b.gguf",
}


def _find_super_mini_files(
    swarm_dir: Path,
    *,
    variant: str | None = None,
    active_arches: list[str] | None = None,
) -> list[tuple[Path, str]]:
    if active_arches is None:
        expected = ["lora-super-mini-qwen35.gguf", "lora-super-mini-inkling2.gguf"]
    else:
        expected = [_SUPER_MINI_BY_ARCH[a] for a in active_arches if a in _SUPER_MINI_BY_ARCH]
    if not expected:
        raise FileNotFoundError("No Super-Mini-Adapter architectures found to package.")
    files: list[tuple[Path, str]] = []
    for fname in expected:
        candidates: list[Path] = []
        if variant is not None:
            candidates.append(swarm_dir / "super_mini_adapters" / variant / fname)
            candidates.append(swarm_dir / "super_mini" / variant / fname)
        candidates.extend(
            [
                swarm_dir / "super_mini_adapters" / fname,
                swarm_dir / "super_mini" / fname,
            ]
        )
        found = next((c for c in candidates if c.is_file()), None)
        if found is None:
            raise FileNotFoundError(
                f"Missing required Super-Mini-Adapter '{fname}' under super_mini_adapters/ or super_mini/."
            )
        files.append((found, f"super_mini_adapters/{fname}"))
    return files


def _find_jinja_template(swarm_dir: Path, *, required: bool = True) -> Path | None:
    candidates = [
        swarm_dir / "inkling_cured.jinja",
        swarm_dir / "models" / "inkling-2-mini" / "inkling_cured.jinja",
        REPO_ROOT / "artifacts" / "ab_benchmarks" / "inkling_cured.jinja",
    ]
    found = next((c for c in candidates if c.is_file()), None)
    if found is None and required:
        raise FileNotFoundError("Missing inkling_cured.jinja in swarm_dir or artifacts/ab_benchmarks/.")
    return found


def _verify_cartridge_kvtc_for_release(
    c_entry: dict[str, Any],
    meta_obj: dict[str, Any],
    kvtc_path: Path,
    codec_path: Path,
    *,
    strict_kvtc: bool,
) -> None:
    cid = str(c_entry.get("id") or meta_obj.get("cartridge_id") or kvtc_path.stem)
    raw_ratio = meta_obj.get("compression_ratio", c_entry.get("compression_ratio"))
    raw_cos = meta_obj.get("cosine_similarity", c_entry.get("cosine_similarity"))

    if raw_ratio is not None:
        ratio_val = float(raw_ratio)
        if ratio_val < 16.0:
            raise ValueError(
                f"Cartridge '{cid}' KVTC compression_ratio={ratio_val:.2f}x violates >= 16.0x gate."
            )
    if raw_cos is not None:
        cos_val = float(raw_cos)
        if cos_val < 0.995:
            raise ValueError(
                f"Cartridge '{cid}' KVTC cosine_similarity={cos_val:.5f} violates >= 0.995 gate."
            )

    if strict_kvtc:
        if raw_ratio is None or raw_cos is None:
            raise ValueError(
                f"Cartridge '{cid}' missing compression_ratio/cosine_similarity metadata for release verification."
            )
        kvtc_bytes = kvtc_path.read_bytes()
        codec_obj = SwarmGateway._load_codec_npz(codec_path)
        recon = decompress_kv_state(kvtc_bytes, codec_obj)
        if not np.all(np.isfinite(recon)):
            raise ValueError(f"Cartridge '{cid}' KVTC decompression produced non-finite values.")
        actual_ratio = float(recon.nbytes) / float(len(kvtc_bytes)) if kvtc_bytes else 0.0
        if actual_ratio < 16.0:
            raise ValueError(
                f"Cartridge '{cid}' actual KVTC ratio={actual_ratio:.2f}x violates >= 16.0x gate."
            )


def _sanitize_receipt(obj: Any, repo_root: Path) -> Any:
    root_posix = repo_root.resolve().as_posix().rstrip("/")
    if isinstance(obj, dict):
        return {k: _sanitize_receipt(v, repo_root) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_receipt(v, repo_root) for v in obj]
    if isinstance(obj, Path):
        obj = obj.as_posix()
    if isinstance(obj, str):
        out = obj.replace("\\", "/")
        out = out.replace(root_posix + "/", "").replace(root_posix, ".")
        if _ABS_DRIVE_OR_UNIX_RE.match(out):
            return Path(out).name
        out = _RFC1918_RE.sub("<redacted-ip>", out)
        return out
    return obj


def _resolve_default_swarm_dir(swarm_dir: str | Path) -> Path:
    p = Path(swarm_dir)
    if p != Path("artifacts/swarm") or p.exists():
        return p.resolve()
    default_dir = REPO_ROOT / "artifacts" / "swarm"
    if (default_dir / "swarm_index.json").is_file():
        return default_dir
    artifacts_root = REPO_ROOT / "artifacts"
    if artifacts_root.is_dir():
        for cand in sorted(artifacts_root.glob("*_swarm")):
            if cand.is_dir() and (cand / "swarm_index.json").is_file():
                return cand
    return p.resolve()


def run_publish_release(
    *,
    swarm_dir: str | Path = Path("artifacts/swarm"),
    stage_dir: str | Path = Path("artifacts/hf_stage"),
    receipt_out: str | Path = Path("artifacts/receipts/hf_github_release_receipt.json"),
    hf_repo_id: str = "Svobikl/lora-cartridge",
    dry_run: bool = False,
    push_hf: bool = False,
    push_github: bool = False,
    strict_counts: bool = True,
    variant: str | None = None,
) -> dict[str, Any]:
    """Validate NC split, sanitize swarm_index.json, build deterministic HF tarballs, and optionally push."""
    if variant is not None and variant not in ("baseline", "full"):
        raise ValueError(f"Unsupported --variant {variant!r}; expected 'baseline' or 'full'.")

    s_dir = _resolve_default_swarm_dir(swarm_dir)
    st_dir = Path(stage_dir).resolve()
    eff_stage_dir = (
        st_dir if (variant is None or st_dir.name == variant) else (st_dir / variant)
    )
    r_out = Path(receipt_out)

    index_path = s_dir / "swarm_index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"swarm_index.json not found at {index_path.as_posix()}")

    raw_index = json.loads(index_path.read_text(encoding="utf-8"))
    lora_entries = list(raw_index.get("loras") or [])
    cart_entries = list(raw_index.get("cartridges") or [])

    if variant == "baseline":
        delta_set = set(DELTA_LORA_IDS)
        lora_entries = [e for e in lora_entries if str(e.get("id", "")) not in delta_set]
        cart_entries = [
            c
            for c in cart_entries
            if int(c.get("pillar_id", 0)) not in (9, 10)
            and not str(c.get("id", "")).startswith(("cart-p9-sci-", "cart-p10-dev-"))
        ]

    # 1. Verify ZERO NC contamination in any LoRA entry
    for entry in lora_entries:
        if is_nc_entry(entry):
            raise ValueError(
                f"NC license/scope prohibited in LoRA entry '{entry.get('id', '<unknown>')}': "
                f"license={entry.get('license')!r}, scope={entry.get('scope')!r}"
            )
        lid_low = str(entry.get("id", "")).lower()
        if any(tok in lid_low for tok in ("homelab-nc", "homelab_nc", "cc-by-nc")):
            raise ValueError(f"NC token prohibited in LoRA id '{entry.get('id')}'.")

    # 2. Partition cartridges into commercial vs personal_homelab_cartridge_only (NC)
    commercial_carts: list[dict[str, Any]] = []
    homelab_nc_carts: list[dict[str, Any]] = []
    comm_files: list[tuple[Path, str]] = []
    nc_files: list[tuple[Path, str]] = []

    for c_entry in cart_entries:
        meta_path = _resolve_file_in_swarm(s_dir, c_entry.get("meta_path"), ("cartridges",))
        kvtc_path = _resolve_file_in_swarm(s_dir, c_entry.get("kvtc_path"), ("cartridges",))
        codec_path = _resolve_file_in_swarm(s_dir, c_entry.get("codec_path"), ("cartridges",))
        meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
        changed_meta = False
        if isinstance(meta_obj.get("kvtc_path"), str) and _ABS_DRIVE_OR_UNIX_RE.search(meta_obj["kvtc_path"]):
            meta_obj["kvtc_path"] = f"cartridges/{kvtc_path.name}"
            changed_meta = True
        if isinstance(meta_obj.get("codec_path"), str) and _ABS_DRIVE_OR_UNIX_RE.search(meta_obj["codec_path"]):
            meta_obj["codec_path"] = f"cartridges/{codec_path.name}"
            changed_meta = True
        raw_meta_txt = json.dumps(meta_obj, ensure_ascii=False)
        if _RFC1918_RE.search(raw_meta_txt):
            meta_obj = json.loads(_RFC1918_RE.sub("<lan-ip>", raw_meta_txt))
            changed_meta = True
        if changed_meta:
            meta_path.write_text(json.dumps(meta_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        _verify_cartridge_kvtc_for_release(
            c_entry,
            meta_obj,
            kvtc_path,
            codec_path,
            strict_kvtc=(variant is not None),
        )

        is_nc = is_nc_entry(c_entry, meta_obj)
        bundle_triple = [
            (kvtc_path, f"cartridges/{kvtc_path.name}"),
            (codec_path, f"cartridges/{codec_path.name}"),
            (meta_path, f"cartridges/{meta_path.name}"),
        ]
        if is_nc:
            homelab_nc_carts.append(c_entry)
            nc_files.extend(bundle_triple)
        else:
            commercial_carts.append(c_entry)
            comm_files.extend(bundle_triple)

    # 3. Collect Qwen3.5, Inkling2, & Qwen4-35B-A3B LoRAs, Hot-Pool LoRAs, and Super-Mini-Adapters
    qwen_lora_files: list[tuple[Path, str]] = []
    inkling_lora_files: list[tuple[Path, str]] = []
    qwen4_lora_files: list[tuple[Path, str]] = []
    hotpool_files: list[tuple[Path, str]] = []
    hotpool_set = set(HOTPOOL_LORA_IDS)

    for entry in lora_entries:
        lid = str(entry.get("id", ""))
        if entry.get("qwen35_path"):
            qp = _resolve_file_in_swarm(s_dir, entry.get("qwen35_path"), ("loras_qwen35",))
            qwen_lora_files.append((qp, f"loras_qwen35/{qp.name}"))
            if lid in hotpool_set:
                hotpool_files.append((qp, f"loras_qwen35/{qp.name}"))
        if entry.get("inkling2_path"):
            ip = _resolve_file_in_swarm(s_dir, entry.get("inkling2_path"), ("loras_inkling2",))
            inkling_lora_files.append((ip, f"loras_inkling2/{ip.name}"))
            if lid in hotpool_set:
                hotpool_files.append((ip, f"loras_inkling2/{ip.name}"))
        q4_raw = entry.get("qwen4_35b_a3b_path") or (
            entry.get("qwen4_35b_a3b", {}).get("output_path")
            if isinstance(entry.get("qwen4_35b_a3b"), dict)
            else None
        )
        if q4_raw:
            q4p = _resolve_file_in_swarm(s_dir, str(q4_raw), ("loras_qwen4_35b_a3b",))
            qwen4_lora_files.append((q4p, f"loras_qwen4_35b_a3b/{q4p.name}"))
            if lid in hotpool_set:
                hotpool_files.append((q4p, f"loras_qwen4_35b_a3b/{q4p.name}"))

    if not hotpool_files:
        hotpool_files.extend(qwen_lora_files[: len(HOTPOOL_LORA_IDS)])
        hotpool_files.extend(inkling_lora_files[: len(HOTPOOL_LORA_IDS)])
        hotpool_files.extend(qwen4_lora_files[: len(HOTPOOL_LORA_IDS)])

    # Ensure UltraTerminals & Science hotpool LoRAs are included in hotpool_loras.tar.gz whenever present on disk
    hotpool_arc_seen = {arc for _, arc in hotpool_files}
    allowed_hotpool_ids = (
        [lid for lid in HOTPOOL_LORA_IDS if lid not in set(DELTA_LORA_IDS)]
        if variant == "baseline"
        else list(HOTPOOL_LORA_IDS)
    )
    active_subdirs: list[str] = []
    if qwen_lora_files or variant is None:
        active_subdirs.append("loras_qwen35")
    if inkling_lora_files or variant is None:
        active_subdirs.append("loras_inkling2")
    if qwen4_lora_files:
        active_subdirs.append("loras_qwen4_35b_a3b")

    for lid in allowed_hotpool_ids:
        for subdir in active_subdirs:
            hp_disk = s_dir / subdir / f"{lid}.gguf"
            hp_arc = f"{subdir}/{hp_disk.name}"
            if hp_disk.is_file() and hp_arc not in hotpool_arc_seen:
                hotpool_files.append((hp_disk, hp_arc))
                hotpool_arc_seen.add(hp_arc)

    if variant is not None:
        active_arches: list[str] | None = []
        if qwen_lora_files:
            active_arches.append("qwen35")
        if inkling_lora_files:
            active_arches.append("inkling2")
        if qwen4_lora_files:
            active_arches.append("qwen4_35b_a3b")
    else:
        active_arches = None
        if qwen4_lora_files and not qwen_lora_files and not inkling_lora_files:
            active_arches = ["qwen4_35b_a3b"]

    super_mini_files = _find_super_mini_files(
        s_dir, variant=variant, active_arches=active_arches
    )
    jinja_src = _find_jinja_template(
        s_dir, required=(variant is None or len(inkling_lora_files) > 0)
    )
    card_src = REPO_ROOT / "hf_dataset_card" / "README.md"
    if not card_src.is_file():
        raise FileNotFoundError(f"HF dataset card missing at {card_src.as_posix()}")
    svg_sources = [
        ("how-lora-cartridge-works.svg", REPO_ROOT / "assets" / "how-lora-cartridge-works.svg"),
        ("benchmark-results.svg", REPO_ROOT / "assets" / "benchmark-results.svg"),
    ]
    for svg_name, svg_src in svg_sources:
        if not svg_src.is_file():
            raise FileNotFoundError(f"Release SVG asset missing at {svg_src.as_posix()}")

    counts = {
        "commercial_cartridges": len(commercial_carts),
        "homelab_nc_cartridges": len(homelab_nc_carts),
        "qwen35_loras": len(qwen_lora_files),
        "inkling2_loras": len(inkling_lora_files),
        "qwen4_35b_a3b_loras": len(qwen4_lora_files),
        "super_mini_adapters": len(super_mini_files),
        "cc_by_nc_in_loras": 0,
        "cc_by_nc_in_commercial_cartridges": 0,
    }

    if strict_counts:
        if counts["cc_by_nc_in_loras"] != 0:
            raise ValueError("NC license/scope prohibited in LoRA entries.")
        if variant == "baseline":
            if counts["commercial_cartridges"] != 245:
                raise ValueError(f"baseline requires 245 commercial cartridges, got {counts['commercial_cartridges']}.")
            if counts["homelab_nc_cartridges"] != 15:
                raise ValueError(f"baseline requires 15 homelab NC cartridges, got {counts['homelab_nc_cartridges']}.")
            present_arch_counts = [
                c for c in (counts["qwen35_loras"], counts["inkling2_loras"], counts["qwen4_35b_a3b_loras"]) if c > 0
            ]
            if not present_arch_counts:
                raise ValueError("baseline requires at least one trained LoRA architecture with 124 LoRAs.")
            for c_val in present_arch_counts:
                if c_val != 124:
                    raise ValueError(f"baseline requires 124 LoRAs per active architecture, got {c_val}.")
            if counts["super_mini_adapters"] != len(present_arch_counts):
                raise ValueError(
                    f"baseline requires {len(present_arch_counts)} super_mini_adapters, got {counts['super_mini_adapters']}."
                )
        elif variant == "full":
            if counts["commercial_cartridges"] < 257:
                raise ValueError(f"full requires >= 257 commercial cartridges, got {counts['commercial_cartridges']}.")
            if counts["homelab_nc_cartridges"] != 15:
                raise ValueError(f"full requires 15 homelab NC cartridges, got {counts['homelab_nc_cartridges']}.")
            present_arch_counts = [
                c for c in (counts["qwen35_loras"], counts["inkling2_loras"], counts["qwen4_35b_a3b_loras"]) if c > 0
            ]
            if not present_arch_counts:
                raise ValueError("full requires at least one trained LoRA architecture with >= 130 LoRAs.")
            for c_val in present_arch_counts:
                if c_val < 130:
                    raise ValueError(f"full requires >= 130 LoRAs per active architecture, got {c_val}.")
            if counts["super_mini_adapters"] != len(present_arch_counts):
                raise ValueError(
                    f"full requires {len(present_arch_counts)} super_mini_adapters, got {counts['super_mini_adapters']}."
                )
        else:
            if counts["commercial_cartridges"] < 245:
                raise ValueError(f"Expected >= 245 commercial cartridges, got {counts['commercial_cartridges']}.")
            if counts["homelab_nc_cartridges"] != 15:
                raise ValueError(f"Expected 15 homelab NC cartridges, got {counts['homelab_nc_cartridges']}.")
            if counts["qwen35_loras"] < 124:
                raise ValueError(f"Expected >= 124 qwen35 LoRAs, got {counts['qwen35_loras']}.")
            if counts["inkling2_loras"] < 124:
                raise ValueError(f"Expected >= 124 inkling2 LoRAs, got {counts['inkling2_loras']}.")
            if counts["super_mini_adapters"] != 2:
                raise ValueError(f"Expected 2 super_mini_adapters, got {counts['super_mini_adapters']}.")

    index_for_stage = copy.deepcopy(raw_index)
    if variant is not None:
        index_for_stage["loras"] = lora_entries
        index_for_stage["cartridges"] = cart_entries
    clean_index = sanitize_swarm_index(index_for_stage)

    comm_arch_name = (
        f"cartridges_commercial_{len(commercial_carts)}.tar.gz"
        if variant is not None
        else "cartridges_commercial_245.tar.gz"
    )
    nc_arch_name = (
        f"cartridges_homelab_nc_{len(homelab_nc_carts)}.tar.gz"
        if variant is not None
        else "cartridges_homelab_nc_15.tar.gz"
    )
    archive_specs: dict[str, list[tuple[Path, str]]] = {
        "super_mini_adapters.tar.gz": super_mini_files,
        "hotpool_loras.tar.gz": hotpool_files,
        comm_arch_name: comm_files,
        nc_arch_name: nc_files,
    }
    if variant is not None:
        if qwen_lora_files:
            archive_specs[f"loras_qwen35_{len(qwen_lora_files)}.tar.gz"] = qwen_lora_files
        if inkling_lora_files:
            archive_specs[f"loras_inkling2_{len(inkling_lora_files)}.tar.gz"] = inkling_lora_files
        if qwen4_lora_files:
            archive_specs[f"loras_qwen4_35b_a3b_{len(qwen4_lora_files)}.tar.gz"] = qwen4_lora_files
    else:
        archive_specs["loras_qwen35_124.tar.gz"] = qwen_lora_files
        archive_specs["loras_inkling2_124.tar.gz"] = inkling_lora_files
        if qwen4_lora_files:
            archive_specs[f"loras_qwen4_35b_a3b_{len(qwen4_lora_files)}.tar.gz"] = qwen4_lora_files

    planned_extra_files = ["swarm_index.json"]
    if jinja_src is not None:
        planned_extra_files.append("inkling_cured.jinja")
    planned_extra_files.extend(["README.md", "how-lora-cartridge-works.svg", "benchmark-results.svg"])

    if dry_run:
        receipt = _sanitize_receipt(
            {
                "schema_version": "5.2.0",
                "status": "DRY_RUN",
                "variant": variant,
                "stage_dir": eff_stage_dir,
                "hf_repo_id": hf_repo_id,
                "counts": counts,
                "planned_archives": list(archive_specs.keys()),
                "planned_files": planned_extra_files,
            },
            REPO_ROOT,
        )
        return receipt

    eff_stage_dir.mkdir(parents=True, exist_ok=True)
    staged_files: dict[str, dict[str, Any]] = {}
    for arch_name, file_pairs in archive_specs.items():
        arch_path = _write_deterministic_tar_gz(eff_stage_dir / arch_name, file_pairs)
        staged_files[arch_name] = {
            "bytes": arch_path.stat().st_size,
            "sha256": _sha256_file(arch_path),
            "members": len({arc for _, arc in file_pairs}),
        }

    # Double-check commercial vs homelab NC isolation on the built archives
    validate_commercial_archive_no_nc(eff_stage_dir / comm_arch_name, cart_entries)
    _validate_homelab_archive_only_nc(eff_stage_dir / nc_arch_name, cart_entries)

    staged_idx_path = eff_stage_dir / "swarm_index.json"
    staged_idx_path.write_text(
        json.dumps(clean_index, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    extra_paths: list[tuple[str, Path]] = [
        ("swarm_index.json", staged_idx_path),
    ]
    if jinja_src is not None:
        staged_jinja_path = eff_stage_dir / "inkling_cured.jinja"
        shutil.copy2(jinja_src, staged_jinja_path)
        extra_paths.append(("inkling_cured.jinja", staged_jinja_path))

    staged_readme_path = eff_stage_dir / "README.md"
    shutil.copy2(card_src, staged_readme_path)
    extra_paths.append(("README.md", staged_readme_path))
    for svg_name, svg_src in svg_sources:
        staged_svg_path = eff_stage_dir / svg_name
        shutil.copy2(svg_src, staged_svg_path)
        extra_paths.append((svg_name, staged_svg_path))

    for extra_name, extra_path in extra_paths:
        staged_files[extra_name] = {
            "bytes": extra_path.stat().st_size,
            "sha256": _sha256_file(extra_path),
        }

    published: dict[str, Any] = {"hf_pushed": False, "github_pushed": False}
    if push_hf:
        try:
            from huggingface_hub import HfApi
        except ImportError as exc:
            raise RuntimeError("huggingface_hub is required for --push-hf.") from exc
        api = HfApi()
        api.create_repo(repo_id=hf_repo_id, repo_type="dataset", exist_ok=True)
        api.upload_folder(
            folder_path=str(eff_stage_dir),
            repo_id=hf_repo_id,
            repo_type="dataset",
            commit_message="Release Svobikl/lora-cartridge (248 LoRAs + 2 Super-Mini + 245/15 KVTC split)",
        )
        published["hf_pushed"] = True

    if push_github:
        subprocess.run(["git", "push", "origin", "HEAD"], cwd=REPO_ROOT, check=True, timeout=300)
        published["github_pushed"] = True

    receipt = _sanitize_receipt(
        {
            "schema_version": "5.2.0",
            "status": "PUBLISHED" if (push_hf or push_github) else "STAGED",
            "variant": variant,
            "stage_dir": eff_stage_dir,
            "hf_repo_id": hf_repo_id,
            "counts": counts,
            "staged_files": staged_files,
            "published": published,
        },
        REPO_ROOT,
    )
    r_out.parent.mkdir(parents=True, exist_ok=True)
    r_out.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return receipt


def run_delta_expansion_stage(
    *,
    swarm_dir: str | Path,
    stage_dir: str | Path = "artifacts/hf_delta_stage",
    receipt_out: str | Path = "artifacts/receipts/hf_delta_release_receipt.json",
    hf_repo_id: str = "Svobikl/lora-cartridge",
    hf_card_path: str | Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Stage UltraTerminals + Science + Polyglot Code LoRAs & Pillar-9/10 Cartridges inside science_ultraterminals_expansion.tar.gz."""
    s_dir = Path(swarm_dir)
    st_dir = Path(stage_dir)
    r_out = Path(receipt_out)
    card_src = Path(hf_card_path) if hf_card_path is not None else (REPO_ROOT / "hf_dataset_card" / "README.md")

    idx_path = s_dir / "swarm_index.json"
    if not idx_path.is_file():
        raise FileNotFoundError(f"swarm_index.json not found in {s_dir.as_posix()}")
    raw_index = json.loads(idx_path.read_text(encoding="utf-8"))
    clean_index = sanitize_swarm_index(raw_index)

    delta_files: list[tuple[Path, str]] = []
    qwen_delta_count = 0
    inkling_delta_count = 0
    qwen4_delta_count = 0
    has_polyglot_loras = False
    for entry in raw_index.get("loras", []):
        if not isinstance(entry, dict):
            continue
        lid = str(entry.get("id") or "")
        if lid not in DELTA_LORA_IDS:
            continue
        if is_nc_entry(entry):
            raise ValueError(f"Non-commercial license prohibited in delta LoRA '{lid}'.")
        if lid.startswith("lora-code-"):
            has_polyglot_loras = True
        q_raw = entry.get("qwen35_path") or (entry.get("qwen35") or {}).get("output_path")
        if q_raw:
            qp = _resolve_file_in_swarm(s_dir, str(q_raw), ("loras_qwen35", "loras"))
            delta_files.append((qp, f"loras_qwen35/{qp.name}"))
            qwen_delta_count += 1
        i_raw = entry.get("inkling2_path") or (entry.get("inkling2") or {}).get("output_path")
        if i_raw:
            ip = _resolve_file_in_swarm(s_dir, str(i_raw), ("loras_inkling2", "loras"))
            delta_files.append((ip, f"loras_inkling2/{ip.name}"))
            inkling_delta_count += 1
        q4_raw = entry.get("qwen4_35b_a3b_path") or (entry.get("qwen4_35b_a3b") or {}).get("output_path")
        if q4_raw:
            q4p = _resolve_file_in_swarm(s_dir, str(q4_raw), ("loras_qwen4_35b_a3b", "loras"))
            delta_files.append((q4p, f"loras_qwen4_35b_a3b/{q4p.name}"))
            qwen4_delta_count += 1

    p9_cart_count = 0
    p10_cart_count = 0
    for c_entry in raw_index.get("cartridges", []):
        if not isinstance(c_entry, dict):
            continue
        cid = str(c_entry.get("cartridge_id") or c_entry.get("id") or "")
        pid = int(c_entry.get("pillar_id", 0) or 0)
        is_p9 = cid.startswith("cart-p9-sci-") or pid == 9
        is_p10 = cid.startswith("cart-p10-dev-") or pid == 10
        if not (is_p9 or is_p10):
            continue
        if is_nc_entry(c_entry):
            raise ValueError(f"Non-commercial license detected in Pillar-{pid or 9} cartridge '{cid}'.")
        if is_p10:
            p10_cart_count += 1
        else:
            p9_cart_count += 1
        for key in ("kvtc_path", "codec_path", "meta_path"):
            raw_p = c_entry.get(key)
            if raw_p:
                cp = _resolve_file_in_swarm(s_dir, str(raw_p), ("cartridges",))
                delta_files.append((cp, f"cartridges/{cp.name}"))

    super_mini_files: list[tuple[Path, str]] = []
    sm = raw_index.get("super_mini_adapters")
    if isinstance(sm, dict):
        for v in sm.values():
            if isinstance(v, str) and v:
                sp = _resolve_file_in_swarm(s_dir, v, ("super_mini_adapters", "super_mini", "loras"))
                super_mini_files.append((sp, f"super_mini_adapters/{sp.name}"))

    counts = {
        "delta_qwen35_loras": qwen_delta_count,
        "delta_inkling2_loras": inkling_delta_count,
        "delta_qwen4_loras": qwen4_delta_count,
        "delta_total_loras": qwen_delta_count + inkling_delta_count + qwen4_delta_count,
        "delta_pillar9_cartridges": p9_cart_count,
        "delta_pillar10_cartridges": p10_cart_count,
        "super_mini_adapters": len(super_mini_files),
        "total_indexed_loras": len(clean_index.get("loras", [])),
        "total_indexed_cartridges": len(clean_index.get("cartridges", [])),
        "cc_by_nc_in_delta": 0,
    }
    expected_loras_per_arch = 10 if (has_polyglot_loras or p10_cart_count > 0) else 6
    active_arch_delta_counts = [
        c for c in (qwen_delta_count, inkling_delta_count, qwen4_delta_count) if c > 0
    ]
    if (
        not active_arch_delta_counts
        or any(c != expected_loras_per_arch for c in active_arch_delta_counts)
        or p9_cart_count != 12
        or p10_cart_count not in (0, 6)
        or (has_polyglot_loras and p10_cart_count != 6)
    ):
        raise ValueError(
            f"Incomplete delta expansion set: expected {expected_loras_per_arch} LoRAs per active arch, "
            f"12 Pillar-9 cartridges, and 0 or 6 Pillar-10 cartridges, got {counts}."
        )

    if dry_run:
        return {
            "schema_version": "5.3.0",
            "status": "DRY_RUN_DELTA",
            "hf_repo_id": hf_repo_id,
            "counts": counts,
            "planned_files": [
                "science_ultraterminals_expansion.tar.gz",
                "super_mini_adapters.tar.gz",
                "swarm_index.json",
                "README.md",
            ],
        }

    st_dir.mkdir(parents=True, exist_ok=True)
    staged_files: dict[str, dict[str, Any]] = {}

    exp_path = _write_deterministic_tar_gz(st_dir / "science_ultraterminals_expansion.tar.gz", delta_files)
    staged_files["science_ultraterminals_expansion.tar.gz"] = {
        "bytes": exp_path.stat().st_size,
        "sha256": _sha256_file(exp_path),
        "members": len({arc for _, arc in delta_files}),
    }
    if super_mini_files:
        sm_path = _write_deterministic_tar_gz(st_dir / "super_mini_adapters.tar.gz", super_mini_files)
        staged_files["super_mini_adapters.tar.gz"] = {
            "bytes": sm_path.stat().st_size,
            "sha256": _sha256_file(sm_path),
            "members": len({arc for _, arc in super_mini_files}),
        }

    staged_idx = st_dir / "swarm_index.json"
    staged_idx.write_text(json.dumps(clean_index, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    staged_files["swarm_index.json"] = {
        "bytes": staged_idx.stat().st_size,
        "sha256": _sha256_file(staged_idx),
    }

    staged_readme = st_dir / "README.md"
    shutil.copy2(card_src, staged_readme)
    staged_files["README.md"] = {
        "bytes": staged_readme.stat().st_size,
        "sha256": _sha256_file(staged_readme),
    }

    receipt = _sanitize_receipt(
        {
            "schema_version": "5.3.0",
            "status": "STAGED_DELTA",
            "hf_repo_id": hf_repo_id,
            "counts": counts,
            "staged_files": staged_files,
        },
        REPO_ROOT,
    )
    r_out.parent.mkdir(parents=True, exist_ok=True)
    r_out.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Package and publish Svobikl/lora-cartridge release.")
    parser.add_argument("--swarm-dir", default="artifacts/swarm")
    parser.add_argument("--stage-dir", default="artifacts/hf_stage")
    parser.add_argument("--receipt-out", default="artifacts/receipts/hf_github_release_receipt.json")
    parser.add_argument("--hf-repo-id", default="Svobikl/lora-cartridge")
    parser.add_argument("--delta-only", action="store_true", help="Package ONLY the new UltraTerminals + Science LoRAs & Pillar-9 cartridges delta bundle")
    parser.add_argument("--variant", choices=("baseline", "full"), default=None, help="Stage separate baseline/ (124+260) or full/ (130+272) release bundle")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--push-hf", action="store_true")
    parser.add_argument("--push-github", action="store_true")
    parser.add_argument("--allow-partial-counts", action="store_true")
    args = parser.parse_args(argv)

    if args.delta_only:
        receipt = run_delta_expansion_stage(
            swarm_dir=args.swarm_dir,
            stage_dir=args.stage_dir,
            receipt_out=args.receipt_out,
            hf_repo_id=args.hf_repo_id,
            dry_run=args.dry_run,
        )
    else:
        receipt = run_publish_release(
            swarm_dir=args.swarm_dir,
            stage_dir=args.stage_dir,
            receipt_out=args.receipt_out,
            hf_repo_id=args.hf_repo_id,
            dry_run=args.dry_run,
            push_hf=args.push_hf,
            push_github=args.push_github,
            strict_counts=not args.allow_partial_counts,
            variant=args.variant,
        )
    print(json.dumps(receipt, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
