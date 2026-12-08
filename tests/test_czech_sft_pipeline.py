"""Tests for Czech Inflection & Morphology SFT LoRA pipeline (M1-M4)."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import unicodedata
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


class TestCzechSFTCorpusM1:
    def test_rejects_nc_gpl_and_banned_czech_datasets_fail_closed(self) -> None:
        from build_czech_sft_corpus import verify_commercial_clean_source

        banned_entries = [
            {"id": "matejklemen/akces_gec", "license": "cc-by-nc-sa-4.0"},
            {"id": "mteb/CzechProductReviewSentimentClassification", "license": "cc-by-4.0"},
            {"id": "custom/cs_gpl", "license": "gpl-3.0"},
            {"id": "custom/cs_nc", "license": "cc-by-nc-4.0"},
            {"id": "custom/cs_agpl", "license": "agpl-3.0"},
            {"id": "custom/cs_missing_lic", "license": ""},
            {"id": "custom/cs_eval", "license": "mit", "role": "eval_only"},
        ]
        for entry in banned_entries:
            with pytest.raises(ValueError):
                verify_commercial_clean_source(entry)

        assert verify_commercial_clean_source({"id": "ufal/cus-qa", "license": "mit"}) is True
        assert verify_commercial_clean_source({"id": "hynky/czech_news_dataset_v2", "license": "odc-by"}) is True

    def test_synthetic_czech_inflection_gec_perturbation(self) -> None:
        import random
        from build_czech_sft_corpus import make_synthetic_gec_pair, perturb_czech_inflection

        rng = random.Random(42)
        clean = "Muži přišli do nového města se zkušenými kolegy a řešili tři složité projekty."
        perturbed = perturb_czech_inflection(clean, rng)
        assert perturbed != clean
        assert unicodedata.is_normalized("NFC", perturbed)

        # Verify agreement mutation on -li / -ly
        agree_sample = "Kolegové přišli včas a ženy viděly nový program."
        mutated_agree = perturb_czech_inflection(agree_sample, random.Random(7))
        assert mutated_agree != agree_sample

        pair = make_synthetic_gec_pair(clean, random.Random(42))
        assert pair is not None
        assert pair["bucket"] == "gec_synthetic"
        assert pair["lang"] == "cs"
        msgs = pair["messages"]
        assert len(msgs) == 2
        assert msgs[0]["role"] == "user"
        assert msgs[1]["role"] == "assistant"
        assert msgs[1]["content"] == unicodedata.normalize("NFC", clean)
        assert msgs[0]["content"] != msgs[1]["content"]
        assert "Oprav" in msgs[0]["content"]

    def test_utf8_nfc_deduplication_collapses_nfd_duplicates(self, tmp_path: Path) -> None:
        from build_czech_sft_corpus import build_czech_sft_corpus

        nfc_q = "Jaké je hlavní město České republiky?"
        nfc_a = "Hlavním městem České republiky je Praha."
        nfd_q = unicodedata.normalize("NFD", nfc_q)
        nfd_a = unicodedata.normalize("NFD", nfc_a)
        assert nfd_q != nfc_q

        cs_sft_dir = tmp_path / "czech_sft"
        cited_dir = cs_sft_dir / "BUT-FIT__CzechCitedSummarization"
        rows = [
            {"prompt": nfc_q, "response": nfc_a},
            {"prompt": nfd_q, "response": nfd_a},
        ]
        # Add unique Czech prose sentences for GEC & SFT
        for i in range(60):
            rows.append(
                {
                    "prompt": f"Shrň článek číslo {i} o české morfologii a skloňování.",
                    "response": f"Článek číslo {i} podrobně popisuje skloňování podstatných jmen v češtině.",
                }
            )
        _write_jsonl(cited_dir / "train.jsonl", rows)

        # Local EN replay file
        en_dir = tmp_path / "huggingface" / "Team-ACE__ToolACE"
        en_dir.mkdir(parents=True, exist_ok=True)
        en_items = [
            {
                "system": "You are a tool assistant.",
                "conversations": [
                    {"from": "user", "value": f"Check weather for city_{i} in celsius."},
                    {"from": "assistant", "value": f"[WeatherAPI(city=\"city_{i}\", unit=\"celsius\")]"},
                ],
            }
            for i in range(30)
        ]
        (en_dir / "data.json").write_text(json.dumps(en_items), encoding="utf-8")

        manifest = {
            "commercial_clean": True,
            "nc_count": 0,
            "datasets": [
                {
                    "id": "BUT-FIT/CzechCitedSummarization",
                    "license": "mit",
                    "role": "czech_summarization_prose",
                    "local_path": str(cited_dir),
                }
            ],
            "existing_local_czech_sources": [],
        }
        manifest_path = cs_sft_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

        out_dir = tmp_path / "out"
        stats = build_czech_sft_corpus(
            manifest_path=manifest_path,
            datasets_root=tmp_path,
            out_dir=out_dir,
            target_rows=60,
            min_rows=20,
            val_ratio=0.1,
            seed=123,
        )

        train_lines = (out_dir / "train_cs_sft.jsonl").read_text(encoding="utf-8").splitlines()
        val_lines = (out_dir / "val_cs_sft.jsonl").read_text(encoding="utf-8").splitlines()
        all_rows = [json.loads(line) for line in train_lines + val_lines]

        # NFC normalized and deduplicated
        seen_prompts: set[str] = set()
        for row in all_rows:
            for msg in row["messages"]:
                assert unicodedata.is_normalized("NFC", msg["content"])
            key = f"{row['messages'][0]['content']}||{row['messages'][1]['content']}"
            assert key not in seen_prompts
            seen_prompts.add(key)

        matching_capital = [
            r
            for r in all_rows
            if r["messages"][0]["content"] == nfc_q and r["messages"][1]["content"] == nfc_a
        ]
        assert len(matching_capital) == 1

        # Verify ~15% EN replay ratio
        en_count = sum(1 for r in all_rows if r.get("lang") == "en")
        en_ratio = en_count / len(all_rows)
        assert 0.10 <= en_ratio <= 0.22
        assert stats["total_rows"] == len(all_rows)
        assert stats["nc_rejected_count"] == 0

    def test_fail_closed_below_min_rows_threshold(self, tmp_path: Path) -> None:
        from build_czech_sft_corpus import build_czech_sft_corpus

        cs_sft_dir = tmp_path / "czech_sft"
        cited_dir = cs_sft_dir / "BUT-FIT__CzechCitedSummarization"
        _write_jsonl(
            cited_dir / "train.jsonl",
            [{"prompt": "Dotaz v češtině.", "response": "Krátká odpověď v češtině."}],
        )
        manifest_path = cs_sft_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "commercial_clean": True,
                    "nc_count": 0,
                    "datasets": [
                        {
                            "id": "BUT-FIT/CzechCitedSummarization",
                            "license": "mit",
                            "local_path": str(cited_dir),
                        }
                    ],
                    "existing_local_czech_sources": [],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="min_rows|fewer than"):
            build_czech_sft_corpus(
                manifest_path=manifest_path,
                datasets_root=tmp_path,
                out_dir=tmp_path / "out",
                target_rows=25000,
                seed=42,
            )


class TestCzechGPUQLoRAConfigM2:
    def test_dry_run_validates_ampere_sm86_qlora_and_dataset(self, tmp_path: Path) -> None:
        from train_czech_sft_lora_gpu import (
            CzechSFTConfig,
            filter_qwen4_target_module_names,
            validate_training_config,
        )

        train_path = tmp_path / "train.jsonl"
        val_path = tmp_path / "val.jsonl"
        sample_rows = [
            {
                "messages": [
                    {"role": "user", "content": "Oprav větu: Muži přišly včas."},
                    {"role": "assistant", "content": "Muži přišli včas."},
                ]
            }
            for _ in range(10)
        ]
        _write_jsonl(train_path, sample_rows)
        _write_jsonl(val_path, sample_rows[:2])

        cfg = CzechSFTConfig(
            train_jsonl=train_path,
            val_jsonl=val_path,
            output_dir=tmp_path / "out",
        )
        summary = validate_training_config(cfg)
        assert summary["quantization"]["load_in_4bit"] is True
        assert summary["quantization"]["bnb_4bit_quant_type"] == "nf4"
        assert summary["quantization"]["bnb_4bit_use_double_quant"] is True
        assert summary["quantization"]["bnb_4bit_compute_dtype"] == "bfloat16"
        assert summary["quantization"]["use_fp8"] is False
        assert summary["quantization"]["use_nvfp4"] is False
        assert summary["memory"]["device_map"] == "auto"
        assert summary["memory"]["max_memory"] == {"0": "18GiB", "cpu": "64GiB"}
        assert summary["lora"]["r"] == 32
        assert summary["lora"]["lora_alpha"] == 64
        assert summary["lora"]["lora_dropout"] == pytest.approx(0.05)
        assert summary["training"]["optim"] == "paged_adamw_8bit"
        assert summary["training"]["gradient_checkpointing"] is True
        assert summary["training"]["max_seq_length"] == 1536

        # Target module filter must keep attention + shared_expert and block blk.40/MTP/router/experts/PLE
        candidate_modules = [
            "model.layers.3.self_attn.q_proj",
            "model.layers.3.self_attn.o_proj",
            "model.layers.0.mlp.shared_expert.gate_proj",
            "model.layers.0.mlp.shared_expert.down_proj",
            "model.layers.3.mlp.gate",
            "model.layers.3.mlp.experts.0.gate_proj",
            "model.layers.40.self_attn.q_proj",
            "model.layers.2.per_layer_embedding.proj",
            "model.mtp.layers.0.self_attn.q_proj",
            "lm_head",
        ]
        kept = filter_qwen4_target_module_names(candidate_modules)
        assert kept == [
            "model.layers.3.self_attn.q_proj",
            "model.layers.3.self_attn.o_proj",
            "model.layers.0.mlp.shared_expert.gate_proj",
            "model.layers.0.mlp.shared_expert.down_proj",
        ]

        # Run real CLI --dry-run
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS_DIR / "train_czech_sft_lora_gpu.py"),
                "--train-jsonl",
                str(train_path),
                "--val-jsonl",
                str(val_path),
                "--output-dir",
                str(tmp_path / "out"),
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        parsed = json.loads(proc.stdout)
        assert parsed["dry_run"] is True
        assert parsed["dataset"]["train_rows"] == 10
        assert parsed["dataset"]["val_rows"] == 2

    def test_rejects_excess_vram_or_fp8_or_nan_loss(self, tmp_path: Path) -> None:
        from train_czech_sft_lora_gpu import (
            CzechSFTConfig,
            check_loss_finite,
            validate_training_config,
        )

        with pytest.raises(ValueError, match="18"):
            validate_training_config(CzechSFTConfig(max_vram_gib=24))
        with pytest.raises(ValueError, match="FP8|NVFP4"):
            validate_training_config(CzechSFTConfig(use_fp8=True))
        with pytest.raises(ValueError, match="FP8|NVFP4"):
            validate_training_config(CzechSFTConfig(use_nvfp4=True))
        with pytest.raises(FloatingPointError):
            check_loss_finite(float("nan"), step=12)
        with pytest.raises(FloatingPointError):
            check_loss_finite(float("inf"), step=13)


class TestCzechInflectionABEvalM4:
    def test_dry_run_has_20_cs_and_5_en_cases(self, tmp_path: Path) -> None:
        from eval_czech_inflection_ab import build_eval_suite

        suite = build_eval_suite()
        cs_cases = [c for c in suite if c["lang"] == "cs"]
        en_cases = [c for c in suite if c["lang"] == "en"]
        assert len(cs_cases) == 20
        assert len(en_cases) == 5

        categories = {c["category"] for c in cs_cases}
        assert {"cases", "agreement", "numerals", "tech_no_anglicisms", "register_gec"} <= categories

        out_receipt = tmp_path / "ab_receipt.json"
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS_DIR / "eval_czech_inflection_ab.py"),
                "--dry-run",
                "--output",
                str(out_receipt),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        receipt = json.loads(out_receipt.read_text(encoding="utf-8"))
        assert receipt["dry_run"] is True
        assert receipt["counts"] == {"cs": 20, "en": 5, "total": 25}

    def test_live_ab_evaluation_against_mock_openai_servers(self, tmp_path: Path) -> None:
        from eval_czech_inflection_ab import evaluate_ab_live

        class _MockHandler(BaseHTTPRequestHandler):
            mode = "raw"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                prompt = body["messages"][-1]["content"]

                if "dedup_preserve_order" in prompt:
                    reply = "```python\ndef dedup_preserve_order(items: list[str]) -> list[str]:\n    return list(dict.fromkeys(items))\n```"
                elif "timeout=5" in prompt:
                    reply = "```diff\n-resp = fetch(url, timeout=5)\n+resp = fetch(url, timeout=15)\n```"
                elif "get_weather" in prompt:
                    reply = '{"name": "get_weather", "arguments": {"city": "Prague", "unit": "celsius"}}'
                elif "FROM `users`" in prompt or "from `users`" in prompt:
                    reply = "SELECT id, email FROM users WHERE active = true ORDER BY created_at DESC LIMIT 10;"
                elif "no commas" in prompt:
                    reply = "unit tests catch regressions early."
                elif self.mode == "gateway":
                    # Gateway arm answers Czech cases accurately
                    reply = (
                        "kolegů projektů řediteli Petru Novákovi všem kolegyním nového programátora starý hrad "
                        "pane doktore paní profesorko novém českém překladači našem pražském sídle "
                        "zkušeným architektem moderním datovým centrem předsedy předsedovi předsedu předsedo předsedou "
                        "hrály štěkali kývaly odešli rostla zůstala smála zářily třásly "
                        "byly 3 soubory bylo 5 souborů dvě hodiny dvě města čtyřmi servery pěti databázemi "
                        "nasadit opravené sestavení ověřit migraci databáze před večerním vydáním "
                        "kvantizace vah nízkoranková adaptace sloučit změnu žádost o začlenění proces "
                        "Vážený zákazníku omlouváme se Vám za výpadek Vaší služby chyba byla odstraněna "
                        "ahoj chceš jít zítra na oběd máme čas "
                        "Včera jsme byli s kolegy v Brně a probírali jsme nové požadavky od našich zákazníků."
                    )
                else:
                    # Raw arm makes classic Czech inflection/anglicism mistakes
                    reply = "Musime deploynout a mergenout bez kolegy s kolegynema."

                is_en = any(k in prompt for k in ("dedup_preserve_order", "timeout=5", "get_weather", "users", "no commas"))
                resp_obj: dict[str, Any] = {
                    "choices": [{"message": {"role": "assistant", "content": reply}}],
                }
                if self.mode == "gateway":
                    resp_obj["_swarm_meta"] = {
                        "active_lora_scales": [] if is_en else [{"lora_id": "lora-lang-cs", "scale": 0.45}]
                    }
                raw_bytes = json.dumps(resp_obj, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw_bytes)))
                self.end_headers()
                self.wfile.write(raw_bytes)

        class _RawHandler(_MockHandler):
            mode = "raw"

        class _GwHandler(_MockHandler):
            mode = "gateway"

        raw_srv = HTTPServer(("127.0.0.1", 0), _RawHandler)
        gw_srv = HTTPServer(("127.0.0.1", 0), _GwHandler)
        t1 = threading.Thread(target=raw_srv.serve_forever, daemon=True)
        t2 = threading.Thread(target=gw_srv.serve_forever, daemon=True)
        t1.start()
        t2.start()
        try:
            receipt = evaluate_ab_live(
                raw_url=f"http://127.0.0.1:{raw_srv.server_port}",
                gateway_url=f"http://127.0.0.1:{gw_srv.server_port}",
                model="qwen4-35b-a3b",
                output_path=tmp_path / "live_receipt.json",
            )
        finally:
            raw_srv.shutdown()
            gw_srv.shutdown()
            raw_srv.server_close()
            gw_srv.server_close()

        assert receipt["cs_delta"] > 0.5
        assert receipt["en_regression_count"] == 0
        assert receipt["en_czech_lora_max_scale"] == 0.0
