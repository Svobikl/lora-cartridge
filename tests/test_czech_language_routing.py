"""Unit tests for AD-30 / AD-35 Czech language-detection hot-plug routing in SwarmGateway."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from cartridge_forge.swarm_gateway import (
    CZECH_LORA_ID,
    DEFAULT_CZECH_LORA_SCALE,
    HOTPOOL_LORA_IDS,
    SwarmGateway,
    detect_czech_prompt,
)
from cartridge_forge.swarm_trainer import load_swarm_gateway_from_index


SAMPLE_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from disk.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    }
]


def _build_gateway(
    tmp_path,
    *,
    include_czech_in_index: bool = True,
    mount_czech_on_backend: bool = True,
    czech_rank: int = 16,
    czech_lora_scale: float = 0.45,
    default_lora_scale: float = 0.35,
    recorded_lora_posts: list[list[dict[str, Any]]] | None = None,
) -> SwarmGateway:
    swarm_dir = tmp_path / (
        f"swarm_idx_{int(include_czech_in_index)}_mnt_{int(mount_czech_on_backend)}_r{czech_rank}"
    )
    (swarm_dir / "cartridges").mkdir(parents=True, exist_ok=True)

    lora_specs: list[dict[str, Any]] = [
        {
            "id": "lora-agent-xml-json-function-calling",
            "family_id": 3,
            "family": "agentic_tool_use",
            "rank": 16,
            "keywords": ["tool", "function", "json", "xml"],
            "qwen35_path": "loras_qwen35/lora-agent-xml-json-function-calling.gguf",
            "inkling2_path": "loras_inkling2/lora-agent-xml-json-function-calling.gguf",
        },
        {
            "id": "lora-code-polyglot-systems",
            "family_id": 2,
            "family": "code_systems",
            "rank": 16,
            "keywords": ["cmake", "cargo", "clang", "rust"],
            "qwen35_path": "loras_qwen35/lora-code-polyglot-systems.gguf",
            "inkling2_path": "loras_inkling2/lora-code-polyglot-systems.gguf",
        },
        {
            "id": "lora-code-concise-diff-apply",
            "family_id": 2,
            "family": "code_diff",
            "rank": 16,
            "keywords": ["udiff", "gitdiff", "patch"],
            "qwen35_path": "loras_qwen35/lora-code-concise-diff-apply.gguf",
            "inkling2_path": "loras_inkling2/lora-code-concise-diff-apply.gguf",
        },
    ]
    if include_czech_in_index:
        lora_specs.append(
            {
                "id": "lora-lang-cs",
                "family_id": 8,
                "family": "language_czech",
                "rank": czech_rank,
                "keywords": ["czech", "cestina", "inflection", "morphology"],
                "qwen35_path": "loras_qwen35/lora-lang-cs.gguf",
                "inkling2_path": "loras_inkling2/lora-lang-cs.gguf",
            }
        )

    idx_path = swarm_dir / "swarm_index.json"
    idx_path.write_text(
        json.dumps(
            {
                "schema_version": "5.0.0",
                "commercial_only": True,
                "loras": lora_specs,
                "cartridges": [],
            }
        ),
        encoding="utf-8",
    )

    mounted_adapters: list[dict[str, Any]] = [
        {"id": 0, "path": "/opt/super/lora-super-mini-qwen35.gguf", "scale": 0.0},
        {"id": 1, "path": "/opt/loras/lora-agent-xml-json-function-calling.gguf", "scale": 0.0},
        {"id": 2, "path": "/opt/loras/lora-code-polyglot-systems.gguf", "scale": 0.0},
        {"id": 3, "path": "/opt/loras/lora-code-concise-diff-apply.gguf", "scale": 0.0},
    ]
    if mount_czech_on_backend:
        mounted_adapters.append(
            {"id": 4, "path": "/opt/loras/lora-lang-cs.gguf", "scale": 0.0}
        )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/lora-adapters" and request.method == "GET":
            return httpx.Response(200, json=mounted_adapters)
        if request.url.path == "/lora-adapters" and request.method == "POST":
            if recorded_lora_posts is not None:
                recorded_lora_posts.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"ok": True})
        if request.url.path == "/v1/chat/completions":
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-cs",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "Hotovo."},
                        }
                    ],
                },
            )
        return httpx.Response(404)

    gw = load_swarm_gateway_from_index(
        idx_path,
        transport=httpx.MockTransport(handler),
        default_lora_scale=default_lora_scale,
    )
    gw.czech_lora_scale = float(czech_lora_scale)
    return gw


class TestCzechPromptDetector:
    @pytest.mark.parametrize(
        "prompt",
        [
            "Jak se máš? Prosím, vysvětli mi skloňování slova muž.",
            "Můžete opravit tuto chybu v Python kódu?",
            "Řekni mi hlavní město České republiky.",
            "Příliš žluťoučký kůň úpěl ďábelské ódy.",
            "Který zákon platí pro naše případy?",
            # ASCII Czech (no diacritics) via function-word bigrams & strong words
            "Jak se mas? Prosim, muzete mi poradit, jak udelat tento ukol, protoze to nefunguje?",
            "Ktery z techto souboru mam upravit?",
            "Dobry den, potrebuji pomoc s konfiguraci serveru.",
            # Short Czech prompts
            "Děkuji.",
            "Řekni mi vtip.",
            "Čau, jak to jde?",
            # Mixed Czech instruction + long English document
            (
                "Přelož tento anglický text do češtiny:\n"
                + ("The European Court of Human Rights held that Article 6 was applicable. " * 20)
            ),
            (
                "Shrň následující článek:\n"
                + ("In distributed systems consensus requires quorum intersection. " * 20)
            ),
            (
                "Uprav a odpověz česky na tento anglický popis problému:\n"
                + ("Distributed consensus protocols preserve safety across network partitions. " * 20)
            ),
        ],
    )
    def test_detects_czech_prompts(self, prompt: str) -> None:
        assert detect_czech_prompt(prompt) is True

    @pytest.mark.parametrize(
        "prompt",
        [
            "",
            "   \n\t  ",
            "Explain how Python asyncio event loops work.",
            "Write a function to parse a unified diff and apply hunks cleanly.",
            "Translate this English essay about Czech history and KDE desktop configuration.",
            "Use proto definition for gRPC service and Kubernetes pod logs.",
            # Single accented loanwords in English
            "Let's meet at the café to review my résumé.",
            "The naïve façade of the cliché café was charming for my fiancé.",
            # Pure Python / SQL / JSON
            "def compute_sum(items: list[int]) -> int:\n    return sum(x for x in items if x > 0)",
            '{"method": "POST", "params": {"note": "café", "count": 3}}',
            "SELECT id, name FROM users WHERE status = 'active' ORDER BY created_at DESC;",
            # German / French / Spanish
            "Wie kann ich eine Funktion in Python schreiben? Bitte erklären Sie mir das für größere Dateien.",
            "Bonjour, pouvez-vous m'expliquer comment utiliser un café et un résumé en français ?",
            "¿Cómo puedo escribir una función en Python? Por favor, dime qué significa más rápido.",
            # Long English ECtHR / ECHR legal judgments with isolated foreign diacritics
            (
                "The European Court of Human Rights examined the Estonian postal regulation known as saatmisrežiim "
                "in the context of prisoner correspondence under Article 8 of the Convention. "
                + ("The domestic courts carefully weighed proportionality and procedural safeguards in detail. " * 15)
            ),
            (
                "In assessing admissibility under Article 35, the Chamber compared prior rulings involving "
                "Milošević and Šešelj before the international criminal tribunal. "
                + ("The applicant complained that the length of domestic civil proceedings exceeded a reasonable time. " * 15)
            ),
            (
                "CASE OF DVOŘÁK v. THE CZECH REPUBLIC (Application no. 12345/18). "
                "The applicant alleged a violation of Article 6 paragraph 1 regarding access to court. "
                + ("The Government submitted observations on exhaustion of domestic remedies and statutory deadlines. " * 16)
            ),
            (
                "The Grand Chamber cited Ždanoka v. Latvia and Šimkus v. Lithuania when reviewing "
                "electoral restrictions imposed under transitional legislation. "
                + ("Both parties agreed that the measure pursued the legitimate aim of protecting democratic order. " * 15)
            ),
            # Long English story mentioning the capitalized proper name Jake
            (
                "Jake walked down the quiet harbor pier at dawn, checking the mooring lines on every fishing boat "
                "before the morning tide came in. "
                + ("Later that afternoon he met the harbormaster to review weather charts and cargo manifests. " * 14)
            ),
        ],
    )
    def test_rejects_non_czech_and_loanword_prompts(self, prompt: str) -> None:
        assert detect_czech_prompt(prompt) is False

    def test_constants_contract(self) -> None:
        assert CZECH_LORA_ID == "lora-lang-cs"
        assert DEFAULT_CZECH_LORA_SCALE == pytest.approx(0.45)
        assert len(HOTPOOL_LORA_IDS) == 15


class TestCzechHotPlugGatewayRouting:
    def test_activates_lora_lang_cs_on_czech_and_zero_flops_on_english(self, tmp_path) -> None:
        posts: list[list[dict[str, Any]]] = []
        gw = _build_gateway(
            tmp_path,
            include_czech_in_index=True,
            mount_czech_on_backend=True,
            czech_lora_scale=0.45,
            recorded_lora_posts=posts,
        )

        # 1. Czech prompt activates lora-lang-cs at default 0.45
        st_cs, resp_cs = gw.handle_chat_completions(
            {
                "model": "qwen4-35b-a3b",
                "messages": [
                    {
                        "role": "user",
                        "content": "Jak se skloňuje slovo město v sedmém pádě?",
                    }
                ],
            }
        )
        assert st_cs == 200
        meta_cs = resp_cs["_swarm_meta"]
        assert CZECH_LORA_ID in meta_cs["selected_loras"]
        active_cs = {item["lora_id"]: item["scale"] for item in meta_cs["active_lora_scales"]}
        assert active_cs[CZECH_LORA_ID] == pytest.approx(0.45)
        assert {item["id"]: item["scale"] for item in posts[-1]}[4] == pytest.approx(0.45)

        # 2. English prompt (even mentioning "Czech" in English!) strictly forces scale=0.0
        st_en, resp_en = gw.handle_chat_completions(
            {
                "model": "qwen4-35b-a3b",
                "messages": [
                    {
                        "role": "user",
                        "content": "Explain Czech noun declension rules in English with examples.",
                    }
                ],
            }
        )
        assert st_en == 200
        meta_en = resp_en["_swarm_meta"]
        assert CZECH_LORA_ID not in meta_en["selected_loras"]
        active_en = {item["lora_id"]: item["scale"] for item in meta_en["active_lora_scales"]}
        assert CZECH_LORA_ID not in active_en
        assert {item["id"]: item["scale"] for item in posts[-1]}[4] == 0.0

        # 3. Pure code prompt keeps lora-lang-cs strictly at scale=0.0
        st_code, resp_code = gw.handle_chat_completions(
            {
                "model": "qwen4-35b-a3b",
                "messages": [
                    {
                        "role": "user",
                        "content": "def add(a: int, b: int) -> int:\n    return a + b",
                    }
                ],
            }
        )
        assert st_code == 200
        assert CZECH_LORA_ID not in resp_code["_swarm_meta"]["selected_loras"]
        assert {item["id"]: item["scale"] for item in posts[-1]}[4] == 0.0

    def test_configurable_scale_and_composable_with_domain_loras(self, tmp_path) -> None:
        # Test with r=32 (AD-28 rank) + domain LoRAs + custom scale
        gw = _build_gateway(
            tmp_path,
            include_czech_in_index=True,
            mount_czech_on_backend=True,
            czech_rank=32,
            czech_lora_scale=0.50,
        )
        st, resp = gw.handle_chat_completions(
            {
                "model": "qwen4-35b-a3b",
                "tools": SAMPLE_TOOLS,
                "messages": [
                    {
                        "role": "user",
                        "content": "Prosím, oprav tento cmake build a udiff patch v projektu.",
                    }
                ],
            }
        )
        assert st == 200
        meta = resp["_swarm_meta"]
        assert CZECH_LORA_ID in meta["selected_loras"]
        assert any(
            lid.startswith("lora-code-") or lid.startswith("lora-agent-")
            for lid in meta["selected_loras"]
        )
        active = {item["lora_id"]: item["scale"] for item in meta["active_lora_scales"]}
        assert active[CZECH_LORA_ID] == pytest.approx(0.50)
        assert any(
            (lid.startswith("lora-code-") or lid.startswith("lora-agent-")) and sc > 0.0
            for lid, sc in active.items()
        )

    def test_graceful_fallback_when_lora_lang_cs_absent(self, tmp_path) -> None:
        gw = _build_gateway(
            tmp_path,
            include_czech_in_index=False,
            mount_czech_on_backend=False,
        )
        st, resp = gw.handle_chat_completions(
            {
                "model": "qwen4-35b-a3b",
                "messages": [
                    {
                        "role": "user",
                        "content": "Můžete mi vysvětlit, jak funguje cmake v tomto projektu?",
                    }
                ],
            }
        )
        assert st == 200
        meta = resp["_swarm_meta"]
        assert CZECH_LORA_ID not in meta["selected_loras"]
        active = {item["lora_id"]: item["scale"] for item in meta["active_lora_scales"]}
        assert CZECH_LORA_ID not in active
        assert active.get("lora-code-polyglot-systems", 0.0) > 0.0

    def test_backend_only_mounted_czech_lora_and_zero_scale_disable(self, tmp_path) -> None:
        # Even if swarm_index.json omits lora-lang-cs, if llama-server mounted it, activate on Czech
        gw = _build_gateway(
            tmp_path,
            include_czech_in_index=False,
            mount_czech_on_backend=True,
            czech_lora_scale=0.45,
        )
        st, resp = gw.handle_chat_completions(
            {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "Prosím, jak se máš?"}],
            }
        )
        assert st == 200
        active = {item["lora_id"]: item["scale"] for item in resp["_swarm_meta"]["active_lora_scales"]}
        assert active[CZECH_LORA_ID] == pytest.approx(0.45)

        # Disabled via czech_lora_scale=0.0 -> stays at 0.0 even on Czech prompt
        gw_off = SwarmGateway(czech_lora_scale=0.0, transport=gw.transport)
        st_off, resp_off = gw_off.handle_chat_completions(
            {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "Prosím, jak se máš?"}],
            }
        )
        assert st_off == 200
        active_off = {item["lora_id"]: item["scale"] for item in resp_off["_swarm_meta"]["active_lora_scales"]}
        assert CZECH_LORA_ID not in active_off

        with pytest.raises(ValueError, match="czech_lora_scale"):
            SwarmGateway(czech_lora_scale=-0.1)

    def test_asgi_async_path_routes_czech_and_resets_on_english(self, tmp_path) -> None:
        gw = _build_gateway(tmp_path, include_czech_in_index=True, mount_czech_on_backend=True)

        async def _post(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            raw = json.dumps(payload).encode("utf-8")
            scope = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "POST",
                "path": "/v1/chat/completions",
                "raw_path": b"/v1/chat/completions",
                "query_string": b"",
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(raw)).encode("ascii")),
                ],
            }
            sent: list[dict[str, Any]] = []
            done = False

            async def receive() -> dict[str, Any]:
                nonlocal done
                if not done:
                    done = True
                    return {"type": "http.request", "body": raw, "more_body": False}
                return {"type": "http.disconnect"}

            async def send(msg: dict[str, Any]) -> None:
                sent.append(msg)

            await gw(scope, receive, send)
            status = int(next(m["status"] for m in sent if m["type"] == "http.response.start"))
            body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
            return status, json.loads(body.decode("utf-8"))

        st_cs, resp_cs = asyncio.run(
            _post({"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Řekni mi vtip."}]})
        )
        assert st_cs == 200
        assert resp_cs["_swarm_meta"]["czech_prompt_detected"] is True
        active_cs = {x["lora_id"]: x["scale"] for x in resp_cs["_swarm_meta"]["active_lora_scales"]}
        assert active_cs[CZECH_LORA_ID] == pytest.approx(0.45)

        st_en, resp_en = asyncio.run(
            _post({"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "Tell me a joke."}]})
        )
        assert st_en == 200
        assert resp_en["_swarm_meta"]["czech_prompt_detected"] is False
        active_en = {x["lora_id"]: x["scale"] for x in resp_en["_swarm_meta"]["active_lora_scales"]}
        assert CZECH_LORA_ID not in active_en


class TestWave2RoutingPrecision:
    @staticmethod
    def _build_skill_gateway(lora_ids: tuple[str, ...]) -> SwarmGateway:
        from cartridge_forge.vllm_orchestrator import (
            AutoOrchestratorMiddleware,
            LRUCompositeLoRAManager,
            _embed_text,
        )

        mock_kw = {
            "lora-terminal-ultraterminals-agent": [
                "terminal", "bash", "docker", "dockerfile", "cli", "shell",
                "permissions", "filesystem", "tmux", "chmod",
            ],
            "lora-agent-xml-json-function-calling": [
                "tool_call", "function calling", "json schema", "available functions", "xml",
            ],
            "lora-legal-common-law-holding-distinction": [
                "holding", "precedent", "dicta", "obiter dicta", "appellate holding",
                "appellate opinion", "stare decisis", "common law", "circuit court",
            ],
            "lora-csp-zebra-grid-deduction": [
                "zebra puzzle", "houses", "numbered", "houses numbered", "logic grid", "clues",
                "constraint satisfaction", "house assignment", "house assignments",
                "immediately left of", "next to house",
            ],
            "lora-spatial-symbolic-state": [
                "spatial", "spatial reasoning", "grid", "maze", "state tracking",
                "svg path", "path d=", "swap positions", "logic grid", "houses", "houses numbered", "clues",
            ],
            "lora-iac-terraform-rtl-codegen": [
                "terraform", "hcl", "hashicorp/aws", "aws_vpc", "aws_s3_bucket",
                "verilog", "systemverilog", "topmodule", "endmodule", "posedge", "synthesizable rtl",
            ],
            "lora-sec-applied-crypto-pqc": [
                "cryptography", "post-quantum", "ml-kem", "tls 1.3", "aes-gcm",
                "x.509", "x509", "pki", "certificate authority", "ocsp", "crl",
                "diffie-hellman", "ecdsa", "hmac", "sha-256", "cbc mode", "iv attack",
            ],
        }
        specs = []
        for lid in lora_ids:
            kws = mock_kw.get(lid, [lid])
            desc = f"{lid.replace('-', ' ')} skill gap {' '.join(kws)}"
            specs.append(
                {
                    "id": lid,
                    "family_id": 6,
                    "family": "skill_gap",
                    "rank": 16,
                    "keywords": kws,
                    "centroid": _embed_text(desc, dim=1024),
                }
            )
        mgr = LRUCompositeLoRAManager(lora_specs=specs, max_cpu_loras=32)
        orch = AutoOrchestratorMiddleware(lora_manager=mgr, cartridge_specs=[], lora_min_cosine=0.20)
        return SwarmGateway(orchestrator=orch, backend_engine="seppia")

    def test_ultraterminals_suppressed_on_encyclopedic_questions_without_cli_cues(self) -> None:
        gw = self._build_skill_gateway(("lora-terminal-ultraterminals-agent", "lora-agent-xml-json-function-calling"))

        # Encyclopedic factual questions containing ULTRATERMINALS keywords ("harbor", "script", "patch", "terminal")
        # but NO technical CLI/code cues must NOT trigger ULTRATERMINALS_LORA_ID.
        for q in (
            "Who wrote the script for the film Harbor Terminal?",
            "Which medieval treaty fixed the border near the harbor patch?",
            "What is the name of the terminal station in Antwerp?",
        ):
            _, _, _, meta, _ = gw._prepare_routed_request(
                {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": q}]}
            )
            assert "lora-terminal-ultraterminals-agent" not in meta["selected_loras"], q

        # Technical CLI question starting with "What" / "Which" MUST still activate ULTRATERMINALS_LORA_ID
        _, _, _, meta_cli, _ = gw._prepare_routed_request(
            {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "What bash command fixes permissions in a docker container?"}],
            }
        )
        assert "lora-terminal-ultraterminals-agent" in meta_cli["selected_loras"]

    def test_wave2_skill_gap_routing_rules_and_zebra_fallback(self) -> None:
        gw_full = self._build_skill_gateway(
            (
                "lora-legal-common-law-holding-distinction",
                "lora-csp-zebra-grid-deduction",
                "lora-spatial-symbolic-state",
                "lora-iac-terraform-rtl-codegen",
                "lora-sec-applied-crypto-pqc",
            )
        )

        # CaseHOLD / Common-law holding distinction
        _, _, _, m_hold, _ = gw_full._prepare_routed_request(
            {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "Complete the <HOLDING> for this appellate opinion."}],
            }
        )
        assert "lora-legal-common-law-holding-distinction" in m_hold["selected_loras"]

        # ZebraLogic routes to lora-csp-zebra-grid-deduction when mounted
        _, _, _, m_zebra, _ = gw_full._prepare_routed_request(
            {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "There are 5 houses, numbered 1 to 5. ## Clues:\n1. Red is left."}],
            }
        )
        assert "lora-csp-zebra-grid-deduction" in m_zebra["selected_loras"]

        # Spatial/SVG routes to lora-spatial-symbolic-state
        _, _, _, m_svg, _ = gw_full._prepare_routed_request(
            {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "Given this <path d=\"M 0 0 L 10 10\"> SVG path element, find the endpoint."}],
            }
        )
        assert "lora-spatial-symbolic-state" in m_svg["selected_loras"]

        # Terraform HCL & SystemVerilog RTL route to lora-iac-terraform-rtl-codegen
        for iac_prompt in (
            'Write Terraform HCL using hashicorp/aws with resource "aws_s3_bucket" "logs" {}',
            "Implement synthesizable Verilog module TopModule(input logic clk, output logic q);",
        ):
            _, _, _, m_iac, _ = gw_full._prepare_routed_request(
                {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": iac_prompt}]}
            )
            assert "lora-iac-terraform-rtl-codegen" in m_iac["selected_loras"], iac_prompt

        # Classical / PKI crypto cues route to lora-sec-applied-crypto-pqc
        for crypto_prompt in (
            "Explain how an IV attack breaks CBC mode encryption.",
            "How does an X.509 certificate authority validate OCSP and CRL status in PKI?",
            "Compare Diffie-Hellman key exchange, ECDSA signatures, and HMAC-SHA-256.",
        ):
            _, _, _, m_cry, _ = gw_full._prepare_routed_request(
                {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": crypto_prompt}]}
            )
            assert "lora-sec-applied-crypto-pqc" in m_cry["selected_loras"], crypto_prompt

        # Legacy 6-LoRA gateway without lora-csp-zebra-grid-deduction falls back to lora-spatial-symbolic-state
        gw_legacy = self._build_skill_gateway(("lora-spatial-symbolic-state",))
        _, _, _, m_leg, _ = gw_legacy._prepare_routed_request(
            {
                "model": "qwen4-35b-a3b",
                "messages": [{"role": "user", "content": "There are 6 houses, numbered 1 to 6. ## Clues:\n1. Alice is first."}],
            }
        )
        assert "lora-spatial-symbolic-state" in m_leg["selected_loras"]
