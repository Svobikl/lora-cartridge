"""Tests for Cartridges++ spec (AD-1) and KVTC transform codec (AD-2) — Matrix M2."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import safetensors

from cartridge_forge.cartridge_spec import (
    CartridgeOrKVTCCodecError,
    SelfStudyPackIR,
    compose_cartridges,
    compute_numeric_span_weights,
    load_cartridge_safetensors,
    save_cartridge_safetensors,
)
from cartridge_forge.kvtc_codec import (
    compress_kv_state,
    decompress_kv_state,
    dp_allocate_bits,
    evaluate_kvtc_roundtrip,
    fit_kvtc_pca,
)


def _make_structured_kv(
    rng: np.random.Generator,
    n_rows: int,
    dim: int,
    basis: np.ndarray,
    decay: np.ndarray,
    noise_std: float = 0.015,
) -> np.ndarray:
    coeffs = rng.standard_normal((n_rows, basis.shape[0]))
    signal = coeffs @ (decay[:, None] * basis)
    noise = noise_std * rng.standard_normal((n_rows, dim))
    return (signal + noise).astype(np.float32)


class TestCartridgesPlusPlusSpec:
    def test_self_study_pack_ir_valid_sunspec_and_ha(self) -> None:
        sunspec_pack = SelfStudyPackIR(
            pack_id="sunspec_modbus_40071",
            domain="energy_modbus",
            license="apache-2.0",
            replay_ratio=0.15,
            k_tokens=128,
            hidden_size=5120,
            dtype="bfloat16",
            samples=[
                {
                    "instruction": "Read SunSpec register 40071 (0x9C87) per §4.2.",
                    "response": "Register 40071 encodes AC current scale factor.",
                }
            ],
        )
        ha_pack = SelfStudyPackIR(
            pack_id="ha_light_turn_on",
            domain="home_automation",
            license="mit",
            replay_ratio=0.20,
            k_tokens=64,
            hidden_size=5120,
            dtype="bf16",
            samples=["service: light.turn_on\ntarget:\n  entity_id: light.kitchen"],
        )
        assert sunspec_pack.replay_ratio == pytest.approx(0.15)
        assert sunspec_pack.dtype == "bfloat16"
        assert ha_pack.dtype == "bfloat16"
        assert ha_pack.k_tokens == 64

    @pytest.mark.parametrize("bad_replay", [0.0, 0.14, 0.1499, -0.1, 1.05])
    def test_self_study_pack_ir_rejects_invalid_replay(self, bad_replay: float) -> None:
        with pytest.raises(CartridgeOrKVTCCodecError):
            SelfStudyPackIR(
                pack_id="bad_replay",
                domain="energy",
                license="apache-2.0",
                replay_ratio=bad_replay,
                k_tokens=64,
                hidden_size=128,
                dtype="bfloat16",
                samples=[],
            )

    @pytest.mark.parametrize("bad_dtype", ["float32", "float16", "fp16", "int8", "uint16"])
    def test_self_study_pack_ir_rejects_dtype_drift(self, bad_dtype: str) -> None:
        with pytest.raises(CartridgeOrKVTCCodecError):
            SelfStudyPackIR(
                pack_id="bad_dtype",
                domain="energy",
                license="apache-2.0",
                replay_ratio=0.15,
                k_tokens=64,
                hidden_size=128,
                dtype=bad_dtype,
                samples=[],
            )

    @pytest.mark.parametrize("bad_k", [0, -1, 513, 1024])
    def test_self_study_pack_ir_rejects_invalid_k_tokens(self, bad_k: int) -> None:
        with pytest.raises(CartridgeOrKVTCCodecError):
            SelfStudyPackIR(
                pack_id="bad_k",
                domain="energy",
                license="apache-2.0",
                replay_ratio=0.15,
                k_tokens=bad_k,
                hidden_size=128,
                dtype="bfloat16",
                samples=[],
            )

    def test_compute_numeric_span_weights(self) -> None:
        tokens = [
            "Set",
            "SunSpec",
            "register",
            "40071",
            "at",
            "0x9C87",
            "under",
            "§12",
            "§",
            "using",
            "light.turn_on",
            "and",
            "key:",
            "entity_id:",
            "3.14",
            "in",
            "the",
            "living",
            "room",
            ".",
        ]
        weights = compute_numeric_span_weights(tokens, base_weight=1.0, entity_weight=3.0)
        assert weights.shape == (len(tokens),)
        expected = np.array(
            [
                1.0,  # Set
                3.0,  # SunSpec
                1.0,  # register
                3.0,  # 40071
                1.0,  # at
                3.0,  # 0x9C87
                1.0,  # under
                3.0,  # §12
                3.0,  # §
                1.0,  # using
                3.0,  # light.turn_on
                1.0,  # and
                3.0,  # key:
                3.0,  # entity_id:
                3.0,  # 3.14
                1.0,  # in
                1.0,  # the
                1.0,  # living
                1.0,  # room
                1.0,  # .
            ],
            dtype=np.float32,
        )
        np.testing.assert_allclose(weights, expected)
        assert compute_numeric_span_weights([]).shape == (0,)

    def test_compose_cartridges_canonical_sort_and_hash_invariance(self) -> None:
        rng = np.random.default_rng(123)
        e_ha = rng.standard_normal((8, 64)).astype(np.float32)
        e_sun = rng.standard_normal((12, 64)).astype(np.float32)

        comp_1, sha_1, ids_1 = compose_cartridges(
            [
                ("cart_sunspec_40071", e_sun, "bfloat16"),
                ("cart_ha_automation", e_ha, "bf16"),
            ]
        )
        comp_2, sha_2, ids_2 = compose_cartridges(
            [
                ("cart_ha_automation", e_ha, "bfloat16"),
                ("cart_sunspec_40071", e_sun, "bfloat16"),
            ]
        )
        assert ids_1 == ["cart_ha_automation", "cart_sunspec_40071"]
        assert ids_2 == ids_1
        assert len(sha_1) == 64
        assert sha_1 == sha_2
        assert comp_1.shape == (20, 64)
        np.testing.assert_array_equal(comp_1, comp_2)
        np.testing.assert_array_equal(comp_1[:8], e_ha)
        np.testing.assert_array_equal(comp_1[8:], e_sun)

    def test_compose_cartridges_uint16_bf16_representation(self) -> None:
        u1 = np.full((4, 32), 0x3F80, dtype=np.uint16)  # 1.0 in BF16
        u2 = np.full((4, 32), 0x4000, dtype=np.uint16)  # 2.0 in BF16
        comp, sha, ids = compose_cartridges(
            [("z_cart", u2, "bfloat16"), ("a_cart", u1, "bfloat16")]
        )
        assert ids == ["a_cart", "z_cart"]
        assert comp.dtype == np.uint16
        assert comp.shape == (8, 32)
        assert len(sha) == 64
        np.testing.assert_array_equal(comp[:4], u1)
        np.testing.assert_array_equal(comp[4:], u2)

    def test_compose_cartridges_rejects_dtype_drift_and_shape_mismatch(self) -> None:
        arr = np.ones((4, 32), dtype=np.float32)
        with pytest.raises(CartridgeOrKVTCCodecError):
            compose_cartridges([("a", arr, "float32")])
        with pytest.raises(CartridgeOrKVTCCodecError):
            compose_cartridges([("a", arr.astype(np.float64), "bfloat16")])
        with pytest.raises(CartridgeOrKVTCCodecError):
            compose_cartridges([("a", arr.astype(np.float16), "bfloat16")])
        with pytest.raises(CartridgeOrKVTCCodecError):
            compose_cartridges(
                [
                    ("a", np.ones((4, 32), dtype=np.float32), "bfloat16"),
                    ("b", np.ones((4, 64), dtype=np.float32), "bfloat16"),
                ]
            )
        with pytest.raises(CartridgeOrKVTCCodecError):
            compose_cartridges(
                [
                    ("a", np.ones((4, 32), dtype=np.float32), "bfloat16"),
                    ("b", np.ones((4, 32), dtype=np.uint16), "bfloat16"),
                ]
            )
        with pytest.raises(CartridgeOrKVTCCodecError):
            compose_cartridges([])

    def test_safetensors_bf16_roundtrip_and_handle_release(self, tmp_path: Path) -> None:
        st_path = tmp_path / "composed_cart.safetensors"
        arr = np.array([[1.0, -2.5, 0.25, 4.0], [0.5, -1.0, 3.0, -0.125]], dtype=np.float32)
        saved_path = save_cartridge_safetensors(
            st_path,
            arr,
            cartridge_id="cart_a+cart_b",
            dtype_tag="bfloat16",
            metadata={"sorted_ids": "cart_a,cart_b"},
        )
        assert Path(saved_path).exists()

        # Verify actual BF16 dtype in safetensors binary header
        raw_bytes = st_path.read_bytes()
        header_len = int.from_bytes(raw_bytes[:8], "little")
        header = json.loads(raw_bytes[8 : 8 + header_len].decode("utf-8"))
        assert header["prompt_embeds"]["dtype"] == "BF16"

        loaded, meta = load_cartridge_safetensors(st_path)
        assert loaded.shape == (2, 4)
        np.testing.assert_allclose(loaded, arr, atol=1e-2, rtol=1e-2)
        assert meta.get("sorted_ids") == "cart_a,cart_b"

        # Verify file handle was cleanly released on Windows so unlink succeeds
        st_path.unlink()
        assert not st_path.exists()

        # Verify loading non-BF16 safetensors file raises CartridgeOrKVTCCodecError
        bad_path = tmp_path / "bad_f32.safetensors"
        f32 = np.ones((2, 4), dtype=np.float32)
        spec = safetensors.TensorSpec(
            dtype="float32", shape=[2, 4], data_ptr=f32.ctypes.data, data_len=f32.nbytes
        )
        bad_path.write_bytes(safetensors.serialize({"prompt_embeds": spec}))
        with pytest.raises(CartridgeOrKVTCCodecError):
            load_cartridge_safetensors(bad_path)


class TestKVTCCodec:
    def test_fit_kvtc_pca_blocks_fold_overlap(self) -> None:
        rng = np.random.default_rng(1)
        cal = rng.standard_normal((16, 64)).astype(np.float32)
        with pytest.raises(CartridgeOrKVTCCodecError):
            fit_kvtc_pca(
                cal,
                calibration_ids={"doc_01", "doc_02", "doc_03"},
                eval_ids={"doc_03", "doc_04"},
            )

    def test_dp_allocate_bits_respects_budget_and_allowed_widths(self) -> None:
        variances = np.array([10.0, 5.0, 2.0, 0.5, 0.1, 0.01], dtype=np.float64)
        alloc = dp_allocate_bits(variances, max_bits=16)
        assert alloc.shape == (6,)
        assert set(np.unique(alloc)).issubset({0, 2, 4, 8})
        assert int(np.sum(alloc)) <= 16
        assert alloc[0] >= alloc[-1]

    @pytest.mark.parametrize("shape", [(4, 256), (8, 128)])
    def test_kvtc_roundtrip_heldout_meets_compression_and_cosine_gates(
        self, shape: tuple[int, int]
    ) -> None:
        n_eval, dim = shape
        rng = np.random.default_rng(2026 + dim)
        rank = 16
        basis = np.linalg.qr(rng.standard_normal((dim, rank)))[0].T
        decay = np.geomspace(4.5, 0.25, rank)

        cal_kv = _make_structured_kv(rng, n_rows=64, dim=dim, basis=basis, decay=decay)
        eval_kv = _make_structured_kv(rng, n_rows=n_eval, dim=dim, basis=basis, decay=decay)

        cal_ids = {f"cal_{i}" for i in range(64)}
        eval_ids = {f"eval_{i}" for i in range(n_eval)}

        codec = fit_kvtc_pca(
            cal_kv,
            calibration_ids=cal_ids,
            eval_ids=eval_ids,
            target_bits_per_dim=1.0,
        )
        assert codec["avx1_safe"] is True
        v = codec["components"]
        np.testing.assert_allclose(v @ v.T, np.eye(v.shape[0]), atol=1e-5)
        assert set(np.unique(codec["bit_allocation"])).issubset({0, 2, 4, 8})

        payload = compress_kv_state(eval_kv, codec)
        assert isinstance(payload, bytes)
        recon = decompress_kv_state(payload, codec)
        assert recon.shape == eval_kv.shape

        metrics = evaluate_kvtc_roundtrip(eval_kv, codec)
        assert metrics["raw_bytes"] == eval_kv.nbytes
        assert metrics["compressed_bytes"] == len(payload)
        assert metrics["compression_ratio"] >= 16.0
        assert metrics["cosine_similarity"] >= 0.995

    def test_kvtc_rejects_corrupted_payload_or_dim_mismatch(self) -> None:
        rng = np.random.default_rng(99)
        cal = rng.standard_normal((24, 64)).astype(np.float32)
        codec = fit_kvtc_pca(cal, target_bits_per_dim=1.0)

        with pytest.raises(CartridgeOrKVTCCodecError):
            compress_kv_state(rng.standard_normal((4, 32)).astype(np.float32), codec)

        with pytest.raises(CartridgeOrKVTCCodecError):
            decompress_kv_state(b"BAD_PAYLOAD", codec)
