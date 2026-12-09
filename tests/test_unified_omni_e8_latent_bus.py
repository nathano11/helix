"""Wave 21A tests: Unified Cross-Modal `E8 + Spin(8)` Latent Bus (Text + Vision + Voice + 3D).

Runs strictly on CPU (`CUDA_VISIBLE_DEVICES=""`) verifying:
  1. Zero eager `torch` / `numpy` import on module load and pure-Python `O(M)` scaling analysis.
  2. Strict LF (`\\n`, zero `\\r`) line endings and zero unregistered `HELIX_*` tokens.
  3. Exact singularity-free `SO(8)` / `Spin(8)` generalized Cayley rotors (including `-1`
     eigenvalue `pi` rotations) with `||Q^T Q - I|| < 1e-5`, `det(Q) = +1`, and octonion
     triality norm preservation.
  4. Exact `E8` lattice validity of all 256 `E8-Shell-256` (+ origin) bus codebook vectors.
  5. `100.0%` Top-1 bidirectional cross-modal retrieval & `>= 0.990` retrieval cosine across ALL
     6 modality pairs (`text<->vision`, `text<->voice`, `text<->3d`, `vision<->voice`,
     `vision<->3d`, `voice<->3d`) on strictly held-out unseen concepts through the compressed bus.
  6. `>= 8.0x` bus bandwidth compression vs FP16 (`<= 2.0 bits/elem` wire-verified) with
     `>= 0.990` reconstruction cosine and `0.0` direct + wire round-trip decode drift.
  7. Pure `block8_spin8` rotor recovery and heterogeneous `d_m < d_bus` Stiefel orthogonality.
  8. Zero-adapter-tax `cross_modal_bus_forward` attention across heterogeneous modalities (`2D`
     and `3D`, with masks, `0` pairwise adapters, `>= 0.990` cosine vs FP32).
  9. Strict `O(M)` linear scaling (`0` pairwise `O(M^2)` adapters) and `O(1)` dynamic modality
     registration.
 10. Fail-closed negative controls: unpaired/random cross-modal eval & permuted calibration yield
     chance-level retrieval (zero leakage); NaN/Inf/unknown-modality/wrong-dim/tampered-CRC32
     inputs fail closed with `ValueError` and atomic calibration rollback.
 11. Full end-to-end `benchmark_unified_omni_e8_bus()` gate verification.
"""
from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys

import pytest
import torch

from qwen_learning.e8_lattice_compressor import is_valid_e8_point
from qwen_learning.unified_omni_e8_latent_bus import (
    ALL_CANONICAL_PAIRS,
    CANONICAL_MODALITIES,
    DEFAULT_BUS_DIM,
    DEFAULT_MODALITY_DIMS,
    VERSION,
    OmniBusConfig,
    PackedOmniBusPacket,
    UnifiedOmniE8LatentBus,
    align_modalities_procrustes_spin8,
    analyze_modality_scaling,
    benchmark_unified_omni_e8_bus,
    build_e8_origin_shell_256_codebook,
    cayley_block8_orthogonality_metrics,
    cayley_blocks_to_matrices,
    cayley_so8_from_matrix,
    cayley_so8_to_matrix,
    cross_modal_bus_forward,
    generate_synthetic_omni_modal_dataset,
    so8_kabsch_projection,
    spin8_octonion_triality_check,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_lazy_torch_import_and_pure_python_scaling() -> None:
    """Importing the Wave 21A module and running config/scaling must NOT eagerly import torch."""
    code = (
        "import sys; "
        "import qwen_learning.unified_omni_e8_latent_bus as mod; "
        "cfg = mod.OmniBusConfig(); "
        "sc = mod.analyze_modality_scaling(cfg.modality_dims, cfg.d_bus); "
        "assert sc['pairwise_adapter_count'] == 0; "
        "assert sc['bus_gauge_count'] == 4; "
        "assert sc['eliminated_undirected_pairs'] == 6; "
        "assert sc['scaling_complexity'] == 'O(M)'; "
        "assert 'torch' not in sys.modules, 'torch was eagerly imported!'; "
        "assert mod.VERSION.startswith('wave21a-unified-omni-e8-latent-bus')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Lazy import check failed: stdout={proc.stdout!r}, stderr={proc.stderr!r}"


def test_strict_lf_and_zero_unregistered_helix_tokens() -> None:
    """Both Wave 21A files must use strict LF (zero CR) and zero unregistered HELIX_* tokens."""
    from qwen_learning.settings import REGISTRY

    registered = {entry["env"] for entry in REGISTRY}
    pat = re.compile(r"HELIX_[A-Z0-9_]+")

    for rel in (
        "qwen_learning/unified_omni_e8_latent_bus.py",
        "tests/test_unified_omni_e8_latent_bus.py",
    ):
        raw = (REPO_ROOT / rel).read_bytes()
        assert b"\r" not in raw, f"CR byte found in {rel}"
        assert raw.endswith(b"\n"), f"Missing trailing LF in {rel}"

    src_text = (REPO_ROOT / "qwen_learning/unified_omni_e8_latent_bus.py").read_text(encoding="utf-8")
    unregistered = sorted({tok for tok in pat.findall(src_text) if tok not in registered})
    assert unregistered == [], f"Unregistered HELIX_* tokens found: {unregistered}"


def test_cayley_so8_singularity_free_orthogonality_and_triality() -> None:
    """Generalized Cayley SO(8) parameterization handles random AND -1-eigenvalue rotations exactly."""
    gen = torch.Generator(device="cpu").manual_seed(2101)
    q_cases = [
        torch.eye(8, dtype=torch.float64),
        torch.diag(torch.tensor([-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float64)),
        torch.diag(torch.tensor([-1.0] * 8, dtype=torch.float64)),
    ]
    for _ in range(13):
        q_cases.append(so8_kabsch_projection(torch.randn((8, 8), generator=gen, dtype=torch.float64)))

    skews = []
    masks = []
    for q_orig in q_cases:
        s28, m_u8 = cayley_so8_from_matrix(q_orig)
        q_rec = cayley_so8_to_matrix(s28, m_u8)
        assert float((q_rec - q_orig).abs().max().item()) < 1e-12
        skews.append(s28)
        masks.append(m_u8)

    q_batched = cayley_blocks_to_matrices(
        torch.stack(skews, dim=0),
        torch.tensor(masks, dtype=torch.uint8),
    )
    metrics = cayley_block8_orthogonality_metrics(q_batched)
    assert metrics["max_orthogonality_err"] < 1e-12
    assert metrics["max_det_err"] < 1e-12

    metrics_f32 = cayley_block8_orthogonality_metrics(q_batched.to(torch.float32))
    assert metrics_f32["max_orthogonality_err"] < 1e-5
    assert metrics_f32["max_det_err"] < 1e-5

    x_bus = torch.randn((16, len(q_cases) * 8), generator=gen, dtype=torch.float32)
    tri = spin8_octonion_triality_check(x_bus, q_batched)
    assert tri["cayley_max_norm_err"] < 1e-12
    assert tri["octonion_spin8_max_norm_err"] < 1e-5
    assert tri["octonion_max_unit_norm_err"] < 1e-5


def test_e8_origin_shell_256_codebook_validity() -> None:
    """Every entry of the 256-vector E8 bus codebook must be a distinct exact E8 lattice point."""
    cb = build_e8_origin_shell_256_codebook(device="cpu", dtype=torch.float32)
    assert cb.shape == (256, 8)
    assert bool(is_valid_e8_point(cb).all().item())
    assert float(cb[0].abs().max().item()) == 0.0
    n2 = cb.pow(2).sum(dim=-1)
    assert float((n2[1:241] - 2.0).abs().max().item()) < 1e-6
    assert float((n2[241:256] - 4.0).abs().max().item()) < 1e-6
    # Verify all 256 codewords are pairwise distinct
    dists = torch.cdist(cb, cb)
    dists.fill_diagonal_(10.0)
    assert float(dists.min().item()) > 1.0


def test_all_six_modality_pairs_100pct_top1_compression_and_zero_drift() -> None:
    """All 6 cross-modal pairs must hit 100% Top-1, >=0.990 cosine, >=8x vs FP16, and 0.0 drift."""
    ds = generate_synthetic_omni_modal_dataset(
        modality_dims=DEFAULT_MODALITY_DIMS,
        d_bus=DEFAULT_BUS_DIM,
        n_cal=512,
        n_eval=128,
        sensor_noise_rel=0.015,
        seed=2102,
    )
    bus = UnifiedOmniE8LatentBus(modality_dims=DEFAULT_MODALITY_DIMS, d_bus=DEFAULT_BUS_DIM)
    align_rep = align_modalities_procrustes_spin8(bus, ds["cal_embeddings"], anchor_modality="text")
    assert bus.is_calibrated is True
    assert align_rep["pairwise_adapter_count"] == 0
    assert align_rep["max_cayley_ortho_err"] < 1e-12
    assert align_rep["max_full_gauge_ortho_err"] < 1e-12

    ortho = bus.gauge_orthogonality_audit()
    assert ortho["passes_orthogonality_gate"] is True
    assert ortho["max_cayley_f32_ortho_err"] < 1e-5
    assert ortho["max_full_gauge_f32_ortho_err"] < 1e-5
    assert ortho["max_cayley_det_err"] < 1e-12

    rep = bus.evaluate_cross_modal_retrieval(
        ds["eval_embeddings"],
        compress_bus=True,
        verify_wire_roundtrip=True,
    )
    assert rep["num_pairs"] == 6
    expected_pair_keys = {f"{a}<->{b}" for a, b in ALL_CANONICAL_PAIRS}
    assert set(rep["pairs"].keys()) == expected_pair_keys

    for pair_key in expected_pair_keys:
        pm = rep["pairs"][pair_key]
        assert pm["top1_fwd"] == 1.0, f"{pair_key} fwd top1={pm['top1_fwd']}"
        assert pm["top1_bwd"] == 1.0, f"{pair_key} bwd top1={pm['top1_bwd']}"
        assert pm["top1_mean"] == 1.0
        assert pm["mrr"] == 1.0
        assert pm["paired_cosine"] >= 0.990, f"{pair_key} cosine={pm['paired_cosine']}"

    for mod in CANONICAL_MODALITIES:
        mm = rep["per_modality"][mod]
        assert mm["reconstruction_cosine"] >= 0.990
        assert mm["compression_vs_fp16_x"] >= 8.0
        assert mm["bits_per_elem"] <= 2.0
        assert mm["decode_drift"] == 0.0
        assert mm["wire_roundtrip_drift"] == 0.0

    assert rep["max_decode_drift"] == 0.0
    assert rep["max_wire_roundtrip_drift"] == 0.0


def test_block8_spin8_pure_rotor_recovery_and_alignment() -> None:
    """Pure block-8 Spin(8) mode (fixed identity bridge) recovers exact SO(8)^B rotations."""
    dims = {"text": 128, "vision": 128, "voice": 128, "3d": 128}
    ds = generate_synthetic_omni_modal_dataset(
        modality_dims=dims,
        d_bus=128,
        n_cal=256,
        n_eval=96,
        sensor_noise_rel=0.01,
        block8_only=True,
        seed=2103,
    )
    bus = UnifiedOmniE8LatentBus(modality_dims=dims, d_bus=128)
    align_rep = align_modalities_procrustes_spin8(
        bus,
        ds["cal_embeddings"],
        anchor_modality="text",
        align_mode="block8_spin8",
    )
    assert align_rep["align_mode"] == "block8_spin8"

    # Stiefel bridge MUST remain exact identity in block8_spin8 mode
    eye = torch.eye(128, dtype=torch.float64)
    for mod in dims:
        assert float((bus.gauges[mod].stiefel_bridge - eye).abs().max().item()) == 0.0

    ortho = bus.gauge_orthogonality_audit()
    assert ortho["passes_orthogonality_gate"] is True
    assert ortho["max_cayley_f64_ortho_err"] < 1e-12

    rep = bus.evaluate_cross_modal_retrieval(ds["eval_embeddings"], compress_bus=True)
    assert rep["min_pair_top1"] == 1.0
    assert rep["min_pair_cosine"] >= 0.990
    assert rep["min_reconstruction_cosine"] >= 0.990
    assert rep["max_decode_drift"] == 0.0


def test_heterogeneous_subdim_modality_lt_d_bus_orthogonality() -> None:
    """Modalities with d_m < d_bus (and even n_cal < d_m) maintain exact Stiefel + SO(8) isometry."""
    gen = torch.Generator(device="cpu").manual_seed(2104)
    dims = {"text": 96, "vision": 192, "voice": 64, "3d": 128}
    d_bus = 128
    bus = UnifiedOmniE8LatentBus(modality_dims=dims, d_bus=d_bus)

    # Deliberately test small n_cal=48 (< d_text=96 and < d_voice=64? 48 < 64!) for QR completion
    z_shared = torch.randn((48, 48), generator=gen, dtype=torch.float32)
    paired = {}
    for m, dm in dims.items():
        proj, _ = torch.linalg.qr(torch.randn((dm, 48), generator=gen, dtype=torch.float32), mode="reduced")
        paired[m] = z_shared @ proj.t()

    align_modalities_procrustes_spin8(bus, paired, anchor_modality="text")
    ortho = bus.gauge_orthogonality_audit()
    assert ortho["passes_orthogonality_gate"] is True
    assert ortho["max_cayley_f64_ortho_err"] < 1e-12
    assert ortho["max_full_gauge_f64_ortho_err"] < 1e-12

    pkt = bus.encode_to_bus("voice", paired["voice"])
    z_dec = bus.decode_from_bus(pkt)
    x_voice_hat = bus.decode_from_bus(pkt, target_modality="voice")
    assert z_dec.shape == (48, d_bus)
    assert x_voice_hat.shape == (48, 64)


def test_cross_modal_bus_forward_zero_adapter_tax_attention() -> None:
    """cross_modal_bus_forward runs exact cross-modal attention in the compressed E8 bus (2D & 3D)."""
    ds = generate_synthetic_omni_modal_dataset(
        modality_dims=DEFAULT_MODALITY_DIMS,
        d_bus=DEFAULT_BUS_DIM,
        n_cal=512,
        n_eval=128,
        sensor_noise_rel=0.015,
        seed=2105,
    )
    bus = UnifiedOmniE8LatentBus(modality_dims=DEFAULT_MODALITY_DIMS, d_bus=DEFAULT_BUS_DIM)
    align_modalities_procrustes_spin8(bus, ds["cal_embeddings"], anchor_modality="text")

    # 2D test: text queries vision + voice + 3d simultaneously
    kv_2d = {m: ds["eval_embeddings"][m] for m in ("vision", "voice", "3d")}
    res_comp = cross_modal_bus_forward(
        bus,
        "text",
        ds["eval_embeddings"]["text"],
        kv_2d,
        compress_bus=True,
    )
    res_fp32 = cross_modal_bus_forward(
        bus,
        "text",
        ds["eval_embeddings"]["text"],
        kv_2d,
        compress_bus=False,
    )
    assert res_comp.output.shape == ds["eval_embeddings"]["text"].shape
    assert res_comp.bus_output.shape == (128, DEFAULT_BUS_DIM)
    assert res_comp.attention_weights.shape == (128, 128 * 3)
    assert res_comp.pairwise_adapter_count == 0
    assert res_comp.active_gauge_count == 4
    assert res_comp.max_decode_drift == 0.0
    assert res_comp.bus_compression_vs_fp16_x >= 8.0
    assert res_comp.bits_per_elem <= 2.0

    attn_cos = float(
        torch.nn.functional.cosine_similarity(res_comp.bus_output, res_fp32.bus_output, dim=-1).mean().item()
    )
    assert attn_cos >= 0.990

    # With QK-Norm in the shared E8 bus, attention focuses 100% on the matching concept across all 3 modalities!
    res_qkn = cross_modal_bus_forward(
        bus,
        "text",
        ds["eval_embeddings"]["text"],
        kv_2d,
        compress_bus=True,
        qk_norm=True,
    )
    n_ev = 128
    top_idx = res_qkn.attention_weights.argmax(dim=-1) % n_ev
    match_rate = float((top_idx == torch.arange(n_ev)).float().mean().item())
    assert match_rate == 1.0

    # 3D batched test + self modality included in kv_streams + boolean attn_mask + return_bus_space
    q_3d = ds["eval_embeddings"]["voice"][:32].reshape(2, 16, DEFAULT_MODALITY_DIMS["voice"])
    kv_3d = {
        "text": ds["eval_embeddings"]["text"][:32].reshape(2, 16, DEFAULT_MODALITY_DIMS["text"]),
        "voice": q_3d,
        "3d": ds["eval_embeddings"]["3d"][:32].reshape(2, 16, DEFAULT_MODALITY_DIMS["3d"]),
    }
    mask = torch.ones((2, 16, 48), dtype=torch.bool)
    mask[:, :, 32:] = False  # Mask out 3d stream
    res_3d = cross_modal_bus_forward(
        bus,
        "voice",
        q_3d,
        kv_3d,
        compress_bus=True,
        return_bus_space=True,
        attn_mask=mask,
    )
    assert res_3d.output.shape == (2, 16, DEFAULT_BUS_DIM)
    assert torch.equal(res_3d.output, res_3d.bus_output)
    assert res_3d.attention_weights.shape == (2, 16, 48)
    assert float(res_3d.attention_weights[:, :, 32:].max().item()) < 1e-6
    assert res_3d.max_decode_drift == 0.0


def test_o_m_linear_scaling_and_dynamic_modality_registration() -> None:
    """Gauge count & params scale strictly linearly O(M) with 0 pairwise O(M^2) adapters."""
    d_bus = 256
    s4 = analyze_modality_scaling({f"m{i}": 256 for i in range(4)}, d_bus=d_bus)
    s8 = analyze_modality_scaling({f"m{i}": 256 for i in range(8)}, d_bus=d_bus)
    s12 = analyze_modality_scaling({f"m{i}": 256 for i in range(12)}, d_bus=d_bus)

    for sc, m in ((s4, 4), (s8, 8), (s12, 12)):
        assert sc["pairwise_adapter_count"] == 0
        assert sc["bus_gauge_count"] == m
        assert sc["eliminated_undirected_pairs"] == (m * (m - 1)) // 2

    # Exact linear growth for bus gauges vs quadratic growth for pairwise adapters!
    assert s8["total_bus_gauge_params"] == 2 * s4["total_bus_gauge_params"]
    assert s12["total_bus_gauge_params"] == 3 * s4["total_bus_gauge_params"]
    assert s8["total_spin8_cayley_params"] == 2 * s4["total_spin8_cayley_params"]
    assert s8["equivalent_pairwise_adapter_params"] * 3 == s4["equivalent_pairwise_adapter_params"] * 14

    # Dynamic O(1) modality registration on live bus
    bus = UnifiedOmniE8LatentBus(modality_dims=DEFAULT_MODALITY_DIMS, d_bus=d_bus)
    assert bus.num_modalities == 4
    assert bus.pairwise_adapter_count == 0
    bus.register_modality("tactile", 304)
    assert bus.num_modalities == 5
    assert bus.num_gauges == 5
    assert bus.pairwise_adapter_count == 0
    assert bus.scaling_report()["eliminated_undirected_pairs"] == 10


def test_packet_serialization_roundtrip_tans_raw_and_single_token() -> None:
    """Wire serialization round-trips with exact 0.0 drift for tANS, raw, N=1, and N=64."""
    ds = generate_synthetic_omni_modal_dataset(n_cal=512, n_eval=64, seed=2106)
    bus = UnifiedOmniE8LatentBus()
    align_modalities_procrustes_spin8(bus, ds["cal_embeddings"])

    for use_tans in (True, False):
        for n_tok in (1, 17, 64):
            x = ds["eval_embeddings"]["vision"][:n_tok]
            pkt = bus.encode_to_bus("vision", x, use_tans=use_tans)
            wire = pkt.to_bytes()
            assert pkt.total_compressed_bytes == len(wire)
            pkt2 = PackedOmniBusPacket.from_bytes(wire)
            z1 = bus.decode_from_bus(pkt)
            z2 = bus.decode_from_bus(pkt2)
            assert torch.equal(z1, z2)
            assert float((z1 - z2).abs().max().item()) == 0.0
            # Cross-modal native projection via exact orthogonal adjoint
            x_text_proj = bus.decode_from_bus(pkt2, target_modality="text")
            assert x_text_proj.shape == (n_tok, DEFAULT_MODALITY_DIMS["text"])
            if n_tok == 64 and use_tans:
                assert pkt.compression_vs_fp16_x >= 8.0
                assert pkt.bits_per_elem <= 2.0


def test_negative_controls_unpaired_random_eval_and_permuted_calibration() -> None:
    """Unpaired/random tokens AND permuted calibration MUST yield chance-level retrieval (0 leakage)."""
    ds = generate_synthetic_omni_modal_dataset(n_cal=512, n_eval=128, seed=2107)
    bus = UnifiedOmniE8LatentBus()
    align_modalities_procrustes_spin8(bus, ds["cal_embeddings"])

    # Negative Control A: independent random eval tokens across all 6 pairs
    neg_eval = bus.evaluate_cross_modal_retrieval(ds["unpaired_random_eval"], compress_bus=True)
    assert neg_eval["mean_pair_top1"] <= 0.08
    assert abs(neg_eval["mean_pair_cosine"]) <= 0.15
    for pair_key, pm in neg_eval["pairs"].items():
        assert pm["top1_mean"] <= 0.08, f"Leakage detected on unpaired {pair_key}: {pm['top1_mean']}"

    # Negative Control B: randomly permuted calibration pairings -> held-out paired eval stays chance!
    gen = torch.Generator(device="cpu").manual_seed(2108)
    permuted_cal = {"text": ds["cal_embeddings"]["text"]}
    for m in ("vision", "voice", "3d"):
        perm = torch.randperm(512, generator=gen)
        permuted_cal[m] = ds["cal_embeddings"][m][perm]

    bus_bad = UnifiedOmniE8LatentBus()
    align_modalities_procrustes_spin8(bus_bad, permuted_cal)
    neg_cal = bus_bad.evaluate_cross_modal_retrieval(ds["eval_embeddings"], compress_bus=True)
    assert neg_cal["mean_pair_top1"] <= 0.08
    assert abs(neg_cal["mean_pair_cosine"]) <= 0.15


def test_fail_closed_value_errors_and_atomic_rollback() -> None:
    """NaN/Inf, unknown modality, wrong dim, tampered CRC32, and bad configs fail closed with ValueError."""
    # Invalid configs
    with pytest.raises(ValueError):
        OmniBusConfig(d_bus=250)  # not a multiple of 8
    with pytest.raises(ValueError):
        OmniBusConfig(modality_dims={})
    with pytest.raises(ValueError):
        OmniBusConfig(tans_num_lanes=30)  # not power of 2

    ds = generate_synthetic_omni_modal_dataset(n_cal=128, n_eval=16, seed=2109)
    bus = UnifiedOmniE8LatentBus()
    align_modalities_procrustes_spin8(bus, ds["cal_embeddings"])
    pre_text_gauge = bus.gauges["text"].full_gauge_matrix().clone()
    pre_vis_gauge = bus.gauges["vision"].full_gauge_matrix().clone()

    # Atomic rollback when calibration receives NaN in one modality
    poisoned_cal = {k: v.clone() for k, v in ds["cal_embeddings"].items()}
    poisoned_cal["3d"][5, 10] = float("nan")
    with pytest.raises(ValueError, match="Non-finite"):
        align_modalities_procrustes_spin8(bus, poisoned_cal)
    assert torch.equal(bus.gauges["text"].full_gauge_matrix(), pre_text_gauge)
    assert torch.equal(bus.gauges["vision"].full_gauge_matrix(), pre_vis_gauge)

    # NaN / Inf / overflow / wrong modality / wrong dim / empty / bad rank
    x_ok = ds["eval_embeddings"]["text"][:4].clone()
    x_nan = x_ok.clone()
    x_nan[0, 0] = float("nan")
    x_inf = x_ok.clone()
    x_inf[0, 1] = float("-inf")
    x_huge = x_ok.clone()
    x_huge[0, 2] = 1e9

    for bad_t in (x_nan, x_inf, x_huge, torch.empty((0, DEFAULT_MODALITY_DIMS["text"])), x_ok[0]):
        with pytest.raises(ValueError):
            bus.encode_to_bus("text", bad_t)
        with pytest.raises(ValueError):
            bus.project_to_bus("text", bad_t)

    with pytest.raises(ValueError, match="Unknown modality"):
        bus.encode_to_bus("smell", x_ok)
    with pytest.raises(ValueError, match="Dimension mismatch"):
        bus.encode_to_bus("text", ds["eval_embeddings"]["vision"][:4])
    with pytest.raises(ValueError, match="Unknown target_modality"):
        bus.decode_from_bus(bus.encode_to_bus("text", x_ok), target_modality="radar")
    with pytest.raises(ValueError):
        cross_modal_bus_forward(bus, "text", x_ok, {})
    with pytest.raises(ValueError):
        cross_modal_bus_forward(bus, "text", x_ok, {"vision": x_nan[:, :10]})

    # Wire packet tamper / truncation / wrong magic / mismatched d_bus
    pkt = bus.encode_to_bus("text", ds["eval_embeddings"]["text"])
    wire = pkt.to_bytes()
    with pytest.raises(ValueError, match="Truncated"):
        PackedOmniBusPacket.from_bytes(wire[:12])
    bad_magic = b"BADMAGIC" + wire[8:]
    with pytest.raises(ValueError, match="Invalid omni bus packet magic"):
        PackedOmniBusPacket.from_bytes(bad_magic)
    tampered = bytearray(wire)
    tampered[len(tampered) // 2] ^= 0xFF
    with pytest.raises(ValueError, match="CRC32"):
        PackedOmniBusPacket.from_bytes(bytes(tampered))

    other_bus = UnifiedOmniE8LatentBus(d_bus=128)
    with pytest.raises(ValueError, match="does not match bus d_bus"):
        other_bus.decode_from_bus(pkt)


def test_benchmark_unified_omni_e8_bus_end_to_end_gates() -> None:
    """Full falsifiable Wave 21A benchmark must pass every single gate on CPU."""
    res = benchmark_unified_omni_e8_bus(seed=2026)
    assert res["version"] == VERSION
    assert res["all_gates_passed"] is True, f"Failed gates: {res['gates']}"
    for gate_name, passed in res["gates"].items():
        assert passed is True, f"Gate {gate_name!r} failed"
    assert res["eval_retrieval"]["min_pair_top1"] == 1.0
    assert res["eval_retrieval"]["min_pair_cosine"] >= 0.990
    assert res["eval_retrieval"]["min_reconstruction_cosine"] >= 0.990
    assert res["eval_retrieval"]["min_compression_vs_fp16_x"] >= 8.0
    assert res["eval_retrieval"]["max_bits_per_elem"] <= 2.0
    assert res["eval_retrieval"]["max_decode_drift"] == 0.0
    assert res["eval_retrieval"]["max_wire_roundtrip_drift"] == 0.0
    assert res["orthogonality"]["max_cayley_f32_ortho_err"] < 1e-5
    assert res["scaling"]["pairwise_adapter_count"] == 0
    assert res["negative_controls"]["unpaired_random_mean_top1"] <= 0.08
