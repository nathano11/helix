"""Hardened Compression IQ Restoration, Held-Out OOS Gate, PLE-2bit & Wave 20B Cascade Tests.

CPU-only (`CUDA_VISIBLE_DEVICES=""`), strict LF line endings, zero live GPU touch.

Proves all 3 root-cause fixes in `scripts/stream_compress_hf_model.py`:
  1. Kills rank-16 Gaussian `LDLQ` overfitting (`cal_tokens=16` in R^512 -> `col_scales` blowup
     `~32x`, true held-out OOS SwiGLU cosine `< 0.72`!) and enforces strictly held-out unseen OOS
     gates + true weight-space cosine + clamped `col_scales <= 2.0` + rank-guarded damped LDLQ.
  2. Restores PLE lookup tables from `v1` `0.64 bpw` (`61.8%` deadzone -> `cos ~ 0.63`) to O(1)
     direct-slice `ple_e8_2bit` (`~2.13 bpw`, `cos >= 0.94`, `0 B` VRAM) with exact locked `#12`
     safetensors schema interoperability against `Qwen4CompressedPLEModule`.
  3. Integrates Wave 20B Cross-Layer Error-Feedback Cascade (`--error-feedback`) with strictly
     held-out OOS monotone acceptance & crash-safe `.resume_state` persistence, plus the one-flag
     `--iq-hq` preset passing `verify_checkpoint_compression_gate` directly.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from qwen_learning.adaptive_moe_efficiency import (
    CompressionGateError,
    EntropyAdaptiveMoERouter,
)
from qwen_learning.specialist_model_orchestrator import verify_checkpoint_compression_gate
from scripts import stream_compress_hf_model as scm


def _cosine_flat(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().to(torch.float64).reshape(-1)
    bf = b.detach().to(torch.float64).reshape(-1)
    den = float(torch.linalg.vector_norm(af).item() * torch.linalg.vector_norm(bf).item())
    if den <= 1e-12:
        return 1.0 if float(torch.linalg.vector_norm(af - bf).item()) <= 1e-12 else 0.0
    return float(torch.dot(af, bf).item() / den)


def _make_qwen4_like_moe_checkpoint(
    model_dir: Path,
    *,
    n_layers: int = 1,
    e_cnt: int = 12,
    d_model: int = 512,
    h_inter: int = 256,
    w_mean_scale: float = 0.015,
    shared_core_scale: float = 0.45,
    delta_scale: float = 0.032,
    include_ple: bool = True,
    ple_rows: int = 2048,
    ple_dim: int = 128,
    include_o_proj: bool = False,
    seed: int = 2026,
) -> dict[str, Any]:
    """Build a realistic Qwen4-like MoE HF checkpoint with cross-expert structure and PLE shards."""
    model_dir.mkdir(parents=True, exist_ok=True)
    g = torch.Generator(device="cpu").manual_seed(seed)
    cfg = {
        "model_type": "qwen3_moe",
        "architectures": ["Qwen3MoeForCausalLM"],
        "num_hidden_layers": n_layers,
        "hidden_size": d_model,
        "intermediate_size": h_inter,
        "moe_intermediate_size": h_inter,
        "num_experts": e_cnt,
        "num_experts_per_tok": min(4, e_cnt),
        "vocab_size": 128,
        "first_k_dense_replace": 0,
    }
    (model_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    g_aux = torch.Generator(device="cpu").manual_seed(seed + 5555)
    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": (torch.randn((128, d_model), generator=g_aux) * 0.02).to(torch.bfloat16),
        "model.norm.weight": torch.ones((d_model,), dtype=torch.bfloat16),
    }
    ple_refs: dict[str, torch.Tensor] = {}
    if include_ple:
        for si in range(2):
            pk = f"model.language_model.ple_embeddings.ngram_embeddings.{si}.weight"
            pw = (torch.randn((ple_rows, ple_dim), generator=g_aux) * 0.03).to(torch.bfloat16).contiguous()
            tensors[pk] = pw
            ple_refs[pk] = pw

    layer_refs: list[dict[str, torch.Tensor]] = []
    for lyr in range(n_layers):
        p = f"model.layers.{lyr}"
        tensors[f"{p}.input_layernorm.weight"] = torch.ones((d_model,), dtype=torch.bfloat16)
        lref: dict[str, torch.Tensor] = {}
        if include_o_proj:
            w_o = (torch.randn((d_model, d_model), generator=g) / (d_model ** 0.5)).to(torch.bfloat16).contiguous()
            tensors[f"{p}.self_attn.o_proj.weight"] = w_o
            lref["o_proj"] = w_o

        def _bank(m: int, n: int) -> torch.Tensor:
            wm = torch.randn((m, n), generator=g) * w_mean_scale
            u = torch.randn((m, 8), generator=g) / (m ** 0.5)
            v = torch.randn((n, 8), generator=g) / (n ** 0.5)
            rows = [
                (
                    wm
                    + (u * (torch.randn((8,), generator=g) * shared_core_scale).unsqueeze(0)) @ v.T
                    + torch.randn((m, n), generator=g) * delta_scale
                ).to(torch.bfloat16)
                for _ in range(e_cnt)
            ]
            return torch.stack(rows, dim=0).contiguous()

        w_up = _bank(h_inter, d_model)
        w_gt = _bank(h_inter, d_model)
        w_dn = _bank(d_model, h_inter)
        rg = (torch.randn((e_cnt, d_model), generator=g) * 0.15).to(torch.bfloat16).contiguous()
        tensors[f"{p}.mlp.gate.weight"] = rg
        tensors[f"{p}.mlp.experts.gate_up_proj"] = torch.cat((w_gt, w_up), dim=1).contiguous()
        tensors[f"{p}.mlp.experts.down_proj"] = w_dn
        lref.update({"router_gate": rg, "experts_up": w_up, "experts_gate": w_gt, "experts_down": w_dn})
        layer_refs.append(lref)

    save_file(tensors, str(model_dir / "model.safetensors"))
    return {"config": cfg, "layer_refs": layer_refs, "ple_refs": ple_refs}


def _make_dense_residual_checkpoint(
    model_dir: Path,
    *,
    n_layers: int = 4,
    d_model: int = 96,
    seed: int = 4242,
) -> list[torch.Tensor]:
    """Build a multi-layer dense residual stack with square `o_proj` projections for Wave 20B tests."""
    model_dir.mkdir(parents=True, exist_ok=True)
    g = torch.Generator(device="cpu").manual_seed(seed)
    cfg = {
        "model_type": "qwen3_moe",
        "architectures": ["Qwen3MoeForCausalLM"],
        "num_hidden_layers": n_layers,
        "hidden_size": d_model,
        "intermediate_size": d_model,
        "moe_intermediate_size": d_model,
        "num_experts": 0,
        "num_experts_per_tok": 0,
        "vocab_size": 64,
        "first_k_dense_replace": n_layers,
    }
    (model_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": (torch.randn((64, d_model), generator=g) * 0.05).to(torch.bfloat16),
        "model.norm.weight": torch.ones((d_model,), dtype=torch.bfloat16),
    }
    o_weights: list[torch.Tensor] = []
    for lyr in range(n_layers):
        p = f"model.layers.{lyr}"
        tensors[f"{p}.input_layernorm.weight"] = torch.ones((d_model,), dtype=torch.bfloat16)
        w_o = (torch.randn((d_model, d_model), generator=g) / (d_model ** 0.5)).to(torch.bfloat16).contiguous()
        tensors[f"{p}.self_attn.o_proj.weight"] = w_o
        o_weights.append(w_o)
    save_file(tensors, str(model_dir / "model.safetensors"))
    return o_weights


def test_1_reproduce_v1_rank16_gaussian_ldlq_overfit_vs_iq_hq_restoration(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Prove `v1` rank-16 LDLQ + 0.65 bpw PLE collapses OOS (< 0.72 / < 0.70) and `--iq-hq` restores >= 0.88+ / >= 0.92+."""
    src = tmp_path / "src_qwen4_like"
    built = _make_qwen4_like_moe_checkpoint(
        src, n_layers=1, e_cnt=12, d_model=512, h_inter=256, include_ple=True, seed=2026,
    )

    # A. Reproduce `v1` failure mode: forced rank-16 Gaussian LDLQ (damp=0.01, unclamped col_scales) + 0.65 bpw PLE
    dst_v1 = tmp_path / "dst_v1"
    m_v1 = scm.compress_hf_model_streaming(
        src,
        dst_v1,
        codec="e8_tans_ldlq",
        cold_e8_mode="e8_1p6bit",
        top_m_hero=0,
        top_m_warm=0,
        cold_shared_rank=8,
        use_ldlq=True,
        ldlq_damp_ratio=0.01,
        max_col_scale_ratio=None,
        cal_tokens=16,
        heldout_eval_tokens=64,
        ple_codec="ple_e8_tans",
        ple_target_bpw=0.65,
        min_hero_cosine=0.40,
        min_cold_cosine=0.40,
        min_layer_output_cosine=0.40,
        verbose=False,
    )
    r_v1 = m_v1["layers"][0]
    assert m_v1["uses_ldlq"] is True
    assert r_v1["col_scales_max_min_ratio"] > 5.0, f"expected v1 col_scales blowup, got {r_v1['col_scales_max_min_ratio']}"
    assert r_v1["cold_swiglu_oos_cosine"] < 0.72, f"expected v1 SwiGLU OOS < 0.72, got {r_v1['cold_swiglu_oos_cosine']}"
    assert r_v1["layer_output_cosine"] < 0.72, f"expected v1 layer OOS < 0.72, got {r_v1['layer_output_cosine']}"
    assert m_v1["ple_format"] == "ple_e8_tans"
    assert m_v1["ple_min_cosine_observed"] is not None and m_v1["ple_min_cosine_observed"] < 0.70

    # A2. Hardened held-out OOS gate MUST reject this `v1` overfitting config fail-closed (writes ZERO shards!)
    dst_v1_rejected = tmp_path / "dst_v1_rejected"
    with pytest.raises(CompressionGateError, match="layer_output_cosine"):
        scm.compress_hf_model_streaming(
            src,
            dst_v1_rejected,
            codec="e8_tans_ldlq",
            cold_e8_mode="e8_1p6bit",
            top_m_hero=0,
            top_m_warm=0,
            cold_shared_rank=8,
            use_ldlq=True,
            ldlq_damp_ratio=0.01,
            max_col_scale_ratio=None,
            cal_tokens=16,
            heldout_eval_tokens=64,
            min_hero_cosine=0.40,
            min_cold_cosine=0.40,
            min_layer_output_cosine=0.85,
            verbose=False,
        )
    assert list(dst_v1_rejected.glob("*.safetensors")) == []
    assert not (dst_v1_rejected / "helix_compression_manifest.json").exists()

    # B. Restore IQ with `--iq-hq` via CLI on the EXACT SAME checkpoint!
    dst_hq = tmp_path / "dst_iq_hq"
    rc_hq = scm.main([
        "--model-dir", str(src),
        "--output-dir", str(dst_hq),
        "--iq-hq",
        "--top-m-hero", "0",
        "--top-m-warm", "0",
        "--cold-shared-rank", "8",
        "--heldout-eval-tokens", "64",
        "--device", "cpu",
        "--json",
    ])
    assert rc_hq == 0
    m_hq = json.loads(capsys.readouterr().out)
    r_hq = m_hq["layers"][0]

    # Verify massive verified IQ restoration across SwiGLU OOS, full-layer OOS, weight-space, col_scales, & PLE!
    assert m_hq["iq_hq"] is True
    assert m_hq["cold_codec"] == "e8_2bit"
    assert m_hq["warm_codec"] == "e8_2bit"
    assert m_hq["stack_shared_basis"] is True
    assert m_hq["heldout_oos_evaluated"] is True
    assert m_hq["error_feedback_cascade"] is True
    assert m_hq["cal_tokens"] == scm.DEFAULT_IQ_HQ_CAL_TOKENS
    assert m_hq["uses_ldlq"] is False
    assert r_hq["cold_swiglu_oos_cosine"] >= 0.88, r_hq
    assert r_hq["layer_output_cosine"] >= 0.88, r_hq
    assert r_hq["cold_swiglu_oos_cosine"] > r_v1["cold_swiglu_oos_cosine"] + 0.18
    assert r_hq["weight_space_min_cosine"] >= 0.90, r_hq
    assert r_hq["col_scales_max_min_ratio"] <= 2.0, r_hq
    assert m_hq["col_scales_max_min_ratio"] <= 2.0
    assert m_hq["ple_format"] == "ple_e8_2bit"
    assert m_hq["ple_min_cosine_observed"] is not None and m_hq["ple_min_cosine_observed"] >= 0.92
    assert m_hq["ple_min_cosine_observed"] > m_v1["ple_min_cosine_observed"] + 0.25
    assert m_hq["ple_mean_bpw_observed"] is not None and 2.00 <= m_hq["ple_mean_bpw_observed"] <= 2.25

    # Passes independent SHA-256 verification AND SpecialistModelOrchestrator hardened IQ gate!
    assert scm.verify_compressed_checkpoint(dst_hq)["ok"] is True
    gate_verdict = verify_checkpoint_compression_gate(m_hq)
    assert gate_verdict["passed"] is True
    assert gate_verdict["heldout_oos_cosine"] >= 0.88
    assert gate_verdict["weight_space_cosine"] >= 0.90
    assert gate_verdict["col_scales_max_min_ratio"] <= 2.0

    # Independent reload from disk matches dense BF16 reference on brand-new unseen probe tokens >= 0.88!
    layer_shard = dst_hq / "model-00001-of-00002.safetensors"
    reloaded, _, spec = scm.load_compressed_layer_from_shard(layer_shard)
    assert spec["cold_up"]["kind"] == "cold_shared_basis_e8"
    assert spec["cold_up"]["e8_mode"] == "e8_2bit"

    g_unseen = torch.Generator(device="cpu").manual_seed(987654)
    x_unseen = torch.randn((32, 512), generator=g_unseen)
    ref0 = built["layer_refs"][0]
    probs = F.softmax(F.linear(x_unseen, ref0["router_gate"].float()), dim=-1)
    sv, si = torch.topk(probs, k=4, dim=-1, sorted=True)
    sw = sv / sv.sum(dim=-1, keepdim=True)
    y_ref = EntropyAdaptiveMoERouter.execute_dense_moe(
        x_unseen, si, sw, ref0["experts_up"], ref0["experts_down"], experts_gate=ref0["experts_gate"],
    )
    y_hq, _ = reloaded.forward_moe(x_unseen, router=None, top_k=4)
    assert _cosine_flat(y_hq, y_ref) >= 0.88


def test_2_safe_ldlq_rank_guard_clamped_col_scales_and_no_ldlq_controls(tmp_path: Path) -> None:
    """Verify `_compute_clamped_col_scales`, `_should_enable_ldlq`, `--safe-iq-preset`, `--no-ldlq`, & fail-closed weight gate."""
    # A. Clamped col_scales strictly holds <= 2.0 even under 100x spiked outlier channels + FP16 quantization!
    g = torch.Generator(device="cpu").manual_seed(11)
    x_spike = torch.randn((32, 64), generator=g)
    x_spike[:, 0] *= 100.0
    x_spike[:, 1] *= 0.01
    cs_unclamped = scm._compute_clamped_col_scales(x_spike, 64, max_ratio=None)
    cs_clamped = scm._compute_clamped_col_scales(x_spike, 64, max_ratio=2.0)
    assert cs_unclamped is not None and scm._measure_col_scales_ratio(cs_unclamped) > 50.0
    assert cs_clamped is not None and scm._measure_col_scales_ratio(cs_clamped) <= 2.0 + 1e-3

    # B. Safe rank-deficiency LDLQ guard contract
    assert scm._should_enable_ldlq(use_ldlq=False, safe_ldlq_guard=False, n_cal_tokens=4096, n_cols=64) is False
    assert scm._should_enable_ldlq(use_ldlq=True, safe_ldlq_guard=True, n_cal_tokens=16, n_cols=2048) is True
    assert scm._should_enable_ldlq(use_ldlq=None, safe_ldlq_guard=True, n_cal_tokens=16, n_cols=512) is False
    assert scm._should_enable_ldlq(use_ldlq=None, safe_ldlq_guard=True, n_cal_tokens=255, n_cols=512) is False
    assert scm._should_enable_ldlq(use_ldlq=None, safe_ldlq_guard=True, n_cal_tokens=256, n_cols=512) is True

    # C. End-to-end `--safe-iq-preset` and `--no-ldlq` on `e8_tans_ldlq`
    src = tmp_path / "src_guard"
    _make_qwen4_like_moe_checkpoint(
        src, n_layers=1, e_cnt=8, d_model=128, h_inter=64, include_ple=False, seed=303,
    )

    # C1. Rank-deficient cal_tokens=16 (< 128 // 2) under safe_iq_preset disables LDLQ automatically!
    m_safe_low = scm.compress_hf_model_streaming(
        src, tmp_path / "dst_safe_low",
        codec="e8_tans_ldlq", cold_e8_mode="e8_1p6bit",
        safe_iq_preset=True, cal_tokens=16, top_m_hero=0, top_m_warm=0, cold_shared_rank=6,
        min_cold_cosine=0.75, min_layer_output_cosine=0.75, verbose=False,
    )
    assert m_safe_low["uses_ldlq"] is False
    assert m_safe_low["col_scales_max_min_ratio"] <= 2.0

    # C2. Well-conditioned cal_tokens=128 (>= 128 // 2) under safe_iq_preset enables damped LDLQ + clamped col_scales!
    m_safe_hi = scm.compress_hf_model_streaming(
        src, tmp_path / "dst_safe_hi",
        codec="e8_tans_ldlq", cold_e8_mode="e8_1p6bit",
        safe_iq_preset=True, cal_tokens=128, top_m_hero=0, top_m_warm=0, cold_shared_rank=6,
        min_cold_cosine=0.75, min_layer_output_cosine=0.75, verbose=False,
    )
    assert m_safe_hi["uses_ldlq"] is True
    assert m_safe_hi["config"]["ldlq_damp_ratio"] >= 0.10
    assert m_safe_hi["col_scales_max_min_ratio"] <= 2.0

    # C3. Explicit `--no-ldlq` disables LDLQ even when cal_tokens >= d_in // 2
    m_noldlq = scm.compress_hf_model_streaming(
        src, tmp_path / "dst_noldlq",
        codec="e8_tans_ldlq", cold_e8_mode="e8_1p6bit",
        use_ldlq=False, max_col_scale_ratio=2.0, cal_tokens=128,
        top_m_hero=0, top_m_warm=0, cold_shared_rank=6,
        min_cold_cosine=0.75, min_layer_output_cosine=0.75, verbose=False,
    )
    assert m_noldlq["uses_ldlq"] is False
    assert m_noldlq["col_scales_max_min_ratio"] <= 2.0

    # C4. Fail-closed `min_weight_cosine` breach rejects layer and writes ZERO shards
    dst_wfail = tmp_path / "dst_wfail"
    with pytest.raises(CompressionGateError, match="weight_space_cosine"):
        scm.compress_hf_model_streaming(
            src, dst_wfail,
            codec="e8_tans_ldlq", use_ldlq=False, top_m_hero=0, top_m_warm=0, cold_shared_rank=4,
            min_cold_cosine=0.50, min_layer_output_cosine=0.50, min_weight_cosine=0.9999,
            verbose=False,
        )
    assert list(dst_wfail.glob("*.safetensors")) == []


def test_3_ple_e8_2bit_locked_schema_o1_lookup_runtime_interop_and_auto_escalation(
    tmp_path: Path,
) -> None:
    """Verify O(1) `ple_e8_2bit` (`cos >= 0.94`), exact locked `#12` schema, runtime interop, & `--ple-min-cosine`."""
    assert scm.DEFAULT_PLE_TARGET_BPW == pytest.approx(1.80)

    # A. Direct `ple_e8_2bit` compression, bit-exact O(1) row lookup parity, and locked `#12` dict packing
    g = torch.Generator(device="cpu").manual_seed(77)
    w_ple = (torch.randn((2048, 128), generator=g) * 0.03).to(torch.bfloat16)
    pkg = scm._compress_ple_ngram_shard_e8_2bit(w_ple, device="cpu", seed=2026)
    assert pkg.weight_cosine >= 0.94
    assert 2.05 <= pkg.effective_bits_per_weight <= 2.25

    full_rec = scm.dequantize_ple_rows_e8_2bit(pkg)
    assert _cosine_flat(full_rec, w_ple.float()) >= 0.94
    probe_ids = torch.tensor([0, 7, 511, 1024, 2047, 7], dtype=torch.long)
    o1_rows = scm.lookup_ple_rows_e8_2bit(pkg, probe_ids)
    assert float((o1_rows - full_rec.index_select(0, probe_ids)).abs().max().item()) == 0.0

    # Pack -> unpack bit-exact round-trip & schema check
    t_dict: dict[str, torch.Tensor] = {}
    orig_k = "model.language_model.ple_embeddings.ngram_embeddings.0.weight"
    pref = f"{orig_k}.__helix_ple_e8_2bit"
    meta = scm._pack_ple_e8_2bit_into_dict(t_dict, pref, pkg)
    assert meta["kind"] == "ple_e8_2bit"
    assert meta["orig_shape"] == [2048, 128]
    assert meta["padded_dim"] == 128
    assert meta["block_size"] == 8
    assert meta["e8_mode"] == "e8_2bit"
    assert f"{pref}.codes_u16" in t_dict and t_dict[f"{pref}.codes_u16"].dtype == torch.uint16
    assert f"{pref}.row_scales" in t_dict and t_dict[f"{pref}.row_scales"].dtype == torch.float16
    assert f"{pref}.mean_bf16" in t_dict and t_dict[f"{pref}.mean_bf16"].dtype == torch.bfloat16
    assert f"{pref}.signs_i8" in t_dict and t_dict[f"{pref}.signs_i8"].dtype == torch.int8
    pkg_rt = scm._unpack_ple_e8_2bit_from_dict(t_dict, pref, meta)
    assert float((scm.lookup_ple_rows_e8_2bit(pkg_rt, probe_ids) - o1_rows).abs().max().item()) == 0.0

    # B. End-to-end `--ple-min-cosine 0.92` auto-escalation from `ple_target_bpw=0.65` + runtime interop!
    src = tmp_path / "src_ple"
    built = _make_qwen4_like_moe_checkpoint(
        src, n_layers=1, e_cnt=6, d_model=64, h_inter=64, include_ple=True, ple_rows=1024, ple_dim=128, seed=88,
    )
    dst_esc = tmp_path / "dst_ple_escalated"
    m_esc = scm.compress_hf_model_streaming(
        src, dst_esc,
        warm_codec="e8_2bit", cold_codec="e8_2bit", stack_shared_basis=True,
        top_m_hero=0, top_m_warm=0, cold_shared_rank=4,
        ple_codec="auto", ple_target_bpw=0.65, ple_min_cosine=0.92,
        min_cold_cosine=0.80, min_layer_output_cosine=0.80,
        verbose=False,
    )
    assert m_esc["ple_format"] == "ple_e8_2bit"
    assert m_esc["ple_min_cosine_observed"] is not None and m_esc["ple_min_cosine_observed"] >= 0.94
    assert scm.verify_compressed_checkpoint(dst_esc)["ok"] is True

    # Live cross-module interop: load the ACTUAL global shard written above into Qwen4CompressedPLEModule!
    from qwen_learning.qwen4_e8_native_runtime import Qwen4CompressedPLEModule, _PackedPLEE82BitShard

    g_shards = [s for s in m_esc["shards"] if s["kind"] == "global"]
    assert len(g_shards) >= 1
    runtime_shards: list[Any] = []
    unpacked_pkgs: list[scm.PackedPLEE82BitTable] = []
    for gs in g_shards:
        gp = dst_esc / gs["shard_file"]
        with safe_open(str(gp), framework="pt", device="cpu") as sf:
            s_meta = sf.metadata() or {}
            gspec = json.loads(s_meta["helix_global_spec"])
            comp = gspec["compressed"]
            for ok in sorted(comp.keys()):
                cm = comp[ok]
                if cm["kind"] != "ple_e8_2bit":
                    continue
                p_k = f"{ok}.__helix_ple_e8_2bit"
                codes = sf.get_tensor(f"{p_k}.codes_u16").contiguous()
                rscales = sf.get_tensor(f"{p_k}.row_scales").contiguous()
                mbf16 = sf.get_tensor(f"{p_k}.mean_bf16").contiguous()
                si8 = sf.get_tensor(f"{p_k}.signs_i8").contiguous()
                runtime_shards.append(
                    _PackedPLEE82BitShard(
                        num_rows=int(cm["orig_shape"][0]),
                        dim=int(cm["orig_shape"][1]),
                        padded_dim=int(cm["padded_dim"]),
                        codes_u16=codes,
                        row_scales_fp16=rscales,
                        mean_bf16=mbf16,
                        signs_i8=si8,
                        use_hadamard=bool(cm["use_hadamard"]),
                        fwht_block_size=int(cm["fwht_block_size"]),
                        hadamard_seed=int(cm["hadamard_seed"]),
                        shift_val=float(cm["shift_val"]),
                    )
                )
                unpacked_pkgs.append(
                    scm._unpack_ple_e8_2bit_from_dict(
                        {
                            f"{p_k}.codes_u16": codes,
                            f"{p_k}.row_scales": rscales,
                            f"{p_k}.mean_bf16": mbf16,
                            f"{p_k}.signs_i8": si8,
                        },
                        p_k,
                        cm,
                    )
                )
    assert len(runtime_shards) == 2
    ple_mod = Qwen4CompressedPLEModule(runtime_shards, out_dtype=torch.float32, row_cache_slots=0)
    ids_q = torch.tensor([[0, 17, 1023, 1024, 1500, 2047]], dtype=torch.long)
    rt_out = ple_mod(ids_q)
    assert rt_out.shape == (1, 6, 128)
    assert ple_mod.telemetry()["chunks_decoded"] == 0
    # Verify 0.0 (exact!) parity between stream_compress_hf_model decoder & Qwen4CompressedPLEModule decoder!
    ref_cat = torch.cat(
        [scm.dequantize_ple_rows_e8_2bit(unpacked_pkgs[0]), scm.dequantize_ple_rows_e8_2bit(unpacked_pkgs[1])],
        dim=0,
    )
    assert float((rt_out[0] - ref_cat.index_select(0, ids_q[0])).abs().max().item()) < 1e-5
    orig_cat = torch.cat(
        [
            built["ple_refs"]["model.language_model.ple_embeddings.ngram_embeddings.0.weight"].float(),
            built["ple_refs"]["model.language_model.ple_embeddings.ngram_embeddings.1.weight"].float(),
        ],
        dim=0,
    )
    assert _cosine_flat(rt_out[0], orig_cat.index_select(0, ids_q[0])) >= 0.92

    # C. Fail-closed gate: forcing legacy `ple_codec="ple_e8_tans"` with unreachable `ple_min_cosine=0.92` MUST fail!
    dst_fail = tmp_path / "dst_ple_fail"
    with pytest.raises(CompressionGateError, match="PLE shard"):
        scm.compress_hf_model_streaming(
            src, dst_fail,
            warm_codec="e8_2bit", cold_codec="e8_2bit", stack_shared_basis=True,
            top_m_hero=0, top_m_warm=0, cold_shared_rank=4,
            ple_codec="ple_e8_tans", ple_target_bpw=0.65, ple_min_cosine=0.92,
            min_cold_cosine=0.80, min_layer_output_cosine=0.80,
            verbose=False,
        )
    assert not (dst_fail / "helix_compression_manifest.json").exists()


def test_4_wave20b_error_feedback_cascade_drift_collapse_and_crash_safe_resume(
    tmp_path: Path,
) -> None:
    """Prove Wave 20B `--error-feedback` collapses multi-layer drift & supports crash-safe `--resume`."""
    # A. 4-layer dense residual stack: Wave 20B proximal Ridge + OOS guard collapses cumulative MSE!
    src_dense = tmp_path / "src_dense4"
    o_weights = _make_dense_residual_checkpoint(src_dense, n_layers=4, d_model=96, seed=4242)

    # Low-rank hero_svd_rank=2 intentionally creates measurable NVFP4+SVD quantization error so drift shows clearly
    m_ind = scm.compress_hf_model_streaming(
        src_dense, tmp_path / "dst_dense_ind",
        hero_svd_rank=2, auto_escalate=False,
        error_feedback=False, cal_tokens=160, heldout_eval_tokens=64,
        min_hero_cosine=0.50, min_layer_output_cosine=0.50, verbose=False,
    )
    m_ef = scm.compress_hf_model_streaming(
        src_dense, tmp_path / "dst_dense_ef",
        hero_svd_rank=2, auto_escalate=False,
        error_feedback=True, error_feedback_gain=0.65, error_feedback_ridge=0.05,
        cal_tokens=160, heldout_eval_tokens=64,
        min_hero_cosine=0.50, min_layer_output_cosine=0.50, verbose=False,
    )
    assert m_ind["error_feedback_cascade"] is False
    assert m_ef["error_feedback_cascade"] is True
    assert all(r["error_feedback_applied_count"] >= 1 for r in m_ef["layers"])
    assert m_ef["cascade_final_heldout_cosine"] is not None

    # Evaluate both 4-layer stacks on brand-new unseen activations!
    g_p = torch.Generator(device="cpu").manual_seed(55555)
    x0 = torch.randn((64, 96), generator=g_p)
    alpha = 0.25

    def _eval_dense_4l(dst_d: Path) -> tuple[float, float]:
        ht, hh = x0.clone(), x0.clone()
        for li in range(4):
            sh = dst_d / f"model-{li+1:05d}-of-00005.safetensors"
            lyr, _, _ = scm.load_compressed_layer_from_shard(sh)
            ok = f"model.layers.{li}.self_attn.o_proj.weight"
            w_hat = scm.ActivationWeightedHessianSVDTower.reconstruct(lyr.backbone_packed[ok]).float()
            ht = ht + alpha * F.linear(ht, o_weights[li].float())
            hh = hh + alpha * F.linear(hh, w_hat)
        return _cosine_flat(hh, ht), float((hh - ht).pow(2).mean().item())

    cos_ind, mse_ind = _eval_dense_4l(tmp_path / "dst_dense_ind")
    cos_ef, mse_ef = _eval_dense_4l(tmp_path / "dst_dense_ef")
    assert mse_ef < mse_ind * 0.75, f"expected >=25% MSE collapse: ind={mse_ind:.6f}, ef={mse_ef:.6f}"
    assert cos_ef > cos_ind, f"expected EF cosine lift: ind={cos_ind:.6f}, ef={cos_ef:.6f}"

    # B. 3-layer MoE + Attention `o_proj` crash-safe `--resume` with Wave 20B cascade state persistence!
    src_moe3 = tmp_path / "src_moe3"
    _make_qwen4_like_moe_checkpoint(
        src_moe3, n_layers=3, e_cnt=6, d_model=64, h_inter=64, include_ple=False, include_o_proj=True, seed=909,
    )
    dst_res = tmp_path / "dst_moe3_resume"

    def _interrupt_after_layer_1(layer_idx: int, _rep: dict[str, Any]) -> None:
        if layer_idx == 1:
            raise RuntimeError("simulated power loss after layer 1")

    with pytest.raises(RuntimeError, match="simulated power loss after layer 1"):
        scm.compress_hf_model_streaming(
            src_moe3, dst_res,
            iq_hq=True, top_m_hero=0, top_m_warm=0, cold_shared_rank=4,
            cal_tokens=96, heldout_eval_tokens=32,
            min_hero_cosine=0.80, min_cold_cosine=0.80, min_layer_output_cosine=0.80,
            layer_hook=_interrupt_after_layer_1, verbose=False,
        )
    assert (dst_res / ".resume_state" / "cascade_layer_00001.safetensors").is_file()

    # Switching `--error-feedback` OFF during `--resume` MUST fail closed with ValueError!
    with pytest.raises(ValueError, match="compression settings changed"):
        scm.compress_hf_model_streaming(
            src_moe3, dst_res,
            warm_codec="e8_2bit", cold_codec="e8_2bit", stack_shared_basis=True,
            top_m_hero=0, top_m_warm=0, cold_shared_rank=4,
            error_feedback=False, cal_tokens=96, heldout_eval_tokens=32,
            resume=True, verbose=False,
        )

    # Matching `--resume` skips verified layers 0 & 1, restores cascade state, and finishes layer 2 cleanly!
    m_res = scm.compress_hf_model_streaming(
        src_moe3, dst_res,
        iq_hq=True, top_m_hero=0, top_m_warm=0, cold_shared_rank=4,
        cal_tokens=96, heldout_eval_tokens=32,
        min_hero_cosine=0.80, min_cold_cosine=0.80, min_layer_output_cosine=0.80,
        resume=True, verbose=False,
    )
    assert m_res["layers_resumed"] == [0, 1]
    assert m_res["layers_compressed_this_run"] == [2]
    assert m_res["error_feedback_cascade"] is True
    assert m_res["cascade_final_heldout_cosine"] is not None and m_res["cascade_final_heldout_cosine"] >= 0.85
    assert scm.verify_compressed_checkpoint(dst_res)["ok"] is True


def test_5_iq_hq_dry_run_budget_qwen4_35b_and_hygiene_invariants(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify `--dry-run-budget --preset qwen4-35b-a3b --iq-hq` & strict LF hygiene on owned files."""
    rc = scm.main(["--dry-run-budget", "--preset", "qwen4-35b-a3b", "--iq-hq", "--json"])
    assert rc == 0
    budget = json.loads(capsys.readouterr().out)
    assert budget["iq_hq"] is True
    assert budget["cold_codec"] == "e8_2bit"
    assert budget["warm_codec"] == "e8_2bit"
    assert budget["stack_shared_basis"] is True
    assert budget["spark_fits_128gb_resident"] is True
    assert budget["streaming_fits_under_8gb"] is True
    assert budget["compressed_total_gib"] < 15.0

    # Strict LF (`\n`, zero `\r`) invariant across all owned files
    repo_root = Path(__file__).resolve().parents[1]
    for rel in (
        "scripts/stream_compress_hf_model.py",
        "tests/test_stream_compress_hf_model.py",
        "tests/test_stream_compress_iq_gates.py",
    ):
        raw = (repo_root / rel).read_bytes()
        assert b"\r" not in raw, f"CRLF detected in {rel}"
