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


def _shard_tensor_payload_bytes(shard_path: Path) -> int:
    """Return exact raw tensor payload byte count inside a `.safetensors` shard."""
    total = 0
    with safe_open(str(shard_path), framework="pt", device="cpu") as sf:
        for k in sf.keys():
            t = sf.get_tensor(k)
            total += int(t.numel() * t.element_size())
    return total


def _make_semantic_embed_moe_checkpoint(
    model_dir: Path,
    *,
    e_cnt: int = 8,
    d_model: int = 128,
    h_inter: int = 64,
    seed: int = 3040,
) -> dict[str, Any]:
    """Build a realistic MoE checkpoint whose `embed_tokens.weight` spans a low-rank LLM semantic subspace."""
    built = _make_qwen4_like_moe_checkpoint(
        model_dir,
        n_layers=1,
        e_cnt=e_cnt,
        d_model=d_model,
        h_inter=h_inter,
        w_mean_scale=0.015,
        shared_core_scale=0.35,
        delta_scale=0.06,
        include_ple=False,
        seed=seed,
    )
    shard = model_dir / "model.safetensors"
    with safe_open(str(shard), framework="pt", device="cpu") as sf:
        tensors = {k: sf.get_tensor(k).clone() for k in sf.keys()}
    ge = torch.Generator(device="cpu").manual_seed(seed + 1)
    basis = torch.randn((24, d_model), generator=ge) / (24 ** 0.5)
    tensors["model.embed_tokens.weight"] = (
        (torch.randn((128, 24), generator=ge) @ basis * 0.05)
        + torch.randn((128, d_model), generator=ge) * 0.005
    ).to(torch.bfloat16).contiguous()
    save_file(tensors, str(shard))
    built["semantic_basis"] = basis
    return built


def test_6_wave30c_voronoi_heal_zero_extra_bytes_oos_improvement_and_all_modes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Wave 30C: Prove `--voronoi-heal` cuts held-out OOS MSE & lifts OOS cosine at +0 B across zero_byte/kfac/mezo."""
    import subprocess
    import sys

    # A. Lazy import check: importing `scripts.stream_compress_hf_model` must NOT eagerly import the Voronoi healer!
    repo_root = Path(__file__).resolve().parents[1]
    chk = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; from scripts import stream_compress_hf_model as scm; "
                "assert 'qwen_learning.lattice_voronoi_kl_healer' not in sys.modules; "
                "assert scm.VORONOI_HEAL_MODES == ('zero_byte', 'mezo', 'kfac')"
            ),
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert chk.returncode == 0, chk.stderr

    # B. End-to-end CLI `--iq-hq --voronoi-heal` vs unhealed `--iq-hq` using checkpoint's own semantic embeddings!
    src = tmp_path / "src_voronoi"
    built = _make_semantic_embed_moe_checkpoint(src, e_cnt=8, d_model=128, h_inter=64, seed=3040)

    dst_base = tmp_path / "dst_base"
    rc_base = scm.main([
        "--model-dir", str(src),
        "--output-dir", str(dst_base),
        "--iq-hq",
        "--top-m-hero", "0",
        "--top-m-warm", "2",
        "--warm-tower-rank", "0",
        "--cold-shared-rank", "4",
        "--cal-tokens", "256",
        "--heldout-eval-tokens", "64",
        "--min-warm-cosine", "0.75",
        "--min-cold-cosine", "0.75",
        "--min-layer-output-cosine", "0.75",
        "--device", "cpu",
        "--json",
    ])
    assert rc_base == 0
    m_base = json.loads(capsys.readouterr().out)
    assert m_base["voronoi_heal_enabled"] is False
    assert m_base["voronoi_flips_accepted"] == 0
    assert m_base["voronoi_extra_bytes"] == 0

    dst_vh = tmp_path / "dst_voronoi_cli"
    rc_vh = scm.main([
        "--model-dir", str(src),
        "--output-dir", str(dst_vh),
        "--iq-hq",
        "--voronoi-heal",
        "--voronoi-heal-passes", "2",
        "--voronoi-heal-mode", "zero_byte",
        "--top-m-hero", "0",
        "--top-m-warm", "2",
        "--warm-tower-rank", "0",
        "--cold-shared-rank", "4",
        "--cal-tokens", "256",
        "--heldout-eval-tokens", "64",
        "--min-warm-cosine", "0.75",
        "--min-cold-cosine", "0.75",
        "--min-layer-output-cosine", "0.75",
        "--device", "cpu",
        "--json",
    ])
    assert rc_vh == 0
    m_vh = json.loads(capsys.readouterr().out)

    # Verify manifest schema, strictly held-out OOS improvement, and EXACT 0 extra storage bytes!
    assert m_vh["voronoi_heal_enabled"] is True
    assert m_vh["voronoi_heal_mode"] == "zero_byte"
    assert m_vh["voronoi_heal_passes"] == 2
    assert m_vh["voronoi_flips_accepted"] > 0
    assert m_vh["voronoi_layers_rolled_back"] == 0
    assert m_vh["voronoi_extra_bytes"] == 0
    assert m_vh["voronoi_oos_mse_before"] is not None and m_vh["voronoi_oos_mse_after"] is not None
    assert m_vh["voronoi_oos_cos_before"] is not None and m_vh["voronoi_oos_cos_after"] is not None
    assert m_vh["voronoi_oos_mse_after"] < m_vh["voronoi_oos_mse_before"] * 0.98
    assert m_vh["voronoi_oos_cos_after"] > m_vh["voronoi_oos_cos_before"] + 0.001
    assert m_vh["packed_bytes"] == m_base["packed_bytes"]
    assert _shard_tensor_payload_bytes(dst_vh / "model-00001-of-00002.safetensors") == _shard_tensor_payload_bytes(
        dst_base / "model-00001-of-00002.safetensors"
    )
    assert scm.verify_compressed_checkpoint(dst_vh)["ok"] is True
    assert verify_checkpoint_compression_gate(m_vh)["passed"] is True

    # C. Verify `kfac` and zero-autograd `mezo` modes on `e8_2bit` + `e8_1p6bit` with explicit `calibration_activations`
    g = torch.Generator(device="cpu").manual_seed(3031)
    basis = built["semantic_basis"]
    x_all = torch.randn((320, 24), generator=g) @ basis + torch.randn((320, 128), generator=g) * 0.12

    m_kfac = scm.compress_hf_model_streaming(
        src, tmp_path / "dst_kfac",
        warm_codec="e8_2bit", cold_codec="e8_1p6bit", stack_shared_basis=True,
        top_m_hero=0, top_m_warm=2, warm_tower_rank=0, cold_shared_rank=4,
        calibration_activations=x_all,
        voronoi_heal=True, voronoi_heal_passes=2, voronoi_heal_mode="kfac",
        min_warm_cosine=0.70, min_cold_cosine=0.70, min_layer_output_cosine=0.70,
        verbose=False,
    )
    assert m_kfac["voronoi_heal_enabled"] is True
    assert m_kfac["voronoi_heal_mode"] == "kfac"
    assert m_kfac["voronoi_flips_accepted"] > 0
    assert m_kfac["voronoi_extra_bytes"] == 0
    assert m_kfac["voronoi_oos_mse_after"] < m_kfac["voronoi_oos_mse_before"]
    assert m_kfac["voronoi_oos_cos_after"] > m_kfac["voronoi_oos_cos_before"]

    m_mezo = scm.compress_hf_model_streaming(
        src, tmp_path / "dst_mezo",
        warm_codec="e8_2bit", cold_codec="e8_2bit", stack_shared_basis=True,
        top_m_hero=0, top_m_warm=2, warm_tower_rank=0, cold_shared_rank=4,
        calibration_activations=x_all,
        voronoi_heal=True, voronoi_heal_passes=2, voronoi_heal_mode="mezo",
        min_warm_cosine=0.70, min_cold_cosine=0.70, min_layer_output_cosine=0.70,
        verbose=False,
    )
    assert m_mezo["voronoi_heal_enabled"] is True
    assert m_mezo["voronoi_heal_mode"] == "mezo"
    assert m_mezo["voronoi_extra_bytes"] == 0
    assert m_mezo["voronoi_oos_mse_after"] <= m_mezo["voronoi_oos_mse_before"]
    assert m_mezo["voronoi_oos_cos_after"] >= m_mezo["voronoi_oos_cos_before"]

    # D. `--resume` blocks switching `--voronoi-heal` mode fail-closed!
    with pytest.raises(ValueError, match="compression settings changed"):
        scm.compress_hf_model_streaming(
            src, dst_vh,
            iq_hq=True, voronoi_heal=False,
            top_m_hero=0, top_m_warm=2, warm_tower_rank=0, cold_shared_rank=4,
            cal_tokens=256, heldout_eval_tokens=64,
            min_warm_cosine=0.75, min_cold_cosine=0.75, min_layer_output_cosine=0.75,
            resume=True, verbose=False,
        )


def test_7_wave30c_voronoi_heal_fail_closed_adversarial_rollback_and_native_runtime_interop(
    tmp_path: Path,
) -> None:
    """Wave 30C: Prove atomic rollback on poisoned/adversarial targets & bit-clean `qwen4_e8_native_runtime` execution."""
    from qwen_learning.qwen4_e8_native_runtime import Qwen4CompressedE8Experts

    src = tmp_path / "src_adv"
    built = _make_semantic_embed_moe_checkpoint(src, e_cnt=8, d_model=128, h_inter=64, seed=3050)
    g = torch.Generator(device="cpu").manual_seed(3051)
    basis = built["semantic_basis"]
    x_all = torch.randn((320, 24), generator=g) @ basis + torch.randn((320, 128), generator=g) * 0.12

    common_kw: dict[str, Any] = {
        "warm_codec": "e8_2bit",
        "cold_codec": "e8_2bit",
        "stack_shared_basis": True,
        "top_m_hero": 0,
        "top_m_warm": 2,
        "warm_tower_rank": 0,
        "cold_shared_rank": 4,
        "calibration_activations": x_all,
        "min_warm_cosine": 0.70,
        "min_cold_cosine": 0.70,
        "min_layer_output_cosine": 0.70,
        "verbose": False,
    }

    # 1. Clean unhealed baseline & clean Voronoi-healed checkpoint
    dst_base = tmp_path / "dst_base"
    m_base = scm.compress_hf_model_streaming(src, dst_base, voronoi_heal=False, **common_kw)

    dst_healed = tmp_path / "dst_healed"
    m_healed = scm.compress_hf_model_streaming(
        src, dst_healed, voronoi_heal=True, voronoi_heal_passes=2, voronoi_heal_mode="zero_byte", **common_kw,
    )
    assert m_healed["voronoi_flips_accepted"] > 0
    assert m_healed["voronoi_layers_rolled_back"] == 0
    assert m_healed["voronoi_extra_bytes"] == 0
    assert m_healed["voronoi_oos_mse_after"] < m_healed["voronoi_oos_mse_before"]
    assert m_healed["voronoi_oos_cos_after"] > m_healed["voronoi_oos_cos_before"]

    # 2. Fail-closed adversarial rollback tests:
    #    (a) Sign-flipped validation targets, (b) NaN validation targets, (c) Sign-flipped train targets
    poison_cases = [
        ("poison_val_neg", {"voronoi_val_target_transform": lambda _x, y: -y}),
        ("poison_val_nan", {"voronoi_val_target_transform": lambda _x, y: torch.full_like(y, float("nan"))}),
        ("poison_train_neg", {"voronoi_train_target_transform": lambda _x, y: -y}),
    ]
    base_shard = dst_base / "model-00001-of-00002.safetensors"
    with safe_open(str(base_shard), framework="pt", device="cpu") as sf_base:
        base_code_tensors = {
            k: sf_base.get_tensor(k).clone() for k in sf_base.keys() if "packed_codes" in k or "row_scales" in k
        }
    assert len(base_code_tensors) > 0

    for label, poison_kw in poison_cases:
        dst_p = tmp_path / f"dst_{label}"
        mp = scm.compress_hf_model_streaming(
            src, dst_p,
            voronoi_heal=True, voronoi_heal_passes=2, voronoi_heal_mode="zero_byte",
            **common_kw,
            **poison_kw,
        )
        assert mp["voronoi_heal_enabled"] is True, label
        assert mp["voronoi_flips_accepted"] == 0, f"{label} should reject all poisoned flips"
        assert mp["voronoi_layers_rolled_back"] == 1, label
        assert mp["voronoi_extra_bytes"] == 0, label
        assert mp["voronoi_oos_mse_after"] == mp["voronoi_oos_mse_before"], label
        assert mp["voronoi_oos_cos_after"] == mp["voronoi_oos_cos_before"], label
        assert mp["layers"][0]["voronoi_rollback_reason"] != "", label

        # Verify BIT-IDENTICAL packed_codes & row_scales rollback vs unhealed baseline shard!
        with safe_open(str(dst_p / "model-00001-of-00002.safetensors"), framework="pt", device="cpu") as sf_p:
            for tk, t_base in base_code_tensors.items():
                assert torch.equal(sf_p.get_tensor(tk), t_base), f"{label} did not atomically restore {tk}"

    # 3. Verify healed shard actually mutated E8 codes (not a no-op) and loads/executes bit-cleanly in native runtime!
    healed_shard = dst_healed / "model-00001-of-00002.safetensors"
    assert _shard_tensor_payload_bytes(healed_shard) == _shard_tensor_payload_bytes(base_shard)
    changed_code_tensors = 0
    with safe_open(str(healed_shard), framework="pt", device="cpu") as sf_h:
        for tk, t_base in base_code_tensors.items():
            if "packed_codes" in tk and not torch.equal(sf_h.get_tensor(tk), t_base):
                changed_code_tensors += 1
    assert changed_code_tensors > 0, "expected Voronoi flips to actually update discrete E8 packed_codes"

    rel_base, _, _ = scm.load_compressed_layer_from_shard(base_shard)
    rel_healed, _, _ = scm.load_compressed_layer_from_shard(healed_shard)
    rt_base = Qwen4CompressedE8Experts(
        rel_base, hidden_act="silu", device="cpu", compute_dtype=torch.float32, force_torch=True,
    )
    rt_healed = Qwen4CompressedE8Experts(
        rel_healed, hidden_act="silu", device="cpu", compute_dtype=torch.float32, force_torch=True,
    )

    # Evaluate both runtime modules on brand-new unseen OOS tokens from the same manifold!
    g_oos = torch.Generator(device="cpu").manual_seed(90909)
    x_oos = torch.randn((48, 24), generator=g_oos) @ basis + torch.randn((48, 128), generator=g_oos) * 0.12
    ref0 = built["layer_refs"][0]
    probs = F.softmax(F.linear(x_oos, ref0["router_gate"].float()), dim=-1)
    sv, si = torch.topk(probs, k=4, dim=-1, sorted=True)
    sw = sv / sv.sum(dim=-1, keepdim=True)
    y_dense = EntropyAdaptiveMoERouter.execute_dense_moe(
        x_oos, si, sw, ref0["experts_up"], ref0["experts_down"], experts_gate=ref0["experts_gate"],
    )

    y_rt_base = rt_base(x_oos, si, sw)
    y_rt_healed = rt_healed(x_oos, si, sw)
    y_layer_healed, _ = rel_healed.forward_moe(x_oos, router=None, top_k=4)

    assert torch.isfinite(y_rt_healed).all()
    assert float((y_rt_healed - y_layer_healed).abs().max().item()) < 1e-5

    mse_rt_base = float((y_rt_base - y_dense).pow(2).mean().item())
    mse_rt_healed = float((y_rt_healed - y_dense).pow(2).mean().item())
    cos_rt_base = _cosine_flat(y_rt_base, y_dense)
    cos_rt_healed = _cosine_flat(y_rt_healed, y_dense)
    assert mse_rt_healed < mse_rt_base, f"expected native runtime OOS MSE drop: {mse_rt_base:.6f} -> {mse_rt_healed:.6f}"
    assert cos_rt_healed > cos_rt_base, f"expected native runtime OOS cos lift: {cos_rt_base:.6f} -> {cos_rt_healed:.6f}"
    assert m_base["packed_bytes"] == m_healed["packed_bytes"]


def _make_permuted_moe_checkpoint_with_ple(
    model_dir: Path,
    *,
    e_cnt: int = 10,
    d_model: int = 128,
    h_inter: int = 64,
    seed: int = 3101,
) -> dict[str, Any]:
    """Build a realistic MoE checkpoint whose experts share permuted latent neurons + semantic embeddings + PLE."""
    model_dir.mkdir(parents=True, exist_ok=True)
    g = torch.Generator(device="cpu").manual_seed(seed)
    cfg = {
        "model_type": "qwen3_moe",
        "architectures": ["Qwen3MoeForCausalLM"],
        "num_hidden_layers": 1,
        "hidden_size": d_model,
        "intermediate_size": h_inter,
        "moe_intermediate_size": h_inter,
        "num_experts": e_cnt,
        "num_experts_per_tok": 4,
        "vocab_size": 128,
        "first_k_dense_replace": 0,
    }
    (model_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    basis = torch.randn((24, d_model), generator=g) / (24 ** 0.5)
    embed_w = (
        (torch.randn((128, 24), generator=g) @ basis * 0.05)
        + torch.randn((128, d_model), generator=g) * 0.005
    ).to(torch.bfloat16).contiguous()

    # Latent expert template + small per-expert specialization, then independently permuted per expert!
    tpl_g = torch.randn((h_inter, d_model), generator=g) * 0.08
    tpl_u = torch.randn((h_inter, d_model), generator=g) * 0.08
    tpl_d = torch.randn((d_model, h_inter), generator=g) * 0.08
    w_gt_list, w_up_list, w_dn_list = [], [], []
    for _ in range(e_cnt):
        perm = torch.randperm(h_inter, generator=g)
        wg = (tpl_g + torch.randn((h_inter, d_model), generator=g) * 0.015).index_select(0, perm).to(torch.bfloat16)
        wu = (tpl_u + torch.randn((h_inter, d_model), generator=g) * 0.015).index_select(0, perm).to(torch.bfloat16)
        wd = (tpl_d + torch.randn((d_model, h_inter), generator=g) * 0.015).index_select(1, perm).to(torch.bfloat16)
        w_gt_list.append(wg)
        w_up_list.append(wu)
        w_dn_list.append(wd)

    w_gt = torch.stack(w_gt_list, dim=0).contiguous()
    w_up = torch.stack(w_up_list, dim=0).contiguous()
    w_dn = torch.stack(w_dn_list, dim=0).contiguous()
    rg = (torch.randn((e_cnt, d_model), generator=g) * 0.15).to(torch.bfloat16).contiguous()

    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": embed_w,
        "model.norm.weight": torch.ones((d_model,), dtype=torch.bfloat16),
        "model.language_model.ple_embeddings.ngram_embeddings.0.weight": (
            torch.randn((1024, 128), generator=g) * 0.03
        ).to(torch.bfloat16).contiguous(),
        "model.language_model.ple_embeddings.ngram_embeddings.1.weight": (
            torch.randn((1024, 128), generator=g) * 0.03
        ).to(torch.bfloat16).contiguous(),
        "model.layers.0.input_layernorm.weight": torch.ones((d_model,), dtype=torch.bfloat16),
        "model.layers.0.mlp.gate.weight": rg,
        "model.layers.0.mlp.experts.gate_up_proj": torch.cat((w_gt, w_up), dim=1).contiguous(),
        "model.layers.0.mlp.experts.down_proj": w_dn,
    }
    save_file(tensors, str(model_dir / "model.safetensors"))
    return {
        "config": cfg,
        "semantic_basis": basis,
        "router_gate": rg,
        "experts_up": w_up,
        "experts_gate": w_gt,
        "experts_down": w_dn,
    }


def test_8_wave31a_ot_align_plus_iq_hq_voronoi_heal_end_to_end(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Wave 31A + 30C: Prove `--iq-hq --ot-align --voronoi-heal` (lazy, +0 B, 0 ops) crushes OOS error end-to-end."""
    import subprocess
    import sys
    from qwen_learning.qwen4_e8_native_runtime import Qwen4CompressedE8Experts

    # A. Strictly lazy import verification for BOTH Wave 31A OT aligner & Wave 29B Voronoi healer!
    repo_root = Path(__file__).resolve().parents[1]
    chk = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; from scripts import stream_compress_hf_model as scm; "
                "assert 'qwen_learning.optimal_transport_expert_aligner' not in sys.modules; "
                "assert 'qwen_learning.lattice_voronoi_kl_healer' not in sys.modules; "
                "assert scm.OT_ALIGN_METHODS == ('auto', 'hungarian', 'sinkhorn')"
            ),
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert chk.returncode == 0, chk.stderr

    src = tmp_path / "src_ot_perm"
    built = _make_permuted_moe_checkpoint_with_ple(src, e_cnt=10, d_model=128, h_inter=64, seed=3101)

    # B. Unaligned baseline (`--iq-hq --no-ot-align`): proves `--no-ot-align` cleanly overrides `--iq-hq` default!
    dst_no_ot = tmp_path / "dst_no_ot"
    rc_no = scm.main([
        "--model-dir", str(src),
        "--output-dir", str(dst_no_ot),
        "--iq-hq",
        "--no-ot-align",
        "--top-m-hero", "0",
        "--top-m-warm", "0",
        "--cold-shared-rank", "4",
        "--cal-tokens", "256",
        "--heldout-eval-tokens", "64",
        "--min-cold-cosine", "0.80",
        "--min-layer-output-cosine", "0.80",
        "--device", "cpu",
        "--json",
    ])
    assert rc_no == 0
    m_no = json.loads(capsys.readouterr().out)
    assert m_no["ot_align_enabled"] is False
    assert m_no["ot_align_layers_aligned"] == 0
    assert m_no["ot_align_extra_bytes"] == 0
    assert m_no["ot_align_extra_runtime_ops"] == 0

    # C. Full triple stack via CLI: `--iq-hq --ot-align --voronoi-heal` (also verifying `--iq-hq` defaults ot_align=True!)
    dst_full = tmp_path / "dst_iqhq_ot_voronoi"
    rc_full = scm.main([
        "--model-dir", str(src),
        "--output-dir", str(dst_full),
        "--iq-hq",
        "--voronoi-heal",
        "--voronoi-heal-passes", "2",
        "--voronoi-heal-mode", "zero_byte",
        "--top-m-hero", "0",
        "--top-m-warm", "0",
        "--cold-shared-rank", "4",
        "--cal-tokens", "256",
        "--heldout-eval-tokens", "64",
        "--device", "cpu",
        "--json",
    ])
    assert rc_full == 0
    m_full = json.loads(capsys.readouterr().out)

    # Verify ALL 4 systems active, 0 extra bytes, 0 extra runtime ops, huge variance & OOS cosine jump!
    assert m_full["iq_hq"] is True
    assert m_full["ot_align_enabled"] is True
    assert m_full["ot_align_layers_aligned"] == 1
    assert m_full["ot_align_mean_variance_reduction_pct"] >= 60.0
    assert m_full["ot_align_extra_bytes"] == 0
    assert m_full["ot_align_extra_runtime_ops"] == 0
    assert m_full["voronoi_heal_enabled"] is True
    assert m_full["voronoi_extra_bytes"] == 0
    assert m_full["error_feedback_cascade"] is True
    assert m_full["ple_format"] == "ple_e8_2bit"
    assert m_full["ple_min_cosine_observed"] is not None and m_full["ple_min_cosine_observed"] >= 0.94

    # Strictly identical tensor bytes on disk (`+0 B` storage for BOTH OT alignment & Voronoi healing!)
    assert m_full["packed_bytes"] == m_no["packed_bytes"]
    assert _shard_tensor_payload_bytes(dst_full / "model-00001-of-00002.safetensors") == _shard_tensor_payload_bytes(
        dst_no_ot / "model-00001-of-00002.safetensors"
    )
    assert m_full["min_layer_output_cosine"] >= 0.96
    assert m_full["min_layer_output_cosine"] > m_no["min_layer_output_cosine"] + 0.05
    assert scm.verify_compressed_checkpoint(dst_full)["ok"] is True
    assert verify_checkpoint_compression_gate(m_full)["passed"] is True

    # D. Independent native runtime execution against ORIGINAL UNPERMUTED BF16 reference weights!
    rel_no, _, _ = scm.load_compressed_layer_from_shard(dst_no_ot / "model-00001-of-00002.safetensors")
    rel_full, _, _ = scm.load_compressed_layer_from_shard(dst_full / "model-00001-of-00002.safetensors")
    rt_no = Qwen4CompressedE8Experts(
        rel_no, hidden_act="silu", device="cpu", compute_dtype=torch.float32, force_torch=True,
    )
    rt_full = Qwen4CompressedE8Experts(
        rel_full, hidden_act="silu", device="cpu", compute_dtype=torch.float32, force_torch=True,
    )

    g_oos = torch.Generator(device="cpu").manual_seed(31313)
    x_oos = torch.randn((48, 24), generator=g_oos) @ built["semantic_basis"] + torch.randn((48, 128), generator=g_oos) * 0.12
    probs = F.softmax(F.linear(x_oos, built["router_gate"].float()), dim=-1)
    sv, si = torch.topk(probs, k=4, dim=-1, sorted=True)
    sw = sv / sv.sum(dim=-1, keepdim=True)
    y_ref = EntropyAdaptiveMoERouter.execute_dense_moe(
        x_oos, si, sw, built["experts_up"], built["experts_down"], experts_gate=built["experts_gate"],
    )
    y_no = rt_no(x_oos, si, sw)
    y_full = rt_full(x_oos, si, sw)
    y_full_lyr, _ = rel_full.forward_moe(x_oos, router=None, top_k=4)

    assert torch.isfinite(y_full).all()
    assert float((y_full - y_full_lyr).abs().max().item()) < 1e-5
    mse_no = float((y_no - y_ref).pow(2).mean().item())
    mse_full = float((y_full - y_ref).pow(2).mean().item())
    cos_no = _cosine_flat(y_no, y_ref)
    cos_full = _cosine_flat(y_full, y_ref)
    assert mse_full < mse_no * 0.25, f"expected >=4x OOS MSE collapse: {mse_no:.6f} -> {mse_full:.6f}"
    assert cos_full >= 0.97 and cos_full > cos_no + 0.05

    # E. `--resume` blocks `--ot-align` <-> `--no-ot-align` config drift fail-closed!
    with pytest.raises(ValueError, match="compression settings changed"):
        scm.compress_hf_model_streaming(
            src, dst_full,
            iq_hq=True, ot_align=False, voronoi_heal=True, voronoi_heal_passes=2, voronoi_heal_mode="zero_byte",
            top_m_hero=0, top_m_warm=0, cold_shared_rank=4, cal_tokens=256, heldout_eval_tokens=64,
            resume=True, verbose=False,
        )


def _make_fused_3d_permuted_moe_checkpoint(
    model_dir: Path,
    *,
    e_cnt: int = 10,
    d_model: int = 128,
    h_inter: int = 64,
    seed: int = 3191,
) -> dict[str, Any]:
    """Build a Qwen4-style fused-3D MoE checkpoint (`gate_up_proj` + transposed `down_proj`) with permuted neurons."""
    model_dir.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(seed)

    cfg = {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForCausalLM"],
        "num_hidden_layers": 1,
        "hidden_size": d_model,
        "moe_intermediate_size": h_inter,
        "num_experts": e_cnt,
        "num_experts_per_tok": 4,
        "vocab_size": 128,
    }
    (model_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    prefix = "model.layers.0"
    router_gate = (torch.randn((e_cnt, d_model), generator=g) * 0.25).to(torch.bfloat16)
    base_gt = torch.randn((h_inter, d_model), generator=g) * 0.12
    base_up = torch.randn((h_inter, d_model), generator=g) * 0.12
    base_dn = torch.randn((d_model, h_inter), generator=g) * 0.12
    u_e, _ = torch.linalg.qr(torch.randn((h_inter, 4), generator=g))
    v_e, _ = torch.linalg.qr(torch.randn((d_model, 4), generator=g))

    gate_up_list: list[torch.Tensor] = []
    down_t_list: list[torch.Tensor] = []
    for _ in range(e_cnt):
        perm = torch.randperm(h_inter, generator=g)
        wg = (base_gt + (u_e * (torch.randn((4,), generator=g) * 0.08).unsqueeze(0)) @ v_e.T + torch.randn((h_inter, d_model), generator=g) * 0.015).to(torch.bfloat16)
        wu = (base_up + (u_e * (torch.randn((4,), generator=g) * 0.08).unsqueeze(0)) @ v_e.T + torch.randn((h_inter, d_model), generator=g) * 0.015).to(torch.bfloat16)
        wd = (base_dn + (v_e * (torch.randn((4,), generator=g) * 0.08).unsqueeze(0)) @ u_e.T + torch.randn((d_model, h_inter), generator=g) * 0.015).to(torch.bfloat16)
        wg = wg.index_select(0, perm).contiguous()
        wu = wu.index_select(0, perm).contiguous()
        wd = wd.index_select(1, perm).contiguous()
        gate_up_list.append(torch.cat((wg, wu), dim=0))
        down_t_list.append(wd.T.contiguous())  # (H, D) transposed 3D orientation

    gate_up_key = f"{prefix}.mlp.experts.gate_up_proj"
    down_key = f"{prefix}.mlp.experts.down_proj"
    tensors = {
        "model.embed_tokens.weight": torch.randn((128, d_model), generator=g).to(torch.bfloat16) * 0.05,
        f"{prefix}.mlp.gate.weight": router_gate,
        gate_up_key: torch.stack(gate_up_list),
        down_key: torch.stack(down_t_list),
        f"{prefix}.input_layernorm.weight": torch.ones((d_model,), dtype=torch.bfloat16),
    }
    save_file(tensors, str(model_dir / "model.safetensors"))
    return {"gate_up_key": gate_up_key, "down_key": down_key, "prefix": prefix}


def test_9_fused_3d_single_read_cache_zero_io_amplification_and_progress(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Regression test: fused-3D tensors MUST be read EXACTLY ONCE per layer (eliminating 5 TB I/O amplification!)."""
    src = tmp_path / "src_fused_3d_io"
    dst = tmp_path / "dst_fused_3d_io"
    built = _make_fused_3d_permuted_moe_checkpoint(src, e_cnt=10, d_model=128, h_inter=64, seed=3191)
    gu_key = built["gate_up_key"]
    dn_key = built["down_key"]

    get_tensor_counts: dict[str, int] = {}
    get_slice_counts: dict[str, int] = {}
    orig_get_tensor = scm.StreamingCheckpointStore.get_tensor
    orig_get_slice = scm.StreamingCheckpointStore.get_leading_slice

    def _spy_get_tensor(self: Any, key: str) -> torch.Tensor:
        get_tensor_counts[key] = get_tensor_counts.get(key, 0) + 1
        return orig_get_tensor(self, key)

    def _spy_get_slice(self: Any, key: str, idx: int) -> torch.Tensor:
        get_slice_counts[key] = get_slice_counts.get(key, 0) + 1
        return orig_get_slice(self, key, idx)

    monkeypatch.setattr(scm.StreamingCheckpointStore, "get_tensor", _spy_get_tensor)
    monkeypatch.setattr(scm.StreamingCheckpointStore, "get_leading_slice", _spy_get_slice)

    # Full `--iq-hq --ot-align --voronoi-heal` run with live progress output enabled!
    manifest = scm.compress_hf_model_streaming(
        src,
        dst,
        iq_hq=True,
        ot_align=True,
        voronoi_heal=True,
        voronoi_heal_passes=2,
        voronoi_heal_mode="zero_byte",
        top_m_hero=1,
        top_m_warm=2,
        cold_shared_rank=4,
        cal_tokens=128,
        heldout_eval_tokens=48,
        min_cold_cosine=0.80,
        min_layer_output_cosine=0.80,
        device="cpu",
        verbose=True,
    )
    out_txt = capsys.readouterr().out

    # 1. CRITICAL: Each fused-3D expert bank MUST be read EXACTLY ONCE per layer (0 leading-slice re-reads!)
    assert get_tensor_counts.get(gu_key, 0) == 1, f"Expected 1 read of {gu_key}, got {get_tensor_counts.get(gu_key, 0)}"
    assert get_tensor_counts.get(dn_key, 0) == 1, f"Expected 1 read of {dn_key}, got {get_tensor_counts.get(dn_key, 0)}"
    assert get_slice_counts == {}, f"Expected 0 get_leading_slice calls under fused-3D cache, got {get_slice_counts}"

    # 2. Verify full stack integrity, telemetry, and live flushed per-layer progress formatting!
    lyr0 = manifest["layers"][0]
    assert lyr0["expert_layout"] == "fused_3d"
    assert lyr0["fused_3d_cache_enabled"] is True
    assert lyr0["voronoi_heal_device"] == "cpu"
    assert manifest["ot_align_layers_aligned"] == 1
    assert manifest["ot_align_mean_variance_reduction_pct"] >= 40.0
    assert manifest["voronoi_heal_enabled"] is True
    assert manifest["voronoi_extra_bytes"] == 0
    assert scm.verify_compressed_checkpoint(dst)["ok"] is True

    assert "[layer 01/01]" in out_txt, out_txt
    assert "stage=ot_align" in out_txt, out_txt
    assert "stage=voronoi_heal" in out_txt, out_txt
    assert "elapsed=" in out_txt and "eta=" in out_txt, out_txt
    assert "ot_var=-" in out_txt and "voronoi_flips=" in out_txt and "oos_cos=" in out_txt, out_txt

    # 3. Direct reader lifecycle & giant-layer fallback (`max_fused_cache_bytes=0`) bit-exact parity check!
    with scm.StreamingCheckpointStore(src) as store:
        layouts, _ = scm._discover_checkpoint_layers(store)
        layout0 = layouts[0]

        get_tensor_counts.clear()
        get_slice_counts.clear()
        rdr_cached = scm._build_lazy_expert_reader(store, layout0, 128, device=torch.device("cpu"))
        rdr_uncached = scm._build_lazy_expert_reader(
            store, layout0, 128, device=torch.device("cpu"), max_fused_cache_bytes=0,
        )
        assert rdr_cached.fused_cache_enabled is True
        assert rdr_uncached.fused_cache_enabled is False

        # Read every expert x every projection 3 times through cached reader -> STILL strictly 1 load per tensor!
        for _ in range(3):
            for eid in range(10):
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    t_c = rdr_cached(proj, eid)
                    assert t_c.ndim == 2
        assert get_tensor_counts.get(gu_key, 0) == 1
        assert get_tensor_counts.get(dn_key, 0) == 1
        assert get_slice_counts == {}
        assert rdr_cached.cached_bytes() > 0

        # Compare bit-exact parity against uncached `get_leading_slice` fallback!
        for eid in (0, 5, 9):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                assert torch.equal(rdr_cached(proj, eid), rdr_uncached(proj, eid))
        assert get_slice_counts.get(gu_key, 0) == 6
        assert get_slice_counts.get(dn_key, 0) == 3

        # Releasing the cache MUST immediately drop cached bytes & references to 0!
        rdr_cached.release_cache()
        assert rdr_cached.cached_bytes() == 0
        assert rdr_cached.fused_cache_keys() == ()


def test_10_wave35c_turbo_codec_lazy_import_parity_and_cli(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Wave 35C regression test: lazy BlackwellTurboE8Codec wiring (`--turbo-codec`, default ON) across e8_tans_ldlq & --iq-hq."""
    import subprocess
    import sys

    # A. Fresh subprocess verifies strictly lazy import of Wave 35C/31A/29B modules + CLI default ON!
    repo_root = Path(__file__).resolve().parents[1]
    chk = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; from scripts import stream_compress_hf_model as scm; "
                "assert 'qwen_learning.blackwell_turbo_e8_codec' not in sys.modules; "
                "assert 'qwen_learning.optimal_transport_expert_aligner' not in sys.modules; "
                "assert 'qwen_learning.lattice_voronoi_kl_healer' not in sys.modules; "
                "p = scm._build_arg_parser(); "
                "assert p.parse_args([]).turbo_codec is True; "
                "assert p.parse_args(['--no-turbo-codec']).turbo_codec is False"
            ),
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert chk.returncode == 0, chk.stderr

    src = tmp_path / "src_turbo"
    _make_fused_3d_permuted_moe_checkpoint(src, e_cnt=8, d_model=128, h_inter=64, seed=3501)

    # B. Cold `e8_tans_ldlq` + `--ot-align` via CLI: default `--turbo-codec` (ON) vs `--no-turbo-codec` (reference)
    dst_tans_turbo = tmp_path / "dst_tans_turbo"
    rc_tt = scm.main([
        "--model-dir", str(src),
        "--output-dir", str(dst_tans_turbo),
        "--codec", "e8_tans_ldlq",
        "--cold-e8-mode", "e8_1p6bit",
        "--ot-align",
        "--top-m-hero", "1",
        "--top-m-warm", "0",
        "--cold-shared-rank", "4",
        "--cal-tokens", "128",
        "--heldout-eval-tokens", "48",
        "--min-cold-cosine", "0.85",
        "--min-layer-output-cosine", "0.90",
        "--device", "cpu",
        "--json",
    ])
    assert rc_tt == 0
    m_tt = json.loads(capsys.readouterr().out)

    dst_tans_ref = tmp_path / "dst_tans_ref"
    rc_tr = scm.main([
        "--model-dir", str(src),
        "--output-dir", str(dst_tans_ref),
        "--codec", "e8_tans_ldlq",
        "--cold-e8-mode", "e8_1p6bit",
        "--ot-align",
        "--no-turbo-codec",
        "--top-m-hero", "1",
        "--top-m-warm", "0",
        "--cold-shared-rank", "4",
        "--cal-tokens", "128",
        "--heldout-eval-tokens", "48",
        "--min-cold-cosine", "0.85",
        "--min-layer-output-cosine", "0.90",
        "--device", "cpu",
        "--json",
    ])
    assert rc_tr == 0
    m_tr = json.loads(capsys.readouterr().out)

    assert m_tt["turbo_codec_enabled"] is True
    assert m_tt["turbo_codec_used"] is True
    assert len(m_tt["turbo_codec_backends"]["snap"]) >= 1
    assert len(m_tt["turbo_codec_backends"]["tans"]) >= 1
    assert m_tr["turbo_codec_enabled"] is False
    assert m_tr["turbo_codec_used"] is False
    # Exact `--resume` compatibility: toggling `--turbo-codec` never invalidates completed layer checkpoints!
    assert m_tt["config_fingerprint"] == m_tr["config_fingerprint"]
    assert abs(m_tt["min_layer_output_cosine"] - m_tr["min_layer_output_cosine"]) <= 0.005
    assert abs(m_tt["blended_bits_per_weight"] - m_tr["blended_bits_per_weight"]) <= 0.05
    assert scm.verify_compressed_checkpoint(dst_tans_turbo)["ok"] is True

    # Round-trip reload & execute turbo-encoded `e8_tans_ldlq` shard through canonical decoder
    rel_tt, _, _ = scm.load_compressed_layer_from_shard(dst_tans_turbo / "model-00001-of-00002.safetensors")
    rel_tr, _, _ = scm.load_compressed_layer_from_shard(dst_tans_ref / "model-00001-of-00002.safetensors")
    g_p = torch.Generator(device="cpu").manual_seed(3509)
    x_probe = torch.randn((16, 128), generator=g_p)
    y_tt, _ = rel_tt.forward_moe(x_probe, router=None, top_k=4)
    y_tr, _ = rel_tr.forward_moe(x_probe, router=None, top_k=4)
    assert torch.isfinite(y_tt).all()
    assert _cosine_flat(y_tt, y_tr) >= 0.995

    # C. `--iq-hq` (`e8_2bit` shared basis + `--ot-align` + `--voronoi-heal`) with `--turbo-codec` ON vs OFF + progress!
    dst_iq_turbo = tmp_path / "dst_iq_turbo"
    m_iq_t = scm.compress_hf_model_streaming(
        src,
        dst_iq_turbo,
        iq_hq=True,
        ot_align=True,
        voronoi_heal=True,
        voronoi_heal_passes=1,
        turbo_codec=True,
        top_m_hero=1,
        top_m_warm=1,
        cold_shared_rank=4,
        cal_tokens=128,
        heldout_eval_tokens=48,
        min_cold_cosine=0.80,
        min_layer_output_cosine=0.80,
        device="cpu",
        verbose=True,
    )
    iq_out_txt = capsys.readouterr().out

    dst_iq_ref = tmp_path / "dst_iq_ref"
    m_iq_r = scm.compress_hf_model_streaming(
        src,
        dst_iq_ref,
        iq_hq=True,
        ot_align=True,
        voronoi_heal=True,
        voronoi_heal_passes=1,
        turbo_codec=False,
        top_m_hero=1,
        top_m_warm=1,
        cold_shared_rank=4,
        cal_tokens=128,
        heldout_eval_tokens=48,
        min_cold_cosine=0.80,
        min_layer_output_cosine=0.80,
        device="cpu",
        verbose=False,
    )

    assert m_iq_t["turbo_codec_enabled"] is True
    assert m_iq_t["turbo_codec_used"] is True
    assert len(m_iq_t["turbo_codec_backends"]["snap"]) >= 1
    assert m_iq_r["turbo_codec_enabled"] is False
    assert m_iq_r["turbo_codec_used"] is False
    assert m_iq_t["packed_bytes"] == m_iq_r["packed_bytes"]
    assert abs(m_iq_t["min_layer_output_cosine"] - m_iq_r["min_layer_output_cosine"]) <= 0.005
    assert scm.verify_compressed_checkpoint(dst_iq_turbo)["ok"] is True
    assert "stage=cold_compress" in iq_out_txt and "turbo=True" in iq_out_txt, iq_out_txt


def test_11_wave37c_turbo_voronoi_batched_heal_tans_compat_and_lazy_import(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Wave 37C regression test: lazy BlackwellTurboVoronoiHealer (`--turbo-voronoi`), `+0 B` OOS heal, & Cold tANS."""
    import subprocess
    import sys

    # A. Fresh subprocess verifies strictly lazy imports of ALL Wave 37C/36A/35C/31A/29B modules + CLI flags
    repo_root = Path(__file__).resolve().parents[1]
    chk = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; from scripts import stream_compress_hf_model as scm; "
                "assert scm.VERSION == '2.7.2'; "
                "assert 'qwen_learning.blackwell_turbo_voronoi_healer' not in sys.modules; "
                "assert 'qwen_learning.blackwell_speed_codesign_compressor' not in sys.modules; "
                "assert 'qwen_learning.blackwell_turbo_e8_codec' not in sys.modules; "
                "assert 'qwen_learning.optimal_transport_expert_aligner' not in sys.modules; "
                "assert 'qwen_learning.lattice_voronoi_kl_healer' not in sys.modules; "
                "p = scm._build_arg_parser(); "
                "help_txt = p.format_help(); "
                "assert '--voronoi-batch-size' in help_txt and '--turbo-codec' in help_txt and '100%' in help_txt; "
                "assert p.parse_args([]).turbo_voronoi is None; "
                "assert p.parse_args(['--turbo-voronoi']).turbo_voronoi is True; "
                "assert p.parse_args(['--no-turbo-voronoi']).turbo_voronoi is False; "
                "assert p.parse_args([]).voronoi_batch_size == 0; "
                "assert p.parse_args([]).voronoi_block_chunk == 32; "
                "assert p.parse_args(['--voronoi-batch-size', '4', '--voronoi-block-chunk', '16']).voronoi_batch_size == 4; "
                "assert p.parse_args(['--voronoi-batch-size', '4', '--voronoi-block-chunk', '16']).voronoi_block_chunk == 16; "
                "assert p.parse_args([]).speed_codesign == 'off'; "
                "assert p.parse_args(['--speed-codesign', 'rtx5090']).speed_codesign == 'rtx5090'; "
                "assert p.parse_args(['--speed-codesign', 'spark']).speed_codesign == 'spark'"
            ),
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert chk.returncode == 0, chk.stderr

    # B. Batched `--voronoi-heal --turbo-voronoi` on `--iq-hq` (`e8_2bit`) via CLI + verbose status line receipt
    src = tmp_path / "src_turbo_vh"
    built = _make_semantic_embed_moe_checkpoint(src, e_cnt=8, d_model=128, h_inter=64, seed=3701)

    dst_tv = tmp_path / "dst_turbo_vh"
    rc_tv = scm.main([
        "--model-dir", str(src),
        "--output-dir", str(dst_tv),
        "--iq-hq",
        "--voronoi-heal",
        "--turbo-voronoi",
        "--voronoi-heal-passes", "2",
        "--top-m-hero", "0",
        "--top-m-warm", "2",
        "--warm-tower-rank", "0",
        "--cold-shared-rank", "4",
        "--cal-tokens", "256",
        "--heldout-eval-tokens", "64",
        "--min-warm-cosine", "0.75",
        "--min-cold-cosine", "0.75",
        "--min-layer-output-cosine", "0.75",
        "--device", "cpu",
    ])
    assert rc_tv == 0
    out_tv = capsys.readouterr().out
    assert "stage=voronoi_heal" in out_tv, out_tv
    assert "turbo_voronoi=True" in out_tv, out_tv
    assert "batch_size=" in out_tv and "block_chunk=" in out_tv, out_tv
    assert "elapsed=" in out_tv, out_tv
    assert "flips_accepted=" in out_tv, out_tv
    assert "experts_accepted=" in out_tv, out_tv
    assert "oos_mse=" in out_tv, out_tv
    assert "extra_bytes=0" in out_tv, out_tv

    m_tv = json.loads((dst_tv / "helix_compression_manifest.json").read_text(encoding="utf-8"))
    assert m_tv["version"] == "2.7.2"
    assert m_tv["voronoi_heal_enabled"] is True
    assert m_tv["voronoi_turbo_enabled"] is True
    assert m_tv["voronoi_turbo_used"] is True
    assert m_tv["voronoi_flips_accepted"] > 0
    assert m_tv["voronoi_experts_accepted"] > 0
    assert m_tv["voronoi_layers_rolled_back"] == 0
    assert m_tv["voronoi_extra_bytes"] == 0
    assert m_tv["voronoi_oos_mse_after"] < m_tv["voronoi_oos_mse_before"] * 0.98
    assert m_tv["voronoi_oos_cos_after"] > m_tv["voronoi_oos_cos_before"] + 0.001
    assert scm.verify_compressed_checkpoint(dst_tv)["ok"] is True

    # `--no-turbo-voronoi` fallback keeps identical `config_fingerprint` for seamless Spark `--resume`!
    dst_leg = tmp_path / "dst_legacy_vh"
    m_leg = scm.compress_hf_model_streaming(
        src,
        dst_leg,
        iq_hq=True,
        voronoi_heal=True,
        turbo_voronoi=False,
        voronoi_heal_passes=2,
        top_m_hero=0,
        top_m_warm=2,
        warm_tower_rank=0,
        cold_shared_rank=4,
        cal_tokens=256,
        heldout_eval_tokens=64,
        min_warm_cosine=0.75,
        min_cold_cosine=0.75,
        min_layer_output_cosine=0.75,
        device="cpu",
        verbose=False,
    )
    assert m_leg["voronoi_turbo_enabled"] is False
    assert m_leg["voronoi_turbo_used"] is False
    assert m_tv["config_fingerprint"] == m_leg["config_fingerprint"]
    assert m_tv["packed_bytes"] == m_leg["packed_bytes"]

    # C. Batched `--voronoi-heal --turbo-voronoi` on Cold `PackedColdTANSE8MoEGroup` (`--codec e8_tans_ldlq`)!
    g_t = torch.Generator(device="cpu").manual_seed(3712)
    basis_t = built["semantic_basis"]
    x_cal_t = torch.randn((256, 24), generator=g_t) @ basis_t + torch.randn((256, 128), generator=g_t) * 0.12

    dst_tans_vh = tmp_path / "dst_tans_vh"
    m_tans = scm.compress_hf_model_streaming(
        src,
        dst_tans_vh,
        codec="e8_tans_ldlq",
        cold_e8_mode="e8_1p6bit",
        voronoi_heal=True,
        turbo_voronoi=True,
        voronoi_heal_passes=2,
        top_m_hero=0,
        top_m_warm=0,
        cold_shared_rank=4,
        calibration_activations=x_cal_t,
        min_cold_cosine=0.70,
        min_layer_output_cosine=0.70,
        device="cpu",
        verbose=True,
    )
    out_tans = capsys.readouterr().out
    assert "stage=voronoi_heal" in out_tans and "turbo_voronoi=True" in out_tans, out_tans
    assert m_tans["voronoi_turbo_used"] is True
    assert m_tans["voronoi_flips_accepted"] > 0
    assert m_tans["voronoi_experts_accepted"] > 0
    assert m_tans["voronoi_layers_rolled_back"] == 0
    assert m_tans["voronoi_oos_mse_after"] < m_tans["voronoi_oos_mse_before"]
    assert m_tans["voronoi_oos_cos_after"] > m_tans["voronoi_oos_cos_before"]
    assert scm.verify_compressed_checkpoint(dst_tans_vh)["ok"] is True

    # Reload healed `e8_tans_ldlq` shard & verify bit-clean forward execution
    rel_tans, _, _ = scm.load_compressed_layer_from_shard(dst_tans_vh / "model-00001-of-00002.safetensors")
    y_tans, _ = rel_tans.forward_moe(x_cal_t[:16], router=None, top_k=4)
    assert torch.isfinite(y_tans).all()

    # Also verify fused-3D `e8_tans_ldlq` + `--ot-align` + `--turbo-voronoi` runs crash-free with fail-closed OOS gate!
    src_tans_f3d = tmp_path / "src_tans_f3d"
    _make_fused_3d_permuted_moe_checkpoint(src_tans_f3d, e_cnt=8, d_model=128, h_inter=64, seed=3711)
    dst_tans_f3d = tmp_path / "dst_tans_f3d"
    m_tans_f3d = scm.compress_hf_model_streaming(
        src_tans_f3d,
        dst_tans_f3d,
        codec="e8_tans_ldlq",
        cold_e8_mode="e8_1p6bit",
        ot_align=True,
        voronoi_heal=True,
        turbo_voronoi=True,
        voronoi_heal_passes=1,
        top_m_hero=1,
        top_m_warm=0,
        cold_shared_rank=4,
        calibration_activations=x_cal_t,
        min_cold_cosine=0.80,
        min_layer_output_cosine=0.80,
        device="cpu",
        verbose=False,
    )
    assert m_tans_f3d["voronoi_turbo_used"] is True
    assert m_tans_f3d["voronoi_oos_mse_after"] <= m_tans_f3d["voronoi_oos_mse_before"]
    assert scm.verify_compressed_checkpoint(dst_tans_f3d)["ok"] is True


def test_12_wave36a_speed_codesign_rtx5090_and_spark_cli_and_gates(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Wave 36A regression test: `--speed-codesign {rtx5090,spark}` RMSNorm+Rot folding, L2 ordering, & fail-closed 2:4."""
    src = tmp_path / "src_speed_codesign"
    src.mkdir(parents=True, exist_ok=True)

    d_model = 128
    h_inter = 64
    e_cnt = 12
    top_k = 3
    g = torch.Generator(device="cpu").manual_seed(3601)

    # 4 clusters of 3 co-activating experts placed at maximally distant slot indices to stress L2 ordering!
    # Clusters: (0, 4, 8), (1, 5, 9), (2, 6, 10), (3, 7, 11)
    cluster_dirs = F.normalize(torch.randn((4, d_model), generator=g), dim=-1)
    router_w = torch.zeros((e_cnt, d_model), dtype=torch.float32)
    for c_idx in range(4):
        for slot_off in range(3):
            eid = c_idx + 4 * slot_off
            router_w[eid] = cluster_dirs[c_idx] * 4.5 + torch.randn((d_model,), generator=g) * 0.15

    # Clustered calibration activations matching the 4 router directions
    x_chunks: list[torch.Tensor] = []
    for c_idx in range(4):
        z_c = cluster_dirs[c_idx].unsqueeze(0).expand(48, -1) + torch.randn((48, d_model), generator=g) * 0.25
        x_chunks.append(z_c)
    x_clustered = torch.cat(x_chunks, dim=0)
    perm_t = torch.randperm(int(x_clustered.shape[0]), generator=g)
    x_clustered = x_clustered[perm_t].contiguous()

    # Non-trivial Qwen4 `1 + w` pre-MoE RMSNorm weight (`gamma = 1 + w` in ~[0.75, 1.35])
    norm_w = (torch.randn((d_model,), generator=g) * 0.15).clamp(-0.25, 0.35).to(torch.bfloat16)

    # Direct linear pair (`q_a_proj` -> `q_b_proj`) to test exact `<1e-12` orthogonal rotation folding
    q_a = (torch.randn((64, d_model), generator=g) * 0.04).to(torch.bfloat16)
    q_b = (torch.randn((d_model, 64), generator=g) * 0.04).to(torch.bfloat16)

    # Naturally 2:4 sparse-friendly projection (`o_proj`: exact 2 nonzeros per 4 cols -> OOS cos ~ 1.0 >= 0.995!)
    o_raw = torch.randn((d_model, d_model), generator=g) * 0.05
    o_mask = torch.zeros_like(o_raw)
    o_mask[:, 0::4] = 1.0
    o_mask[:, 2::4] = 1.0
    o_proj = (o_raw * o_mask).to(torch.bfloat16)

    # Dense uniform Gaussian projection (`v_proj`: 2:4 pruning drops OOS cos << 0.995 -> MUST keep dense fail-closed!)
    v_proj = (torch.randn((d_model, d_model), generator=g) * 0.05).to(torch.bfloat16)

    # Shared-structure MoE experts
    u_base = torch.randn((h_inter, d_model), generator=g) * 0.03
    g_base = torch.randn((h_inter, d_model), generator=g) * 0.03
    d_base = torch.randn((d_model, h_inter), generator=g) * 0.03
    gate_up_3d = torch.empty((e_cnt, 2 * h_inter, d_model), dtype=torch.bfloat16)
    down_3d = torch.empty((e_cnt, d_model, h_inter), dtype=torch.bfloat16)
    for e in range(e_cnt):
        w_g = (g_base + torch.randn((h_inter, d_model), generator=g) * 0.004).to(torch.bfloat16)
        w_u = (u_base + torch.randn((h_inter, d_model), generator=g) * 0.004).to(torch.bfloat16)
        w_d = (d_base + torch.randn((d_model, h_inter), generator=g) * 0.004).to(torch.bfloat16)
        gate_up_3d[e, :h_inter, :] = w_g
        gate_up_3d[e, h_inter:, :] = w_u
        down_3d[e] = w_d

    tensors = {
        "model.embed_tokens.weight": (torch.randn((256, d_model), generator=g) * 0.04).to(torch.bfloat16),
        "model.layers.0.post_attention_layernorm.weight": norm_w,
        "model.layers.0.self_attn.q_a_proj.weight": q_a,
        "model.layers.0.self_attn.q_b_proj.weight": q_b,
        "model.layers.0.self_attn.o_proj.weight": o_proj,
        "model.layers.0.self_attn.v_proj.weight": v_proj,
        "model.layers.0.mlp.gate.weight": router_w.to(torch.bfloat16),
        "model.layers.0.mlp.experts.gate_up_proj": gate_up_3d,
        "model.layers.0.mlp.experts.down_proj": down_3d,
    }
    save_file(tensors, str(src / "model.safetensors"))
    (src / "config.json").write_text(
        json.dumps({
            "model_type": "qwen4_moe",
            "num_hidden_layers": 1,
            "hidden_size": d_model,
            "intermediate_size": h_inter,
            "moe_intermediate_size": h_inter,
            "num_experts": e_cnt,
            "num_experts_per_tok": top_k,
            "vocab_size": 256,
        }),
        encoding="utf-8",
    )

    manifests: dict[str, dict[str, Any]] = {}
    for sc_mode, expected_bp, expected_arch in (
        ("rtx5090", "rtx5090_sm120a", "sm_120a"),
        ("spark", "spark_sm121a", "sm_121a"),
    ):
        dst = tmp_path / f"dst_sc_{sc_mode}"
        rc = scm.main([
            "--model-dir", str(src),
            "--output-dir", str(dst),
            "--speed-codesign", sc_mode,
            "--warm-codec", "e8_2bit",
            "--cold-codec", "e8_2bit",
            "--stack-shared-basis",
            "--top-m-hero", "2",
            "--top-m-warm", "2",
            "--warm-tower-rank", "0",
            "--cold-shared-rank", "4",
            "--cal-tokens", "128",
            "--heldout-eval-tokens", "48",
            "--min-warm-cosine", "0.85",
            "--min-cold-cosine", "0.85",
            "--min-layer-output-cosine", "0.85",
            "--device", "cpu",
        ])
        assert rc == 0, f"--speed-codesign {sc_mode} failed"
        out_txt = capsys.readouterr().out
        assert f"stage=speed_codesign ({sc_mode}/{expected_arch})" in out_txt, out_txt

        m = json.loads((dst / "helix_compression_manifest.json").read_text(encoding="utf-8"))
        manifests[sc_mode] = m
        sc = m["speed_codesign"]
        assert m["speed_codesign_mode"] == sc_mode
        assert sc is not None and sc["enabled"] is True
        assert sc["blueprint"] == expected_bp
        assert sc["arch"] == expected_arch
        # 1. Exact RMSNorm folding (<1e-12 FP64 algebra) + identity folded norm saved in shard!
        assert sc["rmsnorm_folded_total"] == 1
        assert sc["rmsnorm_fold_max_err"] < 1e-12
        # 2. Exact orthogonal rotation pair folding (<1e-12 orthogonality) + SwiGLU gauge balancing!
        assert sc["rotation_pairs_folded_total"] == 1
        assert sc["rotation_ortho_max_err"] < 1e-12
        assert sc["swiglu_gauge_balanced_total"] == 4  # 2 Hero + 2 Warm experts
        # 3. Spectral L2 Expert Ordering (+0 B, 0 runtime ops)
        assert sc["l2_layers_ordered"] == 1
        assert sc["extra_storage_bytes"] == 0
        assert sc["extra_runtime_ops"] == 0
        # 4. Fail-closed Blackwell 2:4 Sparsity gate (>= 0.995 accepted on o_proj; kept dense on v_proj!)
        assert sc["sparsity_24_accepted_total"] >= 1
        assert sc["sparsity_24_kept_dense_total"] >= 1
        assert scm.verify_compressed_checkpoint(dst)["ok"] is True

        # Verify persisted shard has exact identity Qwen4 folded norm (`0.0` so `1 + 0 = 1`) and matches original RMSNorm+MoE!
        rel_sc, passthrough_sc, _ = scm.load_compressed_layer_from_shard(dst / "model-00001-of-00002.safetensors")
        folded_nw = passthrough_sc["model.layers.0.post_attention_layernorm.weight"]
        assert float(folded_nw.float().abs().max().item()) == 0.0

        # End-to-end RMSNorm -> MoE functional check against original unpermuted, unfolded BF16 checkpoint!
        g_ev = torch.Generator(device="cpu").manual_seed(3699)
        z_raw = torch.randn((32, d_model), generator=g_ev)
        rms_z = z_raw * torch.rsqrt(z_raw.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        h_orig = rms_z * (1.0 + norm_w.float()).unsqueeze(0)
        h_folded = rms_z * (1.0 + folded_nw.float()).unsqueeze(0)

        # Original BF16 reference MoE on h_orig
        r_probs = F.softmax(F.linear(h_orig, router_w.to(torch.bfloat16).float()), dim=-1)
        sv, si = torch.topk(r_probs, k=top_k, dim=-1, sorted=True)
        sw = sv / sv.sum(dim=-1, keepdim=True)
        y_orig_ref = torch.zeros_like(h_orig)
        for ti in range(int(h_orig.shape[0])):
            for sl in range(top_k):
                eid_o = int(si[ti, sl].item())
                w_g_o = gate_up_3d[eid_o, :h_inter, :].float()
                w_u_o = gate_up_3d[eid_o, h_inter:, :].float()
                w_d_o = down_3d[eid_o].float()
                h_mid = F.silu(F.linear(h_orig[ti : ti + 1], w_g_o)) * F.linear(h_orig[ti : ti + 1], w_u_o)
                y_orig_ref[ti : ti + 1] += F.linear(h_mid, w_d_o) * float(sw[ti, sl].item())

        y_sc_out, _ = rel_sc.forward_moe(h_folded, router=None, top_k=top_k)
        assert torch.isfinite(y_sc_out).all()
        assert _cosine_flat(y_sc_out, y_orig_ref) >= 0.90

    # Clustered co-activation run proves real L2 span reduction (> 15%) + `--resume` blocks mode switch fail-closed!
    dst_l2 = tmp_path / "dst_sc_l2_clustered"
    m_l2 = scm.compress_hf_model_streaming(
        src,
        dst_l2,
        speed_codesign="rtx5090",
        warm_codec="e8_2bit",
        cold_codec="e8_2bit",
        stack_shared_basis=True,
        top_m_hero=2,
        top_m_warm=2,
        warm_tower_rank=0,
        cold_shared_rank=4,
        calibration_activations=x_clustered,
        min_warm_cosine=0.85,
        min_cold_cosine=0.85,
        min_layer_output_cosine=0.85,
        device="cpu",
        verbose=False,
    )
    assert m_l2["speed_codesign"]["l2_mean_span_reduction_pct"] >= 15.0
    assert manifests["rtx5090"]["config_fingerprint"] != manifests["spark"]["config_fingerprint"]
    with pytest.raises(ValueError, match="compression settings changed"):
        scm.compress_hf_model_streaming(
            src,
            dst_l2,
            speed_codesign="off",
            warm_codec="e8_2bit",
            cold_codec="e8_2bit",
            stack_shared_basis=True,
            top_m_hero=2,
            top_m_warm=2,
            warm_tower_rank=0,
            cold_shared_rank=4,
            calibration_activations=x_clustered,
            min_warm_cosine=0.85,
            min_cold_cosine=0.85,
            min_layer_output_cosine=0.85,
            resume=True,
            device="cpu",
            verbose=False,
        )


def test_13_wave37c_v271_memory_safe_voronoi_batch_sizing(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Wave 37C v2.7.1 regression test: auto memory-safe Voronoi batch sizing (`<= 2.0 GiB`) & Spark `--resume` compat."""
    # 1. Qwen4-35B-A3B real expert shapes: down_proj=(2048, 512), up_proj/gate_proj=(512, 2048)
    b_dn, ch_dn = scm._resolve_memory_safe_voronoi_batch_size(2048, 512)
    b_up, ch_up = scm._resolve_memory_safe_voronoi_batch_size(512, 2048)
    eff_qwen4_b = min(b_dn, b_up)
    eff_qwen4_ch = min(ch_dn, ch_up)
    assert b_dn == 4 and ch_dn == 32, (b_dn, ch_dn)
    assert 1 <= eff_qwen4_b <= 8, (eff_qwen4_b, eff_qwen4_ch)
    assert eff_qwen4_b == 4 and eff_qwen4_ch == 32

    # Confirm exact worst-case peak scratch stays strictly <= 2.0 GiB cap
    peak_qwen4_bytes = eff_qwen4_b * ((48 * 2048 * 512) + (7_168 * 2048 * min(512 // 8, eff_qwen4_ch)))
    assert peak_qwen4_bytes <= scm.DEFAULT_VORONOI_MAX_SCRATCH_BYTES

    # 2. Giant frontier MoE expert (7168, 2048): shrinks batch to 1 and halves block_chunk to stay <= 2.0 GiB
    b_big, ch_big = scm._resolve_memory_safe_voronoi_batch_size(7168, 2048)
    assert b_big == 1 and ch_big <= 16, (b_big, ch_big)
    peak_big_bytes = b_big * ((48 * 7168 * 2048) + (7_168 * 7168 * min(2048 // 8, ch_big)))
    assert peak_big_bytes <= scm.DEFAULT_VORONOI_MAX_SCRATCH_BYTES

    # 3. Small synthetic shape (128, 64) caps cleanly at max_auto_batch=32; explicit overrides respected verbatim
    assert scm._resolve_memory_safe_voronoi_batch_size(128, 64) == (32, 32)
    assert scm._resolve_memory_safe_voronoi_batch_size(2048, 512, requested_batch_size=6, block_chunk_size=16) == (6, 16)

    # 4. Invalid CLI / API values fail closed
    src = tmp_path / "src_v271"
    _make_semantic_embed_moe_checkpoint(src, e_cnt=8, d_model=128, h_inter=64, seed=3727)
    with pytest.raises(ValueError, match="voronoi_batch_size"):
        scm.compress_hf_model_streaming(src, tmp_path / "bad_b", voronoi_batch_size=-1, device="cpu", verbose=False)
    with pytest.raises(ValueError, match="voronoi_block_chunk"):
        scm.compress_hf_model_streaming(src, tmp_path / "bad_c", voronoi_block_chunk=0, device="cpu", verbose=False)

    # 5. End-to-end CLI `--voronoi-batch-size 2 --voronoi-block-chunk 16` vs auto default keeps identical `config_fingerprint`!
    dst_cap = tmp_path / "dst_v271_cap"
    rc_cap = scm.main([
        "--model-dir", str(src),
        "--output-dir", str(dst_cap),
        "--iq-hq",
        "--voronoi-heal",
        "--turbo-voronoi",
        "--voronoi-batch-size", "2",
        "--voronoi-block-chunk", "16",
        "--voronoi-heal-passes", "1",
        "--top-m-hero", "0",
        "--top-m-warm", "2",
        "--warm-tower-rank", "0",
        "--cold-shared-rank", "4",
        "--cal-tokens", "256",
        "--heldout-eval-tokens", "64",
        "--min-warm-cosine", "0.75",
        "--min-cold-cosine", "0.75",
        "--min-layer-output-cosine", "0.75",
        "--device", "cpu",
    ])
    assert rc_cap == 0
    out_cap = capsys.readouterr().out
    assert "stage=voronoi_heal" in out_cap
    assert "batch_size=2 block_chunk=16" in out_cap, out_cap

    m_cap = json.loads((dst_cap / "helix_compression_manifest.json").read_text(encoding="utf-8"))
    assert m_cap["version"] == "2.7.2"
    assert m_cap["voronoi_turbo_used"] is True
    assert m_cap["voronoi_flips_accepted"] > 0
    assert m_cap["voronoi_extra_bytes"] == 0
    assert m_cap["voronoi_oos_mse_after"] < m_cap["voronoi_oos_mse_before"]
    assert m_cap["layers"][0]["voronoi_batch_size_used"] == 2
    assert m_cap["layers"][0]["voronoi_block_chunk_used"] == 16
    assert scm.verify_compressed_checkpoint(dst_cap)["ok"] is True

    dst_auto = tmp_path / "dst_v271_auto"
    m_auto = scm.compress_hf_model_streaming(
        src,
        dst_auto,
        iq_hq=True,
        voronoi_heal=True,
        turbo_voronoi=True,
        voronoi_batch_size=0,
        voronoi_block_chunk=32,
        voronoi_heal_passes=1,
        top_m_hero=0,
        top_m_warm=2,
        warm_tower_rank=0,
        cold_shared_rank=4,
        cal_tokens=256,
        heldout_eval_tokens=64,
        min_warm_cosine=0.75,
        min_cold_cosine=0.75,
        min_layer_output_cosine=0.75,
        device="cpu",
        verbose=False,
    )
    assert m_auto["config_fingerprint"] == m_cap["config_fingerprint"]
    assert m_auto["layers"][0]["voronoi_batch_size_used"] == 32
    assert m_auto["layers"][0]["voronoi_block_chunk_used"] == 32
    assert scm.verify_compressed_checkpoint(dst_auto)["ok"] is True


def test_14_cli_arg_parser_format_help_v272() -> None:
    """v2.7.2 regression test: `_build_arg_parser().format_help()` & `--help` succeed with zero unescaped `%`."""
    import subprocess
    import sys

    parser = scm._build_arg_parser()
    help_text = " ".join(parser.format_help().split())
    assert "--turbo-codec" in help_text
    assert "100% bit-exact checkpoint compatibility" in help_text
    assert "--voronoi-batch-size" in help_text
    assert "--voronoi-block-chunk" in help_text
    assert "--speed-codesign" in help_text

    repo_root = Path(__file__).resolve().parents[1]
    res = subprocess.run(
        [sys.executable, "-B", "scripts/stream_compress_hf_model.py", "--help"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    stdout_norm = " ".join(res.stdout.split())
    assert "--voronoi-batch-size" in stdout_norm
    assert "100% bit-exact checkpoint compatibility" in stdout_norm


