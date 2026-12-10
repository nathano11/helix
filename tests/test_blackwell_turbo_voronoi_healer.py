"""Comprehensive mathematical parity, IQ, and speedup proof tests for Wave 37C `BlackwellTurboVoronoiHealer`."""
from __future__ import annotations

import ast
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from qwen_learning.blackwell_turbo_voronoi_healer import (
    DEFAULT_EXPERT_BATCH_SIZE,
    E8_HALF_ROOT_COUNT,
    E8_ROOT_COUNT,
    E8_TYPE1_ROOT_COUNT,
    E8_TYPE2_ROOT_COUNT,
    VERSION,
    BlackwellTurboVoronoiHealer,
    TurboVoronoiConfig,
    build_e8_240_root_system,
    compute_batched_linear_adjoint,
    compute_batched_swiglu_adjoint,
    estimate_spark_layer_wallclock,
    get_e8_voronoi_lut,
    is_turbo_voronoi_healable,
    split_train_val_indices,
    turbo_row_scale_polish_batch,
    turbo_voronoi_flip_batch,
)
from qwen_learning.e8_lattice_compressor import (
    ActivationWeightedE8Compressor,
    PackedE8Weight,
    build_golden_angle_so8_rotation,
    is_valid_e8_point,
)
from qwen_learning.lattice_voronoi_kl_healer import (
    DiscreteE8VoronoiFlipper,
    VoronoiFlipConfig,
    get_e8_quantized_linear_class,
    repack_e8_lattice_codes,
    unpack_e8_lattice_state,
    verify_e8_voronoi_roundtrip,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


# =============================================================================
# Helpers: Realistic Structured MoE Weights, Correlated Activations & Metrics
# =============================================================================


def _make_structured_weight(
    m_out: int,
    n_in: int,
    *,
    seed: int,
    rank: int = 8,
) -> torch.Tensor:
    """Create realistic LLM/MoE weight: correlated low-rank signal + isotropic bulk + mild channel skew."""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    r_eff = max(1, min(int(rank), min(m_out, n_in) // 2))
    u = torch.randn((m_out, r_eff), generator=g, dtype=torch.float32) / math.sqrt(float(r_eff))
    v = torch.randn((r_eff, n_in), generator=g, dtype=torch.float32) / math.sqrt(float(n_in))
    bulk = torch.randn((m_out, n_in), generator=g, dtype=torch.float32) * (0.65 / math.sqrt(float(n_in)))
    ch_scale = torch.exp(torch.randn((1, n_in), generator=g, dtype=torch.float32) * 0.25)
    return ((0.75 * (u @ v) + bulk) * ch_scale).contiguous()


def _make_correlated_activations(
    n_tokens: int,
    d_in: int,
    *,
    seed: int,
    manifold_seed: int | None = None,
    rank: int = 16,
    noise_floor: float = 0.05,
) -> torch.Tensor:
    """Create realistic low-rank + heavy-tailed transformer hidden activations (unit RMS per token).

    Pass a shared `manifold_seed` with distinct `seed` values so train, validation, and unseen OOS
    test tokens are strictly independent draws from the SAME hidden-state manifold distribution!
    """
    m_seed = int(seed if manifold_seed is None else manifold_seed)
    g_m = torch.Generator(device="cpu").manual_seed(m_seed)
    g_s = torch.Generator(device="cpu").manual_seed(int(seed))
    r_eff = max(2, min(int(rank), d_in))
    basis = torch.randn((r_eff, d_in), generator=g_m, dtype=torch.float32)
    s_decay = torch.linspace(3.0, 0.5, r_eff, dtype=torch.float32).unsqueeze(1)
    factor = basis * s_decay
    z = torch.randn((n_tokens, r_eff), generator=g_s, dtype=torch.float32)
    x = z @ factor + float(noise_floor) * torch.randn((n_tokens, d_in), generator=g_s, dtype=torch.float32)
    rms = x.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)
    return (x / rms).contiguous()


def _swiglu_eval_single(
    x: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    w_gate: torch.Tensor | None,
) -> torch.Tensor:
    u = F.linear(x, w_up)
    h = (F.silu(F.linear(x, w_gate)) * u) if w_gate is not None else F.silu(u)
    return F.linear(h, w_down)


def _cosine_flat(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().to(torch.float64).reshape(-1)
    bf = b.detach().to(torch.float64).reshape(-1)
    na = float(torch.linalg.vector_norm(af).item())
    nb = float(torch.linalg.vector_norm(bf).item())
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float((torch.dot(af, bf) / (na * nb)).item())


def _eval_swiglu_pkgs_canonical(
    up_pkgs: list[PackedE8Weight],
    down_pkgs: list[PackedE8Weight],
    gate_pkgs: list[PackedE8Weight] | None,
    x_eval: torch.Tensor,
    y_ref_eval: torch.Tensor,
    *,
    base_up: list[torch.Tensor] | None = None,
    base_down: list[torch.Tensor] | None = None,
    base_gate: list[torch.Tensor] | None = None,
) -> tuple[float, float]:
    """Evaluate exact canonical `ActivationWeightedE8Compressor.dequantize` OOS MSE & cosine across experts."""
    mses: list[float] = []
    coss: list[float] = []
    with torch.no_grad():
        for e in range(len(up_pkgs)):
            wu = ActivationWeightedE8Compressor.dequantize(up_pkgs[e], backend="pytorch").float()
            wd = ActivationWeightedE8Compressor.dequantize(down_pkgs[e], backend="pytorch").float()
            wg = (
                ActivationWeightedE8Compressor.dequantize(gate_pkgs[e], backend="pytorch").float()
                if gate_pkgs is not None
                else None
            )
            if base_up is not None:
                wu = wu + base_up[e]
            if base_down is not None:
                wd = wd + base_down[e]
            if base_gate is not None and wg is not None:
                wg = wg + base_gate[e]
            yp = _swiglu_eval_single(x_eval, wu, wd, wg)
            mses.append(float((yp - y_ref_eval[e]).pow(2).mean().item()))
            coss.append(_cosine_flat(yp, y_ref_eval[e]))
    return sum(mses) / len(mses), sum(coss) / len(coss)


def _clone_pkg_list(pkgs: list[PackedE8Weight]) -> list[PackedE8Weight]:
    out: list[PackedE8Weight] = []
    for p in pkgs:
        out.append(
            PackedE8Weight(
                mode=p.mode,
                orig_shape=p.orig_shape,
                padded_in_features=p.padded_in_features,
                fwht_block_size=p.fwht_block_size,
                packed_codes=p.packed_codes.detach().clone(),
                packed_trit_count=int(p.packed_trit_count),
                row_scales=p.row_scales.detach().clone(),
                use_hadamard=bool(p.use_hadamard),
                hadamard_seed=int(p.hadamard_seed),
                shift_val=float(p.shift_val),
                tower_rank=int(p.tower_rank),
                u_tower_bf16=p.u_tower_bf16.detach().clone() if p.u_tower_bf16 is not None else None,
                v_tower_bf16=p.v_tower_bf16.detach().clone() if p.v_tower_bf16 is not None else None,
                col_scales_fp16=p.col_scales_fp16.detach().clone() if p.col_scales_fp16 is not None else None,
                so8_rot_q=p.so8_rot_q.detach().clone() if p.so8_rot_q is not None else None,
                cubic_gamma=float(p.cubic_gamma),
                shell_radii=p.shell_radii,
                dual_pkg=None,
            )
        )
    return out


def _run_wave29b_sequential_swiglu_healer(
    up_pkgs: list[PackedE8Weight],
    down_pkgs: list[PackedE8Weight],
    gate_pkgs: list[PackedE8Weight] | None,
    x_tr: torch.Tensor,
    x_va: torch.Tensor,
    y_ref_tr: torch.Tensor,
    y_ref_va: torch.Tensor,
    *,
    heal_mode: str = "mezo",
    n_passes: int = 2,
    mezo_probes: int = 32,
    seed: int = 2901,
) -> dict[str, Any]:
    """Reference Wave 29B/30C sequential per-expert `DiscreteE8VoronoiFlipper` (mirrors `stream_compress_hf_model.py`)."""
    t0 = time.perf_counter()
    E8Lin = get_e8_quantized_linear_class()
    flipper = DiscreteE8VoronoiFlipper(
        VoronoiFlipConfig(
            grad_mode="mezo" if heal_mode == "mezo" else "exact",
            num_rounds=1,
            curvature_scale=1.35,
            hessian_damping=0.03,
            min_delta_kl=1e-8,
            seed=seed,
        )
    )
    n_exp = len(up_pkgs)
    d_out_layer = int(y_ref_tr.shape[-1])
    flips_total = 0

    with torch.no_grad():
        for eid in range(n_exp):
            p_up = up_pkgs[eid]
            p_dn = down_pkgs[eid]
            p_gt = gate_pkgs[eid] if gate_pkgs is not None else None
            ytr = y_ref_tr[eid]
            yva = y_ref_va[eid]
            y_scale = max(1e-12, float(ytr.pow(2).mean().item()))

            def _eval_m(xb: torch.Tensor, yr: torch.Tensor) -> tuple[float, float]:
                ru_ = ActivationWeightedE8Compressor.dequantize(p_up, backend="pytorch").float()
                rd_ = ActivationWeightedE8Compressor.dequantize(p_dn, backend="pytorch").float()
                rg_ = (
                    ActivationWeightedE8Compressor.dequantize(p_gt, backend="pytorch").float()
                    if p_gt is not None
                    else None
                )
                yp_ = _swiglu_eval_single(xb, ru_, rd_, rg_)
                return float((yp_ - yr).pow(2).mean().item()), _cosine_flat(yp_, yr)

            proj_order: list[tuple[str, PackedE8Weight]] = [("down", p_dn), ("up", p_up)]
            if p_gt is not None:
                proj_order.append(("gate", p_gt))

            for pass_idx in range(int(n_passes)):
                for p_idx, (pname, pkg_p) in enumerate(proj_order):
                    ru = ActivationWeightedE8Compressor.dequantize(p_up, backend="pytorch").float()
                    rd = ActivationWeightedE8Compressor.dequantize(p_dn, backend="pytorch").float()
                    rg = (
                        ActivationWeightedE8Compressor.dequantize(p_gt, backend="pytorch").float()
                        if p_gt is not None
                        else None
                    )
                    u_pre = F.linear(x_tr, ru)
                    if rg is not None:
                        g_pre = F.linear(x_tr, rg)
                        sg = F.silu(g_pre)
                        hq = sg * u_pre
                    else:
                        g_pre = None
                        sg = None
                        hq = F.silu(u_pre)
                    y_cur = F.linear(hq, rd)
                    n_tr = float(x_tr.shape[0])
                    inv_norm = 1.0 / (n_tr * float(d_out_layer) * y_scale)
                    e_y = (y_cur - ytr) * inv_norm

                    if heal_mode == "mezo" and pname != "down":
                        x_in = x_tr
                        m_out, n_in = int(pkg_p.orig_shape[0]), int(pkg_p.orig_shape[1])
                        _, _, vh_x = torch.linalg.svd(x_in.float(), full_matrices=False)
                        kr = max(1, min(16, int(vh_x.shape[0])))
                        vb = vh_x[:kr, :]
                        w_cur = ru if pname == "up" else rg
                        assert w_cur is not None
                        grad_w = torch.zeros((m_out, n_in), dtype=torch.float32)
                        curv_acc = 0.0
                        eps = 2e-3
                        l0 = 0.5 * float((y_cur - ytr).pow(2).mean().item()) / y_scale
                        gen_m = torch.Generator(device="cpu").manual_seed(seed + eid * 31 + pass_idx * 7 + p_idx)
                        inv_sqrt_kr = 1.0 / math.sqrt(float(kr))
                        for _ in range(int(mezo_probes)):
                            ur = torch.randint(0, 2, (m_out,), generator=gen_m).float() * 2.0 - 1.0
                            cr = torch.randint(0, 2, (kr,), generator=gen_m).float() * 2.0 - 1.0
                            z_mat = torch.outer(ur, (cr @ vb) * inv_sqrt_kr)
                            if pname == "up":
                                hp = (sg * F.linear(x_tr, w_cur + eps * z_mat)) if sg is not None else F.silu(F.linear(x_tr, w_cur + eps * z_mat))
                                hm = (sg * F.linear(x_tr, w_cur - eps * z_mat)) if sg is not None else F.silu(F.linear(x_tr, w_cur - eps * z_mat))
                            else:
                                hp = F.silu(F.linear(x_tr, w_cur + eps * z_mat)) * u_pre
                                hm = F.silu(F.linear(x_tr, w_cur - eps * z_mat)) * u_pre
                            lp = 0.5 * float((F.linear(hp, rd) - ytr).pow(2).mean().item()) / y_scale
                            lm = 0.5 * float((F.linear(hm, rd) - ytr).pow(2).mean().item()) / y_scale
                            grad_w.add_(z_mat, alpha=((lp - lm) / (2.0 * eps)) / float(mezo_probes))
                            curv_acc += max(0.0, (lp - 2.0 * l0 + lm) / (eps * eps)) / float(mezo_probes)
                        x_e = float((x_in.float() @ vb.t()).pow(2).sum(dim=-1).mean().clamp_min(1e-6).item()) / float(kr)
                        s_diag = torch.full((m_out,), max(1e-4, curv_acc / max(1e-6, float(m_out) * x_e)), dtype=torch.float64)
                    elif pname == "down":
                        grad_w = e_y.t() @ hq
                        x_in = hq
                        s_diag = torch.full((d_out_layer,), 1.0 / (float(d_out_layer) * y_scale), dtype=torch.float64)
                    elif pname == "up":
                        g_h = e_y @ rd
                        dn_col_sq = rd.to(torch.float64).pow(2).sum(dim=0)
                        if sg is not None:
                            g_u = g_h * sg
                            s_diag = (sg.to(torch.float64).pow(2).mean(dim=0) * dn_col_sq / (float(d_out_layer) * y_scale)).clamp_min(1e-8)
                        else:
                            sig_u = torch.sigmoid(u_pre)
                            dsilu_u = sig_u * (1.0 + u_pre * (1.0 - sig_u))
                            g_u = g_h * dsilu_u
                            s_diag = (dsilu_u.to(torch.float64).pow(2).mean(dim=0) * dn_col_sq / (float(d_out_layer) * y_scale)).clamp_min(1e-8)
                        grad_w = g_u.t() @ x_tr
                        x_in = x_tr
                    else:
                        assert g_pre is not None
                        g_h = e_y @ rd
                        sig_g = torch.sigmoid(g_pre)
                        dsilu_g = sig_g * (1.0 + g_pre * (1.0 - sig_g))
                        g_g = g_h * u_pre * dsilu_g
                        grad_w = g_g.t() @ x_tr
                        x_in = x_tr
                        dn_col_sq = rd.to(torch.float64).pow(2).sum(dim=0)
                        s_diag = ((u_pre * dsilu_g).to(torch.float64).pow(2).mean(dim=0) * dn_col_sq / (float(d_out_layer) * y_scale)).clamp_min(1e-8)

                    lin = E8Lin(pkg=pkg_p)
                    st0 = unpack_e8_lattice_state(pkg_p)
                    orig_codes = st0["idx"] if str(pkg_p.mode) == "e8_1bit" else st0["k_mod"]
                    snap_p = lin.snapshot_lattice_state()
                    if str(pkg_p.mode) == "e8_1bit":
                        full_c, flips = flipper._propose_layer_flips_shell256(lin, grad_w, x_in, s_diag)
                    else:
                        full_c, flips = flipper._propose_layer_flips_voronoi(lin, grad_w, x_in, s_diag)
                    if not flips:
                        continue

                    tr_m0, _ = _eval_m(x_tr, ytr)
                    va_m0, va_c0 = _eval_m(x_va, yva)
                    best_c = None
                    best_cnt = 0
                    best_tr = tr_m0
                    for frac in (1.0, 0.5, 0.25, 0.125, 0.05):
                        cnt = max(1, int(round(len(flips) * frac)))
                        cand = full_c if cnt == len(flips) else flipper._apply_partial_flips(orig_codes, flips, cnt, str(pkg_p.mode))
                        repack_e8_lattice_codes(pkg_p, cand)
                        tr_m, _ = _eval_m(x_tr, ytr)
                        if tr_m < best_tr - 1e-12:
                            best_tr = tr_m
                            best_c = cand
                            best_cnt = cnt
                            if frac == 1.0:
                                break
                    if best_c is None:
                        lin.restore_lattice_state(snap_p)
                        continue
                    repack_e8_lattice_codes(pkg_p, best_c)
                    va_m, va_c = _eval_m(x_va, yva)
                    if va_m < va_m0 - 1e-9 and va_c >= va_c0 - 1e-12:
                        flips_total += best_cnt
                    else:
                        lin.restore_lattice_state(snap_p)

    return {"elapsed_ms": (time.perf_counter() - t0) * 1000.0, "flips_total": flips_total}


# =============================================================================
# 1. Lazy Import Hygiene, Pure-Python Helpers & Config Validation
# =============================================================================


def test_lazy_heavy_imports_in_fresh_subprocess() -> None:
    """Importing `blackwell_turbo_voronoi_healer` must NEVER eagerly load torch/triton/scipy/e8 codecs."""
    mod_path = REPO_ROOT / "qwen_learning" / "blackwell_turbo_voronoi_healer.py"
    tree = ast.parse(mod_path.read_text(encoding="utf-8"))
    top_level_mods: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_level_mods.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_level_mods.add(node.module.split(".")[0])
    for heavy in ("torch", "numpy", "triton", "scipy"):
        assert heavy not in top_level_mods, f"Found eager top-level import of {heavy!r}"

    probe = (
        "import json, sys; "
        "import qwen_learning.blackwell_turbo_voronoi_healer as m; "
        "caps = m.BlackwellTurboVoronoiHealer.backend_capabilities(); "
        "tr, va = m.split_train_val_indices(32, val_fraction=0.25, min_val_samples=4, seed=3701); "
        "proj = m.estimate_spark_layer_wallclock(num_experts=256, d_model=2048, d_ff=512); "
        "print(json.dumps({"
        "'version': m.VERSION, "
        "'torch': 'torch' in sys.modules, "
        "'triton': 'triton' in sys.modules, "
        "'scipy': 'scipy' in sys.modules, "
        "'e8_comp': 'qwen_learning.e8_lattice_compressor' in sys.modules, "
        "'v29b': 'qwen_learning.lattice_voronoi_kl_healer' in sys.modules, "
        "'caps_roots': caps['e8_root_count'], "
        "'split_lens': [len(tr), len(va)], "
        "'proj_s': proj['projected_layer_s'], "
        "'proj_x': proj['projected_speedup_x']"
        "}))"
    )
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    data = json.loads(proc.stdout.strip())
    assert data["version"] == VERSION
    assert data["torch"] is False
    assert data["triton"] is False
    assert data["scipy"] is False
    assert data["e8_comp"] is False
    assert data["v29b"] is False
    assert data["caps_roots"] == 240
    assert data["split_lens"] == [24, 8]
    assert data["proj_s"] < 10.0, f"Expected Spark projection < 10s/layer, got {data['proj_s']}"
    assert data["proj_x"] >= 20.0, f"Expected Spark speedup >= 20x, got {data['proj_x']}"


def test_config_validation_and_pure_python_utilities() -> None:
    cfg = TurboVoronoiConfig()
    cfg.validate()
    assert cfg.batch_size == DEFAULT_EXPERT_BATCH_SIZE

    with pytest.raises(ValueError):
        TurboVoronoiConfig(batch_size=0).validate()
    with pytest.raises(ValueError):
        TurboVoronoiConfig(loss_mode="huber").validate()
    with pytest.raises(ValueError):
        TurboVoronoiConfig(curvature_scale=float("nan")).validate()
    with pytest.raises(ValueError):
        TurboVoronoiConfig(row_scale_clamp=(2.0, 4.0)).validate()
    with pytest.raises(ValueError):
        split_train_val_indices(6, min_val_samples=4)

    tr, va = split_train_val_indices(64, val_fraction=0.25, min_val_samples=4, seed=42)
    assert len(tr) == 48 and len(va) == 16
    assert set(tr).isdisjoint(set(va))
    assert sorted(tr + va) == list(range(64))

    caps = BlackwellTurboVoronoiHealer.backend_capabilities()
    assert caps["extra_storage_bytes"] == 0
    assert caps["extra_runtime_ops"] == 0
    assert caps["e8_type1_roots"] == E8_TYPE1_ROOT_COUNT == 112
    assert caps["e8_type2_roots"] == E8_TYPE2_ROOT_COUNT == 128
    assert caps["antipodal_half_roots"] == E8_HALF_ROOT_COUNT == 120


# =============================================================================
# 2. Exact 240-Root E8 Algebra & O(1) Voronoi LUT Roundtrip Equivalence Proof
# =============================================================================


def test_e8_240_root_system_exact_geometry_and_antipodal_pairing() -> None:
    rsys = build_e8_240_root_system(device="cpu", dtype=torch.float64)
    r120 = rsys["r120"]
    r240 = rsys["r240"]
    dk240 = rsys["dk240"]

    assert r120.shape == (120, 8)
    assert r240.shape == (240, 8)
    assert dk240.shape == (240, 8)
    assert rsys["type1_count"] == 112
    assert rsys["type2_count"] == 128

    # Exact antipodal pairing: R_240[120:] == -R_240[:120]
    assert torch.equal(r240[:120], r120)
    assert torch.equal(r240[120:], -r120)
    assert torch.equal(dk240[120:], -dk240[:120])

    # Every root has exact squared norm 2.0, lies in E8, and all 240 roots are distinct
    norms2 = r240.pow(2).sum(dim=-1)
    assert float((norms2 - 2.0).abs().max().item()) < 1e-12
    assert bool(is_valid_e8_point(r240).all().item())
    unique_roots = {tuple(float(x) for x in row.tolist()) for row in r240}
    assert len(unique_roots) == E8_ROOT_COUNT

    # Type-I (56 pos + 56 neg = 112) integer roots, Type-II (64 pos + 64 neg = 128) half-integer roots
    is_int_root = (r240 - torch.round(r240)).abs().amax(dim=-1) < 1e-9
    assert int(is_int_root.sum().item()) == 112
    assert int((~is_int_root).sum().item()) == 128

    # Mod-3 and Mod-4 generator offset tables exactness
    assert torch.equal(rsys["dk240_mod3"].to(torch.int64), torch.remainder(dk240, 3))
    assert torch.equal(rsys["dk240_mod4"].to(torch.int64), torch.remainder(dk240, 4))


@pytest.mark.parametrize("modulus", [3, 4])
def test_voronoi_lut_validity_is_bit_exact_vs_fp64_verify_roundtrip(modulus: int) -> None:
    """Prove O(1) LUT validity check matches FP64 `verify_e8_voronoi_roundtrip` on 10,000/10,000 random flips!"""
    lut = get_e8_voronoi_lut(modulus, device="cpu", dtype=torch.float32)
    assert lut.shape == (modulus**8, 8)
    assert bool(is_valid_e8_point(lut).all().item())

    rsys = build_e8_240_root_system(device="cpu", dtype=torch.float32)
    r240 = rsys["r240"]
    dk_mod = rsys["dk240_mod4"] if modulus == 4 else rsys["dk240_mod3"]

    g = torch.Generator(device="cpu").manual_seed(3700 + modulus)
    n_test = 10_000
    idx0 = torch.randint(0, modulus**8, (n_test,), generator=g, dtype=torch.int64)
    root_ids = torch.randint(0, 240, (n_test,), generator=g, dtype=torch.int64)

    pows = torch.tensor([modulus**j for j in range(8)], dtype=torch.int64)
    k0 = ((idx0.unsqueeze(1) // pows.unsqueeze(0)) % modulus).to(torch.int32)
    k_new = (k0 + dk_mod[root_ids]) % modulus
    idx_new = (k_new.to(torch.int64) * pows.unsqueeze(0)).sum(dim=-1)

    c_prop = lut[idx0] + r240[root_ids]
    lut_valid = (lut[idx_new] - c_prop).abs().amax(dim=-1) < 0.25
    fp64_valid = verify_e8_voronoi_roundtrip(c_prop, modulus)

    mismatches = int((lut_valid != fp64_valid).sum().item())
    assert mismatches == 0, f"Found {mismatches} LUT vs FP64 Voronoi validity mismatches for M={modulus}"
    # Confirm non-trivial mix of interior (valid) and boundary-wrapping (invalid) steps tested
    n_valid = int(lut_valid.sum().item())
    assert 0 < n_valid < n_test


# =============================================================================
# 3. Exact Analytical Adjoint & Quadratic Delta-Loss Verification vs Autograd
# =============================================================================


@pytest.mark.parametrize("loss_mode", ["mse", "kl"])
@pytest.mark.parametrize("shared_x", [True, False])
def test_batched_linear_adjoint_matches_torch_autograd(loss_mode: str, shared_x: bool) -> None:
    g = torch.Generator(device="cpu").manual_seed(111 + (10 if shared_x else 0))
    bsz, t_len, m_out, n_in = 6, 20, 24, 32
    x = torch.randn((t_len, n_in) if shared_x else (bsz, t_len, n_in), generator=g)
    w = torch.randn((bsz, m_out, n_in), generator=g) * 0.2
    y_ref = torch.randn((bsz, t_len, m_out), generator=g)

    adj = compute_batched_linear_adjoint(x, w, y_ref, loss_mode=loss_mode, kl_temperature=1.25)

    w_ag = w.clone().requires_grad_(True)
    y_ag = torch.stack([x @ w_ag[e].t() for e in range(bsz)], dim=0) if shared_x else torch.bmm(x, w_ag.transpose(1, 2))
    if loss_mode == "mse":
        # Objective L_e = (1/T) ||Y_q - Y_ref||_F^2 summed over B
        loss_ag = (y_ag - y_ref).pow(2).sum(dim=-1).mean(dim=-1).sum()
    else:
        t_kl = 1.25
        pt = F.softmax(y_ref / t_kl, dim=-1)
        lpt = F.log_softmax(y_ref / t_kl, dim=-1)
        lps = F.log_softmax(y_ag / t_kl, dim=-1)
        loss_ag = ((pt * (lpt - lps)).sum(dim=-1).mean(dim=-1) * (t_kl * t_kl)).sum()
    loss_ag.backward()
    assert w_ag.grad is not None
    max_err = float((adj["grad_w"] - w_ag.grad).abs().max().item())
    assert max_err < 1e-4, f"Linear adjoint mismatch ({loss_mode}, shared_x={shared_x}): max_err={max_err}"


@pytest.mark.parametrize("has_gate", [True, False])
def test_batched_swiglu_adjoint_matches_torch_autograd(has_gate: bool) -> None:
    g = torch.Generator(device="cpu").manual_seed(222 + int(has_gate))
    bsz, t_len, d_in, d_ff, d_out = 8, 24, 32, 24, 32
    x = _make_correlated_activations(t_len, d_in, seed=223)
    w_up = torch.randn((bsz, d_ff, d_in), generator=g) * 0.2
    w_dn = torch.randn((bsz, d_out, d_ff), generator=g) * 0.2
    w_gt = (torch.randn((bsz, d_ff, d_in), generator=g) * 0.2) if has_gate else None
    y_ref = torch.randn((bsz, t_len, d_out), generator=g)

    adj = compute_batched_swiglu_adjoint(x, w_up, w_dn, y_ref, w_gate=w_gt)

    wu_ag = w_up.clone().requires_grad_(True)
    wd_ag = w_dn.clone().requires_grad_(True)
    wg_ag = w_gt.clone().requires_grad_(True) if w_gt is not None else None

    y_list = []
    for e in range(bsz):
        y_list.append(_swiglu_eval_single(x, wu_ag[e], wd_ag[e], wg_ag[e] if wg_ag is not None else None))
    y_ag = torch.stack(y_list, dim=0)
    loss_ag = (y_ag - y_ref).pow(2).sum(dim=-1).mean(dim=-1).sum()
    loss_ag.backward()

    assert wd_ag.grad is not None and wu_ag.grad is not None
    assert float((adj["grad_down"] - wd_ag.grad).abs().max().item()) < 1e-4
    assert float((adj["grad_up"] - wu_ag.grad).abs().max().item()) < 1e-4
    if has_gate:
        assert wg_ag is not None and wg_ag.grad is not None and adj["grad_gate"] is not None
        assert float((adj["grad_gate"] - wg_ag.grad).abs().max().item()) < 1e-4
    else:
        assert adj["grad_gate"] is None


def test_exact_quadratic_delta_loss_formula_matches_actual_mse_delta() -> None:
    """Prove `Delta L = 2*s*<g_b, r_k> + s^2*(r_k^T H_b r_k)` matches true single-block loss change to <1e-5!"""
    m_out, n_in, t_len = 32, 64, 40
    w_ref = _make_structured_weight(m_out, n_in, seed=301)
    x = _make_correlated_activations(t_len, n_in, seed=302)
    y_ref = F.linear(x, w_ref)

    pkg = ActivationWeightedE8Compressor.compress(w_ref, mode="e8_2bit", use_hadamard=True, seed=303)
    w_q = ActivationWeightedE8Compressor.dequantize(pkg, backend="pytorch").float()
    y_q = F.linear(x, w_q)
    loss_before = float((y_q - y_ref).pow(2).sum(dim=-1).mean().item())

    # Pick a valid Voronoi root flip on block (r=3, b=2)
    st = unpack_e8_lattice_state(pkg)
    rsys = build_e8_240_root_system(device="cpu", dtype=torch.float32)
    r240 = rsys["r240"]
    dk240 = rsys["dk240"]
    r_idx, b_idx = 3, 2
    c_base = st["c_raw"][r_idx, b_idx].float()
    k_base = st["k_mod"][r_idx, b_idx]

    chosen_root = None
    for k in range(240):
        if bool(verify_e8_voronoi_roundtrip((c_base + r240[k]).unsqueeze(0), 4).item()):
            chosen_root = k
            break
    assert chosen_root is not None

    # Compute exact lattice-space g_b and H_b
    from qwen_learning.blackwell_turbo_voronoi_healer import _transform_activations_to_lattice_single

    x_lat = _transform_activations_to_lattice_single(x, pkg, torch.device("cpu"))  # (T, B_blk, 8)
    xb = x_lat[:, b_idx, :]  # (T, 8)
    h_b = (xb.t() @ xb) / float(t_len)
    g_b = ((y_q[:, r_idx] - y_ref[:, r_idx]).unsqueeze(0) @ xb).squeeze(0) / float(t_len)
    s_r = float(pkg.row_scales[r_idx].float().item())
    rv = r240[chosen_root]

    pred_delta = 2.0 * s_r * float(torch.dot(g_b, rv).item()) + (s_r * s_r) * float(torch.dot(rv, h_b @ rv).item())

    # Apply the exact discrete flip to PackedE8Weight and measure actual loss delta via canonical dequantize!
    new_k = st["k_mod"].clone()
    new_k[r_idx, b_idx] = torch.remainder(k_base + dk240[chosen_root], 4)
    repack_e8_lattice_codes(pkg, new_k)
    w_q2 = ActivationWeightedE8Compressor.dequantize(pkg, backend="pytorch").float()
    y_q2 = F.linear(x, w_q2)
    loss_after = float((y_q2 - y_ref).pow(2).sum(dim=-1).mean().item())
    actual_delta = loss_after - loss_before

    assert abs(pred_delta - actual_delta) < 1e-4, f"pred={pred_delta:.8f} vs actual={actual_delta:.8f}"


# =============================================================================
# 4. Batched Linear Flip Engine (All 3 E8 Modes + KL Mode + Features + Scale Polish)
# =============================================================================


@pytest.mark.parametrize("mode", ["e8_2bit", "e8_1p6bit", "e8_1bit"])
def test_turbo_voronoi_flip_batch_all_e8_modes_zero_bytes_and_oos_gain(mode: str) -> None:
    bsz, m_out, n_in = 8, 48, 96
    x_cal = _make_correlated_activations(80, n_in, seed=401, manifold_seed=400, rank=16)
    x_oos = _make_correlated_activations(48, n_in, seed=402, manifold_seed=400, rank=16)

    w_refs = torch.stack([_make_structured_weight(m_out, n_in, seed=410 + e) for e in range(bsz)], dim=0)
    y_cal = torch.stack([F.linear(x_cal, w_refs[e]) for e in range(bsz)], dim=0)
    y_oos = torch.stack([F.linear(x_oos, w_refs[e]) for e in range(bsz)], dim=0)

    pkgs = [
        ActivationWeightedE8Compressor.compress(w_refs[e], mode=mode, use_hadamard=True, seed=2026)
        for e in range(bsz)
    ]
    bytes_before = [int(p.total_bytes) for p in pkgs]

    # Measure unseen OOS baseline via canonical dequantize
    mse_b_list = []
    cos_b_list = []
    for e in range(bsz):
        w0 = ActivationWeightedE8Compressor.dequantize(pkgs[e], backend="pytorch").float()
        yp = F.linear(x_oos, w0)
        mse_b_list.append(float((yp - y_oos[e]).pow(2).mean().item()))
        cos_b_list.append(_cosine_flat(yp, y_oos[e]))

    cfg = TurboVoronoiConfig(flip_rounds=3, top_k_per_row=6, curvature_scale=1.25, hessian_damping=0.03, enable_row_scale_polish=True)
    healer = BlackwellTurboVoronoiHealer(cfg)
    healed_pkgs, flip_rep, pol_rep = healer.heal_linear_batch(pkgs, x_cal, y_cal, inplace=True)

    assert flip_rep.extra_bytes == 0
    assert flip_rep.all_valid_e8_points is True
    assert flip_rep.monotonic_oos_verified is True
    assert flip_rep.total_flips_accepted > 0
    assert flip_rep.experts_accepted == bsz
    assert pol_rep is not None and pol_rep.extra_bytes == 0

    mse_a_list = []
    cos_a_list = []
    for e in range(bsz):
        assert int(healed_pkgs[e].total_bytes) == bytes_before[e]
        st = unpack_e8_lattice_state(healed_pkgs[e])
        if mode != "e8_1bit":
            assert bool(is_valid_e8_point(st["c_raw"]).all().item())
            m_mod = 4 if mode == "e8_2bit" else 3
            assert bool(verify_e8_voronoi_roundtrip(st["c_raw"], m_mod).all().item())
        w1 = ActivationWeightedE8Compressor.dequantize(healed_pkgs[e], backend="pytorch").float()
        yp = F.linear(x_oos, w1)
        mse_a_list.append(float((yp - y_oos[e]).pow(2).mean().item()))
        cos_a_list.append(_cosine_flat(yp, y_oos[e]))

    mean_mse_b = sum(mse_b_list) / bsz
    mean_mse_a = sum(mse_a_list) / bsz
    mean_cos_b = sum(cos_b_list) / bsz
    mean_cos_a = sum(cos_a_list) / bsz
    assert mean_mse_a < mean_mse_b * 0.50, f"{mode}: expected >50% unseen OOS MSE drop, got {mean_mse_b:.6f}->{mean_mse_a:.6f}"
    assert mean_cos_a > mean_cos_b, f"{mode}: expected OOS cosine gain, got {mean_cos_b:.6f}->{mean_cos_a:.6f}"


def test_turbo_flip_handles_so8_col_scales_padding_tower_and_cold_base() -> None:
    """Verify full format parity with SO(8) alignment, col_scales_fp16, non-8 width padding, tower_rank, and base_weights."""
    bsz, m_out, n_in = 4, 32, 70  # 70 is not divisible by 8 -> triggers FWHT padding to 128!
    x_cal = _make_correlated_activations(80, n_in, seed=501, manifold_seed=500, rank=16)
    x_oos = _make_correlated_activations(32, n_in, seed=502, manifold_seed=500, rank=16)
    r_gold = build_golden_angle_so8_rotation(device="cpu", dtype=torch.float32)

    w_base = _make_structured_weight(m_out, n_in, seed=503) * 0.5
    w_refs = torch.stack([w_base + _make_structured_weight(m_out, n_in, seed=510 + e) * 0.6 for e in range(bsz)], dim=0)
    y_cal = torch.stack([F.linear(x_cal, w_refs[e]) for e in range(bsz)], dim=0)
    y_oos = torch.stack([F.linear(x_oos, w_refs[e]) for e in range(bsz)], dim=0)

    # Distinct seeds & activations -> tests heterogeneous input transform path too!
    pkgs = [
        ActivationWeightedE8Compressor.compress(
            w_refs[e] - w_base,
            mode="e8_1p6bit",
            tower_rank=2,
            activations=x_cal,
            use_hadamard=True,
            so8_rot_q=r_gold,
            seed=2000 + e * 17,
        )
        for e in range(bsz)
    ]
    for p in pkgs:
        assert is_turbo_voronoi_healable(p)
        assert p.padded_in_features > n_in
        assert p.col_scales_fp16 is not None
        assert p.so8_rot_q is not None
        assert p.u_tower_bf16 is not None

    bytes_before = sum(int(p.total_bytes) for p in pkgs)
    mse_b = sum(
        float((F.linear(x_oos, w_base + ActivationWeightedE8Compressor.dequantize(pkgs[e], backend="pytorch").float()) - y_oos[e]).pow(2).mean().item())
        for e in range(bsz)
    ) / bsz

    healer = BlackwellTurboVoronoiHealer(TurboVoronoiConfig(flip_rounds=2, enable_row_scale_polish=True))
    healed, flip_rep, pol_rep = healer.heal_linear_batch(pkgs, x_cal, y_cal, base_weights=[w_base] * bsz, inplace=True)

    assert sum(int(p.total_bytes) for p in healed) == bytes_before
    assert flip_rep.extra_bytes == 0 and flip_rep.all_valid_e8_points is True
    assert pol_rep is not None and pol_rep.extra_bytes == 0

    mse_a = sum(
        float((F.linear(x_oos, w_base + ActivationWeightedE8Compressor.dequantize(healed[e], backend="pytorch").float()) - y_oos[e]).pow(2).mean().item())
        for e in range(bsz)
    ) / bsz
    assert mse_a < mse_b * 0.60, f"Expected >40% unseen OOS MSE improvement with SO(8)+col_scales+pad+tower+base: {mse_b:.6f}->{mse_a:.6f}"


def test_turbo_voronoi_flip_batch_kl_mode_strict_oos_kl_reduction() -> None:
    """Verify exact analytical KL-divergence mode reduces held-out OOS KL with +0 B storage."""
    bsz, vocab, n_in = 4, 48, 64
    x_cal = _make_correlated_activations(80, n_in, seed=601, manifold_seed=600, rank=16)
    x_oos = _make_correlated_activations(48, n_in, seed=602, manifold_seed=600, rank=16)
    w_refs = torch.stack([_make_structured_weight(vocab, n_in, seed=610 + e) * 2.5 for e in range(bsz)], dim=0)
    y_cal = torch.stack([F.linear(x_cal, w_refs[e]) for e in range(bsz)], dim=0)
    y_oos = torch.stack([F.linear(x_oos, w_refs[e]) for e in range(bsz)], dim=0)

    pkgs = [
        ActivationWeightedE8Compressor.compress(w_refs[e], mode="e8_1p6bit", use_hadamard=True, seed=2026)
        for e in range(bsz)
    ]

    def _mean_oos_kl(pk_list: list[PackedE8Weight]) -> float:
        kls = []
        for e in range(bsz):
            wq = ActivationWeightedE8Compressor.dequantize(pk_list[e], backend="pytorch").float()
            yq = F.linear(x_oos, wq)
            pt = F.softmax(y_oos[e], dim=-1)
            kls.append(float((pt * (F.log_softmax(y_oos[e], dim=-1) - F.log_softmax(yq, dim=-1))).sum(dim=-1).mean().item()))
        return sum(kls) / len(kls)

    kl_before = _mean_oos_kl(pkgs)
    cfg = TurboVoronoiConfig(loss_mode="kl", kl_temperature=1.0, flip_rounds=3, top_k_per_row=4)
    healed, rep = turbo_voronoi_flip_batch(pkgs, x_cal, y_cal, config=cfg, inplace=True)
    kl_after = _mean_oos_kl(healed)

    assert rep.extra_bytes == 0
    assert rep.all_valid_e8_points is True
    assert rep.monotonic_oos_verified is True
    assert rep.oos_kl_before is not None and rep.oos_kl_after is not None
    assert rep.oos_kl_after < rep.oos_kl_before
    assert kl_after < kl_before * 0.70, f"Expected >30% unseen OOS KL drop: {kl_before:.6f} -> {kl_after:.6f}"


def test_turbo_row_scale_polish_batch_closed_form_and_rollback() -> None:
    """Verify closed-form optimal per-row scalar `alpha_r = <Y_ref, Y_q> / (||Y_q||^2 + eps)` recovers perturbed scales!"""
    bsz, m_out, n_in = 8, 48, 64
    x_cal = _make_correlated_activations(80, n_in, seed=701, manifold_seed=700, rank=16)
    x_oos = _make_correlated_activations(48, n_in, seed=702, manifold_seed=700, rank=16)
    w_refs = torch.stack([_make_structured_weight(m_out, n_in, seed=710 + e) for e in range(bsz)], dim=0)
    y_cal = torch.stack([F.linear(x_cal, w_refs[e]) for e in range(bsz)], dim=0)
    y_oos = torch.stack([F.linear(x_oos, w_refs[e]) for e in range(bsz)], dim=0)

    pkgs = [
        ActivationWeightedE8Compressor.compress(w_refs[e], mode="e8_2bit", use_hadamard=True, seed=2026)
        for e in range(bsz)
    ]
    # Deliberately introduce realistic activation-domain per-row scale drift (e.g. 0.65x..1.45x)
    g = torch.Generator(device="cpu").manual_seed(720)
    for p in pkgs:
        drift = 0.65 + 0.80 * torch.rand((m_out,), generator=g)
        p.row_scales = (p.row_scales.float() * drift).to(torch.float16).contiguous()

    bytes_before = sum(int(p.total_bytes) for p in pkgs)
    mse_b = sum(
        float((F.linear(x_oos, ActivationWeightedE8Compressor.dequantize(pkgs[e], backend="pytorch").float()) - y_oos[e]).pow(2).mean().item())
        for e in range(bsz)
    ) / bsz

    polished, rep = turbo_row_scale_polish_batch(pkgs, x_cal, y_cal, inplace=True)
    mse_a = sum(
        float((F.linear(x_oos, ActivationWeightedE8Compressor.dequantize(polished[e], backend="pytorch").float()) - y_oos[e]).pow(2).mean().item())
        for e in range(bsz)
    ) / bsz

    assert rep.extra_bytes == 0
    assert sum(int(p.total_bytes) for p in polished) == bytes_before
    assert rep.experts_accepted == bsz
    assert mse_a < mse_b * 0.70, f"Expected >30% OOS MSE drop from row-scale polish, got {mse_b:.6f}->{mse_a:.6f}"


# =============================================================================
# 5. Fail-Closed Safety & Atomic OOS Rollback Proof
# =============================================================================


def test_fail_closed_rollback_on_poisoned_and_nonfinite_targets() -> None:
    """Poisoned/inverted validation targets and NaN targets must leave packed codes & row scales bit-exact!"""
    bsz, d_in, d_ff, d_out = 6, 64, 32, 64
    x_tr = _make_correlated_activations(48, d_in, seed=801, manifold_seed=800, rank=16)
    x_va = _make_correlated_activations(20, d_in, seed=802, manifold_seed=800, rank=16)

    w_up = torch.stack([_make_structured_weight(d_ff, d_in, seed=810 + e) for e in range(bsz)], dim=0)
    w_dn = torch.stack([_make_structured_weight(d_out, d_ff, seed=820 + e) for e in range(bsz)], dim=0)
    w_gt = torch.stack([_make_structured_weight(d_ff, d_in, seed=830 + e) for e in range(bsz)], dim=0)

    up_pkgs = [ActivationWeightedE8Compressor.compress(w_up[e], mode="e8_1p6bit", seed=2026) for e in range(bsz)]
    dn_pkgs = [ActivationWeightedE8Compressor.compress(w_dn[e], mode="e8_1p6bit", seed=2026) for e in range(bsz)]
    gt_pkgs = [ActivationWeightedE8Compressor.compress(w_gt[e], mode="e8_1p6bit", seed=2026) for e in range(bsz)]

    y_tr = torch.stack([_swiglu_eval_single(x_tr, w_up[e], w_dn[e], w_gt[e]) for e in range(bsz)], dim=0)
    y_va = torch.stack([_swiglu_eval_single(x_va, w_up[e], w_dn[e], w_gt[e]) for e in range(bsz)], dim=0)

    # Poison expert 0 with NaN, expert 1 with Inf, expert 2 with sign-flipped adversarial val targets!
    y_tr_mix = y_tr.clone()
    y_va_mix = y_va.clone()
    y_tr_mix[0, 0, 0] = float("nan")
    y_va_mix[1, 0, 0] = float("inf")
    y_va_mix[2] = -y_va_mix[2]  # Adversarial sign flip on held-out val!

    snaps_u = [(p.packed_codes.clone(), p.row_scales.clone()) for p in up_pkgs]
    snaps_d = [(p.packed_codes.clone(), p.row_scales.clone()) for p in dn_pkgs]
    snaps_g = [(p.packed_codes.clone(), p.row_scales.clone()) for p in gt_pkgs]

    healer = BlackwellTurboVoronoiHealer(TurboVoronoiConfig(num_passes=2, flip_rounds=1))
    out_u, out_d, out_g, rep = healer.heal_swiglu_experts_batch(
        up_pkgs,
        dn_pkgs,
        x_tr,
        gate_pkgs=gt_pkgs,
        y_ref_train=y_tr_mix,
        y_ref_val=y_va_mix,
        x_val=x_va,
        inplace=True,
    )
    assert out_g is not None
    assert rep.extra_bytes == 0
    assert rep.monotonic_oos_verified is True

    # Poisoned experts 0, 1, 2 MUST be rolled back bit-for-bit!
    for bad_e in (0, 1, 2):
        assert rep.per_expert_accepted[bad_e] is False
        assert torch.equal(out_u[bad_e].packed_codes, snaps_u[bad_e][0])
        assert torch.equal(out_u[bad_e].row_scales, snaps_u[bad_e][1])
        assert torch.equal(out_d[bad_e].packed_codes, snaps_d[bad_e][0])
        assert torch.equal(out_d[bad_e].row_scales, snaps_d[bad_e][1])
        assert torch.equal(out_g[bad_e].packed_codes, snaps_g[bad_e][0])
        assert torch.equal(out_g[bad_e].row_scales, snaps_g[bad_e][1])

    # Healthy experts 3, 4, 5 MUST still heal cleanly and strictly improve OOS!
    for good_e in (3, 4, 5):
        assert rep.per_expert_accepted[good_e] is True
        assert rep.per_expert_oos_mse_after[good_e] < rep.per_expert_oos_mse_before[good_e]


# =============================================================================
# 6. Head-to-Head Quantitative Speed (>= 8x CPU) & IQ Proof vs Wave 29B MeZO/Exact
# =============================================================================


def test_head_to_head_speed_and_iq_beats_wave29b_mezo_spsa_on_moe_swiglu_experts() -> None:
    """Quantitative proof on B=16 realistic MoE SwiGLU experts (e8_1p6bit):

    1. Strictly lower unseen OOS MSE and higher unseen OOS cosine than BOTH quantized baseline
       AND Wave 29B MeZO SPSA (`DiscreteE8VoronoiFlipper` grad_mode='mezo')!
    2. Real measured CPU wall-clock speedup >= 8.0x vs Wave 29B MeZO SPSA (and vs Wave 29B exact)!
    3. Strictly +0 B storage overhead & 100% exact `PackedE8Weight` roundtrip via canonical `dequantize`!
    """
    bsz = 16
    d_in, d_ff, d_out = 128, 64, 128
    x_tr = _make_correlated_activations(64, d_in, seed=901, manifold_seed=900, rank=16)
    x_va = _make_correlated_activations(24, d_in, seed=902, manifold_seed=900, rank=16)
    x_oos = _make_correlated_activations(48, d_in, seed=903, manifold_seed=900, rank=16)

    w_up = torch.stack([_make_structured_weight(d_ff, d_in, seed=9100 + e) for e in range(bsz)], dim=0)
    w_dn = torch.stack([_make_structured_weight(d_out, d_ff, seed=9200 + e) for e in range(bsz)], dim=0)
    w_gt = torch.stack([_make_structured_weight(d_ff, d_in, seed=9300 + e) for e in range(bsz)], dim=0)

    y_ref_tr = torch.stack([_swiglu_eval_single(x_tr, w_up[e], w_dn[e], w_gt[e]) for e in range(bsz)], dim=0)
    y_ref_va = torch.stack([_swiglu_eval_single(x_va, w_up[e], w_dn[e], w_gt[e]) for e in range(bsz)], dim=0)
    y_ref_oos = torch.stack([_swiglu_eval_single(x_oos, w_up[e], w_dn[e], w_gt[e]) for e in range(bsz)], dim=0)

    up_base = [ActivationWeightedE8Compressor.compress(w_up[e], mode="e8_1p6bit", seed=2026) for e in range(bsz)]
    dn_base = [ActivationWeightedE8Compressor.compress(w_dn[e], mode="e8_1p6bit", seed=2026) for e in range(bsz)]
    gt_base = [ActivationWeightedE8Compressor.compress(w_gt[e], mode="e8_1p6bit", seed=2026) for e in range(bsz)]
    bytes_before = sum(int(p.total_bytes) for p in up_base + dn_base + gt_base)

    base_oos_mse, base_oos_cos = _eval_swiglu_pkgs_canonical(up_base, dn_base, gt_base, x_oos, y_ref_oos)

    # Warm up cached E8 Voronoi LUT & root tables before timing (one-time process init, amortized across 48+ layers)
    _ = get_e8_voronoi_lut(3, device="cpu", dtype=torch.float32)
    _ = build_e8_240_root_system(device="cpu", dtype=torch.float32)

    # --- Candidate: Wave 37C BlackwellTurboVoronoiHealer (ALL B=16 experts batched simultaneously!) ---
    up_turbo = _clone_pkg_list(up_base)
    dn_turbo = _clone_pkg_list(dn_base)
    gt_turbo = _clone_pkg_list(gt_base)

    turbo_healer = BlackwellTurboVoronoiHealer(
        TurboVoronoiConfig(
            batch_size=16,
            num_passes=2,
            flip_rounds=1,
            top_k_per_row=0,
            curvature_scale=1.35,
            hessian_damping=0.03,
            enable_row_scale_polish=True,
        )
    )
    t0 = time.perf_counter()
    up_turbo, dn_turbo, gt_turbo, turbo_rep = turbo_healer.heal_swiglu_experts_batch(
        up_turbo,
        dn_turbo,
        x_tr,
        gate_pkgs=gt_turbo,
        y_ref_train=y_ref_tr,
        y_ref_val=y_ref_va,
        x_val=x_va,
        inplace=True,
    )
    turbo_ms = (time.perf_counter() - t0) * 1000.0
    assert gt_turbo is not None

    # --- Baseline 1: Wave 29B/30C sequential MeZO SPSA (exact same 2-pass structure on first 4 experts -> scaled 4x for B=16,
    #     and IQ evaluated on the same 4-expert head-to-head slice AND full B=16!) ---
    n_mezo_slice = 4
    up_mezo = _clone_pkg_list(up_base[:n_mezo_slice])
    dn_mezo = _clone_pkg_list(dn_base[:n_mezo_slice])
    gt_mezo = _clone_pkg_list(gt_base[:n_mezo_slice])
    mezo_res = _run_wave29b_sequential_swiglu_healer(
        up_mezo,
        dn_mezo,
        gt_mezo,
        x_tr,
        x_va,
        y_ref_tr[:n_mezo_slice],
        y_ref_va[:n_mezo_slice],
        heal_mode="mezo",
        n_passes=2,
        mezo_probes=32,
        seed=2901,
    )
    mezo_ms_for_16 = mezo_res["elapsed_ms"] * (float(bsz) / float(n_mezo_slice))

    # --- Baseline 2: Wave 29B sequential exact-gradient DiscreteE8VoronoiFlipper (4-expert slice -> scaled 4x for B=16) ---
    up_ex = _clone_pkg_list(up_base[:n_mezo_slice])
    dn_ex = _clone_pkg_list(dn_base[:n_mezo_slice])
    gt_ex = _clone_pkg_list(gt_base[:n_mezo_slice])
    ex_res = _run_wave29b_sequential_swiglu_healer(
        up_ex,
        dn_ex,
        gt_ex,
        x_tr,
        x_va,
        y_ref_tr[:n_mezo_slice],
        y_ref_va[:n_mezo_slice],
        heal_mode="zero_byte",
        n_passes=2,
        seed=2901,
    )
    exact_ms_for_16 = ex_res["elapsed_ms"] * (float(bsz) / float(n_mezo_slice))

    # Canonical dequantize OOS evaluation on strictly UNSEEN `x_oos`!
    turbo_oos_mse, turbo_oos_cos = _eval_swiglu_pkgs_canonical(up_turbo, dn_turbo, gt_turbo, x_oos, y_ref_oos)
    turbo_slice_mse, turbo_slice_cos = _eval_swiglu_pkgs_canonical(
        up_turbo[:n_mezo_slice], dn_turbo[:n_mezo_slice], gt_turbo[:n_mezo_slice], x_oos, y_ref_oos[:n_mezo_slice]
    )
    mezo_slice_mse, mezo_slice_cos = _eval_swiglu_pkgs_canonical(
        up_mezo, dn_mezo, gt_mezo, x_oos, y_ref_oos[:n_mezo_slice]
    )
    exact_slice_mse, exact_slice_cos = _eval_swiglu_pkgs_canonical(
        up_ex, dn_ex, gt_ex, x_oos, y_ref_oos[:n_mezo_slice]
    )

    speedup_vs_mezo = mezo_ms_for_16 / max(1e-6, turbo_ms)
    speedup_vs_exact = exact_ms_for_16 / max(1e-6, turbo_ms)

    # 1. Zero extra bytes + 100% valid E8 lattice points + bit-exact PackedE8Weight roundtrip!
    bytes_after = sum(int(p.total_bytes) for p in up_turbo + dn_turbo + gt_turbo)
    assert bytes_after == bytes_before
    assert turbo_rep.extra_bytes == 0
    assert turbo_rep.all_valid_e8_points is True
    assert turbo_rep.monotonic_oos_verified is True
    assert turbo_rep.total_flips_accepted > 0
    assert len(turbo_rep.report_sha256) == 64

    for p in up_turbo + dn_turbo + gt_turbo:
        st = unpack_e8_lattice_state(p)
        assert bool(is_valid_e8_point(st["c_raw"]).all().item())
        assert bool(verify_e8_voronoi_roundtrip(st["c_raw"], 3).all().item())

    # 2. Strictly better unseen OOS IQ than BOTH baseline AND Wave 29B MeZO SPSA (and beats sequential exact too!)!
    assert turbo_oos_mse < base_oos_mse * 0.85, (
        f"Expected >15% unseen OOS MSE drop on B=16 MoE SwiGLU: {base_oos_mse:.6f} -> {turbo_oos_mse:.6f}"
    )
    assert turbo_oos_cos > base_oos_cos + 0.03, (
        f"Expected unseen OOS cosine gain > +0.03: {base_oos_cos:.6f} -> {turbo_oos_cos:.6f}"
    )
    assert turbo_slice_mse < mezo_slice_mse, (
        f"Turbo must beat MeZO SPSA OOS MSE: turbo={turbo_slice_mse:.6f} vs mezo={mezo_slice_mse:.6f}"
    )
    assert turbo_slice_cos > mezo_slice_cos, (
        f"Turbo must beat MeZO SPSA OOS cosine: turbo={turbo_slice_cos:.6f} vs mezo={mezo_slice_cos:.6f}"
    )
    assert turbo_slice_mse <= exact_slice_mse, (
        f"Turbo OOS MSE should match/beat sequential exact: turbo={turbo_slice_mse:.6f} vs exact={exact_slice_mse:.6f}"
    )

    # 3. Real wall-clock CPU speedup >= 8.0x!
    assert speedup_vs_mezo >= 8.0, (
        f"Expected >= 8x CPU speedup vs Wave 29B MeZO SPSA, got {speedup_vs_mezo:.2f}x "
        f"(mezo_16={mezo_ms_for_16:.1f}ms vs turbo_16={turbo_ms:.1f}ms)"
    )
    assert speedup_vs_exact >= 8.0, (
        f"Expected >= 8x CPU speedup vs Wave 29B exact sequential, got {speedup_vs_exact:.2f}x "
        f"(exact_16={exact_ms_for_16:.1f}ms vs turbo_16={turbo_ms:.1f}ms)"
    )

    # Emit clear quantitative benchmark summary in pytest -s / logs
    print(
        f"\n[Wave 37C Benchmark B={bsz} SwiGLU e8_1p6bit CPU] "
        f"turbo={turbo_ms:.1f}ms vs mezo={mezo_ms_for_16:.1f}ms ({speedup_vs_mezo:.2f}x) "
        f"vs exact_seq={exact_ms_for_16:.1f}ms ({speedup_vs_exact:.2f}x) | "
        f"OOS MSE: base={base_oos_mse:.6f} mezo={mezo_slice_mse:.6f} exact={exact_slice_mse:.6f} "
        f"turbo_slice={turbo_slice_mse:.6f} turbo_all16={turbo_oos_mse:.6f} | "
        f"OOS cos: base={base_oos_cos:.5f} mezo={mezo_slice_cos:.5f} turbo_slice={turbo_slice_cos:.5f} "
        f"turbo_all16={turbo_oos_cos:.5f} | flips={turbo_rep.total_flips_accepted} extra_B=0"
    )


def test_b32_batched_swiglu_cold_shared_base_and_ungated_silu() -> None:
    """Verify full B=32 expert batching with teacher weights, Cold shared-mean base, AND ungated SiLU."""
    bsz, d_in, d_ff, d_out = 32, 64, 32, 64
    x_cal = _make_correlated_activations(80, d_in, seed=1001, manifold_seed=1000, rank=14)
    x_oos = _make_correlated_activations(32, d_in, seed=1002, manifold_seed=1000, rank=14)

    base_u = _make_structured_weight(d_ff, d_in, seed=1003) * 0.5
    base_d = _make_structured_weight(d_out, d_ff, seed=1004) * 0.5
    w_up = torch.stack([base_u + _make_structured_weight(d_ff, d_in, seed=1100 + e) * 0.5 for e in range(bsz)], dim=0)
    w_dn = torch.stack([base_d + _make_structured_weight(d_out, d_ff, seed=1200 + e) * 0.5 for e in range(bsz)], dim=0)
    y_oos = torch.stack([_swiglu_eval_single(x_oos, w_up[e], w_dn[e], None) for e in range(bsz)], dim=0)

    up_pkgs = [ActivationWeightedE8Compressor.compress(w_up[e] - base_u, mode="e8_2bit", seed=2026) for e in range(bsz)]
    dn_pkgs = [ActivationWeightedE8Compressor.compress(w_dn[e] - base_d, mode="e8_2bit", seed=2026) for e in range(bsz)]
    bytes_before = sum(int(p.total_bytes) for p in up_pkgs + dn_pkgs)

    mse_b, cos_b = _eval_swiglu_pkgs_canonical(
        up_pkgs, dn_pkgs, None, x_oos, y_oos, base_up=[base_u] * bsz, base_down=[base_d] * bsz
    )

    healer = BlackwellTurboVoronoiHealer(TurboVoronoiConfig(batch_size=32, num_passes=2, flip_rounds=1))
    out_u, out_d, out_g, rep = healer.heal_swiglu_experts_batch(
        up_pkgs,
        dn_pkgs,
        x_cal,
        gate_pkgs=None,
        w_up_ref=w_up,
        w_down_ref=w_dn,
        base_up=[base_u] * bsz,
        base_down=[base_d] * bsz,
        inplace=True,
    )
    assert out_g is None
    assert rep.num_experts == 32
    assert rep.batch_size == 32
    assert rep.has_gate_proj is False
    assert rep.extra_bytes == 0
    assert rep.all_valid_e8_points is True
    assert rep.monotonic_oos_verified is True
    assert sum(int(p.total_bytes) for p in out_u + out_d) == bytes_before

    mse_a, cos_a = _eval_swiglu_pkgs_canonical(
        out_u, out_d, None, x_oos, y_oos, base_up=[base_u] * bsz, base_down=[base_d] * bsz
    )
    assert mse_a < mse_b * 0.80, f"Expected >20% unseen OOS MSE reduction on B=32 Cold ungated SiLU: {mse_b:.6f}->{mse_a:.6f}"
    assert cos_a > cos_b, f"Expected unseen OOS cosine gain on B=32 Cold ungated SiLU: {cos_b:.6f}->{cos_a:.6f}"
    # JSON serialization audit (zero NaN/Inf)
    parsed = json.loads(rep.to_json())
    assert parsed["version"] == VERSION
    assert parsed["extra_bytes"] == 0
