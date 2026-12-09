"""Wave 23A CPU-verified pytest suite: Zero-Sync MoE Router Dispatch + Fused `Gate+Up+SiLU`
Batched `E8` Kernel + Native `Qwen4` 1-Layer `MTP` Speculative Verifier.

Runs strictly on CPU (`CUDA_VISIBLE_DEVICES=""`) verifying:
  1. Lazy `torch` / `triton` / `numpy` imports (AST check + isolated subprocess running pure-Python
     RTX 5090 roofline & HBM savings without loading heavy dependencies).
  2. Strict LF (`\\n`, zero `\\r`), zero unregistered `HELIX_*` tokens, and `@triton.jit` `tl.int64`
     pointer-arithmetic hygiene across all 3 fused Blackwell E8 kernels.
  3. Pillar 1 (`ZeroSyncMoERouterDispatch`): `sync_calls == 0` across 40 Qwen4 layers (vs `40`
     `.tolist()` syncs in Wave 22D baseline), `max_abs_err == 0.0` bit-exact routing & MoE scatter
     parity for `B=1` and `B=5`/`B=8` (including sentinel & zero-weight slots), and `0` graph breaks
     under `torch.compile(fullgraph=True)`.
  4. Pillar 2 (`triton_fused_batched_e8_gate_up_silu`): `< 1e-4` parity across `e8_1p6bit`, `e8_2bit`
     (+ SVD tower), `e8_1bit`, and real `PackedColdTANSE8MoEGroup` (diagonal & Tucker); exact `50.0%`
     FWHT call cut (`1` vs `2`); `0 B` intermediate gate/up HBM; `sync_calls == 0` hot path; and
     `torch.library.custom_op` (`register_fake`) + `torch.compile(fullgraph=True)` (`0` graph breaks).
  5. Pillar 3 (`Qwen4MTPSpeculativeVerifier`): `100.0%` lossless greedy token-for-token identity,
     `< 1e-5` hybrid Attention KV + Gated-DeltaNet recurrent state parity, `>= 2.8x` effective
     tokens/step, exact Leviathan rejection sampling (`TV < 0.03`), `0 B` extra embed/LM VRAM, and
     mismatched-draft negative control (`100.0%` exact tokens, safe `~1.0x` fallback, `K -> 1`).
  6. Pillar 4 (`benchmark_wave23a_live_overdrive` + fail-closed negative controls): exact Wave 22D
     measured RTX 5090 baseline (`8.82 tok/s`) compounded to `35-60+ tok/s`, plus exhaustive NaN/Inf
     and boundary fail-closed rejection checks.
"""
from __future__ import annotations

import ast
from pathlib import Path
import re
import subprocess
import sys

import pytest
import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode

from qwen_learning.live_e8_cuda_graph_speculative_decoder import (
    LIVE_RTX5090_WAVE22D_BASELINE_MS,
    QWEN4_LIVE_SPEC,
    SUPPORTED_E8_FUSED_MODES,
    TIER_COLD,
    TIER_HERO,
    TIER_INVALID,
    TIER_WARM,
    VERSION,
    AdaptiveMTPHorizonController,
    FusedE8GateUpPack,
    HybridQwen4MTPModel,
    Qwen4MTPConfig,
    Qwen4MTPSpeculativeVerifier,
    ZeroSyncMoERouterDispatch,
    benchmark_wave23a_live_overdrive,
    estimate_fused_gate_up_hbm_savings,
    estimate_rtx5090_wave23a_roofline,
    register_wave23a_custom_ops,
    track_sync_calls,
    triton_fused_batched_e8_gate_up_silu,
    unfused_batched_e8_gate_up_silu,
)
from scripts.stream_compress_hf_model import StreamingCrossExpertE8TANSLDLQCompressor

REPO_ROOT = Path(__file__).resolve().parents[1]


# =============================================================================
# 1. Lazy `torch`/`triton` Imports, Strict LF, Settings Hygiene & AST Audits
# =============================================================================
def test_lazy_torch_and_triton_imports_and_pure_python_roofline() -> None:
    """Importing live_e8_cuda_graph_speculative_decoder & running roofline math must NOT load torch/triton."""
    src_path = REPO_ROOT / "qwen_learning" / "live_e8_cuda_graph_speculative_decoder.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in ("torch", "triton", "numpy"), f"Eager import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert node.module.split(".")[0] not in ("torch", "triton", "numpy"), f"Eager import: {node.module}"

    code = (
        "import sys; "
        "import qwen_learning.live_e8_cuda_graph_speculative_decoder as m; "
        "assert 'torch' not in sys.modules, 'torch eagerly imported'; "
        "assert 'triton' not in sys.modules, 'triton eagerly imported'; "
        "hbm = m.estimate_fused_gate_up_hbm_savings(); "
        "assert hbm['fwht_reduction_pct'] == 50.0 and hbm['fused_intermediate_gate_up_hbm_bytes'] == 0; "
        "rf = m.estimate_rtx5090_wave23a_roofline(measured_mtp_tokens_per_step=3.5, draft_k=4); "
        "assert abs(rf['wave22d_measured_baseline']['tok_s'] - 8.82) < 0.02; "
        "assert rf['compound_projected_tok_s'] >= 50.0; "
        "assert 'torch' not in sys.modules and 'triton' not in sys.modules; "
        "print('WAVE23A_LAZY_OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lazy import failed: stdout={proc.stdout!r}, stderr={proc.stderr!r}"
    assert "WAVE23A_LAZY_OK" in proc.stdout


def test_strict_lf_zero_unregistered_tokens_and_triton_int64_hygiene() -> None:
    """Verify strict LF (zero CR), zero unregistered HELIX_* tokens, and tl.int64 indexing in all Triton kernels."""
    from qwen_learning.settings import REGISTRY

    registered = {entry["env"] for entry in REGISTRY}
    pat = re.compile(r"HELIX_[A-Z0-9_]+")

    mod_path = REPO_ROOT / "qwen_learning" / "live_e8_cuda_graph_speculative_decoder.py"
    test_path = Path(__file__).resolve()
    for p in (mod_path, test_path):
        raw = p.read_bytes()
        assert b"\r" not in raw, f"CR byte found in {p.name} (must be strict LF)"
        assert raw.endswith(b"\n"), f"Missing trailing LF in {p.name}"

    mod_src = mod_path.read_text(encoding="utf-8")
    unregistered = sorted({tok for tok in pat.findall(mod_src) if tok not in registered})
    assert unregistered == [], f"Unregistered tokens found: {unregistered}"

    tree = ast.parse(mod_src)
    jit_funcs: dict[str, ast.FunctionDef] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for dec in node.decorator_list:
                if isinstance(dec, ast.Attribute) and dec.attr == "jit":
                    jit_funcs[node.name] = node

    expected_kernels = (
        "_triton_fused_batched_e8_1p6bit_gate_up_silu_kernel",
        "_triton_fused_batched_e8_2bit_gate_up_silu_kernel",
        "_triton_fused_batched_e8_1bit_gate_up_silu_kernel",
    )
    for kname in expected_kernels:
        assert kname in jit_funcs, f"Missing @triton.jit kernel: {kname}"
        ksrc = ast.get_source_segment(mod_src, jit_funcs[kname]) or ""
        assert "tl.int64" in ksrc, f"Kernel {kname} must use tl.int64 pointer indexing"
        assert "tl.sigmoid" in ksrc, f"Kernel {kname} must fuse SiLU(gate) * up in registers"


# =============================================================================
# 2. Pillar 1: Zero-Sync Device-Side MoE Bucket Dispatcher
# =============================================================================
def test_sync_auditor_positive_control() -> None:
    """Non-vacuous positive control proving `track_sync_calls()` traps every CUDA-Graph-breaking op."""
    t = torch.tensor([0, 1, 1, 2], dtype=torch.int64)
    with track_sync_calls() as audit:
        _ = t.tolist()
        _ = int(t[0].item())
        _ = t.cpu()
        arr = t.numpy()
        _ = torch.from_numpy(arr.copy())
        _ = torch.nonzero(t)
        _ = torch.unique(t)
    assert audit.tolist_calls >= 1
    assert audit.item_calls >= 1
    assert audit.cpu_calls >= 1
    assert audit.numpy_calls >= 1
    assert audit.from_numpy_calls >= 1
    assert audit.nonzero_calls >= 1
    assert audit.unique_calls >= 1
    assert audit.sync_calls >= 7


def test_pillar1_zero_sync_40_layers_and_bit_exact_routing_parity() -> None:
    """Verify `sync_calls == 0` across 40 Qwen4 layers (vs 40 `.tolist()` syncs) & `0.0` routing parity."""
    gen = torch.Generator(device="cpu").manual_seed(2301)
    dispatcher = ZeroSyncMoERouterDispatch.for_qwen4_default(device="cpu")
    n_layers = int(QWEN4_LIVE_SPEC["num_hidden_layers"])
    n_exp = int(QWEN4_LIVE_SPEC["num_experts"])
    top_k = int(QWEN4_LIVE_SPEC["num_experts_per_tok"])

    # 1. Single-token decode (B=1) across ALL 40 Qwen4 layers
    idxs = [torch.randperm(n_exp, generator=gen)[:top_k].unsqueeze(0) for _ in range(n_layers)]
    ws = [F.softmax(torch.randn((1, top_k), generator=gen), dim=-1) for _ in range(n_layers)]

    with track_sync_calls() as ref_audit:
        refs = [dispatcher.reference_python_tolist_dispatch(i, w) for i, w in zip(idxs, ws)]
    assert ref_audit.sync_calls == n_layers  # Exact 40 per-layer `.tolist()` GPU->CPU syncs!
    assert ref_audit.tolist_calls == n_layers

    with track_sync_calls() as zs_audit:
        plans = [dispatcher.dispatch(i, w, validate_finite=False) for i, w in zip(idxs, ws)]
    assert zs_audit.sync_calls == 0, f"Expected 0 syncs across 40 layers, got {zs_audit.to_dict()}"

    for rp, zp in zip(refs, plans):
        assert zp.sorted_tok.tolist() == rp["sorted_tok"]
        assert zp.sorted_slot.tolist() == rp["sorted_slot"]
        assert zp.sorted_eid.tolist() == rp["sorted_eid"]
        assert zp.sorted_local_idx.tolist() == rp["sorted_local_idx"]
        assert zp.sorted_tier.tolist() == rp["sorted_tier"]
        assert zp.sorted_valid.tolist() == rp["sorted_valid"]
        assert zp.tier_counts.tolist() == rp["tier_counts"]
        assert zp.expert_counts.tolist() == rp["expert_counts"]
        assert max(abs(a - b) for a, b in zip(zp.sorted_w.tolist(), rp["sorted_w"])) == 0.0
        # Verify strictly monotonic tier buckets: HERO <= WARM <= COLD <= INVALID
        tiers = zp.sorted_tier.tolist()
        assert tiers == sorted(tiers)
        assert zp.tier_offsets.tolist() == [
            0,
            rp["tier_counts"][0],
            rp["tier_counts"][0] + rp["tier_counts"][1],
            rp["tier_counts"][0] + rp["tier_counts"][1] + rp["tier_counts"][2],
            sum(rp["tier_counts"]),
        ]

    # 2. Multi-token speculative verify batch (B=5, K=8) with padding sentinels (`eid=256`, `eid=-1`) & zero weights!
    b_spec = 5
    idx_b = torch.randint(0, n_exp, (b_spec, top_k), generator=gen, dtype=torch.int64)
    w_b = F.softmax(torch.randn((b_spec, top_k), generator=gen), dim=-1)
    idx_b[1, 7] = n_exp       # Qwen4 sentinel padding expert ID
    idx_b[2, 3] = -1          # Negative out-of-range sentinel
    w_b[3, 5] = 0.0           # Zero routing weight slot

    ref_b = dispatcher.reference_python_tolist_dispatch(idx_b, w_b)
    with track_sync_calls() as b_audit:
        plan_b = dispatcher.dispatch(idx_b, w_b, validate_finite=False)
    assert b_audit.sync_calls == 0

    assert plan_b.sorted_tok.tolist() == ref_b["sorted_tok"]
    assert plan_b.sorted_slot.tolist() == ref_b["sorted_slot"]
    assert plan_b.sorted_eid.tolist() == ref_b["sorted_eid"]
    assert plan_b.sorted_local_idx.tolist() == ref_b["sorted_local_idx"]
    assert plan_b.sorted_tier.tolist() == ref_b["sorted_tier"]
    assert plan_b.sorted_valid.tolist() == ref_b["sorted_valid"]
    assert plan_b.tier_counts.tolist() == ref_b["tier_counts"]
    assert plan_b.expert_counts.tolist() == ref_b["expert_counts"]
    assert max(abs(a - b) for a, b in zip(plan_b.sorted_w.tolist(), ref_b["sorted_w"])) == 0.0
    # Exactly 3 invalid slots pushed to the tail as TIER_INVALID
    assert plan_b.sorted_tier[-3:].tolist() == [TIER_INVALID, TIER_INVALID, TIER_INVALID]
    assert plan_b.sorted_valid[-3:].tolist() == [False, False, False]

    # 3. Bit-exact (`max_abs_err == 0.0`) end-to-end MoE scatter-combine vs Python `.tolist()` loop
    d_model = 32
    expert_mats = torch.randn((n_exp + 1, d_model, d_model), generator=gen, dtype=torch.float32) * 0.12
    expert_mats[n_exp].zero_()
    x_b = torch.randn((b_spec, d_model), generator=gen, dtype=torch.float32)

    ref_acc = torch.zeros((b_spec, d_model), dtype=torch.float32)
    for tok_i in range(b_spec):
        for slot_j in range(top_k):
            eid = int(ref_b["idx_rows"][tok_i][slot_j])
            wt = float(ref_b["w_rows"][tok_i][slot_j])
            if 0 <= eid < n_exp and wt != 0.0:
                y_e = (expert_mats[eid] * x_b[tok_i].unsqueeze(0)).sum(dim=-1)
                ref_acc[tok_i] = ref_acc[tok_i] + y_e * wt

    with track_sync_calls() as scatter_audit:
        p = dispatcher.dispatch(idx_b, w_b, validate_finite=False)
        w_sel = expert_mats.index_select(0, p.sorted_eid)
        x_sel = x_b.index_select(0, p.sorted_tok)
        y_sorted = (w_sel * x_sel.unsqueeze(1)).sum(dim=-1)
        zs_acc = dispatcher.scatter_combine_sorted_outputs(p, y_sorted)

    assert scatter_audit.sync_calls == 0
    assert float((zs_acc - ref_acc).abs().max().item()) == 0.0


def test_pillar1_torch_compile_fullgraph_zero_breaks() -> None:
    """`ZeroSyncMoERouterDispatch` compiles under `torch.compile(fullgraph=True)` with `0` graph breaks."""
    dispatcher = ZeroSyncMoERouterDispatch.for_qwen4_default(device="cpu")
    gen = torch.Generator(device="cpu").manual_seed(2302)
    d_model = 16
    expert_mats = torch.randn((257, d_model, d_model), generator=gen, dtype=torch.float32) * 0.1
    expert_mats[256].zero_()

    def _full_zero_sync_moe_step(x_in: torch.Tensor, idx_in: torch.Tensor, w_in: torch.Tensor) -> torch.Tensor:
        plan = dispatcher.dispatch(idx_in, w_in, validate_finite=False)
        w_sel = expert_mats.index_select(0, plan.sorted_eid)
        x_sel = x_in.index_select(0, plan.sorted_tok)
        y_sorted = torch.bmm(w_sel, x_sel.unsqueeze(-1)).squeeze(-1)
        return dispatcher.scatter_combine_sorted_outputs(plan, y_sorted)

    for b_sz in (1, 5):
        x_in = torch.randn((b_sz, d_model), generator=gen)
        idx_in = torch.randint(0, 256, (b_sz, 8), generator=gen, dtype=torch.int64)
        w_in = F.softmax(torch.randn((b_sz, 8), generator=gen), dim=-1)

        exp = torch._dynamo.explain(_full_zero_sync_moe_step)(x_in, idx_in, w_in)
        assert exp.graph_break_count == 0, f"B={b_sz} graph breaks: {exp.break_reasons}"

        compiled = torch.compile(_full_zero_sync_moe_step, fullgraph=True, backend="eager")
        y_comp = compiled(x_in, idx_in, w_in)
        y_eager = _full_zero_sync_moe_step(x_in, idx_in, w_in)
        assert float((y_comp - y_eager).abs().max().item()) == 0.0


# =============================================================================
# 3. Pillar 2: Fused `Gate + Up + SiLU` Single-Pass Batched `E8` Kernel
# =============================================================================
@pytest.mark.parametrize(
    ("e8_mode", "tower_rank", "in_features"),
    [
        ("e8_1p6bit", 0, 64),
        ("e8_1p6bit", 4, 70),  # non-multiple-of-8 padded width + SVD tower
        ("e8_2bit", 4, 64),    # Warm E8-2bit + SVD tower
        ("e8_1bit", 0, 64),    # E8-Shell-256 1-bit
    ],
)
def test_pillar2_fused_e8_gate_up_silu_parity_and_50pct_fwht_cut(
    e8_mode: str,
    tower_rank: int,
    in_features: int,
) -> None:
    """Verify `< 1e-4` parity vs unfused `SiLU(gate(x)) * up(x)`, `50%` FWHT cut, `0 B` gate/up HBM, & `0` syncs."""
    gen = torch.Generator(device="cpu").manual_seed(2303)
    n_exp, m_inter = 6, 32
    w_gate = torch.randn((n_exp, m_inter, in_features), generator=gen, dtype=torch.float32) * 0.20
    w_up = torch.randn((n_exp, m_inter, in_features), generator=gen, dtype=torch.float32) * 0.20
    acts = torch.randn((16, in_features), generator=gen, dtype=torch.float32)

    pack = FusedE8GateUpPack.from_dense_experts(
        w_gate, w_up, mode=e8_mode, tower_rank=tower_rank, activations=acts, seed=2303, device="cpu"
    )
    assert pack.shared_fwht is True

    cidx = torch.tensor([0, 2, 4, 5], dtype=torch.int64)

    # 1. Shared single-token input `x: (1, N)` (B=1 decode)
    x_shared = torch.randn((1, in_features), generator=gen, dtype=torch.float32)
    with track_sync_calls() as hot_audit:
        h_fused, tel_f = triton_fused_batched_e8_gate_up_silu(
            x_shared, pack, cidx, x_shared=True, validate_inputs=False, return_telemetry=True
        )
    assert hot_audit.sync_calls == 0, f"Unexpected sync in hot fused E8 path: {hot_audit.to_dict()}"

    h_unfused, tel_u = unfused_batched_e8_gate_up_silu(x_shared, pack, cidx, x_shared=True, return_telemetry=True)
    max_err = float((h_fused - h_unfused).abs().max().item())
    assert max_err < 1e-4, f"{e8_mode} shared-x max_abs_err={max_err}"
    assert tel_f["fwht_calls"] == 1 and tel_u["fwht_calls"] == 2
    assert tel_f["fwht_reduction_pct"] == 50.0
    assert tel_f["intermediate_gate_up_hbm_bytes"] == 0
    assert tel_u["intermediate_gate_up_hbm_bytes"] > 0

    # 2. Per-dispatch input `x: (K, N)` (multi-token speculative verification `B = K + 1`)
    x_batched = torch.randn((4, in_features), generator=gen, dtype=torch.float32)
    h_fused_b = triton_fused_batched_e8_gate_up_silu(x_batched, pack, cidx, x_shared=False, validate_inputs=True)
    h_unfused_b = unfused_batched_e8_gate_up_silu(x_batched, pack, cidx, x_shared=False)
    assert float((h_fused_b - h_unfused_b).abs().max().item()) < 1e-4

    # 3. BF16 I/O dtype preservation
    x_bf16 = x_shared.to(torch.bfloat16)
    h_bf16 = triton_fused_batched_e8_gate_up_silu(x_bf16, pack, cidx, x_shared=True, validate_inputs=True)
    h_bf16_ref = unfused_batched_e8_gate_up_silu(x_bf16, pack, cidx, x_shared=True)
    assert h_bf16.dtype == torch.bfloat16
    assert float((h_bf16.float() - h_bf16_ref.float()).abs().max().item()) < 1e-2


@pytest.mark.parametrize("core_mode", ["diagonal", "tucker"])
def test_pillar2_fused_cold_tans_moe_group_exact_parity(core_mode: str) -> None:
    """Verify `FusedE8GateUpPack.from_cold_tans_groups` matches `reconstruct_expert` within `< 1e-4`."""
    gen = torch.Generator(device="cpu").manual_seed(2304)
    n_exp, m_inter, n_in, r_sh = 6, 32, 64, 4
    wg_base = torch.randn((m_inter, n_in), generator=gen) * 0.15
    wu_base = torch.randn((m_inter, n_in), generator=gen) * 0.15
    wg = {e: wg_base + torch.randn((m_inter, n_in), generator=gen) * 0.04 for e in range(n_exp)}
    wu = {e: wu_base + torch.randn((m_inter, n_in), generator=gen) * 0.04 for e in range(n_exp)}
    acts = torch.randn((16, n_in), generator=gen)

    # Compress with identical seed so paired cold gate+up share ONE FWHT!
    g_grp = StreamingCrossExpertE8TANSLDLQCompressor.compress_experts(
        list(range(n_exp)), lambda e: wg[e], e8_mode="e8_1p6bit", shared_rank=r_sh,
        core_mode=core_mode, activations=acts, device="cpu", seed=2304,
    )
    u_grp = StreamingCrossExpertE8TANSLDLQCompressor.compress_experts(
        list(range(n_exp)), lambda e: wu[e], e8_mode="e8_1p6bit", shared_rank=r_sh,
        core_mode=core_mode, activations=acts, device="cpu", seed=2304,
    )

    pack = FusedE8GateUpPack.from_cold_tans_groups(g_grp, u_grp, device="cpu")
    assert pack.shared_fwht is True

    x = torch.randn((1, n_in), generator=gen)
    eids = [0, 2, 5]
    cidx = torch.tensor(eids, dtype=torch.int64)
    h_fused, tel = triton_fused_batched_e8_gate_up_silu(x, pack, cidx, return_telemetry=True)
    assert tel["fwht_calls"] == 1 and tel["fwht_reduction_pct"] == 50.0
    assert tel["intermediate_gate_up_hbm_bytes"] == 0

    refs = []
    for eid in eids:
        w_g_rec = StreamingCrossExpertE8TANSLDLQCompressor.reconstruct_expert(g_grp, eid)
        w_u_rec = StreamingCrossExpertE8TANSLDLQCompressor.reconstruct_expert(u_grp, eid)
        refs.append(F.silu(F.linear(x, w_g_rec)) * F.linear(x, w_u_rec))
    h_ref = torch.cat(refs, dim=0)
    assert float((h_fused - h_ref).abs().max().item()) < 1e-4


def test_pillar2_custom_op_fake_tensor_and_fullgraph_compile() -> None:
    """`torch.ops.helix_wave23a.fused_e8_gate_up_silu` passes FakeTensorMode & `torch.compile(fullgraph=True)` (`0` breaks)."""
    gen = torch.Generator(device="cpu").manual_seed(2305)
    ops = register_wave23a_custom_ops()
    op_fn = ops["fused_e8_gate_up_silu"]

    pack = FusedE8GateUpPack.from_dense_experts(
        torch.randn((4, 32, 64), generator=gen) * 0.2,
        torch.randn((4, 32, 64), generator=gen) * 0.2,
        mode="e8_1p6bit",
        seed=2305,
    )
    x = torch.randn((1, 64), generator=gen)
    cidx = torch.tensor([0, 2, 3], dtype=torch.int64)

    with FakeTensorMode():
        fx = torch.empty((1, 64), dtype=torch.float32)
        fgc = torch.empty(pack.gate_codes.shape, dtype=pack.gate_codes.dtype)
        fuc = torch.empty(pack.up_codes.shape, dtype=pack.up_codes.dtype)
        fgrs = torch.empty(pack.gate_row_scales.shape, dtype=torch.float32)
        furs = torch.empty(pack.up_row_scales.shape, dtype=torch.float32)
        fes = torch.empty(pack.gate_eff_signs.shape, dtype=torch.float32)
        fci = torch.empty((3,), dtype=torch.int64)
        fout = op_fn(fx, fgc, fuc, fgrs, furs, fes, fci, "e8_1p6bit", pack.fwht_block_size, 0.25, 0.25)
        assert tuple(fout.shape) == (3, 32) and fout.dtype == torch.float32

    def _compiled_op(xi, gc, uc, grs, urs, es, ci):
        return op_fn(xi, gc, uc, grs, urs, es, ci, "e8_1p6bit", pack.fwht_block_size, pack.shift_scalar_gate, pack.shift_scalar_up)

    exp = torch._dynamo.explain(_compiled_op)(
        x, pack.gate_codes, pack.up_codes, pack.gate_row_scales, pack.up_row_scales, pack.gate_eff_signs, cidx
    )
    assert exp.graph_break_count == 0, f"Pillar 2 graph breaks: {exp.break_reasons}"

    compiled = torch.compile(_compiled_op, fullgraph=True, backend="eager")
    h_comp = compiled(
        x, pack.gate_codes, pack.up_codes, pack.gate_row_scales, pack.up_row_scales, pack.gate_eff_signs, cidx
    )
    h_ref = unfused_batched_e8_gate_up_silu(x, pack, cidx)
    assert float((h_comp - h_ref).abs().max().item()) < 1e-4


def test_unified_zero_sync_plus_fused_e8_gate_up_silu_fullgraph_pipeline() -> None:
    """End-to-end Pillar 1 + Pillar 2 (`ZeroSync` -> `Fused E8 Gate+Up+SiLU` -> `scatter_combine`) has `0` syncs & `0` breaks."""
    gen = torch.Generator(device="cpu").manual_seed(2309)
    n_exp, m_inter, d_model, top_k = 8, 32, 64, 4
    w_gate = torch.randn((n_exp, m_inter, d_model), generator=gen, dtype=torch.float32) * 0.2
    w_up = torch.randn((n_exp, m_inter, d_model), generator=gen, dtype=torch.float32) * 0.2
    w_down = torch.randn((n_exp, d_model, m_inter), generator=gen, dtype=torch.float32) * 0.2

    pack = FusedE8GateUpPack.from_dense_experts(w_gate, w_up, mode="e8_1p6bit", seed=2309, device="cpu")
    dispatcher = ZeroSyncMoERouterDispatch(
        num_experts=n_exp, hero_expert_ids=(), warm_expert_ids=(), cold_expert_ids=range(n_exp), device="cpu"
    )
    ops = register_wave23a_custom_ops()
    op_fused = ops["fused_e8_gate_up_silu"]

    def _unified_moe_layer(x_in: torch.Tensor, idx_in: torch.Tensor, w_in: torch.Tensor) -> torch.Tensor:
        plan = dispatcher.dispatch(idx_in, w_in, validate_finite=False)
        x_sel = x_in.index_select(0, plan.sorted_tok)
        h_act = op_fused(
            x_sel,
            pack.gate_codes,
            pack.up_codes,
            pack.gate_row_scales,
            pack.up_row_scales,
            pack.gate_eff_signs,
            plan.sorted_local_idx,
            "e8_1p6bit",
            pack.fwht_block_size,
            pack.shift_scalar_gate,
            pack.shift_scalar_up,
        )
        wd_sel = w_down.index_select(0, plan.sorted_local_idx)
        y_sorted = torch.bmm(wd_sel, h_act.unsqueeze(-1)).squeeze(-1)
        return dispatcher.scatter_combine_sorted_outputs(plan, y_sorted)

    for b_sz in (1, 5):
        x_in = torch.randn((b_sz, d_model), generator=gen)
        idx_in = torch.randint(0, n_exp, (b_sz, top_k), generator=gen, dtype=torch.int64)
        w_in = F.softmax(torch.randn((b_sz, top_k), generator=gen), dim=-1)

        # 1. Zero-sync execution check (using direct hot-path call with validate_inputs=False)
        with track_sync_calls() as audit:
            plan = dispatcher.dispatch(idx_in, w_in, validate_finite=False)
            x_sel = x_in.index_select(0, plan.sorted_tok)
            h_hot = triton_fused_batched_e8_gate_up_silu(
                x_sel, pack, plan.sorted_local_idx, x_shared=False, validate_inputs=False
            )
            y_hot = torch.bmm(w_down.index_select(0, plan.sorted_local_idx), h_hot.unsqueeze(-1)).squeeze(-1)
            out_hot = dispatcher.scatter_combine_sorted_outputs(plan, y_hot)
        assert audit.sync_calls == 0, f"B={b_sz} unified pipeline syncs: {audit.to_dict()}"

        # 2. Fullgraph torch.compile (0 graph breaks!)
        exp = torch._dynamo.explain(_unified_moe_layer)(x_in, idx_in, w_in)
        assert exp.graph_break_count == 0, f"B={b_sz} unified graph breaks: {exp.break_reasons}"
        compiled = torch.compile(_unified_moe_layer, fullgraph=True, backend="eager")
        out_comp = compiled(x_in, idx_in, w_in)
        assert float((out_comp - out_hot).abs().max().item()) < 1e-5

        # 3. Unfused Python `.tolist()` MoE reference parity (< 1e-4)
        ref_out = torch.zeros((b_sz, d_model), dtype=torch.float32)
        idx_l = idx_in.tolist()
        w_l = w_in.tolist()
        for t_i in range(b_sz):
            for s_j in range(top_k):
                eid = int(idx_l[t_i][s_j])
                wt = float(w_l[t_i][s_j])
                h_u = unfused_batched_e8_gate_up_silu(
                    x_in[t_i : t_i + 1], pack, torch.tensor([eid], dtype=torch.int64), x_shared=True
                )
                y_u = F.linear(h_u, w_down[eid])[0]
                ref_out[t_i] = ref_out[t_i] + y_u * wt
        assert float((out_comp - ref_out).abs().max().item()) < 1e-4


# =============================================================================
# 4. Pillar 3: Native `Qwen4` 1-Layer `MTP` + `E8-1Bit` Speculative Verifier
# =============================================================================
def test_pillar3_qwen4_mtp_lossless_greedy_hybrid_cache_and_speedup() -> None:
    """Verify `100.0%` lossless greedy token identity, hybrid KV+DeltaNet parity `< 1e-5`, and `>= 2.8x` tok/step."""
    cfg = Qwen4MTPConfig(
        vocab_size=64,
        d_model=64,
        n_heads=4,
        d_ff=128,
        layer_types=("full_attention", "linear_attention", "linear_attention", "full_attention"),
        max_seq_len=256,
        primary_residual_scale=0.16,
        tail_residual_scale=0.03,
        mtp_e8_1bit=True,
    )
    model = HybridQwen4MTPModel(cfg, seed=2306, device="cpu")
    verifier = Qwen4MTPSpeculativeVerifier(model)
    prompt = [4, 19, 31, 7, 52, 11, 2, 27]

    base_tokens, _, base_cache = verifier.generate_baseline_autoregressive(
        prompt, max_new_tokens=48, temperature=0.0, seed=2306, return_cache=True
    )
    mtp_res = verifier.generate_speculative_mtp(
        prompt, max_new_tokens=48, draft_k=4, adaptive_k=True, temperature=0.0, seed=2306, return_cache=True
    )

    assert mtp_res.tokens == base_tokens, "MTP greedy decode must be 100.0% token-for-token identical!"
    assert mtp_res.tokens_generated == 48
    assert mtp_res.tokens_per_verify_step >= 2.8, f"Expected >= 2.8 tok/step, got {mtp_res.tokens_per_verify_step:.3f}"
    assert mtp_res.extra_embed_lm_bytes == 0
    assert mtp_res.mtp_e8_1bit_bytes > 0

    # Verify BOTH Attention KV AND Gated-DeltaNet recurrent state match autoregressive baseline `< 1e-5`!
    assert base_cache is not None and mtp_res.cache is not None
    for l_idx, ltype in enumerate(cfg.layer_types):
        if ltype == "full_attention":
            assert float((base_cache.k_layers[l_idx] - mtp_res.cache.k_layers[l_idx]).abs().max().item()) < 1e-5
            assert float((base_cache.v_layers[l_idx] - mtp_res.cache.v_layers[l_idx]).abs().max().item()) < 1e-5
        else:
            assert float((base_cache.recurrent_states[l_idx] - mtp_res.cache.recurrent_states[l_idx]).abs().max().item()) < 1e-5


def test_pillar3_mtp_stochastic_rejection_sampling_and_mismatched_draft_fallback() -> None:
    """Verify exact Leviathan rejection sampling (`TV < 0.03`) and safe `~1.0x` fallback on mismatched drafts."""
    cfg = Qwen4MTPConfig(vocab_size=48, d_model=48, n_heads=4, d_ff=96, max_seq_len=128)
    model = HybridQwen4MTPModel(cfg, seed=2307, device="cpu")
    verifier = Qwen4MTPSpeculativeVerifier(model)

    # 1. Exact stochastic rejection sampling distribution check (T = 1.0, 2500 Monte Carlo trials)
    stat_gen = torch.Generator(device="cpu").manual_seed(777)
    p_z = torch.tensor([2.4, 1.6, 0.9, 0.2, -0.3, -0.7, -1.1, -1.8], dtype=torch.float32)
    q_z = torch.tensor([1.1, 2.0, 0.4, 0.8, 0.0, -0.4, -0.9, -1.3], dtype=torch.float32)
    p_true = F.softmax(p_z, dim=-1)
    q_draft = F.softmax(q_z, dim=-1)

    n_trials = 2500
    counts = torch.zeros((8,), dtype=torch.float64)
    target_2 = torch.stack((p_z, p_z), dim=0)
    for _ in range(n_trials):
        d_tok = int(torch.multinomial(q_draft, num_samples=1, generator=stat_gen).item())
        step = verifier.verify_logits([d_tok], target_2, draft_probs=[q_draft], temperature=1.0, gen=stat_gen)
        counts[step.emitted_tokens[0]] += 1.0
    p_emp = (counts / float(n_trials)).to(torch.float32)
    tv_dist = 0.5 * float((p_emp - p_true).abs().sum().item())
    assert tv_dist < 0.03, f"Rejection sampling TV distance too high: {tv_dist:.4f}"

    # 2. Mismatched / adversarial draft negative control: 100.0% lossless tokens + safe ~1.0x fallback + K->1
    prompt = [1, 9, 14, 22, 5, 33]
    base_tokens, _, base_cache = verifier.generate_baseline_autoregressive(
        prompt, max_new_tokens=32, temperature=0.0, seed=2307, return_cache=True
    )
    adv_gen = torch.Generator(device="cpu").manual_seed(9999)

    def _adversarial_draft(_j: int, _hist: list[int]) -> torch.Tensor:
        return torch.randn((cfg.vocab_size,), generator=adv_gen, dtype=torch.float32) * 0.05

    neg_res = verifier.generate_speculative_mtp(
        prompt,
        max_new_tokens=32,
        draft_k=4,
        adaptive_k=True,
        temperature=0.0,
        seed=2307,
        draft_override=_adversarial_draft,
        return_cache=True,
    )
    assert neg_res.tokens == base_tokens, "Mismatched draft MUST still produce 100.0% exact target tokens!"
    assert 1.0 <= neg_res.tokens_per_verify_step <= 1.25
    assert neg_res.final_k == 1
    assert base_cache is not None and neg_res.cache is not None
    for l_idx, ltype in enumerate(cfg.layer_types):
        if ltype == "full_attention":
            assert float((base_cache.k_layers[l_idx] - neg_res.cache.k_layers[l_idx]).abs().max().item()) < 1e-5
        else:
            assert float((base_cache.recurrent_states[l_idx] - neg_res.cache.recurrent_states[l_idx]).abs().max().item()) < 1e-5


# =============================================================================
# 5. Pillar 4: Live RTX 5090 Compound Roofline & Fail-Closed Negative Controls
# =============================================================================
def test_pillar4_rtx5090_live_overdrive_benchmark_and_roofline() -> None:
    """End-to-end `benchmark_wave23a_live_overdrive` passes ALL 4 pillars & pushes RTX 5090 `8.82 -> 35-60+ tok/s`."""
    rep = benchmark_wave23a_live_overdrive(num_tokens=40, sampling_trials=2000, seed=2026, device="cpu")
    assert rep["ok"] is True, f"Wave 23A benchmark failed: {rep}"
    assert rep["version"] == VERSION

    p1 = rep["pillar1_zero_sync_router"]
    assert p1["baseline_sync_calls"] == 40
    assert p1["zero_sync_calls"] == 0
    assert p1["moe_scatter_sync_calls"] == 0
    assert p1["routing_mismatches"] == 0
    assert p1["routing_weight_max_abs_err"] == 0.0
    assert p1["moe_scatter_max_abs_err"] == 0.0
    assert p1["compile_graph_breaks"] == 0
    assert p1["compile_exact_match"] is True

    p2 = rep["pillar2_fused_e8_gate_up_silu"]
    for mode_name in SUPPORTED_E8_FUSED_MODES:
        m = p2["modes"][mode_name]
        assert m["max_abs_err"] < 1e-4
        assert m["shared_fwht"] is True
        assert m["fused_fwht_calls"] == 1
        assert m["unfused_fwht_calls"] == 2
        assert m["fwht_reduction_pct"] == 50.0
        assert m["intermediate_gate_up_hbm_bytes"] == 0
    assert p2["compile_graph_breaks"] == 0
    assert p2["compile_max_abs_err"] < 1e-4

    p3 = rep["pillar3_qwen4_mtp_verifier"]
    assert p3["greedy_exact_match_rate"] == 1.0
    assert p3["hybrid_kv_deltanet_max_abs_err"] < 1e-5
    assert p3["tokens_per_verify_step"] >= 2.8
    assert p3["extra_embed_lm_bytes"] == 0
    assert p3["sampling_tv_distance"] < 0.03
    assert p3["mismatched_draft_exact_match_rate"] == 1.0
    assert 1.0 <= p3["mismatched_draft_tokens_per_step"] <= 1.25
    assert p3["mismatched_draft_final_k"] == 1

    rf = rep["pillar4_rtx5090_live_roofline"]
    b = rf["wave22d_measured_baseline"]
    assert b["ple_ms"] == pytest.approx(LIVE_RTX5090_WAVE22D_BASELINE_MS["ple"])
    assert b["linear_attn_ms"] == pytest.approx(LIVE_RTX5090_WAVE22D_BASELINE_MS["linear_attn"])
    assert b["experts_ms"] == pytest.approx(LIVE_RTX5090_WAVE22D_BASELINE_MS["experts"])
    assert b["other_ms"] == pytest.approx(LIVE_RTX5090_WAVE22D_BASELINE_MS["other"])
    assert b["total_ms_per_tok"] == pytest.approx(113.36, abs=0.02)
    assert b["tok_s"] == pytest.approx(8.82, abs=0.02)
    assert rf["stage1_zero_sync_router"]["host_syncs_per_tok"] == 0
    assert rf["stage2_fused_gate_up_silu_e8"]["fwht_reduction_pct"] == 50.0
    assert rf["stage3_cudagraph_fullgraph_b1"]["tok_s"] >= 30.0
    assert rf["compound_projected_tok_s"] >= 35.0
    assert rf["stage4_mtp_speculative_overdrive"]["high_predictability_4p2x"]["effective_tok_s"] >= 60.0
    assert all(rep["negative_controls"].values())


def test_fail_closed_nan_inf_and_boundary_negative_controls() -> None:
    """Exhaustive fail-closed rejection of NaN/Inf, out-of-bounds indices, and invalid configs."""
    dispatcher = ZeroSyncMoERouterDispatch.for_qwen4_default(device="cpu")
    idx = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=torch.int64)
    w_ok = torch.full((1, 8), 0.125, dtype=torch.float32)

    # 1. NaN / Inf routing weights rejected fail-closed when validate_finite=True
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        w_bad = w_ok.clone()
        w_bad[0, 3] = bad_val
        with pytest.raises(ValueError, match="non-finite"):
            dispatcher.dispatch(idx, w_bad, validate_finite=True)

    with pytest.raises(ValueError, match="2D"):
        dispatcher.dispatch(idx[0], w_ok[0])
    with pytest.raises(ValueError, match="Shape mismatch"):
        dispatcher.dispatch(idx, w_ok[:, :4])
    with pytest.raises(ValueError):
        ZeroSyncMoERouterDispatch(0)
    with pytest.raises(ValueError, match="both hero and warm"):
        ZeroSyncMoERouterDispatch(8, hero_expert_ids=(0, 1), warm_expert_ids=(1, 2))

    # 2. NaN / Inf / OOB cidx / shape errors rejected by fused Gate+Up+SiLU kernel
    gen = torch.Generator(device="cpu").manual_seed(2308)
    pack = FusedE8GateUpPack.from_dense_experts(
        torch.randn((4, 16, 32), generator=gen) * 0.2,
        torch.randn((4, 16, 32), generator=gen) * 0.2,
        mode="e8_1p6bit",
        seed=2308,
    )
    x_ok = torch.randn((1, 32), generator=gen)
    cidx_ok = torch.tensor([0, 2], dtype=torch.int64)

    for bad_val in (float("nan"), float("inf")):
        x_bad = x_ok.clone()
        x_bad[0, 5] = bad_val
        with pytest.raises(ValueError, match="non-finite"):
            triton_fused_batched_e8_gate_up_silu(x_bad, pack, cidx_ok, validate_inputs=True)

    with pytest.raises(ValueError, match="out of range"):
        triton_fused_batched_e8_gate_up_silu(x_ok, pack, torch.tensor([0, 99], dtype=torch.int64), validate_inputs=True)
    with pytest.raises(ValueError, match="feature dim"):
        triton_fused_batched_e8_gate_up_silu(torch.randn((1, 16)), pack, cidx_ok)

    # 3. NaN / Inf logits & probs rejected by MTP verifier
    z_ok = torch.randn((3, 16), generator=gen)
    z_nan = z_ok.clone()
    z_nan[1, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        Qwen4MTPSpeculativeVerifier.verify_logits([1, 2], z_nan, temperature=0.0)

    q_nan = F.softmax(z_ok[0], dim=-1)
    q_nan[0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        Qwen4MTPSpeculativeVerifier.verify_logits([1, 2], z_ok, draft_probs=[q_nan, F.softmax(z_ok[1], dim=-1)], temperature=1.0)

    with pytest.raises(ValueError, match="vocab bounds"):
        Qwen4MTPSpeculativeVerifier.verify_logits([99, 1], z_ok, temperature=0.0)
    with pytest.raises(ValueError, match="target_logits shape"):
        Qwen4MTPSpeculativeVerifier.verify_logits([1], z_ok, temperature=0.0)

    # 4. Invalid roofline & horizon inputs
    with pytest.raises(ValueError):
        estimate_rtx5090_wave23a_roofline(measured_mtp_tokens_per_step=0.5)
    with pytest.raises(ValueError):
        estimate_rtx5090_wave23a_roofline(measured_mtp_tokens_per_step=float("nan"))
    with pytest.raises(ValueError):
        estimate_rtx5090_wave23a_roofline(draft_k=0)
    with pytest.raises(ValueError):
        estimate_fused_gate_up_hbm_savings(active_experts=0)
    with pytest.raises(ValueError):
        AdaptiveMTPHorizonController(initial_k=5, min_k=1, max_k=3)
