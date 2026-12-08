"""HELIX Unified Mathematical & Blackwell Accelerator Facade (`qwen_learning.accel`).

Single clean entrypoint consolidating Passes 2-9 across:
  - 4M-Context Attention & RoPE    : `Blackwell4MHadamardCache`, `YaRN4MRoPE`, `fwht_torch`
  - GatedDeltaNet Unified Engine   : `DeltaNetEngine` (Chunkwise WY Tensor-Core prefill +
                                     O(log L) associative scan + closed-form inverse rollback +
                                     mid-stream document erasure + Verified MCTS Tree Search)
  - Weight & Quantization Engines  : `BlackwellNVFP4Microscaler` (NVFP4 + LoRC-NVFP4),
                                     `LoRCHadamardLinear` (LoRC-int2), `HadamardInt2Linear`,
                                     `KroneckerFactorizedLinear`, `SpectralMoEExpertMerger`
  - Optimizers & Adaptation        : `MuonNewtonSchulzOptimizer`, `newton_schulz_orthogonalize`,
                                     `DoRArsLoRALinear`, `CayleyOrthogonalAdapter`,
                                     `FourierCirculantDoRA`, `ReversibleCouplingDoRAStack`,
                                     `OrthogonalNullspaceProjector`, `woodbury_natural_gradient_step`,
                                     `shampoo_chebyshev_precondition`, `ChebyshevSpectralOperator`
  - Speculative & Parallel Decode  : `HybridQwen4SpeculativeEngine`, `TreeSpeculativeVerifier`,
                                     `LosslessSpeculativeDecoder`, `JacobiParallelDecoder`,
                                     `AndersonFixedPointAccelerator`
  - Fast Memory & Exact Algebra    : `WoodburyFastWeightMemory`, `SuperpositionSparseMemory`,
                                     `HyperDualTensor`, `FreivaldsMatmulVerifier`,
                                     `FrequentDirectionsSketch`, `GF2ParityInvariantSolver`,
                                     `ExactLogSinkhornRouter`, `randomized_svd_fast`

Run `python -m qwen_learning.accel --verify` for an instant live hardware + self-audit report!
"""
from __future__ import annotations

import argparse
import json
import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .advanced_matrix_barriers import (
    OrthogonalNullspaceProjector,
    XNORPopcnt4MIndexer,
    matmul_hadamard_int2_plus_residual,
    quantize_hadamard_int2_plus_residual,
    spectral_merge_redundant_moe_experts,
)
from .beyond_classical import (
    AndersonFixedPointAccelerator,
    FreivaldsMatmulVerifier,
    FrequentDirectionsSketch,
    HyperDualTensor,
    JacobiParallelDecoder,
    SuperpositionSparseMemory,
)
from .blackwell_final_horizons import (
    BlackwellNVFP4Microscaler,
    HybridQwen4SpeculativeEngine,
    VerifiedDeltaNetTreeSearch,
)
from .blackwell_kv_kernel import (
    Blackwell4MConfig,
    Blackwell4MHadamardCache,
    fwht_torch,
)
from .frontier_sorcery import (
    FourierCirculantDoRA,
    WoodburyFastWeightMemory,
    YaRN4MRoPE,
    exact_speculative_marginal_distribution,
    optimize_split_brain_spec_gamma,
    speculative_verify_step,
)
from .impossible_barriers import (
    ChebyshevSpectralOperator,
    DeltaNetParallelAssociativeEngine,
    ExactLogSinkhornRouter,
    ReversibleCouplingDoRAStack,
    TreeSpeculativeVerifier,
)
from .mathematical_horizons import (
    CayleyOrthogonalAdapter,
    ChunkwiseWYDeltaNetEngine,
    KroneckerFactorizedLinear,
    MuonNewtonSchulzOptimizer,
    newton_schulz_orthogonalize,
)
from .matrix_shortcuts import (
    GF2ParityInvariantSolver,
    HadamardInt2KVCache,
    matmul_hadamard_int2_lut,
    quantize_matrix_hadamard_int2,
    randomized_svd_fast,
    shampoo_chebyshev_precondition,
    woodbury_natural_gradient_step,
)
from .ultimate_adapters import DoRArsLoRALinear
from .unified_omni_model import (
    Native4MContextModule,
    UnifiedOmniBrainModel,
    UnifiedOmniConfig,
    estimate_spark_unified_omni_footprint,
)


class DeltaNetEngine:
    """Unified GatedDeltaNet Engine combining Chunkwise WY Tensor-Core Prefill + O(log L) Scan + Rollback."""

    forward_serial = staticmethod(ChunkwiseWYDeltaNetEngine.forward_serial)
    forward_serial_outputs = staticmethod(ChunkwiseWYDeltaNetEngine.forward_serial)
    forward_serial_state = staticmethod(DeltaNetParallelAssociativeEngine.forward_serial)
    forward_chunkwise_wy = staticmethod(ChunkwiseWYDeltaNetEngine.forward_chunkwise_wy)
    forward_parallel_associative = staticmethod(DeltaNetParallelAssociativeEngine.forward_parallel_associative)
    rollback_steps = staticmethod(DeltaNetParallelAssociativeEngine.rollback_steps)
    erase_middle_segment = staticmethod(DeltaNetParallelAssociativeEngine.erase_middle_segment)


def detect_accel_hardware() -> dict[str, Any]:
    """Detect active GPU/Blackwell capabilities (RTX 5090 sm_120, DGX Spark GB10 sm_121, or CPU)."""
    cuda = torch.cuda.is_available()
    dev_name = torch.cuda.get_device_name(0) if cuda else "CPU"
    cap = tuple(torch.cuda.get_device_capability(0)) if cuda else (0, 0)
    is_blackwell = bool(cuda and cap[0] >= 12)
    try:
        import triton  # type: ignore[import-not-found]
        triton_ver = getattr(triton, "__version__", "installed")
    except Exception:
        triton_ver = None
    return {
        "torch_version": torch.__version__,
        "cuda_available": cuda,
        "device_name": dev_name,
        "compute_capability": f"{cap[0]}.{cap[1]}" if cuda else None,
        "blackwell_nvfp4_native": is_blackwell,
        "triton_version": triton_ver,
        "fp8_e4m3_dtype_available": hasattr(torch, "float8_e4m3fn"),
    }


def self_verify_all_accelerators(*, device: str = "auto") -> dict[str, Any]:
    """Fast (< 2s) live algebraic self-audit across all 9 passes of HELIX accelerators."""
    t0 = time.perf_counter()
    hw = detect_accel_hardware()
    dev = torch.device("cuda" if (device == "auto" and hw["cuda_available"]) else ("cpu" if device == "auto" else device))
    torch.manual_seed(2026)

    # 1. Canonical FWHT fp64 self-inverse
    x64 = torch.randn(8, 256, dtype=torch.float64, device=dev)
    fwht_err = float((fwht_torch(fwht_torch(x64)) - x64).abs().max().item())

    # 2. Flash Online-Softmax Tiled 4M Cache exact parity vs un-tiled
    cfg = Blackwell4MConfig(num_q_heads=16, num_kv_heads=2, head_dim=256, n_sinks=4, local_window=32, top_b_distant=64)
    cache = Blackwell4MHadamardCache(cfg, device=dev)
    cache.append(torch.randn(2, 512, 256, device=dev), torch.randn(2, 512, 256, device=dev), start_pos=3_999_488)
    q_kv = torch.randn(16, 1, 256, device=dev)
    o_plain, _ = cache.attend(q_kv, position=4_000_000, exact_full_scan=True, tile_size=None)
    o_tiled, tel_t = cache.attend(q_kv, position=4_000_000, exact_full_scan=True, tile_size=64)
    flash_tile_err = float((o_plain - o_tiled).abs().max().item())

    # 3. NVFP4 + LoRC-NVFP4 on 18x outlier matrix
    w_out = torch.randn(256, 256, device=dev)
    w_out[:, :8] *= 18.0
    _, nvfp4_metrics = BlackwellNVFP4Microscaler.quantize_lorc_nvfp4(w_out, svd_rank=16)

    # 4. Chunkwise WY DeltaNet fp64 parity
    qd = torch.randn(64, 32, dtype=torch.float64, device=dev)
    kd = F.normalize(torch.randn(64, 32, dtype=torch.float64, device=dev), dim=-1)
    vd = torch.randn(64, 32, dtype=torch.float64, device=dev)
    ad = torch.full((64,), 0.97, dtype=torch.float64, device=dev)
    bd = torch.full((64,), 0.20, dtype=torch.float64, device=dev)
    os_, ss_ = DeltaNetEngine.forward_serial(qd, kd, vd, ad, bd)
    ow_, sw_, _ = DeltaNetEngine.forward_chunkwise_wy(qd, kd, vd, ad, bd, chunk_size=16)
    wy_err = float((ow_ - os_).abs().max().item() + (sw_ - ss_).abs().max().item())

    # 5. Muon Polar-Express orthogonality
    g_ns = torch.randn(128, 128, device=dev)
    p_ns = newton_schulz_orthogonalize(g_ns, steps=5)
    u_s, _, vh_s = torch.linalg.svd(g_ns, full_matrices=False)
    muon_cos = float(F.cosine_similarity(p_ns.reshape(-1), (u_s @ vh_s).reshape(-1), dim=0).item())

    # 6. Woodbury-Cayley SO(128) spectral preservation
    lin = torch.nn.Linear(128, 128, bias=False).to(dev)
    sv0 = torch.linalg.svdvals(lin.weight.detach().float())
    cay = CayleyOrthogonalAdapter(lin, rank=8).to(dev)
    with torch.no_grad():
        cay.v_param.normal_(0.0, 0.1)
    cay.merge_into_base_()
    sv_drift = float((torch.linalg.svdvals(lin.weight.detach().float()) - sv0).abs().max().item())

    # 7. Exact Log-Sinkhorn 0.0 load CV
    _, sk = ExactLogSinkhornRouter.solve(torch.randn(128, 32, device=dev), epsilon=0.5)

    # 8. Hyper-Dual exact 2nd-order scalar check: d2/dx2 sin(x) == -sin(x)
    x_s = torch.tensor([1.2], dtype=torch.float64)
    hd_s = HyperDualTensor.seed(x_s, torch.ones_like(x_s), torch.ones_like(x_s)).sin()
    hd_err = float(abs(hd_s.d12.item() + math.sin(1.2)))

    checks = {
        "fwht_fp64_err": fwht_err,
        "flash_online_softmax_tile_err": flash_tile_err,
        "flash_tiles_used": tel_t["flash_online_softmax_tiles"],
        "lorc_nvfp4_cos": nvfp4_metrics["lorc_nvfp4_cos"],
        "lorc_nvfp4_mse_gain_x": nvfp4_metrics["mse_reduction_vs_plain_nvfp4_x"],
        "wy_deltanet_fp64_err": wy_err,
        "muon_polar_cos": round(muon_cos, 5),
        "cayley_spectral_drift": sv_drift,
        "sinkhorn_load_cv": sk["expert_load_cv"],
        "hyperdual_2nd_deriv_err": hd_err,
    }
    all_ok = bool(
        fwht_err < 1e-13
        and flash_tile_err < 1e-5
        and nvfp4_metrics["lorc_nvfp4_cos"] > 0.999
        and wy_err < 1e-11
        and muon_cos > 0.97
        and sv_drift < 1e-3
        and sk["expert_load_cv"] < 1e-5
        and hd_err < 1e-14
    )
    return {
        "ok": all_ok,
        "device_tested": str(dev),
        "hardware": hw,
        "checks": checks,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


__all__ = [
    "AndersonFixedPointAccelerator",
    "Blackwell4MConfig",
    "Blackwell4MHadamardCache",
    "BlackwellNVFP4Microscaler",
    "CayleyOrthogonalAdapter",
    "ChebyshevSpectralOperator",
    "ChunkwiseWYDeltaNetEngine",
    "DeltaNetEngine",
    "DeltaNetParallelAssociativeEngine",
    "DoRArsLoRALinear",
    "ExactLogSinkhornRouter",
    "FourierCirculantDoRA",
    "FreivaldsMatmulVerifier",
    "FrequentDirectionsSketch",
    "GF2ParityInvariantSolver",
    "HadamardInt2KVCache",
    "HybridQwen4SpeculativeEngine",
    "HyperDualTensor",
    "JacobiParallelDecoder",
    "KroneckerFactorizedLinear",
    "MuonNewtonSchulzOptimizer",
    "Native4MContextModule",
    "OrthogonalNullspaceProjector",
    "ReversibleCouplingDoRAStack",
    "SuperpositionSparseMemory",
    "TreeSpeculativeVerifier",
    "UnifiedOmniBrainModel",
    "UnifiedOmniConfig",
    "VerifiedDeltaNetTreeSearch",
    "WoodburyFastWeightMemory",
    "XNORPopcnt4MIndexer",
    "YaRN4MRoPE",
    "detect_accel_hardware",
    "estimate_spark_unified_omni_footprint",
    "exact_speculative_marginal_distribution",
    "fwht_torch",
    "matmul_hadamard_int2_lut",
    "matmul_hadamard_int2_plus_residual",
    "newton_schulz_orthogonalize",
    "optimize_split_brain_spec_gamma",
    "quantize_hadamard_int2_plus_residual",
    "quantize_matrix_hadamard_int2",
    "randomized_svd_fast",
    "self_verify_all_accelerators",
    "shampoo_chebyshev_precondition",
    "spectral_merge_redundant_moe_experts",
    "speculative_verify_step",
    "woodbury_natural_gradient_step",
]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="HELIX Unified Mathematical & Blackwell Accelerator Self-Audit")
    ap.add_argument("--verify", action="store_true", help="Run live algebraic self-audit")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda")
    args = ap.parse_args()
    out = self_verify_all_accelerators(device=args.device) if args.verify else detect_accel_hardware()
    print(json.dumps(out, indent=2, sort_keys=True))
    raise SystemExit(0 if out.get("ok", True) else 1)
